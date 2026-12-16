# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 NVFP4 routed experts with bf16 activations on AITER FlyDSL's
`moe_2stage_a16wmix` (gfx950, prefill-sized batches).

From the routing outputs on, this replaces what `Inkling2Experts.forward`
runs for these experts:

    layout_rows -> bmm_a16(w13) -> swiglu_quantize(bf16) -> bmm_a16(w2) -> combine
    sorted_layout -> gemm1 (w13 + SiTU) -> gemm2 (w2, reduce) -> combine

with the same rounding points: weights decoded exactly to bf16, fp32
accumulation, `acc * expert_scale` rounded to bf16, the softcapped SiTU times
the routing weight rounded to bf16, the down projection's `acc *
expert_scale` rounded to bf16 and the fp32 `combine`. Only the accumulation
order and the device-library tanh/exp2 differ.

It needs an AITER whose a16w4 stages take `w_dtype="nvfp4"` (`row_scale` in
`flydsl_a16w4_gemm1`); with any other AITER, every call keeps the Triton path.
"""

import functools
import importlib
import inspect
import math
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_AITER_A16 = "aiter.ops.flydsl.kernels.moe_2stage_a16wmix"
# Below this many tokens the Triton GEMMs are as fast (0.99x at 512 tokens).
MIN_TOKENS = 768


class Config(NamedTuple):
    bm: int  # rows per FlyDSL block, both stages; divides the token tile
    n1: int  # gemm1 tile_n (SiTU output columns)
    k1: int  # gemm1 tile_k
    bnt1: int  # gemm1 weight cache modifier (0 cached, 2 non-temporal)
    n2: int  # gemm2 tile_n
    k2: int  # gemm2 tile_k
    bnt2: int


def default_config(tokens: int, tile: int) -> Config:
    bnt1 = 2 if tokens <= 1024 else 0
    bnt2 = 2 if tokens < 2048 else 0
    return Config(min(64, tile), 128, 128, bnt1, 256, 128, bnt2)


@functools.cache
def aiter_a16():
    """AITER's a16w4 MoE stages if they take NVFP4 weights, else None."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return None
    try:
        module = importlib.import_module(_AITER_A16)
        gemm1 = inspect.signature(module.flydsl_a16w4_gemm1)
    except Exception as e:  # any failure keeps the Triton path
        logger.info_once("Inkling2 NVFP4 experts: no AITER FlyDSL a16w4 (%s)", e)
        return None
    if "row_scale" not in gemm1.parameters:
        logger.info_once("Inkling2 NVFP4 experts: AITER FlyDSL a16w4 lacks NVFP4")
        return None
    return module


def eligible(experts, x: torch.Tensor, plan) -> bool:
    """Whether `Inkling2Experts.forward` of `x` runs here."""
    if x.shape[0] < MIN_TOKENS or x.dtype != torch.bfloat16:
        return False
    if not (experts.gate_cap > 0 and experts.up_cap > 0):
        return False
    cfg = default_config(x.shape[0], plan.tile)
    hidden, inter = experts.hidden_size, experts.intermediate_size
    return (
        plan.tile % cfg.bm == 0
        and hidden % cfg.k1 == 0
        and hidden % cfg.n2 == 0
        and inter % cfg.n1 == 0
        and inter % cfg.k2 == 0
        and aiter_a16() is not None
    )


@triton.jit(do_not_specialize=["max_ctas", "n_tokens"])
def _sorted_tiles_kernel(
    Tiles,
    NewStart,
    Eids,
    Ids,
    Cumsum,
    max_ctas,
    n_tokens,
    NUM_EXPERTS: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    CTAS_POW2: tl.constexpr,
):
    """One program. Each tile of the route layout keeps its rows, padded to
    a multiple of BM: its new start, the expert of each BM block, the total
    rows (Cumsum) and the ids of the pad rows (token `n_tokens`)."""
    t = tl.arange(0, CTAS_POW2)
    num_tiles = tl.load(Tiles + 2 * max_ctas)
    live = t < num_tiles
    expert = tl.load(Tiles + t, mask=live, other=0)
    expert = tl.minimum(tl.maximum(expert, 0), NUM_EXPERTS - 1)
    row_end = tl.load(Tiles + max_ctas + t, mask=live, other=0)
    rows = tl.where(live, row_end - t * TILE, 0)
    padded = (rows + BM - 1) // BM * BM
    start = tl.cumsum(padded, 0) - padded
    tl.store(NewStart + t, start, mask=t < max_ctas)
    tl.store(Cumsum, tl.sum(padded, 0))
    for j in tl.static_range(TILE // BM):
        tl.store(Eids + start // BM + j, expert, mask=live & (j * BM < padded))
    for j in tl.static_range(BM):
        tl.store(Ids + start + rows + j, n_tokens, mask=live & (j < padded - rows))


@triton.jit(do_not_specialize=["n"])
def _sorted_rows_kernel(
    Src2Dst,
    Gammas,
    Tiles,
    NewStart,
    Es13,
    Es2,
    Ids,
    RowScale,
    Sw2,
    SrcRow,
    n,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per (token, slot): the packed id `token | slot << 24` at its sorted
    row, that row's (w13 expert scale, routing weight) and w2 expert scale,
    and its row of the reduce output for `combine` (-1 when not routed)."""
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = p < n
    dst = tl.load(Src2Dst + p, mask=in_range, other=-1)
    routed = in_range & (dst >= 0)
    t = tl.where(routed, dst // TILE, 0)
    expert = tl.load(Tiles + t, mask=routed, other=0)
    row = tl.load(NewStart + t, mask=routed, other=0) + (dst - t * TILE)
    token = p // TOPK
    tl.store(Ids + row, token | ((p - token * TOPK) << 24), mask=routed)
    es13 = tl.load(Es13 + expert, mask=routed, other=0.0)
    gamma = tl.load(Gammas + dst, mask=routed, other=0.0)
    tl.store(RowScale + 2 * row, es13, mask=routed)
    tl.store(RowScale + 2 * row + 1, gamma, mask=routed)
    tl.store(Sw2 + row, tl.load(Es2 + expert, mask=routed, other=0.0), mask=routed)
    tl.store(SrcRow + p, tl.where(routed, p, -1), mask=in_range)


def sorted_layout(
    src2dst, gammas, tiles, plan, topk, n_tokens, num_experts, es13, es2, bm
) -> dict[str, torch.Tensor]:
    """FlyDSL's sorted layout of the `route` outputs, each expert's rows
    padded to `bm` (not to the token tile), without a host sync."""
    assert plan.tile % bm == 0, (plan.tile, bm)
    device = src2dst.device
    rows = plan.rows
    n = src2dst.numel()
    layout = {
        "ids": torch.empty(rows, dtype=torch.int32, device=device),
        "eids": torch.empty(rows // bm, dtype=torch.int32, device=device),
        "cumsum": torch.empty(1, dtype=torch.int32, device=device),
        "row_scale": torch.empty((rows, 2), dtype=torch.float32, device=device),
        "sw2": torch.empty(rows, dtype=torch.float32, device=device),
        "src_row": torch.empty(n, dtype=torch.int32, device=device),
    }
    new_start = torch.empty(plan.max_ctas, dtype=torch.int32, device=device)
    _sorted_tiles_kernel[(1,)](
        tiles,
        new_start,
        layout["eids"],
        layout["ids"],
        layout["cumsum"],
        plan.max_ctas,
        n_tokens,
        NUM_EXPERTS=num_experts,
        TILE=plan.tile,
        BM=bm,
        CTAS_POW2=plan.ctas_pow2,
    )
    block = 256
    _sorted_rows_kernel[(triton.cdiv(n, block),)](
        src2dst,
        gammas,
        tiles,
        new_start,
        es13,
        es2,
        layout["ids"],
        layout["row_scale"],
        layout["sw2"],
        layout["src_row"],
        n,
        TOPK=topk,
        TILE=plan.tile,
        BLOCK=block,
    )
    return layout


def _run(experts, x, routing, plan, cfg: Config) -> torch.Tensor:
    from .moe import combine

    a16 = aiter_a16()
    src2dst, gammas, _, tiles = routing
    tokens, hidden = x.shape
    inter, topk = experts.intermediate_size, experts.topk
    num_experts = experts.num_experts
    layout = sorted_layout(
        src2dst,
        gammas,
        tiles,
        plan,
        topk,
        tokens,
        num_experts,
        experts.w13_expert_scale,
        experts.w2_expert_scale,
        cfg.bm,
    )
    intermediate = x.new_empty((plan.rows, inter))
    down = x.new_empty((tokens * topk, hidden))
    common = dict(
        sorted_expert_ids=layout["eids"],
        cumsum_tensor=layout["cumsum"],
        NE=num_experts,
        D_HIDDEN=hidden,
        D_INTER=inter,
        topk=topk,
        tile_m=cfg.bm,
        xcd_swizzle=1,
        w_dtype="nvfp4",
    )
    a16.flydsl_a16w4_gemm1(
        a_bf16=x,
        w1_u8=experts.w13_weight,
        w1_scale_u8=experts.w13_weight_scale,
        m_indices=layout["ids"],
        inter_sorted_bf16=intermediate,
        n_tokens=tokens,
        tile_n=cfg.n1,
        tile_k=cfg.k1,
        b_nt=cfg.bnt1,
        act="softcap_situ",
        situ_beta=float(experts.gate_cap),
        situ_linear_beta=float(experts.up_cap),
        swiglu_limit=math.inf,
        activation_bf16=True,
        row_scale=layout["row_scale"],
        **common,
    )
    a16.flydsl_a16w4_gemm2(
        inter_sorted_bf16=intermediate,
        w2_u8=experts.w2_weight,
        w2_scale_u8=experts.w2_weight_scale,
        sorted_token_ids=layout["ids"],
        sorted_weights=layout["sw2"],
        flat_out=down,
        M_logical=tokens,
        max_sorted=plan.rows,
        tile_n=cfg.n2,
        tile_k=cfg.k2,
        b_nt=cfg.bnt2,
        epilog="reduce",
        **common,
    )
    return combine(down, layout["src_row"], topk, x.dtype)


_warmed = False


def _warm_up(experts, x, routing, plan) -> None:
    """On the first call (vLLM's profile run, the largest batch), build each
    other config `default_config` picks for fewer tokens, so no request
    compiles a FlyDSL kernel. The outputs are discarded."""
    global _warmed
    if _warmed or torch.cuda.is_current_stream_capturing():
        return
    _warmed = True
    here = default_config(x.shape[0], plan.tile)
    others = {default_config(t, plan.tile) for t in range(MIN_TOKENS, x.shape[0])}
    for cfg in others - {here}:
        if plan.tile % cfg.bm == 0:
            _run(experts, x, routing, plan, cfg)


def experts_forward(experts, x: torch.Tensor, routing, plan) -> torch.Tensor:
    """The routed-expert output of an `eligible` call, before any
    all-reduce."""
    out = _run(experts, x, routing, plan, default_config(x.shape[0], plan.tile))
    _warm_up(experts, x, routing, plan)
    return out
