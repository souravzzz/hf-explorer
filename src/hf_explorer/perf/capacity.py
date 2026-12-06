"""Per-rank HBM capacity, KV/SSM cache ceilings, activation peak, and OOM refusal logic."""

from __future__ import annotations

import math

from pydantic import BaseModel

from .hardware import HardwareSpec
from .ir import ExecutionProgram, Refusal, StageBlock, WorkloadPoint, dtype_bytes

FRAMEWORK_OVERHEAD_BYTES = 1 * (1024**3)  # 1 GiB runtime/allocator baseline overhead


class MemoryBreakdown(BaseModel):
    """Per-rank HBM footprint breakdown at the requested WorkloadPoint."""

    usable_hbm_bytes: float
    total_hbm_bytes: float
    resident_weight_bytes: float
    kv_cache_bytes: float
    recurrent_state_bytes: float
    activation_peak_bytes: float
    total_used_bytes: float
    free_headroom_bytes: float
    utilization_pct: float
    kv_bytes_per_token_per_rank: float
    kv_bytes_per_request_per_rank: float
    state_bytes_per_request_per_rank: float
    activation_peak_b1_bytes: float
    max_decode_batch_per_rank: int
    max_decode_batch_total: int
    max_prefill_batch_per_rank: int
    fits_weights: bool
    fits_requested: bool
    weight_deficit_bytes: float = 0.0
    binding_pp_stage: int = 0


def _stage_activation_peak_b1(stage: StageBlock, point: WorkloadPoint) -> float:
    """Estimate peak live activation bytes across a post-fusion StageBlock at B=1."""
    b1_point = point.model_copy(update={"batch_size": 1})
    peak = 0.0
    # Post-fusion liveness: track concurrent input + output tensors per op plus residual stream
    residual_bytes = 0.0
    for op in stage.ops:
        if op.kind == "comm":
            continue
        live = 0.0
        for td in op.inputs:
            b = td.eval_bytes(b1_point, batch_scale_den=1)
            if (
                b1_point.phase == "prefill"
                and op.sampled_last_token_in_prefill
                and b1_point.effective_query_tokens_per_seq > 1
            ):
                b /= float(b1_point.effective_query_tokens_per_seq)
            live += b
            if op.role == "residual_add" and b > residual_bytes:
                residual_bytes = b
        for td in op.outputs:
            b = td.eval_bytes(b1_point, batch_scale_den=1)
            if (
                b1_point.phase == "prefill"
                and op.sampled_last_token_in_prefill
                and b1_point.effective_query_tokens_per_seq > 1
            ):
                b /= float(b1_point.effective_query_tokens_per_seq)
            live += b
        if op.kind == "attention" and op.cache is not None and op.cache.eager_materializes_scores:
            c = op.cache
            h_local = float(max(1, c.mla_num_heads)) / float(max(1, c.compute_shard_divisor))
            s_q = float(b1_point.effective_query_tokens_per_seq)
            eff_kv = float(b1_point.effective_kv_len)
            if c.kv_window_size:
                eff_kv = min(eff_kv, float(c.kv_window_size))
            live += h_local * s_q * eff_kv * dtype_bytes(op.compute_dtype)
        peak = max(peak, live + residual_bytes)
    return peak


def _stage_resident_weights(stage: StageBlock) -> float:
    return (
        sum(w.local_owned_bytes * op.copy_count for op in stage.ops for w in op.weights)
        * stage.repeat_count
    )


def _stage_kv_and_state_per_req(
    stage: StageBlock,
    point: WorkloadPoint,
    request_context_tokens: int,
) -> tuple[float, float, float]:
    """Return `(kv_bytes_per_tok, kv_bytes_per_req, state_bytes_per_req)` for one stage."""
    kv_per_tok = 0.0
    kv_per_req = 0.0
    state_per_req = 0.0
    for op in stage.ops:
        if op.cache is None:
            continue
        c = op.cache
        kv_dt = point.kv_dtype or c.kv_dtype
        per_tok = (float(c.kv_elems_per_token) / float(max(1, c.kv_shard_divisor))) * dtype_bytes(kv_dt)
        if per_tok > 0:
            eff_len = min(request_context_tokens, c.kv_window_size) if c.kv_window_size else request_context_tokens
            kv_per_tok += per_tok * op.copy_count
            kv_per_req += per_tok * eff_len * op.copy_count
        if c.state_bytes_per_seq > 0:
            state_per_req += (float(c.state_bytes_per_seq) / float(max(1, c.state_shard_divisor))) * op.copy_count
    rep = stage.repeat_count
    return kv_per_tok * rep, kv_per_req * rep, state_per_req * rep


def evaluate_capacity(
    program: ExecutionProgram,
    hw: HardwareSpec,
    point: WorkloadPoint,
    *,
    dp_attn: int = 1,
    dp_replicas: int = 1,
    pp_stage_map: dict[int, list[str]] | None = None,
) -> tuple[MemoryBreakdown, Refusal | None]:
    """Evaluate per-rank HBM footprint, max concurrency ceilings, and OOM refusal."""
    total_hbm = hw.hbm_bytes
    usable_hbm = point.gpu_memory_fraction * total_hbm
    stage_by_id = {s.stage_id: s for s in program.stages}

    # Partition stages by PP rank (single stage 0 when pp == 1)
    if pp_stage_map and len(pp_stage_map) > 1:
        pp_groups: list[tuple[int, list[StageBlock]]] = [
            (pp_idx, [stage_by_id[sid] for sid in sids if sid in stage_by_id])
            for pp_idx, sids in sorted(pp_stage_map.items())
        ]
    else:
        pp_groups = [(0, list(program.stages))]

    req_ctx_tokens = (
        max(1, point.kv_len + 1)
        if point.phase == "decode"
        else max(1, point.seq_len)
    )
    local_batch = max(1.0, float(point.batch_size) / float(max(1, dp_attn)))

    # Pick the bottleneck PP stage (lowest max_decode_batch / worst weight deficit)
    best_binding: tuple[int, float, float, float, float, float, int] | None = None
    for pp_idx, group_stages in pp_groups:
        w_bytes = sum(_stage_resident_weights(s) for s in group_stages)
        kv_tok = 0.0
        kv_req = 0.0
        st_req = 0.0
        act_b1 = 0.0
        for s in group_stages:
            kt, kr, sr = _stage_kv_and_state_per_req(s, point, req_ctx_tokens)
            kv_tok += kt
            kv_req += kr
            st_req += sr
            act_b1 = max(act_b1, _stage_activation_peak_b1(s, point))
        avail_for_kv = usable_hbm - w_bytes
        per_req_mem = kv_req + st_req
        if avail_for_kv <= 0:
            max_b = 0
        elif per_req_mem > 0:
            max_b = math.floor(avail_for_kv / per_req_mem)
        else:
            max_b = 100_000
        cand = (pp_idx, w_bytes, kv_tok, kv_req, st_req, act_b1, max_b)
        if best_binding is None or (cand[6], usable_hbm - cand[1]) < (best_binding[6], usable_hbm - best_binding[1]):
            best_binding = cand

    assert best_binding is not None
    pp_idx, w_bytes, kv_tok, kv_req, st_req, act_b1, max_b_rank = best_binding

    fits_weights = w_bytes <= usable_hbm
    weight_deficit = max(0.0, w_bytes - usable_hbm)

    kv_total_used = kv_req * local_batch
    state_total_used = st_req * local_batch
    act_total_used = act_b1 * local_batch

    # Prefill activation budget includes reserve outside gpu_memory_fraction minus framework overhead
    act_budget = max(0.0, (total_hbm - usable_hbm) - FRAMEWORK_OVERHEAD_BYTES + max(0.0, usable_hbm - w_bytes))
    if not fits_weights:
        max_prefill_b = 0
    elif act_b1 > 0:
        max_prefill_b = max(0, math.floor(act_budget / act_b1))
    else:
        max_prefill_b = 100_000

    total_used = w_bytes + kv_total_used + state_total_used + act_total_used
    free_headroom = total_hbm - total_used
    util_pct = (total_used / total_hbm * 100.0) if total_hbm > 0 else 0.0
    max_b_total = max_b_rank * max(1, dp_attn) * max(1, dp_replicas)

    refusal: Refusal | None = None
    fits_requested = True
    if not fits_weights:
        fits_requested = False
        refusal = Refusal(
            code="weight_oom",
            message=(
                f"Per-rank weights require {w_bytes / (1024**3):.1f} GiB vs "
                f"{usable_hbm / (1024**3):.1f} GiB usable on {hw.display_name} "
                f"(deficit: {weight_deficit / (1024**3):.1f} GiB)."
            ),
            details={
                "resident_weight_gib": round(w_bytes / (1024**3), 2),
                "usable_hbm_gib": round(usable_hbm / (1024**3), 2),
                "deficit_gib": round(weight_deficit / (1024**3), 2),
            },
        )
    elif point.phase == "decode" and (w_bytes + kv_total_used + state_total_used) > usable_hbm:
        fits_requested = False
        refusal = Refusal(
            code="kv_oom",
            message=(
                f"Requested batch {point.batch_size} (local {local_batch:g}) at KV={req_ctx_tokens} "
                f"requires {(w_bytes + kv_total_used + state_total_used) / (1024**3):.1f} GiB "
                f"vs {usable_hbm / (1024**3):.1f} GiB usable (max batch/rank: {max_b_rank})."
            ),
            details={
                "max_decode_batch_per_rank": max_b_rank,
                "max_decode_batch_total": max_b_total,
                "kv_bytes_per_request_mb": round(kv_req / (1024**2), 2),
            },
        )
    elif point.phase == "prefill" and total_used > total_hbm:
        fits_requested = False
        refusal = Refusal(
            code="activation_oom",
            message=(
                f"Prefill batch {point.batch_size} at S={point.seq_len} exceeds HBM "
                f"({total_used / (1024**3):.1f} GiB > {total_hbm / (1024**3):.1f} GiB; "
                f"max prefill batch/rank: {max_prefill_b})."
            ),
            details={
                "max_prefill_batch_per_rank": max_prefill_b,
                "activation_peak_gib": round(act_total_used / (1024**3), 2),
            },
        )

    breakdown = MemoryBreakdown(
        usable_hbm_bytes=usable_hbm,
        total_hbm_bytes=total_hbm,
        resident_weight_bytes=w_bytes,
        kv_cache_bytes=kv_total_used,
        recurrent_state_bytes=state_total_used,
        activation_peak_bytes=act_total_used,
        total_used_bytes=total_used,
        free_headroom_bytes=free_headroom,
        utilization_pct=util_pct,
        kv_bytes_per_token_per_rank=kv_tok,
        kv_bytes_per_request_per_rank=kv_req,
        state_bytes_per_request_per_rank=st_req,
        activation_peak_b1_bytes=act_b1,
        max_decode_batch_per_rank=max_b_rank,
        max_decode_batch_total=max_b_total,
        max_prefill_batch_per_rank=max_prefill_b,
        fits_weights=fits_weights,
        fits_requested=fits_requested,
        weight_deficit_bytes=weight_deficit,
        binding_pp_stage=pp_idx,
    )
    return breakdown, refusal
