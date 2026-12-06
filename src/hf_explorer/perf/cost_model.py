"""Pluggable operator cost models and step schedulers.

MVP implements a transparent, zero-fudge-factor 4-bound Speed-of-Light (SoL) roofline
behind the `OpCostModel` Protocol so future compiler-based operator cost models or
overlap-aware DAG schedulers can drop in without touching IR, sharding, fusion, CLI, or UI.
"""

from __future__ import annotations

import importlib
import math
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from .hardware import HardwareSpec
from .ir import (
    BoundKind,
    CommSpec,
    ExecOp,
    StageBlock,
    WorkloadPoint,
    dtype_bytes,
    peak_dtype_key,
)


class OpCost(BaseModel):
    """Per-operator analytical cost record (single execution of the op within its stage)."""

    exec_op_id: str
    display_label: str
    origin_node_ids: tuple[str, ...] = ()
    kind: str
    role: str
    compute_dtype: str
    flops: float = 0.0
    weight_bytes: float = 0.0
    kv_bytes: float = 0.0
    state_bytes: float = 0.0
    act_io_bytes: float = 0.0
    comm_bytes: float = 0.0
    t_compute_s: float = 0.0
    t_memory_s: float = 0.0
    t_comm_s: float = 0.0
    t_launch_s: float = 0.0
    t_total_s: float = 0.0
    bound_by: BoundKind = "zero"
    arithmetic_intensity: float = 0.0
    attained_tflops: float = 0.0
    per_rank_shape: str = ""
    formula: str = ""


class StageCost(BaseModel):
    """Aggregated cost for one folded StageBlock (multiplied by `repeat_count`)."""

    stage_id: str
    label: str
    kind: str
    repeat_count: int = 1
    op_costs: list[OpCost] = Field(default_factory=list)
    total_flops: float = 0.0
    total_hbm_bytes: float = 0.0
    total_comm_bytes: float = 0.0
    t_total_s: float = 0.0


class StepSummary(BaseModel):
    """End-to-end step projection (Prefill TTFT or Decode TPOT + throughput + bound shares)."""

    phase: str
    t_step_s: float = 0.0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tok_s_per_user: float = 0.0
    tok_s_per_gpu: float = 0.0
    cluster_tok_s: float = 0.0
    total_flops: float = 0.0
    total_weight_bytes: float = 0.0
    total_kv_bytes: float = 0.0
    total_state_bytes: float = 0.0
    total_act_io_bytes: float = 0.0
    total_hbm_bytes: float = 0.0
    total_comm_bytes: float = 0.0
    arithmetic_intensity: float = 0.0
    dominant_bound: BoundKind = "zero"
    time_by_bound_s: dict[str, float] = Field(
        default_factory=lambda: {"compute": 0.0, "memory": 0.0, "comm": 0.0, "launch": 0.0}
    )
    launches_per_step: int = 0
    formula: str = ""


@runtime_checkable
class OpCostModel(Protocol):
    """Pluggable operator cost model seam (simple SoL today; compiler cost model tomorrow)."""

    name: str

    def price_op(
        self,
        op: ExecOp,
        point: WorkloadPoint,
        hw: HardwareSpec,
        *,
        comm_pricer: CommPricer | None = None,
    ) -> OpCost: ...


@runtime_checkable
class CommPricer(Protocol):
    """Pluggable collective communication timer."""

    def price_comm(
        self,
        spec: CommSpec,
        point: WorkloadPoint,
        hw: HardwareSpec,
    ) -> tuple[float, float, str]:
        """Return `(wire_bytes_per_rank, latency_s, formula)`."""
        ...


@runtime_checkable
class StepScheduler(Protocol):
    """Pluggable step scheduler seam (serial sum today; overlap/critical-path DAG tomorrow)."""

    name: str

    def schedule(
        self,
        stage_costs: list[StageCost],
        point: WorkloadPoint,
        total_gpus: int,
        dp_replicas: int = 1,
    ) -> StepSummary: ...


def _expected_active_moe_fraction(num_experts: int, top_k: int, tokens: float) -> float:
    if num_experts <= 0 or top_k <= 0:
        return 1.0
    p_miss = max(0.0, 1.0 - float(top_k) / float(num_experts))
    return 1.0 - math.pow(p_miss, max(1.0, float(tokens)))


def _default_comm_price(
    spec: CommSpec,
    point: WorkloadPoint,
    hw: HardwareSpec,
) -> tuple[float, float, str]:
    """Minimal built-in α-β collective fallback (overridden by perf/comm.py in Step 3)."""
    n = max(1, spec.group_size)
    if n <= 1:
        return 0.0, 0.0, "group=1 -> 0"
    elems = 1.0
    for ax in spec.payload_axes:
        elems *= ax.eval_size(point, batch_scale_den=spec.batch_scale_den)
    payload = elems * dtype_bytes(spec.dtype)
    bw = hw.scale_up_bw_bytes_s if n <= hw.scale_up_domain_size else hw.scale_out_bw_bytes_s
    hop_s = (hw.intra_hop_latency_us if n <= hw.scale_up_domain_size else hw.inter_hop_latency_us) * 1e-6
    if spec.comm_op == "all_reduce":
        factor = (n - 1.0) / n if (hw.in_network_reduction and n <= hw.scale_up_domain_size) else 2.0 * (n - 1.0) / n
        hops = 2 if (hw.in_network_reduction and n <= hw.scale_up_domain_size) else 2 * math.ceil(math.log2(n))
    elif spec.comm_op == "p2p":
        factor = 1.0
        hops = 1
    else:
        factor = (n - 1.0) / n
        hops = math.ceil(math.log2(n))
    wire = payload * factor
    t_s = wire / bw + hops * hop_s
    formula = f"{spec.comm_op}(N={n}): {wire/1e6:.2f}MB / {bw/1e9:.0f}GB/s + {hops}*{hop_s*1e6:.1f}us"
    return wire, t_s, formula


class SimpleSolRoofline:
    """Transparent 4-bound Speed-of-Light roofline operator cost model (no fudge factors)."""

    name: str = "sol_roofline"

    def price_op(
        self,
        op: ExecOp,
        point: WorkloadPoint,
        hw: HardwareSpec,
        *,
        comm_pricer: CommPricer | None = None,
    ) -> OpCost:
        b_local = float(point.batch_size) / float(max(1, op.batch_scale_den))
        s_q = 1.0 if (point.phase == "prefill" and op.sampled_last_token_in_prefill) else float(
            point.effective_query_tokens_per_seq
        )
        t_local = b_local * s_q

        # 1. Collective communication ops (including comm-fused ops like allreduce_fused_rmsnorm)
        if op.kind == "comm" and op.comm is not None:
            pricer = comm_pricer.price_comm if comm_pricer is not None else _default_comm_price
            wire_b, t_comm_s, formula = pricer(op.comm, point, hw)
            t_comm_s *= op.copy_count
            wire_b *= op.copy_count
            # If fused with norm/add, also account for boundary HBM traffic & norm weights
            w_b = sum(w.local_total_bytes * op.copy_count for w in op.weights)
            act_b = 0.0
            for td in op.inputs:
                act_b += td.eval_bytes(point, batch_scale_den=op.batch_scale_den)
            for td in op.outputs:
                act_b += td.eval_bytes(point, batch_scale_den=op.batch_scale_den)
            act_b *= op.copy_count
            hbm_b = w_b + act_b
            t_mem_s = hbm_b / hw.hbm_bw_bytes_s if hbm_b > 0 else 0.0
            t_tot = max(t_comm_s, t_mem_s)
            bound: BoundKind = "zero"
            if t_tot > 0.0:
                bound = "comm" if t_comm_s >= t_mem_s else "memory"
            return OpCost(
                exec_op_id=op.exec_op_id,
                display_label=op.display_label,
                origin_node_ids=op.origin_node_ids,
                kind=op.kind,
                role=op.role,
                compute_dtype=op.comm.dtype,
                weight_bytes=w_b,
                act_io_bytes=act_b,
                comm_bytes=wire_b,
                t_memory_s=t_mem_s,
                t_comm_s=t_comm_s,
                t_total_s=t_tot,
                bound_by=bound,
                per_rank_shape=f"{op.comm.comm_op}(N={op.comm.group_size})",
                formula=formula,
            )

        # 2. Compute FLOPs
        flops = 0.0
        shape_str = ""
        formula_parts: list[str] = []

        if op.kind in ("gemm", "grouped_mm") and op.gemm is not None:
            g = op.gemm
            if op.kind == "grouped_mm" or g.groups > 1:
                m_eff = t_local * max(1, g.active_groups) * op.moe_token_scale * point.ep_load_factor
                flops = 2.0 * m_eff * g.k * g.n * op.copy_count
                shape_str = f"G({g.groups}, top{g.active_groups}) M={m_eff:.0f}×K={g.k}×N={g.n}"
                formula_parts.append(f"FLOPs = 2·{m_eff:.1f}·{g.k}·{g.n}")
            else:
                m_eff = t_local
                flops = 2.0 * m_eff * g.k * g.n * op.copy_count
                shape_str = f"M={m_eff:.0f}×K={g.k}×N={g.n}"
                formula_parts.append(f"FLOPs = 2·{m_eff:.0f}·{g.k}·{g.n}")
        elif op.kind == "attention" and op.cache is not None:
            c = op.cache
            q_per_pair = c.flops_per_pair / float(max(1, c.compute_shard_divisor))
            if point.phase == "decode":
                eff_kv = float(point.effective_kv_len)
                if c.kv_window_size:
                    eff_kv = min(eff_kv, float(c.kv_window_size))
                if c.sparse_topk_keys:
                    eff_kv = min(eff_kv, float(c.sparse_topk_keys))
                pairs = b_local * 1.0 * eff_kv
            else:
                s_q_len = float(point.effective_query_tokens_per_seq)
                s_pre = float(point.effective_prefix_len)
                s_tot = float(point.effective_kv_len)
                eff_span = min(s_tot, float(c.kv_window_size)) if c.kv_window_size else s_tot
                if c.sparse_topk_keys:
                    eff_span = min(eff_span, float(c.sparse_topk_keys))
                if c.is_causal:
                    if c.kv_window_size or c.sparse_topk_keys:
                        # Banded causal pairs: s_q * min(eff_span, avg_past)
                        avg_past = s_pre + 0.5 * s_q_len
                        pairs = b_local * s_q_len * min(eff_span, avg_past)
                    else:
                        pairs = b_local * (s_q_len * s_pre + 0.5 * s_q_len * s_q_len)
                else:
                    pairs = b_local * s_q_len * eff_span
            flops = pairs * q_per_pair * op.copy_count
            shape_str = f"{c.attn_kind.upper()} B={b_local:.0f} Sq={s_q:.0f} Skv={point.effective_kv_len}"
            formula_parts.append(f"FLOPs = {pairs:.0f} pairs · {q_per_pair:.0f}")
        else:
            flops = t_local * op.flops_per_token * op.copy_count
            if op.outputs:
                shape_str = op.outputs[0].format_shape()
            if flops > 0:
                formula_parts.append(f"FLOPs = {t_local:.0f}·{op.flops_per_token:.0f}")

        # 3. Weight read bytes (per rank)
        weight_bytes = 0.0
        for w in op.weights:
            local_w = w.local_total_bytes * op.copy_count
            if op.is_lookup and w.logical_shape and w.logical_shape[0] > 0:
                rows = float(w.logical_shape[0])
                row_bytes = local_w / rows
                weight_bytes += min(local_w, t_local * row_bytes)
            elif w.expert_count > 1 and w.active_experts > 0:
                # Routed MoE bank read scales with expected active distinct experts hit by
                # all tokens routed into the shared EP pool (`global_tokens = t_local * batch_scale_den`).
                global_tokens = t_local * float(max(1, op.batch_scale_den)) * point.ep_load_factor
                frac = _expected_active_moe_fraction(w.expert_count, w.active_experts, global_tokens)
                weight_bytes += local_w * frac
            else:
                weight_bytes += local_w

        # 4. KV cache read/write traffic & SSM state traffic (per rank)
        kv_bytes = 0.0
        state_bytes = 0.0
        if op.cache is not None:
            c = op.cache
            kv_dt = point.kv_dtype or c.kv_dtype
            kv_b_per_tok = (float(c.kv_elems_per_token) / float(max(1, c.kv_shard_divisor))) * dtype_bytes(kv_dt)
            if kv_b_per_tok > 0:
                if point.phase == "decode":
                    eff_kv = float(point.effective_kv_len)
                    if c.kv_window_size:
                        eff_kv = min(eff_kv, float(c.kv_window_size))
                    if c.sparse_topk_keys:
                        eff_kv = min(eff_kv, float(c.sparse_topk_keys))
                    # Read cached KV + write 1 new token
                    kv_bytes = b_local * (eff_kv + 1.0) * kv_b_per_tok * op.copy_count
                else:
                    # Prefill writes S_q new KV tokens + reads S_prefix cached KV tokens
                    eff_pre = float(point.effective_prefix_len)
                    if c.kv_window_size:
                        eff_pre = min(eff_pre, float(c.kv_window_size))
                    kv_bytes = b_local * (eff_pre + float(point.effective_query_tokens_per_seq)) * kv_b_per_tok * op.copy_count
            if c.state_bytes_per_seq > 0:
                # Read + write recurrent state per step
                state_per_seq = float(c.state_bytes_per_seq) / float(max(1, c.state_shard_divisor))
                state_bytes = 2.0 * b_local * state_per_seq * op.copy_count

        # 5. Boundary activation read + write bytes
        act_io_bytes = 0.0
        for td in op.inputs:
            act_io_bytes += td.eval_bytes(point, batch_scale_den=op.batch_scale_den)
        for td in op.outputs:
            act_io_bytes += td.eval_bytes(point, batch_scale_den=op.batch_scale_den)
        if point.phase == "prefill" and op.sampled_last_token_in_prefill and point.effective_query_tokens_per_seq > 1:
            act_io_bytes /= float(point.effective_query_tokens_per_seq)
        # Unfused eager attention materializes [B_local, H_local, S_q, S_kv] score + prob matrices in HBM
        # (2 writes + 2 reads = 4 passes over score matrix; eliminated by flash_attention fusion).
        if op.kind == "attention" and op.cache is not None and op.cache.eager_materializes_scores:
            c = op.cache
            h_local = float(max(1, c.mla_num_heads)) / float(max(1, c.compute_shard_divisor))
            eff_kv = float(point.effective_kv_len)
            if c.kv_window_size:
                eff_kv = min(eff_kv, float(c.kv_window_size))
            if c.sparse_topk_keys:
                eff_kv = min(eff_kv, float(c.sparse_topk_keys))
            score_elems = b_local * h_local * s_q * eff_kv
            act_io_bytes += 4.0 * score_elems * dtype_bytes(op.compute_dtype)
        act_io_bytes *= op.copy_count

        hbm_bytes = weight_bytes + kv_bytes + state_bytes + act_io_bytes

        # 6. Four-bound SoL Roofline
        dt_key = peak_dtype_key(op.compute_dtype)
        peak_f = hw.peak_flops(dt_key)
        if peak_f is None:
            # Fallback to bf16 peak if hardware lacks narrow dtype MMA (e.g., weight-only dequant)
            peak_f = hw.peak_flops("bf16") or hw.peak_flops("fp32") or 1e12
        t_compute_s = flops / peak_f if flops > 0 else 0.0
        t_memory_s = hbm_bytes / hw.hbm_bw_bytes_s if hbm_bytes > 0 else 0.0
        t_comm_s = 0.0
        has_work = (flops > 0.0) or (hbm_bytes > 0.0)
        t_launch_s = hw.launch_floor_s * op.copy_count if has_work else 0.0

        t_total_s = max(t_compute_s, t_memory_s, t_comm_s, t_launch_s)
        if t_total_s <= 0.0:
            bound_by: BoundKind = "zero"
        elif t_compute_s >= t_memory_s and t_compute_s >= t_comm_s and t_compute_s >= t_launch_s:
            bound_by = "compute"
        elif t_memory_s >= t_comm_s and t_memory_s >= t_launch_s:
            bound_by = "memory"
        elif t_comm_s >= t_launch_s:
            bound_by = "comm"
        else:
            bound_by = "launch"

        ai = (flops / hbm_bytes) if hbm_bytes > 0 else 0.0
        attained_tflops = (flops / t_total_s / 1e12) if (t_total_s > 0 and flops > 0) else 0.0
        formula_parts.append(
            f"HBM={hbm_bytes/1e6:.2f}MB/{hw.hbm_bw_gbps:.0f}GB/s -> "
            f"max(cmp={t_compute_s*1e3:.3f}ms, mem={t_memory_s*1e3:.3f}ms, launch={t_launch_s*1e3:.3f}ms)"
        )

        return OpCost(
            exec_op_id=op.exec_op_id,
            display_label=op.display_label,
            origin_node_ids=op.origin_node_ids,
            kind=op.kind,
            role=op.role,
            compute_dtype=op.compute_dtype,
            flops=flops,
            weight_bytes=weight_bytes,
            kv_bytes=kv_bytes,
            state_bytes=state_bytes,
            act_io_bytes=act_io_bytes,
            comm_bytes=0.0,
            t_compute_s=t_compute_s,
            t_memory_s=t_memory_s,
            t_comm_s=t_comm_s,
            t_launch_s=t_launch_s,
            t_total_s=t_total_s,
            bound_by=bound_by,
            arithmetic_intensity=ai,
            attained_tflops=attained_tflops,
            per_rank_shape=shape_str,
            formula=" | ".join(formula_parts),
        )


class SerialStepScheduler:
    """Serial per-op step scheduler: sums post-fusion leaf times with zero hidden overlap."""

    name: str = "serial"

    def schedule(
        self,
        stage_costs: list[StageCost],
        point: WorkloadPoint,
        total_gpus: int,
        dp_replicas: int = 1,
    ) -> StepSummary:
        t_step_s = 0.0
        total_flops = 0.0
        total_w = 0.0
        total_kv = 0.0
        total_state = 0.0
        total_act = 0.0
        total_comm = 0.0
        launches = 0
        time_by_bound = {"compute": 0.0, "memory": 0.0, "comm": 0.0, "launch": 0.0}

        for sc in stage_costs:
            rep = sc.repeat_count
            for oc in sc.op_costs:
                t_step_s += oc.t_total_s * rep
                total_flops += oc.flops * rep
                total_w += oc.weight_bytes * rep
                total_kv += oc.kv_bytes * rep
                total_state += oc.state_bytes * rep
                total_act += oc.act_io_bytes * rep
                total_comm += oc.comm_bytes * rep
                if oc.bound_by in time_by_bound:
                    time_by_bound[oc.bound_by] += oc.t_total_s * rep
                if oc.t_total_s > 0.0:
                    launches += rep

        total_hbm = total_w + total_kv + total_state + total_act
        ai = (total_flops / total_hbm) if total_hbm > 0 else 0.0

        dom: BoundKind = "zero"
        if t_step_s > 0.0:
            best_key = max(time_by_bound.items(), key=lambda kv: kv[1])[0]
            if best_key == "compute":
                dom = "compute"
            elif best_key == "memory":
                dom = "memory"
            elif best_key == "comm":
                dom = "comm"
            elif best_key == "launch":
                dom = "launch"

        ttft_ms: float | None = None
        tpot_ms: float | None = None
        if point.phase == "prefill":
            ttft_ms = t_step_s * 1e3
            toks_per_user = float(point.effective_query_tokens_per_seq)
        else:
            tpot_ms = t_step_s * 1e3
            toks_per_user = 1.0

        tok_s_per_user = (toks_per_user / t_step_s) if t_step_s > 0 else 0.0
        cluster_tok_s = tok_s_per_user * float(point.batch_size) * float(max(1, dp_replicas))
        tok_s_per_gpu = cluster_tok_s / float(max(1, total_gpus))

        return StepSummary(
            phase=point.phase,
            t_step_s=t_step_s,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            tok_s_per_user=tok_s_per_user,
            tok_s_per_gpu=tok_s_per_gpu,
            cluster_tok_s=cluster_tok_s,
            total_flops=total_flops,
            total_weight_bytes=total_w,
            total_kv_bytes=total_kv,
            total_state_bytes=total_state,
            total_act_io_bytes=total_act,
            total_hbm_bytes=total_hbm,
            total_comm_bytes=total_comm,
            arithmetic_intensity=ai,
            dominant_bound=dom,
            time_by_bound_s=time_by_bound,
            launches_per_step=launches,
            formula=f"t_step = Σ(stage.repeat · Σ t_op) = {t_step_s*1e3:.3f} ms ({launches} launches)",
        )


def price_stage(
    stage: StageBlock,
    point: WorkloadPoint,
    hw: HardwareSpec,
    cost_model: OpCostModel,
    comm_pricer: CommPricer | None = None,
) -> StageCost:
    op_costs = [cost_model.price_op(op, point, hw, comm_pricer=comm_pricer) for op in stage.ops]
    rep = stage.repeat_count
    return StageCost(
        stage_id=stage.stage_id,
        label=stage.label,
        kind=stage.kind,
        repeat_count=rep,
        op_costs=op_costs,
        total_flops=sum(o.flops for o in op_costs) * rep,
        total_hbm_bytes=sum(o.weight_bytes + o.kv_bytes + o.state_bytes + o.act_io_bytes for o in op_costs) * rep,
        total_comm_bytes=sum(o.comm_bytes for o in op_costs) * rep,
        t_total_s=sum(o.t_total_s for o in op_costs) * rep,
    )


_BUILTIN_COST_MODELS: dict[str, type[SimpleSolRoofline]] = {
    "sol_roofline": SimpleSolRoofline,
    "sol": SimpleSolRoofline,
}


def resolve_cost_model(spec: str | OpCostModel) -> OpCostModel:
    """Resolve a built-in cost model name or 'pkg.module:ClassName' plugin path."""
    if not isinstance(spec, str):
        return spec
    key = spec.strip()
    if key.lower() in _BUILTIN_COST_MODELS:
        return _BUILTIN_COST_MODELS[key.lower()]()
    if ":" in key:
        mod_name, attr_name = key.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls_or_obj = getattr(mod, attr_name)
        return cls_or_obj() if callable(cls_or_obj) else cls_or_obj
    raise KeyError(f"Unknown cost model '{spec}'. Use 'sol_roofline' or 'module.path:ClassName'.")
