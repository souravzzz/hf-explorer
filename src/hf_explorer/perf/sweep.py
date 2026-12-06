"""Cell-vs-Point parallelism strategy sweep engine (Law 7 & Law 8).

Compiles each `(model, phase, engine, parallel)` deployment Cell ONCE, prunes
legality/weight-OOM failures cleanly into structured `PrunedCell` records, and
evaluates every feasible `(hw, seq, kv, batch)` point in milliseconds.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from ..schema import ModelIR
from .capacity import evaluate_capacity
from .comm import AlphaBetaCommPricer
from .cost_model import CommPricer, OpCostModel, StepScheduler, resolve_cost_model
from .engine_policy import EnginePolicy, load_engine_policy
from .evaluator import CellPlan, compile_cell, evaluate_cell
from .hardware import HardwareSpec, load_hardware
from .ir import ExecutionProgram, WorkloadPoint
from .lifter import lift_model_ir
from .parallel import ParallelConfig, ParallelismCompiler, StrategyRuleCompiler
from .pareto import PrunedCell, SlaFilter, SweepPoint, mark_pareto_frontier

StrategyFamily = Literal["tp", "dp_ep", "tp_ep", "pp"]


def _default_gpus() -> list[int]:
    return [1, 2, 4, 8, 16]


def _default_strategies() -> list[StrategyFamily]:
    return ["tp", "dp_ep", "tp_ep"]


def _default_batches() -> list[int | Literal["max"]]:
    return [1, 4, 8, 16, 32, 64, 128, 256, "max"]


class SweepSpec(BaseModel):
    """Declarative sweep configuration shared by CLI, YAML experiments, and Web API."""

    hardware_ids: list[str] = Field(default_factory=lambda: ["b200", "mi355x"])
    engine: str = "vllm"
    cost_model: str = "sol_roofline"
    phase: Literal["prefill", "decode"] = "decode"
    gpus: list[int] = Field(default_factory=_default_gpus)
    strategies: list[StrategyFamily] = Field(default_factory=_default_strategies)
    batches: list[int | Literal["max"]] = Field(default_factory=_default_batches)
    seq_lens: list[int] = Field(default_factory=lambda: [4096])
    kv_lens: list[int] = Field(default_factory=lambda: [4096])
    prefix_len: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=512, ge=1)
    kv_dtype: str | None = None
    sla: SlaFilter | None = None
    shard_overrides: dict[str, str] = Field(default_factory=dict)
    cap_tp_to_node: bool = True


class SweepResult(BaseModel):
    """Complete sweep output: feasible points, Pareto IDs, structured pruned cells, timing."""

    model_id: str
    display_name: str
    architecture: str
    model_type: str
    is_moe: bool
    phase: Literal["prefill", "decode"]
    engine: str
    cost_model: str
    hardware_ids: list[str]
    points: list[SweepPoint] = Field(default_factory=list)
    pareto_ids: list[str] = Field(default_factory=list)
    pruned: list[PrunedCell] = Field(default_factory=list)
    cells_compiled: int = 0
    points_evaluated: int = 0
    elapsed_ms: float = 0.0


def _enumerate_candidates(
    program: ExecutionProgram,
    gpus: list[int],
    strategies: list[StrategyFamily],
    *,
    max_node_gpus: int,
    cap_tp_to_node: bool,
    shard_overrides: dict[str, str],
) -> list[tuple[Literal["1x", "tp", "dp_ep", "tp_ep", "pp"], ParallelConfig]]:
    """Enumerate deduplicated candidate `(strategy_family, ParallelConfig)` pairs."""
    seen_keys: set[tuple[int, int, int, int, int, int]] = set()
    candidates: list[tuple[Literal["1x", "tp", "dp_ep", "tp_ep", "pp"], ParallelConfig]] = []

    def _add(fam: Literal["1x", "tp", "dp_ep", "tp_ep", "pp"], pc: ParallelConfig) -> None:
        key = (pc.tp_attn, pc.tp_ffn, pc.tp_moe, pc.ep, pc.dp_attn, pc.pp)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append((fam, pc))

    for g in sorted(set(gpus)):
        if g < 1:
            continue
        if g == 1:
            _add("1x", ParallelConfig(shard_overrides=shard_overrides))
            continue

        if "tp" in strategies:
            if not cap_tp_to_node or g <= max_node_gpus:
                _add("tp", ParallelConfig.tp(g).model_copy(update={"shard_overrides": shard_overrides}))
            else:
                # Multi-node TP spills into PP × intra-node TP if PP not requested separately
                if g % max_node_gpus == 0:
                    _add(
                        "pp",
                        ParallelConfig.tp(max_node_gpus, pp=g // max_node_gpus).model_copy(
                            update={"shard_overrides": shard_overrides}
                        ),
                    )

        if "dp_ep" in strategies and program.is_moe:
            _add("dp_ep", ParallelConfig.dp_ep(g).model_copy(update={"shard_overrides": shard_overrides}))

        if "tp_ep" in strategies and program.is_moe:
            # Hybrid TP x DP x EP grid where TP is power-of-two in [2, min(g, max_node_gpus)]
            t = 2
            while t <= g and (not cap_tp_to_node or t <= max_node_gpus):
                if g % t == 0:
                    _add(
                        "tp_ep",
                        ParallelConfig.tp_ep(tp=t, ep=g).model_copy(update={"shard_overrides": shard_overrides}),
                    )
                t *= 2

        if "pp" in strategies:
            # Pair PP with intra-node TP (or pure PP for small g)
            pp_deg = 2
            while pp_deg <= g:
                if g % pp_deg == 0:
                    tp_deg = g // pp_deg
                    if not cap_tp_to_node or tp_deg <= max_node_gpus:
                        _add(
                            "pp",
                            ParallelConfig.tp(tp_deg, pp=pp_deg).model_copy(
                                update={"shard_overrides": shard_overrides}
                            ),
                        )
                pp_deg *= 2

    return candidates


def run_sweep(
    ir_or_program: ModelIR | ExecutionProgram,
    spec: SweepSpec,
    *,
    hardware_specs: list[HardwareSpec] | None = None,
    engine_policy: EnginePolicy | None = None,
    parallel_compiler: ParallelismCompiler | None = None,
    cost_model: str | OpCostModel | None = None,
    scheduler: StepScheduler | None = None,
    comm_pricer: CommPricer | None = None,
) -> SweepResult:
    """Execute a fast Cell-vs-Point strategy sweep and compute the 2D Pareto frontier."""
    t0 = time.perf_counter()
    program = lift_model_ir(ir_or_program) if isinstance(ir_or_program, ModelIR) else ir_or_program
    hw_list = hardware_specs if hardware_specs is not None else [load_hardware(hid) for hid in spec.hardware_ids]
    policy = engine_policy if engine_policy is not None else load_engine_policy(spec.engine)
    compiler = parallel_compiler if parallel_compiler is not None else StrategyRuleCompiler()
    cost_impl = resolve_cost_model(cost_model if cost_model is not None else spec.cost_model)
    comm_impl = comm_pricer if comm_pricer is not None else AlphaBetaCommPricer()

    max_node = max((hw.scale_up_domain_size for hw in hw_list), default=8)
    candidates = _enumerate_candidates(
        program,
        spec.gpus,
        spec.strategies,
        max_node_gpus=max_node,
        cap_tp_to_node=spec.cap_tp_to_node,
        shard_overrides=spec.shard_overrides,
    )

    # Phase 1: Compile each candidate cell ONCE (independent of HW / batch / context!)
    compiled_cells: list[tuple[Literal["1x", "tp", "dp_ep", "tp_ep", "pp"], CellPlan]] = []
    for fam, pc in candidates:
        cell = compile_cell(
            program,
            phase=spec.phase,
            engine=policy,
            parallel=pc,
            parallel_compiler=compiler,
        )
        compiled_cells.append((fam, cell))

    # Phase 2: Evaluate points per (hw, cell) with weight-fit early exit
    points: list[SweepPoint] = []
    pruned: list[PrunedCell] = []
    points_eval = 0

    for hw in hw_list:
        for fam, cell in compiled_cells:
            pc = cell.parallel
            # Respect hardware-specific intra-node TP cap for hybrid tp_ep
            if spec.cap_tp_to_node and pc.tp_attn > hw.scale_up_domain_size:
                continue

            if cell.refusal is not None:
                pruned.append(
                    PrunedCell(
                        hardware_id=hw.id,
                        strategy_family=fam,
                        strategy_label=pc.strategy_label,
                        total_gpus=pc.total_gpus,
                        parallel=pc,
                        refusal=cell.refusal,
                    )
                )
                continue

            # Weight-fit early exit (independent of batch/context)
            probe_pt = WorkloadPoint(
                phase=spec.phase,
                batch_size=1,
                seq_len=spec.seq_lens[0],
                kv_len=spec.kv_lens[0],
                prefix_len=spec.prefix_len,
                output_tokens=spec.output_tokens,
                kv_dtype=spec.kv_dtype,
            )
            probe_cap, probe_ref = evaluate_capacity(
                cell.program,
                hw,
                probe_pt,
                dp_attn=pc.dp_attn,
                dp_replicas=pc.dp_replicas,
                pp_stage_map=cell.pp_stage_map,
            )
            if not probe_cap.fits_weights and probe_ref is not None:
                pruned.append(
                    PrunedCell(
                        hardware_id=hw.id,
                        strategy_family=fam,
                        strategy_label=pc.strategy_label,
                        total_gpus=pc.total_gpus,
                        parallel=pc,
                        refusal=probe_ref,
                    )
                )
                continue

            # Evaluate (seq_len, kv_len, batch) grid
            ctx_pairs: list[tuple[int, int]] = (
                [(s, s) for s in spec.seq_lens]
                if spec.phase == "prefill"
                else [(spec.seq_lens[0], kv) for kv in spec.kv_lens]
            )
            for s_len, kv_len in ctx_pairs:
                # Resolve "max" batch sentinel at this (cell, hw, context)
                ctx_probe = WorkloadPoint(
                    phase=spec.phase,
                    batch_size=1,
                    seq_len=s_len,
                    kv_len=kv_len,
                    prefix_len=spec.prefix_len,
                    output_tokens=spec.output_tokens,
                    kv_dtype=spec.kv_dtype,
                )
                ctx_cap, _ = evaluate_capacity(
                    cell.program,
                    hw,
                    ctx_probe,
                    dp_attn=pc.dp_attn,
                    dp_replicas=pc.dp_replicas,
                    pp_stage_map=cell.pp_stage_map,
                )
                max_b = (
                    ctx_cap.max_decode_batch_total
                    if spec.phase == "decode"
                    else ctx_cap.max_prefill_batch_per_rank * pc.dp_attn * pc.dp_replicas
                )
                resolved_batches: list[int] = []
                for b_item in spec.batches:
                    b_val = max_b if b_item == "max" else int(b_item)
                    if b_val >= 1 and b_val not in resolved_batches:
                        resolved_batches.append(b_val)

                # Under dp_attn > 1, ensure global batch >= dp_attn (at least 1 seq/rank)
                any_feasible_for_ctx = False
                last_refusal = None
                for b_val in resolved_batches:
                    if pc.dp_attn > 1 and b_val < pc.dp_attn:
                        continue
                    pt = WorkloadPoint(
                        phase=spec.phase,
                        batch_size=b_val,
                        seq_len=s_len,
                        kv_len=kv_len,
                        prefix_len=spec.prefix_len,
                        output_tokens=spec.output_tokens,
                        kv_dtype=spec.kv_dtype,
                    )
                    res = evaluate_cell(
                        cell,
                        hw,
                        pt,
                        cost_model=cost_impl,
                        scheduler=scheduler,
                        comm_pricer=comm_impl,
                    )
                    points_eval += 1
                    if res.refusal is not None or res.step is None:
                        last_refusal = res.refusal
                        continue
                    any_feasible_for_ctx = True
                    st = res.step
                    comm_pct = (
                        (st.time_by_bound_s.get("comm", 0.0) / st.t_step_s * 100.0)
                        if st.t_step_s > 0
                        else 0.0
                    )
                    pid = f"{hw.id}:{fam}:{pc.strategy_label}:B{b_val}:S{s_len}:KV{kv_len}"
                    points.append(
                        SweepPoint(
                            point_id=pid,
                            hardware_id=hw.id,
                            hardware_name=hw.display_name,
                            engine=policy.engine,
                            strategy_family=fam,
                            strategy_label=pc.strategy_label,
                            total_gpus=pc.total_gpus,
                            parallel=pc,
                            phase=spec.phase,
                            batch_size=b_val,
                            seq_len=s_len,
                            kv_len=kv_len,
                            prefix_len=spec.prefix_len,
                            kv_dtype=spec.kv_dtype,
                            t_step_ms=st.t_step_s * 1e3,
                            ttft_ms=st.ttft_ms,
                            tpot_ms=st.tpot_ms,
                            tok_s_per_user=st.tok_s_per_user,
                            tok_s_per_gpu=st.tok_s_per_gpu,
                            cluster_tok_s=st.cluster_tok_s,
                            dominant_bound=st.dominant_bound,
                            comm_share_pct=comm_pct,
                            memory_utilization_pct=res.capacity.utilization_pct,
                            resident_weight_gib=res.capacity.resident_weight_bytes / (1024**3),
                            kv_cache_gib=res.capacity.kv_cache_bytes / (1024**3),
                            max_decode_batch_total=res.capacity.max_decode_batch_total,
                        )
                    )
                if not any_feasible_for_ctx and last_refusal is not None:
                    pruned.append(
                        PrunedCell(
                            hardware_id=hw.id,
                            strategy_family=fam,
                            strategy_label=pc.strategy_label,
                            total_gpus=pc.total_gpus,
                            parallel=pc,
                            refusal=last_refusal,
                        )
                    )

    final_points, pareto_ids = mark_pareto_frontier(points, group_by="hardware_id", sla=spec.sla)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    return SweepResult(
        model_id=program.model_id,
        display_name=program.display_name,
        architecture=program.architecture,
        model_type=program.model_type,
        is_moe=program.is_moe,
        phase=spec.phase,
        engine=policy.engine,
        cost_model=cost_impl.name,
        hardware_ids=[hw.id for hw in hw_list],
        points=final_points,
        pareto_ids=pareto_ids,
        pruned=pruned,
        cells_compiled=len(compiled_cells),
        points_evaluated=points_eval,
        elapsed_ms=elapsed_ms,
    )
