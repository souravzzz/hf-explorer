"""Cell compilation & single-point analytical performance evaluation.

Pass order (Law 4, docs/architecture-principles.md):
  ModelIR -> lift_model_ir -> ParallelismCompiler (comm insertion) -> apply_fusion -> CellPlan
  CellPlan + WorkloadPoint -> evaluate_capacity + OpCostModel + StepScheduler -> EvalResult
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..schema import ModelIR
from .capacity import MemoryBreakdown, evaluate_capacity
from .comm import AlphaBetaCommPricer
from .cost_model import (
    CommPricer,
    OpCostModel,
    SerialStepScheduler,
    StageCost,
    StepScheduler,
    StepSummary,
    price_stage,
    resolve_cost_model,
)
from .engine_policy import EnginePolicy, load_engine_policy
from .fusion import apply_fusion
from .hardware import HardwareSpec, load_hardware
from .ir import ExecutionProgram, FusionRecord, Refusal, ShardAssignment, WorkloadPoint
from .lifter import lift_model_ir
from .parallel import ParallelConfig, ParallelismCompiler, StrategyRuleCompiler


class FusionDelta(BaseModel):
    """Exact pre-fusion (eager) vs post-fusion (engine) savings summary."""

    eager_hbm_bytes: float
    fused_hbm_bytes: float
    hbm_bytes_saved: float
    hbm_bytes_saved_pct: float
    eager_launches: int
    fused_launches: int
    launches_saved: int
    eager_act_peak_bytes: float
    fused_act_peak_bytes: float
    eager_step_ms: float | None = None
    fused_step_ms: float | None = None
    latency_saved_ms: float | None = None
    rules_applied: dict[str, int] = Field(default_factory=dict)


class CellPlan(BaseModel):
    """Compiled deployment cell (lowered once; evaluated across many WorkloadPoints)."""

    program: ExecutionProgram
    eager_program: ExecutionProgram | None = None
    engine: str
    phase: Literal["prefill", "decode"]
    parallel: ParallelConfig
    shard_plan: dict[str, ShardAssignment] = Field(default_factory=dict)
    pp_stage_map: dict[int, list[str]] = Field(default_factory=dict)
    fusions: list[FusionRecord] = Field(default_factory=list)
    refusal: Refusal | None = None


class EvalResult(BaseModel):
    """Complete single-point analytical performance projection."""

    model_id: str
    display_name: str
    architecture: str
    model_type: str
    hardware_id: str
    hardware_name: str
    engine: str = "vllm"
    cost_model: str = "sol_roofline"
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    strategy_label: str = "1x"
    total_gpus: int = 1
    workload: WorkloadPoint
    capacity: MemoryBreakdown
    step: StepSummary | None = None
    stages: list[StageCost] = Field(default_factory=list)
    shard_plan: dict[str, ShardAssignment] = Field(default_factory=dict)
    fusions: list[FusionRecord] = Field(default_factory=list)
    fusion_delta: FusionDelta | None = None
    refusal: Refusal | None = None
    warnings: list[str] = Field(default_factory=list)


def compile_cell(
    base_program: ExecutionProgram,
    *,
    phase: Literal["prefill", "decode"] = "decode",
    engine: str | EnginePolicy = "vllm",
    parallel: ParallelConfig | None = None,
    parallel_compiler: ParallelismCompiler | None = None,
    keep_eager_program: bool = False,
) -> CellPlan:
    """Lower ExecutionProgram once for a `(model, phase, engine, parallel)` deployment cell."""
    pc = parallel if parallel is not None else ParallelConfig()
    policy = load_engine_policy(engine) if isinstance(engine, str) else engine
    compiler = parallel_compiler if parallel_compiler is not None else StrategyRuleCompiler()

    # Pass 1: Parallelism & Collective Insertion (runs BEFORE fusion!)
    dist = compiler.compile(base_program, pc, policy)
    if dist.refusal is not None:
        return CellPlan(
            program=dist.program,
            eager_program=dist.program if keep_eager_program else None,
            engine=policy.engine,
            phase=phase,
            parallel=pc,
            shard_plan=dist.shard_plan,
            pp_stage_map=dist.pp_stage_map,
            fusions=[],
            refusal=dist.refusal,
        )

    # Pass 2: Engine Fusion (absorbs AllReduce+Add+RMSNorm, FlashAttn, MLA decode, QKV, Gate+Up, SiLU+Mul)
    fused_prog, fusions = apply_fusion(dist.program, policy, phase=phase)
    # Propagate representative ShardAssignment from absorbed pre-fusion ops onto fused_op_id
    shard_plan = dict(dist.shard_plan)
    for fr in fusions:
        if fr.fused_op_id not in shard_plan:
            for src_id in fr.absorbed_op_ids:
                if src_id in shard_plan:
                    shard_plan[fr.fused_op_id] = shard_plan[src_id].model_copy(
                        update={"exec_op_id": fr.fused_op_id}
                    )
                    break
    return CellPlan(
        program=fused_prog,
        eager_program=dist.program if keep_eager_program else None,
        engine=policy.engine,
        phase=phase,
        parallel=pc,
        shard_plan=shard_plan,
        pp_stage_map=dist.pp_stage_map,
        fusions=fusions,
        refusal=None,
    )


def evaluate_program(
    program: ExecutionProgram,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    engine: str = "vllm",
    parallel: ParallelConfig | None = None,
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
    comm_pricer: CommPricer | None = None,
    pp_stage_map: dict[int, list[str]] | None = None,
    shard_plan: dict[str, ShardAssignment] | None = None,
    fusions: list[FusionRecord] | None = None,
    fusion_delta: FusionDelta | None = None,
    upstream_refusal: Refusal | None = None,
) -> EvalResult:
    """Evaluate a lowered ExecutionProgram at a concrete WorkloadPoint."""
    pc = parallel if parallel is not None else ParallelConfig()
    hw_spec = load_hardware(hw) if isinstance(hw, str) else hw
    model_impl = resolve_cost_model(cost_model)
    sched_impl = scheduler if scheduler is not None else SerialStepScheduler()
    comm_impl = comm_pricer if comm_pricer is not None else AlphaBetaCommPricer()

    capacity, cap_refusal = evaluate_capacity(
        program,
        hw_spec,
        workload,
        dp_attn=pc.dp_attn,
        dp_replicas=pc.dp_replicas,
        pp_stage_map=pp_stage_map,
    )
    refusal = upstream_refusal or cap_refusal

    stages: list[StageCost] = []
    step: StepSummary | None = None
    if refusal is None:
        stages = [
            price_stage(s, workload, hw_spec, model_impl, comm_pricer=comm_impl)
            for s in program.stages
        ]
        step = sched_impl.schedule(
            stages,
            workload,
            total_gpus=pc.total_gpus,
            dp_replicas=pc.dp_replicas,
        )

    return EvalResult(
        model_id=program.model_id,
        display_name=program.display_name,
        architecture=program.architecture,
        model_type=program.model_type,
        hardware_id=hw_spec.id,
        hardware_name=hw_spec.display_name,
        engine=engine,
        cost_model=model_impl.name,
        parallel=pc,
        strategy_label=pc.strategy_label,
        total_gpus=pc.total_gpus,
        workload=workload,
        capacity=capacity,
        step=step,
        stages=stages,
        shard_plan=shard_plan or {},
        fusions=fusions or [],
        fusion_delta=fusion_delta,
        refusal=refusal,
        warnings=list(program.warnings),
    )


def compute_fusion_delta(
    eager_res: EvalResult,
    fused_res: EvalResult,
) -> FusionDelta:
    """Compute exact pre- vs post-fusion savings between eager and fused evaluations."""
    e_hbm = eager_res.step.total_hbm_bytes if eager_res.step else 0.0
    f_hbm = fused_res.step.total_hbm_bytes if fused_res.step else 0.0
    saved_hbm = max(0.0, e_hbm - f_hbm)
    saved_pct = (saved_hbm / e_hbm * 100.0) if e_hbm > 0 else 0.0
    e_launches = eager_res.step.launches_per_step if eager_res.step else 0
    f_launches = fused_res.step.launches_per_step if fused_res.step else 0
    e_ms = eager_res.step.t_step_s * 1e3 if eager_res.step else None
    f_ms = fused_res.step.t_step_s * 1e3 if fused_res.step else None
    saved_ms = (e_ms - f_ms) if (e_ms is not None and f_ms is not None) else None
    rule_counts: dict[str, int] = {}
    for fr in fused_res.fusions:
        rule_counts[fr.rule_name] = rule_counts.get(fr.rule_name, 0) + 1
    return FusionDelta(
        eager_hbm_bytes=e_hbm,
        fused_hbm_bytes=f_hbm,
        hbm_bytes_saved=saved_hbm,
        hbm_bytes_saved_pct=saved_pct,
        eager_launches=e_launches,
        fused_launches=f_launches,
        launches_saved=max(0, e_launches - f_launches),
        eager_act_peak_bytes=eager_res.capacity.activation_peak_bytes,
        fused_act_peak_bytes=fused_res.capacity.activation_peak_bytes,
        eager_step_ms=e_ms,
        fused_step_ms=f_ms,
        latency_saved_ms=saved_ms,
        rules_applied=rule_counts,
    )


def evaluate_cell(
    cell: CellPlan,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
    comm_pricer: CommPricer | None = None,
    include_fusion_delta: bool = False,
) -> EvalResult:
    """Fast point evaluation against a pre-compiled CellPlan."""
    res = evaluate_program(
        cell.program,
        hw,
        workload,
        engine=cell.engine,
        parallel=cell.parallel,
        cost_model=cost_model,
        scheduler=scheduler,
        comm_pricer=comm_pricer,
        pp_stage_map=cell.pp_stage_map,
        shard_plan=cell.shard_plan,
        fusions=cell.fusions,
        upstream_refusal=cell.refusal,
    )
    if include_fusion_delta and cell.eager_program is not None and cell.engine != "eager" and cell.refusal is None:
        eager_res = evaluate_program(
            cell.eager_program,
            hw,
            workload,
            engine="eager",
            parallel=cell.parallel,
            cost_model=cost_model,
            scheduler=scheduler,
            comm_pricer=comm_pricer,
            pp_stage_map=cell.pp_stage_map,
            shard_plan=cell.shard_plan,
        )
        res = res.model_copy(update={"fusion_delta": compute_fusion_delta(eager_res, res)})
    return res


def evaluate_model_ir(
    ir: ModelIR,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    engine: str | EnginePolicy = "vllm",
    parallel: ParallelConfig | None = None,
    parallel_compiler: ParallelismCompiler | None = None,
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
    comm_pricer: CommPricer | None = None,
    include_fusion_delta: bool = False,
) -> EvalResult:
    """End-to-end single-point projection from immutable ModelIR."""
    base_program = lift_model_ir(ir)
    cell = compile_cell(
        base_program,
        phase=workload.phase,
        engine=engine,
        parallel=parallel,
        parallel_compiler=parallel_compiler,
        keep_eager_program=include_fusion_delta,
    )
    return evaluate_cell(
        cell,
        hw,
        workload,
        cost_model=cost_model,
        scheduler=scheduler,
        comm_pricer=comm_pricer,
        include_fusion_delta=include_fusion_delta,
    )
