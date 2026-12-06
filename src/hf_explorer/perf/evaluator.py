"""Single-cell compilation & single-point analytical performance evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..schema import ModelIR
from .capacity import MemoryBreakdown, evaluate_capacity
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


def evaluate_program(
    program: ExecutionProgram,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    engine: str = "eager",
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
    comm_pricer: CommPricer | None = None,
    total_gpus: int = 1,
    dp_attn: int = 1,
    dp_replicas: int = 1,
    pp_stage_map: dict[int, list[str]] | None = None,
    shard_plan: dict[str, ShardAssignment] | None = None,
    fusions: list[FusionRecord] | None = None,
    fusion_delta: FusionDelta | None = None,
    upstream_refusal: Refusal | None = None,
) -> EvalResult:
    """Evaluate a lowered ExecutionProgram at a concrete WorkloadPoint."""
    hw_spec = load_hardware(hw) if isinstance(hw, str) else hw
    model_impl = resolve_cost_model(cost_model)
    sched_impl = scheduler if scheduler is not None else SerialStepScheduler()

    capacity, cap_refusal = evaluate_capacity(
        program,
        hw_spec,
        workload,
        dp_attn=dp_attn,
        dp_replicas=dp_replicas,
        pp_stage_map=pp_stage_map,
    )
    refusal = upstream_refusal or cap_refusal

    stages: list[StageCost] = []
    step: StepSummary | None = None
    if refusal is None:
        stages = [
            price_stage(s, workload, hw_spec, model_impl, comm_pricer=comm_pricer)
            for s in program.stages
        ]
        step = sched_impl.schedule(stages, workload, total_gpus=total_gpus, dp_replicas=dp_replicas)

    return EvalResult(
        model_id=program.model_id,
        display_name=program.display_name,
        architecture=program.architecture,
        model_type=program.model_type,
        hardware_id=hw_spec.id,
        hardware_name=hw_spec.display_name,
        engine=engine,
        cost_model=model_impl.name,
        total_gpus=total_gpus,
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


def evaluate_model_ir(
    ir: ModelIR,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    engine: str | EnginePolicy = "vllm",
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
    include_fusion_delta: bool = False,
) -> EvalResult:
    """Lift ModelIR, apply engine fusion policy, and evaluate a single-GPU SoL projection."""
    base_program = lift_model_ir(ir)
    policy = load_engine_policy(engine) if isinstance(engine, str) else engine
    fused_program, fusions = apply_fusion(base_program, policy, phase=workload.phase)

    fused_res = evaluate_program(
        fused_program,
        hw,
        workload,
        engine=policy.engine,
        cost_model=cost_model,
        scheduler=scheduler,
        fusions=fusions,
    )
    if include_fusion_delta and policy.engine != "eager":
        eager_res = evaluate_program(
            base_program,
            hw,
            workload,
            engine="eager",
            cost_model=cost_model,
            scheduler=scheduler,
        )
        fused_res = fused_res.model_copy(update={"fusion_delta": compute_fusion_delta(eager_res, fused_res)})
    return fused_res
