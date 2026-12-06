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
from .hardware import HardwareSpec, load_hardware
from .ir import ExecutionProgram, FusionRecord, Refusal, ShardAssignment, WorkloadPoint
from .lifter import lift_model_ir


class EvalResult(BaseModel):
    """Complete single-point analytical performance projection."""

    model_id: str
    display_name: str
    architecture: str
    model_type: str
    hardware_id: str
    hardware_name: str
    engine: str = "eager"
    cost_model: str = "sol_roofline"
    total_gpus: int = 1
    workload: WorkloadPoint
    capacity: MemoryBreakdown
    step: StepSummary | None = None
    stages: list[StageCost] = Field(default_factory=list)
    shard_plan: dict[str, ShardAssignment] = Field(default_factory=dict)
    fusions: list[FusionRecord] = Field(default_factory=list)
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
        refusal=refusal,
        warnings=list(program.warnings),
    )


def evaluate_model_ir(
    ir: ModelIR,
    hw: HardwareSpec | str,
    workload: WorkloadPoint,
    *,
    cost_model: str | OpCostModel = "sol_roofline",
    scheduler: StepScheduler | None = None,
) -> EvalResult:
    """Lift ModelIR and evaluate a single-GPU baseline SoL projection."""
    program = lift_model_ir(ir)
    return evaluate_program(
        program,
        hw,
        workload,
        engine="eager",
        cost_model=cost_model,
        scheduler=scheduler,
    )
