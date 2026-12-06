"""Analytical performance modeling substrate for hf-explorer.

Law 2 (docs/architecture-principles.md):
- Consumes immutable ModelIR v2.0 as pure data; never imports `torch` or `transformers`.
- Shared by Python SDK, CLI, YAML experiment runner, and FastAPI web backend.
"""

from .capacity import MemoryBreakdown, evaluate_capacity
from .cost_model import (
    CommPricer,
    OpCost,
    OpCostModel,
    SerialStepScheduler,
    SimpleSolRoofline,
    StageCost,
    StepScheduler,
    StepSummary,
    resolve_cost_model,
)
from .evaluator import EvalResult, evaluate_model_ir, evaluate_program
from .hardware import HardwareSpec, list_hardware, load_hardware
from .ir import (
    AxisTerm,
    CacheContract,
    CommSpec,
    ExecOp,
    ExecutionProgram,
    FusionRecord,
    Refusal,
    ShardAssignment,
    StageBlock,
    TensorDesc,
    WeightRef,
    WorkloadPoint,
    dtype_bytes,
    peak_dtype_key,
)
from .lifter import lift_model_ir

__all__ = [
    "AxisTerm",
    "CacheContract",
    "CommPricer",
    "CommSpec",
    "EvalResult",
    "ExecOp",
    "ExecutionProgram",
    "FusionRecord",
    "HardwareSpec",
    "MemoryBreakdown",
    "OpCost",
    "OpCostModel",
    "Refusal",
    "SerialStepScheduler",
    "ShardAssignment",
    "SimpleSolRoofline",
    "StageBlock",
    "StageCost",
    "StepScheduler",
    "StepSummary",
    "TensorDesc",
    "WeightRef",
    "WorkloadPoint",
    "dtype_bytes",
    "evaluate_capacity",
    "evaluate_model_ir",
    "evaluate_program",
    "lift_model_ir",
    "list_hardware",
    "load_hardware",
    "peak_dtype_key",
    "resolve_cost_model",
]
