"""Analytical performance modeling substrate for hf-explorer.

Law 2 (docs/architecture-principles.md):
- Consumes immutable ModelIR v2.0 as pure data; never imports `torch` or `transformers`.
- Shared by Python SDK, CLI, YAML experiment runner, and FastAPI web backend.
"""

from .capacity import MemoryBreakdown, evaluate_capacity
from .comm import AlphaBetaCommPricer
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
from .engine_policy import (
    EnginePolicy,
    FusionRuleSpec,
    ShardingRuleSpec,
    list_engines,
    load_engine_policy,
)
from .evaluator import (
    CellPlan,
    EvalResult,
    FusionDelta,
    compile_cell,
    compute_fusion_delta,
    evaluate_cell,
    evaluate_model_ir,
    evaluate_program,
)
from .fusion import apply_fusion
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
from .parallel import (
    DistributedProgram,
    ParallelConfig,
    ParallelismCompiler,
    StrategyRuleCompiler,
)

__all__ = [
    "AlphaBetaCommPricer",
    "AxisTerm",
    "CacheContract",
    "CellPlan",
    "CommPricer",
    "CommSpec",
    "DistributedProgram",
    "EnginePolicy",
    "EvalResult",
    "ExecOp",
    "ExecutionProgram",
    "FusionDelta",
    "FusionRecord",
    "FusionRuleSpec",
    "HardwareSpec",
    "MemoryBreakdown",
    "OpCost",
    "OpCostModel",
    "ParallelConfig",
    "ParallelismCompiler",
    "Refusal",
    "SerialStepScheduler",
    "ShardAssignment",
    "ShardingRuleSpec",
    "SimpleSolRoofline",
    "StageBlock",
    "StageCost",
    "StepScheduler",
    "StepSummary",
    "StrategyRuleCompiler",
    "TensorDesc",
    "WeightRef",
    "WorkloadPoint",
    "apply_fusion",
    "compile_cell",
    "compute_fusion_delta",
    "dtype_bytes",
    "evaluate_capacity",
    "evaluate_cell",
    "evaluate_model_ir",
    "evaluate_program",
    "lift_model_ir",
    "list_engines",
    "list_hardware",
    "load_engine_policy",
    "load_hardware",
    "peak_dtype_key",
    "resolve_cost_model",
]
