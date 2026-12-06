"""Analytical performance modeling substrate for hf-explorer.

Law 2 (docs/architecture-principles.md):
- Consumes immutable ModelIR v2.0 as pure data; never imports `torch` or `transformers`.
- Shared by Python SDK, CLI, YAML experiment runner, and FastAPI web backend.
"""

from .cache import PERF_CACHE_DIR, PerfCache, PerfCacheStats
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
from .experiment import (
    ExperimentOutputs,
    ExperimentSpec,
    ExperimentSweepSection,
    ExperimentWorkload,
    HardwareInlineOverride,
    load_experiment,
    run_experiment_on_ir,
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
from .pareto import (
    PrunedCell,
    SlaFilter,
    SweepPoint,
    mark_pareto_frontier,
    points_to_csv,
)
from .sweep import StrategyFamily, SweepResult, SweepSpec, run_sweep

__all__ = [
    "PERF_CACHE_DIR",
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
    "ExperimentOutputs",
    "ExperimentSpec",
    "ExperimentSweepSection",
    "ExperimentWorkload",
    "FusionDelta",
    "FusionRecord",
    "FusionRuleSpec",
    "HardwareInlineOverride",
    "HardwareSpec",
    "MemoryBreakdown",
    "OpCost",
    "OpCostModel",
    "ParallelConfig",
    "ParallelismCompiler",
    "PerfCache",
    "PerfCacheStats",
    "PrunedCell",
    "Refusal",
    "SerialStepScheduler",
    "ShardAssignment",
    "ShardingRuleSpec",
    "SimpleSolRoofline",
    "SlaFilter",
    "StageBlock",
    "StageCost",
    "StepScheduler",
    "StepSummary",
    "StrategyFamily",
    "StrategyRuleCompiler",
    "SweepPoint",
    "SweepResult",
    "SweepSpec",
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
    "load_experiment",
    "load_hardware",
    "mark_pareto_frontier",
    "peak_dtype_key",
    "points_to_csv",
    "resolve_cost_model",
    "run_experiment_on_ir",
    "run_sweep",
]
