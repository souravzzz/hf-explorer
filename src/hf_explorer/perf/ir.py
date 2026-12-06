"""Layer-1 ExecutionIR schema for analytical performance modeling.

Law 1 & 2 (docs/architecture-principles.md):
- ModelIR (src/hf_explorer/schema.py) is the immutable Layer-0 ground-truth trace.
- ExecutionIR is a lean, lowerable analytical IR derived from ModelIR.
- This module MUST NEVER import `torch` or `transformers`.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..schema import GemmSpec, TaskArchetype

OpKind = Literal[
    "gemm",
    "grouped_mm",
    "attention",
    "ssm_scan",
    "norm",
    "elementwise",
    "router",
    "embedding",
    "comm",
    "cast",
    "fused",
]

OpRole = Literal[
    "embed",
    "lm_head",
    "final_norm",
    "attn_norm",
    "attn_qkv",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_q_a",
    "attn_q_b",
    "attn_kv_a",
    "attn_kv_b",
    "attn_core",
    "attn_out",
    "attn_indexer",
    "ssm_in_proj",
    "ssm_conv",
    "ssm_core",
    "ssm_out_proj",
    "ffn_norm",
    "ffn_gate_up",
    "ffn_gate",
    "ffn_up",
    "ffn_act",
    "ffn_gate_mul",
    "ffn_down",
    "moe_router",
    "moe_permute",
    "moe_gate_up",
    "moe_gate",
    "moe_up",
    "moe_act",
    "moe_down",
    "moe_combine",
    "moe_shared_gate_up",
    "moe_shared_gate",
    "moe_shared_up",
    "moe_shared_down",
    "residual_add",
    "comm",
    "other",
]

BoundKind = Literal["compute", "memory", "comm", "launch", "zero"]

AxisSymbol = Literal[
    "B",
    "S_q",
    "S_kv",
    "S_prefix",
    "T",
    "V",
    "D",
    "H",
    "Hkv",
    "Dh",
    "Rkv",
    "Rqk",
    "F",
    "Fe",
    "E",
    "K",
    "H_idx",
    "const",
]

AttnKind = Literal["mha", "gqa", "mla", "swa", "sparse", "ssm", "none"]

CommOpKind = Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"]

CommGroupAxis = Literal["tp_attn", "tp_ffn", "tp_moe", "ep", "pp", "cp"]

RefusalCode = Literal[
    "weight_oom",
    "kv_oom",
    "activation_oom",
    "head_indivisible",
    "expert_indivisible",
    "ffn_indivisible",
    "ep_on_dense",
    "invalid_mesh",
    "unsupported_dtype",
    "unmodeled_op",
]


def dtype_bytes(dtype_str: str | None) -> float:
    """Return logical/storage bytes per element for a dtype string (no torch import)."""
    if not dtype_str:
        return 2.0
    s = dtype_str.lower().strip()
    if any(k in s for k in ("float64", "f64", "int64", "i64", "double")):
        return 8.0
    if any(k in s for k in ("float32", "f32", "fp32", "int32", "i32", "uint32", "u32")):
        return 4.0
    if any(k in s for k in ("bfloat16", "bf16", "float16", "fp16", "f16", "int16", "i16", "half")):
        return 2.0
    if any(k in s for k in ("fp8", "f8", "float8", "int8", "i8", "uint8", "u8", "bool", "e4m3", "e5m2")):
        return 1.0
    if any(k in s for k in ("fp4", "f4", "mxfp4", "nvfp4", "nf4", "int4", "i4", "uint4", "u4")):
        return 0.5
    if any(k in s for k in ("int2", "i2", "fp2")):
        return 0.25
    return 2.0


def peak_dtype_key(dtype_str: str | None) -> str:
    """Map a concrete tensor/compute dtype string onto a HardwareSpec.peak_tflops key."""
    if not dtype_str:
        return "bf16"
    s = dtype_str.lower().strip()
    if any(k in s for k in ("fp4", "f4", "mxfp4", "nvfp4", "nf4")):
        return "fp4"
    if any(k in s for k in ("fp8", "f8", "float8", "e4m3", "e5m2")):
        return "fp8"
    if any(k in s for k in ("int8", "i8", "uint8", "u8", "int4", "i4")):
        return "int8"
    if any(k in s for k in ("float16", "fp16", "f16", "half")):
        return "fp16"
    if any(k in s for k in ("bfloat16", "bf16")):
        return "bf16"
    if any(k in s for k in ("float32", "fp32", "f32", "float64", "fp64")):
        return "fp32"
    return "bf16"


class WorkloadPoint(BaseModel):
    """Single workload evaluation point (cheaply substituted across compiled cells)."""

    phase: Literal["prefill", "decode"] = "decode"
    batch_size: int = Field(default=1, ge=1)
    seq_len: int = Field(default=4096, ge=1)
    kv_len: int = Field(default=4096, ge=0)
    prefix_len: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=512, ge=1)
    kv_dtype: str | None = None
    ep_load_factor: float = Field(default=1.0, ge=1.0)
    gpu_memory_fraction: float = Field(default=0.90, gt=0.0, le=1.0)

    @property
    def effective_query_tokens_per_seq(self) -> int:
        if self.phase == "decode":
            return 1
        eff_prefix = min(self.prefix_len, max(0, self.seq_len - 1))
        return max(1, self.seq_len - eff_prefix)

    @property
    def effective_kv_len(self) -> int:
        if self.phase == "decode":
            return max(1, self.kv_len + 1)
        return max(1, self.seq_len)

    @property
    def effective_prefix_len(self) -> int:
        if self.phase == "decode":
            return max(0, self.kv_len)
        return min(self.prefix_len, max(0, self.seq_len - 1))

    @property
    def total_query_tokens(self) -> int:
        return self.batch_size * self.effective_query_tokens_per_seq


class AxisTerm(BaseModel):
    """Atomic symbolic or constant dimension factor with rational sharding scale."""

    symbol: AxisSymbol = "const"
    static_size: int | None = None
    scale_num: int = 1
    scale_den: int = 1

    def eval_size(self, point: WorkloadPoint, batch_scale_den: int = 1) -> float:
        if self.symbol == "B":
            base = float(point.batch_size) / max(1, batch_scale_den)
        elif self.symbol == "S_q":
            base = float(point.effective_query_tokens_per_seq)
        elif self.symbol == "S_kv":
            base = float(point.effective_kv_len)
        elif self.symbol == "S_prefix":
            base = float(point.effective_prefix_len)
        elif self.symbol == "T":
            base = (float(point.batch_size) / max(1, batch_scale_den)) * float(
                point.effective_query_tokens_per_seq
            )
        else:
            base = float(self.static_size if self.static_size is not None else 1)
        return base * (float(self.scale_num) / float(max(1, self.scale_den)))

    def scaled(self, num: int = 1, den: int = 1) -> AxisTerm:
        n = self.scale_num * num
        d = self.scale_den * den
        g = math.gcd(abs(n), abs(d)) or 1
        return self.model_copy(update={"scale_num": n // g, "scale_den": d // g})

    def format_expr(self) -> str:
        base = str(self.static_size) if self.symbol == "const" else self.symbol
        if self.scale_num == 1 and self.scale_den == 1:
            return base
        if self.scale_den == 1:
            return f"{self.scale_num}*{base}"
        if self.scale_num == 1:
            return f"{base}/{self.scale_den}"
        return f"({self.scale_num}/{self.scale_den})*{base}"


class TensorDesc(BaseModel):
    """Typed tensor description flowing between ExecOps."""

    tensor_id: str
    axes: tuple[AxisTerm, ...] = ()
    dtype: str = "bfloat16"
    is_kv_cache: bool = False
    is_recurrent_state: bool = False

    def eval_numel(self, point: WorkloadPoint, batch_scale_den: int = 1) -> float:
        if not self.axes:
            return 0.0
        prod = 1.0
        for ax in self.axes:
            prod *= ax.eval_size(point, batch_scale_den=batch_scale_den)
        return prod

    def eval_bytes(self, point: WorkloadPoint, batch_scale_den: int = 1) -> float:
        return self.eval_numel(point, batch_scale_den=batch_scale_den) * dtype_bytes(self.dtype)

    def format_shape(self) -> str:
        return "(" + ", ".join(ax.format_expr() for ax in self.axes) + ")"


class WeightRef(BaseModel):
    """Reference to an authentic ModelIR parameter (packed storage + quant aux bytes)."""

    param_name: str
    logical_shape: tuple[int, ...] = ()
    logical_dtype: str = "bfloat16"
    total_bytes: int = 0
    aux_bytes: int = 0
    is_tied: bool = False
    expert_count: int = 1
    active_experts: int = 1
    shard_axes: tuple[str, ...] = ()
    shard_divisor: int = 1  # Per-rank resident weight divisor applied by ParallelismCompiler

    @property
    def local_total_bytes(self) -> float:
        return float(self.total_bytes) / float(max(1, self.shard_divisor))

    @property
    def local_owned_bytes(self) -> float:
        return 0.0 if self.is_tied else self.local_total_bytes


class CacheContract(BaseModel):
    """Three-axis attention/SSM cache contract: compute pairs, KV storage, KV read."""

    attn_kind: AttnKind = "none"
    kv_elems_per_token: int = 0
    kv_dtype: str = "bfloat16"
    kv_head_axis_shardable: bool = True  # False for MLA latent (replicated under TP)
    kv_window_size: int | None = None
    sparse_topk_keys: int | None = None
    state_bytes_per_seq: int = 0
    is_causal: bool = True
    flops_per_pair: float = 0.0
    # Per-rank sharding divisors populated by ParallelismCompiler
    compute_shard_divisor: int = 1
    kv_shard_divisor: int = 1
    state_shard_divisor: int = 1
    # MLA decode absorption metadata (used by vLLM mla_absorbed_decode fusion)
    mla_kv_lora_rank: int = 0
    mla_qk_rope_head_dim: int = 0
    mla_qk_nope_head_dim: int = 0
    mla_v_head_dim: int = 0
    mla_num_heads: int = 0
    # True in unfused eager attention (materializes [B, H, S_q, S_kv] score matrix in HBM);
    # cleared to False by flash_attention fusion pass.
    eager_materializes_scores: bool = True
    # True once MLA decode absorption has folded kv_b_proj into Q/O projections.
    mla_absorbed: bool = False


class CommSpec(BaseModel):
    """Specification of a materialized collective communication ExecOp."""

    comm_op: CommOpKind
    group_size: int = Field(ge=1)
    group_axis: CommGroupAxis
    payload_axes: tuple[AxisTerm, ...] = ()
    dtype: str = "bfloat16"
    # MoE AllToAll enrichment
    moe_num_experts: int = 0
    moe_top_k: int = 0
    moe_n_group: int = 1
    moe_topk_group: int = 1
    dedup_dispatch: bool = True
    batch_scale_den: int = 1
    note: str = ""


class ExecOp(BaseModel):
    """Lean execution-IR operator (topology, role, typed shapes, weight/cache/comm refs)."""

    exec_op_id: str
    display_label: str
    origin_node_ids: tuple[str, ...] = ()
    kind: OpKind
    role: OpRole = "other"
    inputs: tuple[TensorDesc, ...] = ()
    outputs: tuple[TensorDesc, ...] = ()
    weights: tuple[WeightRef, ...] = ()
    gemm: GemmSpec | None = None
    cache: CacheContract | None = None
    comm: CommSpec | None = None
    compute_dtype: str = "bfloat16"
    # Analytical per-token FLOPs for ops without explicit GemmSpec (norms, elementwise, ssm, router)
    flops_per_token: float = 0.0
    # Local batch divisor (set by DP-attention / CP passes)
    batch_scale_den: int = 1
    # MoE routed token scale factor (when DP-attention feeds shared EP experts)
    moe_token_scale: float = 1.0
    # Multiplicity within the stage (e.g., shared expert copies > 1)
    copy_count: int = 1
    # Provenance if created by FusionPass
    fused_from: tuple[str, ...] = ()
    fusion_rule: str | None = None
    # True if this op is a single-row lookup (embedding) rather than full-weight stream
    is_lookup: bool = False
    # True if this op's output is sampled only at 1 logit position per sequence in prefill
    sampled_last_token_in_prefill: bool = False


class StageBlock(BaseModel):
    """Folded stage template in ExecutionProgram (directly mirrors verified ModelIR repeats)."""

    stage_id: str
    label: str
    kind: Literal["embed", "decoder_layer", "encoder_layer", "head", "mtp_head"] = "decoder_layer"
    repeat_count: int = Field(default=1, ge=1)
    layer_indices: tuple[int, ...] = ()
    origin_node_id: str | None = None
    ops: list[ExecOp] = Field(default_factory=list)
    live_inputs: tuple[str, ...] = ()
    live_outputs: tuple[str, ...] = ()


class ExecutionProgram(BaseModel):
    """Layer-1 analytical execution program lowered from ModelIR v2.0."""

    model_id: str
    display_name: str
    architecture: str
    model_type: str
    task_archetype: TaskArchetype = "causal_lm"
    named_dims: dict[str, int] = Field(default_factory=dict)
    activation_dtype: str = "bfloat16"
    total_params: int = 0
    active_params: int = 0
    total_weight_bytes: int = 0
    stages: list[StageBlock] = Field(default_factory=list)
    ir_schema_version: str = "2.0"
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_moe(self) -> bool:
        return self.named_dims.get("E", 0) > 1 or any(
            op.kind == "grouped_mm" or any(w.expert_count > 1 for w in op.weights)
            for s in self.stages
            for op in s.ops
        )

    @property
    def num_decoder_layers(self) -> int:
        return sum(s.repeat_count for s in self.stages if s.kind == "decoder_layer")

    def owned_weight_bytes(self) -> float:
        total = 0.0
        for stage in self.stages:
            stage_bytes = sum(
                w.local_owned_bytes * op.copy_count
                for op in stage.ops
                for w in op.weights
            )
            total += stage_bytes * stage.repeat_count
        return total


class ShardAssignment(BaseModel):
    """Columnar output from ParallelismCompiler for one ExecOp."""

    exec_op_id: str
    rule: str
    axis: str | None = None
    divisor: int = 1
    ep_divisor: int = 1
    tp_divisor: int = 1
    dp_divisor: int = 1
    note: str = ""


class FusionRecord(BaseModel):
    """Columnar provenance record for one fusion rewrite."""

    fused_op_id: str
    rule_name: str
    absorbed_op_ids: tuple[str, ...]
    stage_id: str
    note: str = ""


class Refusal(BaseModel):
    """Structured fail-closed explanation of why a deployment/point is infeasible."""

    code: RefusalCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
