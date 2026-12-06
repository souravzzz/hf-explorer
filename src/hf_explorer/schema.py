"""Pydantic v2 schema for the Unified HF X-Ray JSON Intermediate Representation (IR)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SemanticFamily = Literal[
    "embedding",
    "attention",
    "ssm",
    "ffn",
    "moe",
    "norm",
    "linear",
    "activation",
    "residual",
    "output",
    "structure",
    "param",
    "op",
]

VisualShape = Literal[
    "box",
    "trapezoid_up",
    "trapezoid_down",
    "hexagon",
    "circle_op",
    "plot",
    "bars",
    "io",
    "param",
]

NodeKind = Literal[
    "io",
    "param",
    "module",
    "repeat",
    "op",
]

DtypeSource = Literal[
    "checkpoint",
    "quant_config",
    "config_dtype",
    "meta_default",
]

QuantAuxRole = Literal["scale", "scale_inv", "zero_point", "global_scale", "g_idx", "other"]

SourceRefRole = Literal["impl", "definition", "init", "call", "op"]

EdgeKind = Literal["data", "skip", "tied_weight", "state", "param"]

SourceKind = Literal["preset", "hub", "local"]

TaskArchetype = Literal["causal_lm", "encoder", "encoder_decoder", "vision", "vlm", "other"]

TraceMode = Literal["meta_dynamic", "static_fallback"]

TensorRole = Literal["activation", "weight", "control"]


class TensorSpec(BaseModel):
    tensor_id: str
    name: str | None = None
    role: TensorRole = "activation"
    shape: list[int] = Field(default_factory=list)
    sym_shape: list[str | int] = Field(default_factory=list)
    dtype: str = "float32"


class PortSpec(BaseModel):
    id: str
    name: str
    direction: Literal["in", "out"]
    tensor_id: str | None = None
    shape: list[int] = Field(default_factory=list)
    sym_shape: list[str | int] = Field(default_factory=list)
    dtype: str | None = None


class QuantAuxTensor(BaseModel):
    name: str
    role: QuantAuxRole = "other"
    shape: list[int] = Field(default_factory=list)
    dtype: str = "unknown"
    byte_size: int = 0
    shard: str | None = None


class ParameterInfo(BaseModel):
    name: str
    shape: list[int] = Field(default_factory=list)  # Logical weight shape
    num_params: int = 0  # Logical parameter count = prod(shape)
    meta_dtype: str = "float32"
    logical_dtype: str = "float32"  # Authentic logical weight dtype (e.g. mxfp4, nvfp4, int4, fp8_e4m3, bfloat16)
    storage_dtype: str = "F32"  # On-disk/in-memory packed container dtype (e.g. U8, I32, F8_E4M3, BF16)
    storage_shape: list[int] = Field(default_factory=list)  # Packed container shape
    pack_factor: int = 1  # Logical elements per storage element (e.g. 2 for FP4 in U8, 8 for INT4 in I32)
    bits_per_elem: float = 32.0  # Raw logical weight bit-width
    effective_bits_per_elem: float = 32.0  # Total bits/weight including scale & zero-point overhead
    group_size: int | None = None
    quant_method: str | None = None
    dtype_source: DtypeSource = "meta_default"
    checkpoint_dtype: str | None = None
    shard: str | None = None
    byte_size: int = 0  # Primary weight tensor storage bytes
    aux_bytes: int = 0  # Scale / zero-point / metadata tensor bytes
    total_bytes: int = 0  # byte_size + aux_bytes
    aux_tensors: list[QuantAuxTensor] = Field(default_factory=list)
    tied_to: str | None = None
    quant_meta: dict[str, Any] | None = None


class SourceRef(BaseModel):
    file: str
    start_line: int
    end_line: int
    col_start: int | None = None
    col_end: int | None = None
    role: SourceRefRole = "op"
    symbol: str | None = None


class GemmSpec(BaseModel):
    name: str | None = None
    op: str
    m_expr: str  # e.g. "B*S", "B*S*8", "S"
    k: int
    n: int
    groups: int = 1
    active_groups: int = 1
    dtype: str | None = None


class NodeMetrics(BaseModel):
    total_params: int = 0  # Unique owned logical parameters (deduplicated for tied weights)
    active_params: int = 0  # Active logical parameters per token (deduplicated for tied weights)
    flops_per_token: float = 0.0  # Op-derived linear/conv/MoE FLOPs per token (includes tied compute)
    flops_prefill_base: float = 0.0
    flops_quadratic_coeff: float = 0.0  # Op-derived attn FLOPs per token pair (e.g. 2*H*(D_qk + D_v))
    is_causal_attention: bool = True
    activation_elems_per_token: int = 0
    activation_bytes_per_token: int = 0
    kv_elems_per_token: int = 0  # Logical KV cache elements per token (e.g. 2*Hkv*Dh or kv_lora+qk_rope)
    kv_bytes_per_token: int = 0  # Default KV cache bytes per token in model activation dtype
    kv_window_size: int | None = None  # Sliding window cap if applicable
    state_bytes_per_seq: int = 0  # Fixed recurrent state bytes per sequence (SSM/DeltaNet)
    weight_bytes: int = 0  # Unique owned weight storage bytes (including quant scales/zeros)
    active_weight_bytes: int = 0  # Weight bytes read per single token (includes tied compute & K/E MoE)
    moe_total_expert_bytes: int = 0  # Total bytes across all E routed experts (for batch/prefill E_active)
    moe_num_experts: int = 0
    moe_top_k: int = 0
    gemm_shapes: list[GemmSpec] = Field(default_factory=list)


class GraphNode(BaseModel):
    id: str
    kind: NodeKind = "module"
    label: str
    subtitle: str | None = None
    badges: list[str] = Field(default_factory=list)
    family: SemanticFamily = "structure"
    visual_shape: VisualShape = "box"
    glyph: str | None = None
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    repeat_count: int = 1
    repeat_indices: list[int] = Field(default_factory=list)
    is_plumbing: bool = False
    is_expandable: bool = False
    module_path: str | None = None
    module_class: str | None = None
    op_name: str | None = None
    op_attrs: dict[str, Any] = Field(default_factory=dict)
    inputs: list[TensorSpec] = Field(default_factory=list)
    outputs: list[TensorSpec] = Field(default_factory=list)
    input_ports: list[PortSpec] = Field(default_factory=list)
    output_ports: list[PortSpec] = Field(default_factory=list)
    parameters: list[ParameterInfo] = Field(default_factory=list)
    metrics: NodeMetrics = Field(default_factory=NodeMetrics)
    source_refs: list[SourceRef] = Field(default_factory=list)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    source_port: str | None = None
    target_port: str | None = None
    is_boundary: bool = False
    tensor_id: str | None = None
    arg_name: str | None = None
    kind: EdgeKind = "data"
    label: str | None = None
    shape: list[int] = Field(default_factory=list)
    sym_shape: list[str | int] = Field(default_factory=list)
    dtype: str | None = None


class SourceFile(BaseModel):
    file_id: str
    path: str
    is_primary: bool = False
    content: str


class LineAnnotation(BaseModel):
    node_ids: list[str] = Field(default_factory=list)
    shape_annotation: str | None = None
    op_label: str | None = None


class CheckpointSummary(BaseModel):
    available: bool = False
    source: str | None = None
    total_bytes: int = 0
    num_shards: int = 0
    dtypes: dict[str, int] = Field(default_factory=dict)
    quantization: dict[str, Any] | None = None
    format: str | None = None


class NamedAxis(BaseModel):
    symbol: str
    label: str
    value: int
    editable: bool = False


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    severity: Literal["error", "warning", "info"] = "error"
    summary: str
    details: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    passed: bool = True
    checks: list[ValidationCheck] = Field(default_factory=list)


class ModelMeta(BaseModel):
    id: str
    display_name: str
    source_kind: SourceKind = "preset"
    architecture: str
    model_type: str
    task_archetype: TaskArchetype = "causal_lm"
    trace_mode: TraceMode = "meta_dynamic"
    trace_warnings: list[str] = Field(default_factory=list)
    batch_size: int = 1
    seq_len: int = 16
    activation_dtype: str = "bfloat16"
    weight_dtype_summary: str = "bfloat16"
    dtype_source: DtypeSource = "meta_default"
    config: dict[str, Any] = Field(default_factory=dict)
    total_params: int = 0
    active_params: int = 0
    total_weight_bytes: int = 0
    active_weight_bytes: int = 0
    untraced_params: int = 0
    checkpoint: CheckpointSummary = Field(default_factory=CheckpointSummary)
    named_axes: list[NamedAxis] = Field(default_factory=list)


class GraphIndex:
    """Typed O(1) navigation index over a `ModelIR`'s flat `nodes` list."""

    __slots__ = ("_by_id", "_roots")

    def __init__(self, nodes: list[GraphNode]) -> None:
        self._by_id: dict[str, GraphNode] = {n.id: n for n in nodes}
        self._roots: list[GraphNode] = [n for n in nodes if n.parent_id is None]

    def __getitem__(self, node_id: str) -> GraphNode:
        return self._by_id[node_id]

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._by_id

    def get(self, node_id: str | None) -> GraphNode | None:
        if node_id is None:
            return None
        return self._by_id.get(node_id)

    def parent_of(self, node: GraphNode) -> GraphNode | None:
        if node.parent_id is None:
            return None
        return self._by_id.get(node.parent_id)

    def children_of(self, node: GraphNode) -> list[GraphNode]:
        return [self._by_id[cid] for cid in node.children if cid in self._by_id]

    def roots(self) -> list[GraphNode]:
        return list(self._roots)


class ModelIR(BaseModel):
    schema_version: str = "2.0"
    model: ModelMeta
    sources: dict[str, SourceFile] = Field(default_factory=dict)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    line_index: dict[str, dict[str, LineAnnotation]] = Field(default_factory=dict)
    validation: ValidationReport = Field(default_factory=ValidationReport)

    def node_index(self) -> GraphIndex:
        """Build an O(1) typed tree-navigation index over this IR's nodes."""
        return GraphIndex(self.nodes)


PresetCategory = Literal["dense", "moe", "hybrid_ssm", "encoder_vision"]


class PresetSummary(BaseModel):
    id: str
    display_name: str
    family: str
    archetype: str
    category: PresetCategory = "dense"
    description: str
    approx_params: str
    total_params_label: str = ""
    active_params_label: str | None = None
    precision: str = "BF16"
    attention_kind: str = ""
    routing_summary: str = "Dense"
    highlights: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    hub_repo: str | None = None
    cached: bool = False
