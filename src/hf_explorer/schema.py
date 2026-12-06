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
]

NodeKind = Literal[
    "io",
    "module",
    "repeat",
    "op",
]


class TensorSpec(BaseModel):
    tensor_id: str
    name: str | None = None
    shape: list[int] = Field(default_factory=list)
    sym_shape: list[str | int] = Field(default_factory=list)
    dtype: str = "float32"


class ParameterInfo(BaseModel):
    name: str
    shape: list[int] = Field(default_factory=list)
    num_params: int = 0
    meta_dtype: str = "float32"
    checkpoint_dtype: str | None = None
    shard: str | None = None
    byte_size: int | None = None
    tied_to: str | None = None
    quant_meta: dict[str, Any] | None = None


class SourceRef(BaseModel):
    file: str
    start_line: int
    end_line: int
    role: Literal["definition", "init", "call", "op"] = "op"
    symbol: str | None = None


class NodeMetrics(BaseModel):
    total_params: int = 0
    active_params: int = 0
    flops_per_token: float = 0.0
    flops_prefill_base: float = 0.0
    flops_quadratic_coeff: float = 0.0  # coefficient multiplying B * S * (S + KV)
    activation_elems_per_token: int = 0
    kv_bytes_per_token: int = 0
    weight_bytes: int = 0


class GraphNode(BaseModel):
    id: str
    kind: NodeKind = "module"
    label: str
    subtitle: str | None = None
    badges: list[str] = Field(default_factory=list)
    family: SemanticFamily = "structure"
    visual_shape: VisualShape = "box"
    glyph: str | None = None  # e.g. "silu", "gelu", "relu", "relu2", "sigmoid", "softmax", "rope", "gqa", "mha", "mqa", "mla", "cross", "causal", "sliding", "add", "mul"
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
    parameters: list[ParameterInfo] = Field(default_factory=list)
    metrics: NodeMetrics = Field(default_factory=NodeMetrics)
    source_refs: list[SourceRef] = Field(default_factory=list)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    tensor_id: str | None = None
    kind: Literal["data", "skip", "tied_weight", "state"] = "data"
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


class ModelMeta(BaseModel):
    id: str
    display_name: str
    source_kind: Literal["preset", "hub", "local"] = "preset"
    architecture: str
    model_type: str
    task_archetype: Literal["causal_lm", "encoder", "encoder_decoder", "vision", "vlm", "other"] = "causal_lm"
    trace_mode: Literal["meta_dynamic", "static_fallback"] = "meta_dynamic"
    trace_warnings: list[str] = Field(default_factory=list)
    batch_size: int = 1
    seq_len: int = 16
    config: dict[str, Any] = Field(default_factory=dict)
    total_params: int = 0
    active_params: int = 0
    checkpoint: CheckpointSummary = Field(default_factory=CheckpointSummary)
    named_axes: list[NamedAxis] = Field(default_factory=list)


class ModelIR(BaseModel):
    schema_version: str = "1.0"
    model: ModelMeta
    sources: dict[str, SourceFile] = Field(default_factory=dict)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    line_index: dict[str, dict[str, LineAnnotation]] = Field(default_factory=dict)


class PresetSummary(BaseModel):
    id: str
    display_name: str
    family: str
    archetype: str
    description: str
    approx_params: str
    highlights: list[str] = Field(default_factory=list)
    hub_repo: str | None = None
