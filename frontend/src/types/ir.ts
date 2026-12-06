export type SemanticFamily =
  | 'embedding'
  | 'attention'
  | 'ssm'
  | 'ffn'
  | 'moe'
  | 'norm'
  | 'linear'
  | 'activation'
  | 'residual'
  | 'output'
  | 'structure'
  | 'op';

export type VisualShape =
  | 'box'
  | 'trapezoid_up'
  | 'trapezoid_down'
  | 'hexagon'
  | 'circle_op'
  | 'plot'
  | 'bars'
  | 'io';

export type NodeKind = 'io' | 'module' | 'repeat' | 'op';

export interface TensorSpec {
  tensor_id: string;
  name?: string | null;
  shape: number[];
  sym_shape: (string | number)[];
  dtype: string;
}

export interface ParameterInfo {
  name: string;
  shape: number[];
  num_params: number;
  meta_dtype: string;
  checkpoint_dtype?: string | null;
  shard?: string | null;
  byte_size?: number | null;
  tied_to?: string | null;
  quant_meta?: Record<string, unknown> | null;
}

export interface SourceRef {
  file: string;
  start_line: number;
  end_line: number;
  role: 'definition' | 'init' | 'call' | 'op';
  symbol?: string | null;
}

export interface NodeMetrics {
  total_params: number;
  active_params: number;
  flops_per_token: number;
  flops_prefill_base: number;
  flops_quadratic_coeff: number;
  activation_elems_per_token: number;
  kv_bytes_per_token: number;
  weight_bytes: number;
}

export interface GraphNode {
  id: string;
  kind: NodeKind;
  label: string;
  subtitle?: string | null;
  badges: string[];
  family: SemanticFamily;
  visual_shape: VisualShape;
  glyph?: string | null;
  parent_id?: string | null;
  children: string[];
  repeat_count: number;
  repeat_indices: number[];
  is_plumbing: boolean;
  is_expandable: boolean;
  module_path?: string | null;
  module_class?: string | null;
  op_name?: string | null;
  op_attrs: Record<string, unknown>;
  inputs: TensorSpec[];
  outputs: TensorSpec[];
  parameters: ParameterInfo[];
  metrics: NodeMetrics;
  source_refs: SourceRef[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  tensor_id?: string | null;
  kind: 'data' | 'skip' | 'tied_weight' | 'state';
  label?: string | null;
  shape: number[];
  sym_shape: (string | number)[];
  dtype?: string | null;
}

export interface SourceFile {
  file_id: string;
  path: string;
  is_primary: boolean;
  content: string;
}

export interface LineAnnotation {
  node_ids: string[];
  shape_annotation?: string | null;
  op_label?: string | null;
}

export interface CheckpointSummary {
  available: boolean;
  source?: string | null;
  total_bytes: number;
  num_shards: number;
  dtypes: Record<string, number>;
  quantization?: Record<string, unknown> | null;
  format?: string | null;
}

export interface NamedAxis {
  symbol: string;
  label: string;
  value: number;
  editable: boolean;
}

export interface ModelMeta {
  id: string;
  display_name: string;
  source_kind: 'preset' | 'hub' | 'local';
  architecture: string;
  model_type: string;
  task_archetype: 'causal_lm' | 'encoder' | 'encoder_decoder' | 'vision' | 'vlm' | 'other';
  trace_mode: 'meta_dynamic' | 'static_fallback';
  trace_warnings: string[];
  batch_size: number;
  seq_len: number;
  config: Record<string, unknown>;
  total_params: number;
  active_params: number;
  checkpoint: CheckpointSummary;
  named_axes: NamedAxis[];
}

export interface ModelIR {
  schema_version: string;
  model: ModelMeta;
  sources: Record<string, SourceFile>;
  nodes: GraphNode[];
  edges: GraphEdge[];
  line_index: Record<string, Record<string, LineAnnotation>>;
}

export interface PresetSummary {
  id: string;
  display_name: string;
  family: string;
  archetype: string;
  description: string;
  approx_params: string;
  highlights: string[];
  hub_repo?: string | null;
}

export interface HubSearchHit {
  id: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string | null;
  library_name?: string | null;
}

export type ExecMode = 'prefill' | 'decode';
export type OverlayMode = 'family' | 'params' | 'flops' | 'kv' | 'dtype';
export type LayoutDirection = 'DOWN' | 'UP';

export interface WhatIfState {
  execMode: ExecMode;
  batchSize: number;
  seqLen: number;
  kvLen: number;
  dtypeBytes: number; // 2 = bf16/fp16, 1 = fp8, 0.5 = int4, 4 = fp32
}
