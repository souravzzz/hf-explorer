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
  | 'param'
  | 'op';

export type VisualShape =
  | 'box'
  | 'trapezoid_up'
  | 'trapezoid_down'
  | 'hexagon'
  | 'circle_op'
  | 'plot'
  | 'bars'
  | 'io'
  | 'param';

export type NodeKind = 'io' | 'param' | 'module' | 'repeat' | 'op';

export type DtypeSource = 'checkpoint' | 'quant_config' | 'config_dtype' | 'meta_default';

export type TensorRole = 'activation' | 'weight' | 'control';

export interface TensorSpec {
  tensor_id: string;
  name?: string | null;
  role?: TensorRole;
  shape: number[];
  sym_shape: (string | number)[];
  dtype: string;
}

export interface PortSpec {
  id: string;
  name: string;
  direction: 'in' | 'out';
  tensor_id?: string | null;
  shape: number[];
  sym_shape: (string | number)[];
  dtype?: string | null;
}

export interface QuantAuxTensor {
  name: string;
  role: 'scale' | 'scale_inv' | 'zero_point' | 'global_scale' | 'g_idx' | 'other';
  shape: number[];
  dtype: string;
  byte_size: number;
  shard?: string | null;
}

export interface ParameterInfo {
  name: string;
  shape: number[];
  num_params: number;
  meta_dtype: string;
  logical_dtype: string;
  storage_dtype: string;
  storage_shape: number[];
  pack_factor: number;
  bits_per_elem: number;
  effective_bits_per_elem: number;
  group_size?: number | null;
  quant_method?: string | null;
  dtype_source: DtypeSource;
  checkpoint_dtype?: string | null;
  shard?: string | null;
  byte_size: number;
  aux_bytes: number;
  total_bytes: number;
  aux_tensors: QuantAuxTensor[];
  tied_to?: string | null;
  quant_meta?: Record<string, unknown> | null;
}

export interface SourceRef {
  file: string;
  start_line: number;
  end_line: number;
  col_start?: number | null;
  col_end?: number | null;
  role: 'impl' | 'definition' | 'init' | 'call' | 'op';
  symbol?: string | null;
}

export interface GemmSpec {
  name?: string | null;
  op: string;
  m_expr: string;
  k: number;
  n: number;
  groups: number;
  active_groups: number;
  dtype?: string | null;
}

export interface NodeMetrics {
  total_params: number;
  active_params: number;
  flops_per_token: number;
  flops_prefill_base: number;
  flops_quadratic_coeff: number;
  is_causal_attention: boolean;
  activation_elems_per_token: number;
  activation_bytes_per_token: number;
  kv_elems_per_token: number;
  kv_bytes_per_token: number;
  kv_window_size?: number | null;
  state_bytes_per_seq: number;
  weight_bytes: number;
  active_weight_bytes: number;
  moe_total_expert_bytes: number;
  moe_num_experts: number;
  moe_top_k: number;
  gemm_shapes: GemmSpec[];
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
  input_ports: PortSpec[];
  output_ports: PortSpec[];
  parameters: ParameterInfo[];
  metrics: NodeMetrics;
  source_refs: SourceRef[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  source_port?: string | null;
  target_port?: string | null;
  is_boundary: boolean;
  tensor_id?: string | null;
  arg_name?: string | null;
  kind: 'data' | 'skip' | 'tied_weight' | 'state' | 'param';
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

export interface ValidationCheck {
  name: string;
  passed: boolean;
  severity: 'error' | 'warning' | 'info';
  summary: string;
  details: string[];
}

export interface ValidationReport {
  passed: boolean;
  checks: ValidationCheck[];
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
  activation_dtype: string;
  weight_dtype_summary: string;
  dtype_source: DtypeSource;
  config: Record<string, unknown>;
  total_params: number;
  active_params: number;
  total_weight_bytes: number;
  active_weight_bytes: number;
  untraced_params: number;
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
  validation: ValidationReport;
}

export type PresetCategory = 'dense' | 'moe' | 'hybrid_ssm' | 'encoder_vision';

export interface PresetSummary {
  id: string;
  display_name: string;
  family: string;
  archetype: string;
  category: PresetCategory;
  description: string;
  approx_params: string;
  total_params_label: string;
  active_params_label?: string | null;
  precision: string;
  attention_kind: string;
  routing_summary: string;
  highlights: string[];
  tags: string[];
  hub_repo?: string | null;
  cached: boolean;
}

export interface RecentModelSummary {
  target: string;
  revision: string;
  display_name: string;
  source_kind: 'preset' | 'hub' | 'local' | string;
  total_params: number;
  active_params: number;
  weight_dtype_summary: string;
  fetch_safetensors_meta: boolean;
  updated_at: number;
}

export interface PresetsResponse {
  initial_model: string | null;
  transformers_version: string;
  presets: PresetSummary[];
  recent: RecentModelSummary[];
}

export interface HubSearchHit {
  id: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string | null;
  library_name?: string | null;
}

export type ExecMode = 'prefill' | 'decode';
export type OverlayMode = 'family' | 'params' | 'flops' | 'kv' | 'dtype' | 'latency' | 'bound';

export interface WhatIfState {
  execMode: ExecMode;
  batchSize: number;
  seqLen: number;
  kvLen: number;
}
