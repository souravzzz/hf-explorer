export type WorkspaceTab = 'xray' | 'perf' | 'sweep';

export type BoundKind = 'compute' | 'memory' | 'comm' | 'launch' | 'zero';

export type StrategyFamily = '1x' | 'tp' | 'dp_ep' | 'tp_ep' | 'pp';

export interface HardwareSpec {
  id: string;
  display_name: string;
  vendor: 'nvidia' | 'amd' | 'google' | 'aws' | 'custom';
  arch_family: string;
  hbm_gb: number;
  hbm_bw_gbps: number;
  peak_tflops: Record<string, number>;
  scale_up_domain_size: number;
  scale_up_bw_gbps: number;
  in_network_reduction: boolean;
  scale_out_bw_gbps: number;
  intra_hop_latency_us: number;
  inter_hop_latency_us: number;
  launch_floor_us: number;
  tdp_w?: number | null;
  notes?: string;
}

export interface EngineSummary {
  engine: string;
  display_name: string;
  version_note: string;
}

export interface PerfMetaResponse {
  hardware: HardwareSpec[];
  engines: EngineSummary[];
}

export interface ParallelConfig {
  tp_attn: number;
  tp_ffn: number;
  tp_moe: number;
  ep: number;
  dp_attn: number;
  pp: number;
  dp_replicas: number;
  sequence_parallel: boolean;
  shard_overrides: Record<string, string>;
}

export interface WorkloadPoint {
  phase: 'prefill' | 'decode';
  batch_size: number;
  seq_len: number;
  kv_len: number;
  prefix_len: number;
  output_tokens: number;
  kv_dtype: string | null;
  ep_load_factor: number;
  gpu_memory_fraction: number;
}

export interface Refusal {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface MemoryBreakdown {
  usable_hbm_bytes: number;
  total_hbm_bytes: number;
  resident_weight_bytes: number;
  kv_cache_bytes: number;
  recurrent_state_bytes: number;
  activation_peak_bytes: number;
  total_used_bytes: number;
  free_headroom_bytes: number;
  utilization_pct: number;
  kv_bytes_per_token_per_rank: number;
  kv_bytes_per_request_per_rank: number;
  state_bytes_per_request_per_rank: number;
  activation_peak_b1_bytes: number;
  max_decode_batch_per_rank: number;
  max_decode_batch_total: number;
  max_prefill_batch_per_rank: number;
  fits_weights: boolean;
  fits_requested: boolean;
  weight_deficit_bytes: number;
  binding_pp_stage: number;
}

export interface OpCost {
  exec_op_id: string;
  display_label: string;
  origin_node_ids: string[];
  kind: string;
  role: string;
  compute_dtype: string;
  flops: number;
  weight_bytes: number;
  kv_bytes: number;
  state_bytes: number;
  act_io_bytes: number;
  comm_bytes: number;
  t_compute_s: number;
  t_memory_s: number;
  t_comm_s: number;
  t_launch_s: number;
  t_total_s: number;
  bound_by: BoundKind;
  arithmetic_intensity: number;
  attained_tflops: number;
  per_rank_shape: string;
  formula: string;
}

export interface StageCost {
  stage_id: string;
  label: string;
  kind: string;
  repeat_count: number;
  op_costs: OpCost[];
  total_flops: number;
  total_hbm_bytes: number;
  total_comm_bytes: number;
  t_total_s: number;
}

export interface StepSummary {
  phase: string;
  t_step_s: number;
  ttft_ms: number | null;
  tpot_ms: number | null;
  tok_s_per_user: number;
  tok_s_per_gpu: number;
  cluster_tok_s: number;
  total_flops: number;
  total_weight_bytes: number;
  total_kv_bytes: number;
  total_state_bytes: number;
  total_act_io_bytes: number;
  total_hbm_bytes: number;
  total_comm_bytes: number;
  arithmetic_intensity: number;
  dominant_bound: BoundKind;
  time_by_bound_s: Record<string, number>;
  launches_per_step: number;
  formula: string;
}

export interface ShardAssignment {
  exec_op_id: string;
  rule: string;
  axis?: string | null;
  divisor: number;
  ep_divisor: number;
  tp_divisor: number;
  dp_divisor: number;
  note: string;
}

export interface FusionRecord {
  fused_op_id: string;
  rule_name: string;
  absorbed_op_ids: string[];
  stage_id: string;
  note: string;
}

export interface FusionDelta {
  eager_hbm_bytes: number;
  fused_hbm_bytes: number;
  hbm_bytes_saved: number;
  hbm_bytes_saved_pct: number;
  eager_launches: number;
  fused_launches: number;
  launches_saved: number;
  eager_act_peak_bytes: number;
  fused_act_peak_bytes: number;
  eager_step_ms: number | null;
  fused_step_ms: number | null;
  latency_saved_ms: number | null;
  rules_applied: Record<string, number>;
}

export interface EvalResult {
  model_id: string;
  display_name: string;
  architecture: string;
  model_type: string;
  hardware_id: string;
  hardware_name: string;
  engine: string;
  cost_model: string;
  parallel: ParallelConfig;
  strategy_label: string;
  total_gpus: number;
  workload: WorkloadPoint;
  capacity: MemoryBreakdown;
  step: StepSummary | null;
  stages: StageCost[];
  shard_plan: Record<string, ShardAssignment>;
  fusions: FusionRecord[];
  fusion_delta: FusionDelta | null;
  refusal: Refusal | null;
  warnings: string[];
}

export interface SlaFilter {
  max_tpot_ms?: number | null;
  max_ttft_ms?: number | null;
  min_tok_s_per_user?: number | null;
}

export interface SweepSpec {
  hardware_ids: string[];
  engine: string;
  cost_model: string;
  phase: 'prefill' | 'decode';
  gpus: number[];
  strategies: ('tp' | 'dp_ep' | 'tp_ep' | 'pp')[];
  batches: (number | 'max')[];
  seq_lens: number[];
  kv_lens: number[];
  prefix_len: number;
  output_tokens: number;
  kv_dtype: string | null;
  sla: SlaFilter | null;
  shard_overrides: Record<string, string>;
  cap_tp_to_node: boolean;
}

export interface SweepPoint {
  point_id: string;
  hardware_id: string;
  hardware_name: string;
  engine: string;
  strategy_family: StrategyFamily;
  strategy_label: string;
  total_gpus: number;
  parallel: ParallelConfig;
  phase: 'prefill' | 'decode';
  batch_size: number;
  seq_len: number;
  kv_len: number;
  prefix_len: number;
  kv_dtype: string | null;
  t_step_ms: number;
  ttft_ms: number | null;
  tpot_ms: number | null;
  tok_s_per_user: number;
  tok_s_per_gpu: number;
  cluster_tok_s: number;
  dominant_bound: string;
  comm_share_pct: number;
  memory_utilization_pct: number;
  resident_weight_gib: number;
  kv_cache_gib: number;
  max_decode_batch_total: number;
  meets_sla: boolean;
  is_pareto: boolean;
}

export interface PrunedCell {
  hardware_id: string;
  strategy_family: string;
  strategy_label: string;
  total_gpus: number;
  parallel: ParallelConfig;
  refusal: Refusal;
}

export interface SweepResult {
  model_id: string;
  display_name: string;
  architecture: string;
  model_type: string;
  is_moe: boolean;
  phase: 'prefill' | 'decode';
  engine: string;
  cost_model: string;
  hardware_ids: string[];
  points: SweepPoint[];
  pareto_ids: string[];
  pruned: PrunedCell[];
  cells_compiled: number;
  points_evaluated: number;
  elapsed_ms: number;
}

export interface PerfDeploymentState {
  hardwareId: string;
  engine: 'vllm' | 'eager';
  parallel: ParallelConfig;
  prefixLen: number;
  kvDtype: string | null;
}

export const DEFAULT_PARALLEL_CONFIG: ParallelConfig = {
  tp_attn: 1,
  tp_ffn: 1,
  tp_moe: 1,
  ep: 1,
  dp_attn: 1,
  pp: 1,
  dp_replicas: 1,
  sequence_parallel: false,
  shard_overrides: {},
};
