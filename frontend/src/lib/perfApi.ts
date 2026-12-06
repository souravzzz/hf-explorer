import type { ModelIR } from '../types/ir';
import type {
  EvalResult,
  OpCost,
  ParallelConfig,
  PerfMetaResponse,
  SweepPoint,
  SweepResult,
  SweepSpec,
  WorkloadPoint,
} from '../types/perf';

export async function fetchPerfMetadata(): Promise<PerfMetaResponse> {
  const res = await fetch('/api/perf/hardware');
  if (!res.ok) {
    throw new Error(`Failed to fetch hardware metadata (${res.status})`);
  }
  return res.json();
}

export async function evaluatePerf(params: {
  target: string;
  revision?: string;
  fetchSafetensors?: boolean;
  hardwareId: string;
  engine: string;
  parallel: ParallelConfig;
  workload: WorkloadPoint;
  includeFusionDelta?: boolean;
  signal?: AbortSignal;
}): Promise<EvalResult> {
  const res = await fetch('/api/perf/evaluate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: params.signal,
    body: JSON.stringify({
      target: params.target,
      revision: params.revision || 'main',
      fetch_safetensors_meta: params.fetchSafetensors ?? true,
      hardware_id: params.hardwareId,
      engine: params.engine,
      parallel: params.parallel,
      workload: params.workload,
      include_fusion_delta: params.includeFusionDelta ?? true,
    }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(body.detail || `Evaluate failed (${res.status})`);
  }
  return res.json();
}

export async function runPerfSweep(params: {
  target: string;
  revision?: string;
  fetchSafetensors?: boolean;
  bypassCache?: boolean;
  spec: SweepSpec;
  signal?: AbortSignal;
}): Promise<SweepResult> {
  const url = params.bypassCache ? '/api/perf/sweep?bypass_cache=true' : '/api/perf/sweep';
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: params.signal,
    body: JSON.stringify({
      target: params.target,
      revision: params.revision || 'main',
      fetch_safetensors_meta: params.fetchSafetensors ?? true,
      spec: params.spec,
    }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(body.detail || `Sweep failed (${res.status})`);
  }
  return res.json();
}

export function buildPerfCliCommand(params: {
  modelId: string;
  hardwareId: string;
  engine: string;
  parallel: ParallelConfig;
  workload: WorkloadPoint;
}): string {
  const { modelId, hardwareId, engine, parallel, workload } = params;
  const parts = [
    `hf-explorer perf ${modelId}`,
    `--hw ${hardwareId}`,
    `--engine ${engine}`,
    `--mode ${workload.phase}`,
    `-B ${workload.batch_size}`,
  ];
  if (workload.phase === 'decode') {
    parts.push(`--kv ${workload.kv_len}`);
  } else {
    parts.push(`-S ${workload.seq_len}`);
    if (workload.prefix_len > 0) parts.push(`--prefix ${workload.prefix_len}`);
  }
  if (workload.kv_dtype) parts.push(`--kv-dtype ${workload.kv_dtype}`);
  if (parallel.tp_attn > 1) parts.push(`--tp ${parallel.tp_attn}`);
  const defaultTpMoe = parallel.ep > 1 ? 1 : parallel.tp_attn;
  if (parallel.tp_moe !== defaultTpMoe) parts.push(`--tp-moe ${parallel.tp_moe}`);
  if (parallel.ep > 1) parts.push(`--ep ${parallel.ep}`);
  if (parallel.dp_attn > 1) parts.push(`--dp-attn ${parallel.dp_attn}`);
  if (parallel.pp > 1) parts.push(`--pp ${parallel.pp}`);
  if (parallel.sequence_parallel) parts.push('--sp');
  parts.push('--compare-eager --breakdown ops');
  return parts.join(' ');
}

export function buildSweepYaml(modelId: string, spec: SweepSpec): string {
  const slaBlock =
    spec.sla && (spec.sla.max_tpot_ms || spec.sla.max_ttft_ms)
      ? [
          '  sla:',
          spec.sla.max_tpot_ms ? `    max_tpot_ms: ${spec.sla.max_tpot_ms}` : null,
          spec.sla.max_ttft_ms ? `    max_ttft_ms: ${spec.sla.max_ttft_ms}` : null,
        ]
          .filter(Boolean)
          .join('\n')
      : '';
  return [
    `name: ${modelId.replace(/[^a-zA-Z0-9_-]/g, '_')}_${spec.phase}_sweep`,
    `model: ${modelId}`,
    `engine: ${spec.engine}`,
    `cost_model: ${spec.cost_model}`,
    '',
    'hardware:',
    ...spec.hardware_ids.map((id) => `  - ${id}`),
    '',
    'workload:',
    `  phase: ${spec.phase}`,
    spec.phase === 'prefill'
      ? `  seq_len: [${spec.seq_lens.join(', ')}]`
      : `  kv_len: [${spec.kv_lens.join(', ')}]`,
    ...(spec.prefix_len > 0 ? [`  prefix_len: ${spec.prefix_len}`] : []),
    ...(spec.kv_dtype ? [`  kv_dtype: ${spec.kv_dtype}`] : []),
    `  batch: [${spec.batches.join(', ')}]`,
    '',
    'sweep:',
    `  gpus: [${spec.gpus.join(', ')}]`,
    `  strategies: [${spec.strategies.join(', ')}]`,
    ...(slaBlock ? [slaBlock] : []),
  ].join('\n');
}

export function sweepPointsToCsv(points: SweepPoint[], paretoOnly = false): string {
  const rows = paretoOnly ? points.filter((p) => p.is_pareto) : points;
  const header = [
    'hardware_id',
    'engine',
    'strategy_family',
    'strategy_label',
    'total_gpus',
    'phase',
    'batch_size',
    'seq_len',
    'kv_len',
    'tpot_ms',
    'ttft_ms',
    'tok_s_per_user',
    'tok_s_per_gpu',
    'dominant_bound',
    'comm_share_pct',
    'memory_utilization_pct',
    'is_pareto',
  ];
  const lines = [header.join(',')];
  for (const p of rows) {
    lines.push(
      [
        p.hardware_id,
        p.engine,
        p.strategy_family,
        p.strategy_label,
        p.total_gpus,
        p.phase,
        p.batch_size,
        p.seq_len,
        p.kv_len,
        p.tpot_ms != null ? p.tpot_ms.toFixed(3) : '',
        p.ttft_ms != null ? p.ttft_ms.toFixed(3) : '',
        p.tok_s_per_user.toFixed(2),
        p.tok_s_per_gpu.toFixed(2),
        p.dominant_bound,
        p.comm_share_pct.toFixed(1),
        p.memory_utilization_pct.toFixed(1),
        String(p.is_pareto),
      ].join(',')
    );
  }
  return lines.join('\n') + '\n';
}

export function boundColor(bound: string): { bg: string; text: string; hex: string } {
  switch (bound) {
    case 'compute':
      return { bg: 'rgba(37, 99, 235, 0.12)', text: '#1d4ed8', hex: '#2563eb' };
    case 'memory':
      return { bg: 'rgba(217, 119, 6, 0.13)', text: '#b45309', hex: '#d97706' };
    case 'comm':
      return { bg: 'rgba(124, 58, 237, 0.13)', text: '#6d28d9', hex: '#7c3aed' };
    case 'launch':
      return { bg: 'rgba(100, 116, 139, 0.14)', text: '#475569', hex: '#64748b' };
    default:
      return { bg: 'rgba(148, 163, 184, 0.12)', text: '#64748b', hex: '#94a3b8' };
  }
}

export function parallelTotalGpus(p: ParallelConfig): number {
  const perStage = Math.max(
    p.tp_attn * p.dp_attn,
    p.tp_ffn * p.dp_attn,
    p.tp_moe * p.ep
  );
  return Math.max(1, p.pp * perStage * (p.dp_replicas || 1));
}

export function formatParallelShort(p: ParallelConfig): string {
  const parts: string[] = [];
  if (p.pp > 1) parts.push(`PP${p.pp}`);
  if ((p.dp_replicas || 1) > 1) parts.push(`DP${p.dp_replicas}`);
  if (p.dp_attn > 1) parts.push(`ADP${p.dp_attn}`);
  if (p.tp_attn > 1 || p.tp_ffn > 1 || p.tp_moe > 1) {
    if (p.tp_attn === p.tp_ffn && (p.tp_moe === 1 || p.tp_moe === p.tp_attn)) {
      parts.push(`TP${p.tp_attn}`);
    } else {
      parts.push(`TP(${p.tp_attn}/${p.tp_ffn}/${p.tp_moe})`);
    }
  }
  if (p.ep > 1) parts.push(`EP${p.ep}`);
  if (p.sequence_parallel) parts.push('SP');
  return parts.length ? parts.join('·') : '1x';
}

export function pinCompositeKey(pt: SweepPoint): string {
  return `${pt.point_id}|${pt.phase}|${pt.engine}|${pt.kv_dtype ?? 'auto'}`;
}

/**
 * Pure synthetic collectives inserted by ParallelismCompiler (AllReduce, AllToAll, P2P, etc.)
 * have no single-GPU source line in Hugging Face modeling_*.py; their origin_node_ids only
 * mark an insertion boundary anchor.
 */
export function isSyntheticCollective(op: Pick<OpCost, 'kind' | 'role'>): boolean {
  return op.kind === 'comm' && op.role === 'comm';
}

export interface MatchedExecOp {
  op: OpCost;
  stageLabel: string;
  repeatCount: number;
  totalTimeMs: number;
  pctStep: number;
}

/**
 * Resolve the ExecutionIR op(s) corresponding to a ModelIR node (direct origin match first,
 * falling back to descendant nodes if the user selected a container block like SelfAttention/MLP).
 */
export function findMatchingExecOpsForNode(
  ir: ModelIR | null,
  perfEval: EvalResult | null,
  nodeId: string | null
): MatchedExecOp[] {
  if (!ir || !perfEval?.step || !nodeId) return [];
  const totalStepS = Math.max(perfEval.step.t_step_s, 1e-12);

  const collect = (idSet: Set<string>): MatchedExecOp[] => {
    const hits: MatchedExecOp[] = [];
    for (const sc of perfEval.stages) {
      for (const oc of sc.op_costs) {
        if (isSyntheticCollective(oc)) continue;
        if (oc.origin_node_ids.some((oid) => idSet.has(oid))) {
          const tS = oc.t_total_s * sc.repeat_count;
          hits.push({
            op: oc,
            stageLabel: sc.label,
            repeatCount: sc.repeat_count,
            totalTimeMs: tS * 1e3,
            pctStep: (tS / totalStepS) * 100,
          });
        }
      }
    }
    hits.sort((a, b) => b.totalTimeMs - a.totalTimeMs);
    return hits;
  };

  const direct = collect(new Set([nodeId]));
  if (direct.length > 0) return direct;

  // Container fallback: collect all descendant ModelIR node IDs
  const childrenByParent = new Map<string, string[]>();
  for (const n of ir.nodes) {
    if (!n.parent_id) continue;
    const arr = childrenByParent.get(n.parent_id) ?? [];
    arr.push(n.id);
    childrenByParent.set(n.parent_id, arr);
  }
  const descendants = new Set<string>();
  const queue = [nodeId];
  while (queue.length > 0) {
    const cur = queue.pop()!;
    for (const ch of childrenByParent.get(cur) ?? []) {
      if (!descendants.has(ch)) {
        descendants.add(ch);
        queue.push(ch);
      }
    }
  }
  if (descendants.size === 0) return [];
  return collect(descendants);
}
