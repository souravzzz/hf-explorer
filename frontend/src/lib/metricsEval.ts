import type { GraphNode, ModelIR, SemanticFamily, TensorSpec, WhatIfState } from '../types/ir';

export interface EvaluatedNodeCost {
  totalParams: number;
  activeParams: number;
  flops: number;
  linearFlops: number;
  attentionFlops: number;
  ownedWeightBytes: number;
  weightReadBytes: number;
  activationBytes: number;
  kvBytes: number;
  stateBytes: number;
  totalMemoryBytes: number;
  arithmeticIntensity: number; // Pure HW-independent FLOPs / Byte
}

export function dtypeBytesOf(dtype: string | null | undefined): number {
  const s = (dtype || '').toLowerCase();
  if (s.includes('64')) return 8;
  if (s.includes('32')) return 4;
  if (s.includes('16')) return 2;
  if (s.includes('fp8') || s.includes('f8') || s.includes('int8') || s.includes('uint8') || s === 'u8' || s === 'i8' || s === 'bool') return 1;
  if (s.includes('4')) return 0.5;
  return 2;
}

/**
 * Expected number of distinct MoE experts activated by `tokens = B * S` tokens
 * under uniform routing: E * (1 - (1 - K/E)^T).
 * At T=1 -> exactly K; at large T -> approaches E (full expert weight read in prefill / high-batch).
 */
function expectedActiveMoEFraction(numExperts: number, topK: number, tokens: number): number {
  if (numExperts <= 0 || topK <= 0) return 1;
  const pMiss = Math.max(0, 1 - topK / numExperts);
  return 1 - Math.pow(pMiss, Math.max(1, tokens));
}

export function evalNodeCost(node: GraphNode, whatIf: WhatIfState): EvaluatedNodeCost {
  const m = node.metrics;
  const B = Math.max(1, whatIf.batchSize);
  const S = whatIf.execMode === 'decode' ? 1 : Math.max(1, whatIf.seqLen);
  const KV = whatIf.execMode === 'decode' ? Math.max(1, whatIf.kvLen) : 0;
  const T = B * S;

  const linearFlops = T * m.flops_per_token;
  // Causal prefill attends ~0.5 * S * S pairs; non-causal (encoder/cross) attends S * S pairs.
  // Decode attends 1 query over min(KV + 1, window) keys.
  const effCtxDecode = m.kv_window_size ? Math.min(KV + 1, m.kv_window_size) : KV + 1;
  const effCtxPrefill = m.kv_window_size ? Math.min(S, m.kv_window_size) : S;
  const causalFactor = m.is_causal_attention ? 0.5 : 1.0;

  const attentionFlops =
    whatIf.execMode === 'decode'
      ? B * 1 * effCtxDecode * m.flops_quadratic_coeff
      : B * S * effCtxPrefill * causalFactor * m.flops_quadratic_coeff;
  const flops = linearFlops + attentionFlops;

  // Authentic weight read bytes (derived from real per-tensor packed storage + scale bytes!):
  // Non-MoE weights are read once per step; MoE routed expert weights scale with E_active(B*S).
  let weightReadBytes = m.active_weight_bytes;
  if (m.moe_total_expert_bytes > 0 && m.moe_num_experts > 0 && m.moe_top_k > 0) {
    const singleTokMoe = Math.round(m.moe_total_expert_bytes * (m.moe_top_k / m.moe_num_experts));
    const densePart = Math.max(0, m.active_weight_bytes - singleTokMoe);
    const moeRead = m.moe_total_expert_bytes * expectedActiveMoEFraction(m.moe_num_experts, m.moe_top_k, T);
    weightReadBytes = densePart + moeRead;
  }

  // KV cache traffic (capped at sliding window if applicable)
  const kvTokens = whatIf.execMode === 'decode' ? effCtxDecode : effCtxPrefill;
  const kvBytes = B * kvTokens * m.kv_bytes_per_token;

  // Fixed SSM / DeltaNet recurrent state bytes per sequence (O(1) w.r.t. context length)
  const stateBytes = B * m.state_bytes_per_seq;

  // Output activation footprint for this step
  const activationBytes = T * m.activation_bytes_per_token;

  const totalMemoryBytes = weightReadBytes + kvBytes + stateBytes;
  const arithmeticIntensity = totalMemoryBytes > 0 ? flops / totalMemoryBytes : 0;

  return {
    totalParams: m.total_params,
    activeParams: m.active_params,
    flops,
    linearFlops,
    attentionFlops,
    ownedWeightBytes: m.weight_bytes,
    weightReadBytes,
    activationBytes,
    kvBytes,
    stateBytes,
    totalMemoryBytes,
    arithmeticIntensity,
  };
}

export function evalModelTotals(ir: ModelIR, whatIf: WhatIfState): EvaluatedNodeCost {
  let linearFlops = 0;
  let attentionFlops = 0;
  let weightReadBytes = 0;
  let activationBytes = 0;
  let kvBytes = 0;
  let stateBytes = 0;
  for (const n of ir.nodes) {
    if (n.parent_id !== null && n.parent_id !== undefined) continue;
    const c = evalNodeCost(n, whatIf);
    linearFlops += c.linearFlops;
    attentionFlops += c.attentionFlops;
    weightReadBytes += c.weightReadBytes;
    activationBytes += c.activationBytes;
    kvBytes += c.kvBytes;
    stateBytes += c.stateBytes;
  }
  const flops = linearFlops + attentionFlops;
  const totalMemoryBytes = weightReadBytes + kvBytes + stateBytes;
  const arithmeticIntensity = totalMemoryBytes > 0 ? flops / totalMemoryBytes : 0;
  return {
    totalParams: ir.model.total_params,
    activeParams: ir.model.active_params,
    flops,
    linearFlops,
    attentionFlops,
    ownedWeightBytes: ir.model.total_weight_bytes,
    weightReadBytes,
    activationBytes,
    kvBytes,
    stateBytes,
    totalMemoryBytes,
    arithmeticIntensity,
  };
}

export function evalShapeParts(
  shape: number[],
  symShape: (string | number)[] | undefined,
  whatIf: WhatIfState
): { names: string[]; nums: number[]; hasSym: boolean } {
  const S = whatIf.execMode === 'decode' ? 1 : Math.max(1, whatIf.seqLen);
  const B = Math.max(1, whatIf.batchSize);
  const syms = symShape?.length ? symShape : shape;
  if (!syms.length) return { names: [], nums: [], hasSym: false };

  const names: string[] = [];
  const nums: number[] = [];

  for (let i = 0; i < syms.length; i++) {
    const s = syms[i];
    const orig = shape[i] ?? 0;
    if (typeof s === 'number') {
      names.push(String(s));
      nums.push(s);
    } else if (s === 'B') {
      names.push('B');
      nums.push(B);
    } else if (s === 'S') {
      names.push(whatIf.execMode === 'decode' ? '1' : 'S');
      nums.push(S);
    } else if (s === 'S_dec') {
      names.push('S_dec');
      nums.push(whatIf.execMode === 'decode' ? 1 : Math.max(1, Math.round(S / 2)));
    } else if (s === 'B*S') {
      names.push('B·S');
      nums.push(B * S);
    } else if (s === 'B*S_dec') {
      names.push('B·S_dec');
      nums.push(B * (whatIf.execMode === 'decode' ? 1 : Math.max(1, Math.round(S / 2))));
    } else if (s.startsWith('B*S*')) {
      const k = parseInt(s.slice(4), 10) || 1;
      names.push(`B·S·${k}`);
      nums.push(B * S * k);
    } else if (s.startsWith('B*')) {
      const k = parseInt(s.slice(2), 10) || 1;
      names.push(`B·${k}`);
      nums.push(B * k);
    } else if (s.startsWith('S*')) {
      const k = parseInt(s.slice(2), 10) || 1;
      names.push(`S·${k}`);
      nums.push(S * k);
    } else if (s.startsWith('S+ceil(S/')) {
      const closeIdx = s.indexOf(')');
      const c = parseInt(s.slice(9, closeIdx), 10) || 4;
      const tail = closeIdx >= 0 ? s.slice(closeIdx + 1) : '';
      const off = tail.startsWith('+') ? parseInt(tail.slice(1), 10) || 0 : 0;
      names.push(s);
      nums.push(S + Math.ceil(S / c) + off);
    } else if (s.startsWith('S+floor(S/') && s.endsWith(')')) {
      const c = parseInt(s.slice(10, -1), 10) || 4;
      names.push(s);
      nums.push(S + Math.floor(S / c));
    } else if (s.startsWith('S+')) {
      const k = parseInt(s.slice(2), 10) || 0;
      names.push(s);
      nums.push(S + k);
    } else if (s.startsWith('S-')) {
      const k = parseInt(s.slice(2), 10) || 0;
      names.push(s);
      nums.push(Math.max(0, S - k));
    } else if (s.startsWith('pad(S,')) {
      const closeIdx = s.indexOf(')');
      const c = parseInt(s.slice(6, closeIdx), 10) || 64;
      const tail = closeIdx >= 0 ? s.slice(closeIdx + 1) : '';
      const off = tail.startsWith('+') ? parseInt(tail.slice(1), 10) || 0 : 0;
      names.push(s);
      nums.push(Math.ceil(S / c) * c + off);
    } else if (s.startsWith('ceil(S/')) {
      const closeIdx = s.indexOf(')');
      const c = parseInt(s.slice(7, closeIdx), 10) || 64;
      const tail = closeIdx >= 0 ? s.slice(closeIdx + 1) : '';
      const off = tail.startsWith('+') ? parseInt(tail.slice(1), 10) || 0 : 0;
      names.push(s);
      nums.push(Math.ceil(S / c) + off);
    } else if (s.includes('(') && s.endsWith(')')) {
      const [axis, rest] = s.split('(');
      names.push(axis);
      nums.push(parseInt(rest, 10) || orig);
    } else {
      names.push(s);
      nums.push(orig);
    }
  }

  return { names, nums, hasSym: syms.some((x) => typeof x === 'string') };
}

export function evalSymbolicShape(
  spec: Pick<TensorSpec, 'shape' | 'sym_shape'>,
  whatIf: WhatIfState
): string {
  const { names, nums, hasSym } = evalShapeParts(spec.shape, spec.sym_shape, whatIf);
  if (!nums.length) return '';
  if (hasSym) {
    return `(${names.join(', ')}) = (${nums.join(', ')})`;
  }
  return `(${nums.join(', ')})`;
}

export function formatCompactShape(
  shape: number[],
  symShape: (string | number)[] | undefined,
  whatIf: WhatIfState
): string {
  const { names, nums } = evalShapeParts(shape, symShape, whatIf);
  if (!nums.length) return '';
  return `[${names.join(',')}]`;
}

export function evalTensorBytes(
  shape: number[],
  symShape: (string | number)[] | undefined,
  dtype: string | null | undefined,
  whatIf: WhatIfState
): { numel: number; bytes: number } {
  const { nums } = evalShapeParts(shape, symShape, whatIf);
  if (!nums.length) return { numel: 0, bytes: 0 };
  const numel = nums.reduce((acc, v) => acc * Math.max(0, v), 1);
  return { numel, bytes: Math.round(numel * dtypeBytesOf(dtype)) };
}

export function formatCount(n: number): string {
  if (!n || n <= 0) return '0';
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export function formatFlops(n: number): string {
  if (!n || n <= 0) return '0';
  if (n >= 1e15) return `${(n / 1e15).toFixed(2)} PFLOPs`;
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TFLOPs`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GFLOPs`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MFLOPs`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KFLOPs`;
  return `${Math.round(n)} FLOPs`;
}

export function formatBytes(n: number): string {
  if (!n || n <= 0) return '0 B';
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TB`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`;
  return `${Math.round(n)} B`;
}

export function getDominantDtype(node: GraphNode): string | null {
  if (!node.parameters.length) return null;
  const counts = new Map<string, number>();
  for (const p of node.parameters) {
    const dt = p.logical_dtype || p.checkpoint_dtype || p.meta_dtype;
    counts.set(dt, (counts.get(dt) || 0) + p.num_params);
  }
  let best: string | null = null;
  let bestN = -1;
  for (const [k, v] of counts) {
    if (v > bestN) {
      best = k;
      bestN = v;
    }
  }
  return best;
}

export function heatColor(ratio: number, dark: boolean): { fill: string; stroke: string } {
  const t = Math.max(0, Math.min(1, Math.sqrt(ratio)));
  if (dark) {
    const r = Math.round(28 + t * 145);
    const g = Math.round(35 + (1 - Math.abs(t - 0.45)) * 55 - t * 20);
    const b = Math.round(48 - t * 28);
    return {
      fill: `rgb(${r}, ${Math.max(20, g)}, ${Math.max(18, b)})`,
      stroke: t > 0.5 ? '#fb923c' : '#60a5fa',
    };
  }
  const r = Math.round(244 + t * 11);
  const g = Math.round(247 - t * 110);
  const b = Math.round(250 - t * 155);
  return {
    fill: `rgb(${r}, ${g}, ${b})`,
    stroke: t > 0.45 ? '#c2410c' : '#64748b',
  };
}

export function exportPerfTableCsv(ir: ModelIR, whatIf: WhatIfState): string {
  const header = [
    'id',
    'kind',
    'label',
    'module_class',
    'repeat_count',
    'total_params',
    'active_params',
    'weight_dtype',
    'owned_weight_bytes',
    'weight_read_bytes',
    'kv_bytes',
    'state_bytes',
    'activation_bytes',
    'flops',
    'flops_per_byte',
  ];
  const rows = [header.join(',')];
  for (const n of ir.nodes) {
    if (n.is_plumbing || n.kind === 'io' || n.kind === 'param') continue;
    const c = evalNodeCost(n, whatIf);
    const dt = getDominantDtype(n) || (n.outputs[0]?.dtype ?? '');
    const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    rows.push(
      [
        esc(n.id),
        esc(n.kind),
        esc(n.label),
        esc(n.module_class || n.op_name || ''),
        n.repeat_count,
        c.totalParams,
        c.activeParams,
        esc(dt),
        c.ownedWeightBytes,
        Math.round(c.weightReadBytes),
        Math.round(c.kvBytes),
        Math.round(c.stateBytes),
        Math.round(c.activationBytes),
        Math.round(c.flops),
        c.arithmeticIntensity.toFixed(2),
      ].join(',')
    );
  }
  return rows.join('\n');
}

/**
 * Evaluate a symbolic GEMM M expression (e.g. "B*S", "B*S*8", "B*S_dec", "16")
 * into a concrete integer under the current Prefill / Decode What-If state.
 */
export function evalGemmM(mExpr: string, whatIf: WhatIfState): number | null {
  const s = (mExpr || '').trim();
  if (!s) return null;
  const B = Math.max(1, whatIf.batchSize);
  const S = whatIf.execMode === 'decode' ? 1 : Math.max(1, whatIf.seqLen);
  const Sdec = whatIf.execMode === 'decode' ? 1 : Math.max(1, Math.round(S / 2));

  if (/^\d+$/.test(s)) return parseInt(s, 10);
  if (s === 'B') return B;
  if (s === 'S') return S;
  if (s === 'S_dec') return Sdec;
  if (s === 'B*S' || s === 'B·S') return B * S;
  if (s === 'B*S_dec' || s === 'B·S_dec') return B * Sdec;
  const bsMul = s.match(/^B[*·]S[*·](\d+)$/);
  if (bsMul) return B * S * parseInt(bsMul[1], 10);
  const bMul = s.match(/^B[*·](\d+)$/);
  if (bMul) return B * parseInt(bMul[1], 10);
  const sMul = s.match(/^S[*·](\d+)$/);
  if (sMul) return S * parseInt(sMul[1], 10);
  return null;
}

/**
 * Compute the cumulative repeat_count multiplier of all strict ancestors of `nodeId`.
 * A child inside `DecoderLayer ×36` has ancestorRepeatMultiplier = 36, meaning
 * `evalNodeCost(child)` is per-instance (1 layer) and `cost * 36` is its total model impact.
 */
export function getAncestorRepeatMultiplier(
  nodesById: Map<string, GraphNode>,
  nodeId: string
): number {
  let mult = 1;
  let cur = nodesById.get(nodeId);
  const seen = new Set<string>();
  while (cur?.parent_id && !seen.has(cur.parent_id)) {
    seen.add(cur.parent_id);
    const parent = nodesById.get(cur.parent_id);
    if (!parent) break;
    mult *= Math.max(1, parent.repeat_count);
    cur = parent;
  }
  return mult;
}

export interface FamilyCostEntry {
  family: SemanticFamily;
  label: string;
  flops: number;
  weightReadBytes: number;
  kvAndStateBytes: number;
  totalMemoryBytes: number;
  totalParams: number;
  activeParams: number;
}

const FAMILY_LABELS: Record<SemanticFamily, string> = {
  attention: 'Attention',
  ssm: 'SSM / Linear Attn',
  moe: 'MoE Experts',
  ffn: 'FFN / MLP',
  embedding: 'Embedding',
  output: 'LM Head / Output',
  linear: 'Linear',
  norm: 'Normalization',
  activation: 'Activation',
  residual: 'Residual',
  structure: 'Structure',
  param: 'Parameter',
  op: 'Primitive Op',
};

export function getFamilyLabel(family: SemanticFamily): string {
  return FAMILY_LABELS[family] || family;
}

/**
 * Partition total model step cost cleanly by semantic family without double-counting.
 * Recurses through `structure` and `repeat` wrapper containers while carrying `repeat_count`.
 */
export function evalModelFamilyBreakdown(ir: ModelIR, whatIf: WhatIfState): FamilyCostEntry[] {
  const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));
  const childrenByParent = new Map<string | null, GraphNode[]>();
  for (const n of ir.nodes) {
    const pid = n.parent_id ?? null;
    const list = childrenByParent.get(pid) || [];
    list.push(n);
    childrenByParent.set(pid, list);
  }

  const acc = new Map<SemanticFamily, FamilyCostEntry>();
  const addTo = (fam: SemanticFamily, cost: EvaluatedNodeCost, mult: number) => {
    const cur = acc.get(fam) || {
      family: fam,
      label: getFamilyLabel(fam),
      flops: 0,
      weightReadBytes: 0,
      kvAndStateBytes: 0,
      totalMemoryBytes: 0,
      totalParams: 0,
      activeParams: 0,
    };
    cur.flops += cost.flops * mult;
    cur.weightReadBytes += cost.weightReadBytes * mult;
    cur.kvAndStateBytes += (cost.kvBytes + cost.stateBytes) * mult;
    cur.totalMemoryBytes += cost.totalMemoryBytes * mult;
    cur.totalParams += cost.totalParams * mult;
    cur.activeParams += cost.activeParams * mult;
    acc.set(fam, cur);
  };

  const walk = (node: GraphNode, inheritedMult: number) => {
    if (node.kind === 'io' || node.kind === 'param' || node.is_plumbing) return;
    const kids = (childrenByParent.get(node.id) || []).filter(
      (c) => c.kind !== 'io' && c.kind !== 'param' && !c.is_plumbing
    );
    const shouldDescend =
      kids.length > 0 && (node.kind === 'repeat' || node.family === 'structure');
    if (shouldDescend) {
      const nextMult = inheritedMult * Math.max(1, node.repeat_count);
      for (const k of kids) walk(k, nextMult);
      return;
    }
    // `node.metrics` already includes `node.repeat_count`, so multiply only by `inheritedMult`.
    const cost = evalNodeCost(node, whatIf);
    if (cost.flops > 0 || cost.totalMemoryBytes > 0 || cost.totalParams > 0) {
      addTo(node.family, cost, inheritedMult);
    }
  };

  for (const root of childrenByParent.get(null) || []) {
    walk(root, 1);
  }

  // Fallback if a root container had no semantic children
  if (acc.size === 0) {
    for (const root of childrenByParent.get(null) || []) {
      if (root.kind === 'io' || root.kind === 'param') continue;
      const c = evalNodeCost(root, whatIf);
      if (c.flops > 0 || c.totalMemoryBytes > 0 || c.totalParams > 0) {
        addTo(root.family, c, 1);
      }
    }
  }

  void nodesById;
  return [...acc.values()].sort((a, b) => b.flops - a.flops || b.totalMemoryBytes - a.totalMemoryBytes);
}

export interface BottleneckEntry {
  node: GraphNode;
  multiplier: number; // effective model-wide count (inherited repeat_count * node.repeat_count)
  singleCost: EvaluatedNodeCost;
  aggregateFlops: number;
  aggregateMemoryBytes: number;
  aggregateParams: number;
  arithmeticIntensity: number;
}

/**
 * Find the highest-cost semantic blocks across the model (aggregating repeated layers
 * cleanly via ancestor repeat_count so a block inside `×36` reflects its real model impact).
 */
export function evalTopBottlenecks(
  ir: ModelIR,
  whatIf: WhatIfState,
  sortBy: 'flops' | 'bytes' | 'params',
  limit = 6
): BottleneckEntry[] {
  const childrenByParent = new Map<string | null, GraphNode[]>();
  for (const n of ir.nodes) {
    const pid = n.parent_id ?? null;
    const list = childrenByParent.get(pid) || [];
    list.push(n);
    childrenByParent.set(pid, list);
  }

  const candidates: BottleneckEntry[] = [];

  const walk = (node: GraphNode, inheritedMult: number) => {
    if (node.kind === 'io' || node.kind === 'param' || node.is_plumbing) return;
    const kids = (childrenByParent.get(node.id) || []).filter(
      (c) => c.kind !== 'io' && c.kind !== 'param' && !c.is_plumbing
    );
    const shouldDescend =
      kids.length > 0 && (node.kind === 'repeat' || node.family === 'structure');
    if (shouldDescend) {
      const nextMult = inheritedMult * Math.max(1, node.repeat_count);
      for (const k of kids) walk(k, nextMult);
      return;
    }
    const cost = evalNodeCost(node, whatIf);
    const aggFlops = cost.flops * inheritedMult;
    const aggBytes = cost.totalMemoryBytes * inheritedMult;
    const aggParams = cost.totalParams * inheritedMult;
    if (aggFlops <= 0 && aggBytes <= 0 && aggParams <= 0) return;

    candidates.push({
      node,
      multiplier: inheritedMult * Math.max(1, node.repeat_count),
      singleCost: cost,
      aggregateFlops: aggFlops,
      aggregateMemoryBytes: aggBytes,
      aggregateParams: aggParams,
      arithmeticIntensity: cost.arithmeticIntensity,
    });
  };

  for (const root of childrenByParent.get(null) || []) {
    walk(root, 1);
  }

  candidates.sort((a, b) => {
    if (sortBy === 'bytes') return b.aggregateMemoryBytes - a.aggregateMemoryBytes;
    if (sortBy === 'params') return b.aggregateParams - a.aggregateParams;
    return b.aggregateFlops - a.aggregateFlops;
  });

  return candidates.slice(0, limit);
}

export function formatPct(part: number, total: number): string {
  if (!total || total <= 0 || !part || part <= 0) return '0%';
  const pct = (part / total) * 100;
  if (pct >= 99.95) return '100%';
  if (pct >= 10) return `${pct.toFixed(0)}%`;
  if (pct >= 1) return `${pct.toFixed(1)}%`;
  if (pct >= 0.1) return `${pct.toFixed(1)}%`;
  return '<0.1%';
}

export function formatArithmeticIntensity(ai: number): string {
  if (!ai || ai <= 0) return '—';
  if (ai < 10) return `${ai.toFixed(2)} F/B`;
  if (ai < 100) return `${ai.toFixed(1)} F/B`;
  return `${Math.round(ai).toLocaleString()} F/B`;
}

/**
 * Pure HW-independent log-scale position (0..100%) across [0.5, 2000] FLOPs/Byte
 * plus a qualitative regime descriptor (never fabricates GPU TFLOPs).
 */
export function describeArithmeticIntensity(ai: number): {
  pct: number;
  regime: string;
  tone: 'bw' | 'mid' | 'compute';
} {
  if (!ai || ai <= 0) return { pct: 0, regime: 'No compute', tone: 'bw' };
  const lo = Math.log10(0.5);
  const hi = Math.log10(2000);
  const clamped = Math.max(0.5, Math.min(2000, ai));
  const pct = ((Math.log10(clamped) - lo) / (hi - lo)) * 100;
  if (ai < 16) return { pct, regime: 'Bandwidth-heavy', tone: 'bw' };
  if (ai < 128) return { pct, regime: 'Balanced / Transition', tone: 'mid' };
  return { pct, regime: 'Compute-heavy', tone: 'compute' };
}
