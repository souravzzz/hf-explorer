import type { GraphNode, ModelIR, TensorSpec, WhatIfState } from '../types/ir';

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
    } else if (s.startsWith('S+')) {
      const k = parseInt(s.slice(2), 10) || 0;
      names.push(s);
      nums.push(S + k);
    } else if (s.startsWith('pad(S,') && s.endsWith(')')) {
      const c = parseInt(s.slice(6, -1), 10) || 64;
      names.push(s);
      nums.push(Math.ceil(S / c) * c);
    } else if (s.startsWith('ceil(S/') && s.endsWith(')')) {
      const c = parseInt(s.slice(7, -1), 10) || 64;
      names.push(s);
      nums.push(Math.ceil(S / c));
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
