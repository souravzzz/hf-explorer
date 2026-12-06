import type { GraphNode, ModelIR, TensorSpec, WhatIfState } from '../types/ir';

export interface EvaluatedNodeCost {
  totalParams: number;
  activeParams: number;
  flops: number;
  linearFlops: number;
  attentionFlops: number;
  weightReadBytes: number;
  kvBytes: number;
  arithmeticIntensity: number; // FLOPs / byte
  bottleneck: 'compute' | 'memory' | 'neutral';
}

export function evalNodeCost(node: GraphNode, whatIf: WhatIfState): EvaluatedNodeCost {
  const m = node.metrics;
  const B = Math.max(1, whatIf.batchSize);
  const S = whatIf.execMode === 'decode' ? 1 : Math.max(1, whatIf.seqLen);
  const KV = whatIf.execMode === 'decode' ? Math.max(1, whatIf.kvLen) : 0;

  const linearFlops = B * S * m.flops_per_token;
  // Prefill causal attention computes ~0.5 * S * S pairs; decode attends 1 query over (KV + 1) keys
  const attentionFlops =
    whatIf.execMode === 'decode'
      ? B * 1 * (KV + 1) * m.flops_quadratic_coeff
      : B * S * S * 0.5 * m.flops_quadratic_coeff;
  const flops = linearFlops + attentionFlops;

  // Weight read bytes scale with active params & selected precision (or true checkpoint bytes if available at default bf16)
  const weightReadBytes = m.active_params * whatIf.dtypeBytes;
  // KV cache bytes read/written at this step
  const kvScale = whatIf.dtypeBytes / 2;
  const kvTokens = whatIf.execMode === 'decode' ? KV + 1 : S;
  const kvBytes = B * kvTokens * m.kv_bytes_per_token * kvScale;

  const totalTraffic = weightReadBytes + kvBytes;
  const arithmeticIntensity = totalTraffic > 0 ? flops / totalTraffic : 0;

  let bottleneck: 'compute' | 'memory' | 'neutral' = 'neutral';
  if (flops > 0 && totalTraffic > 0) {
    // Modern GPUs (H100/B200) ridge point is ~150-300 FLOPs/byte
    bottleneck = arithmeticIntensity >= 120 ? 'compute' : 'memory';
  }

  return {
    totalParams: m.total_params,
    activeParams: m.active_params,
    flops,
    linearFlops,
    attentionFlops,
    weightReadBytes,
    kvBytes,
    arithmeticIntensity,
    bottleneck,
  };
}

export function evalModelTotals(ir: ModelIR, whatIf: WhatIfState): EvaluatedNodeCost {
  let linearFlops = 0;
  let attentionFlops = 0;
  let kvBytes = 0;
  for (const n of ir.nodes) {
    if (n.parent_id !== null && n.parent_id !== undefined) continue;
    const c = evalNodeCost(n, whatIf);
    linearFlops += c.linearFlops;
    attentionFlops += c.attentionFlops;
    kvBytes += c.kvBytes;
  }
  const flops = linearFlops + attentionFlops;
  const weightReadBytes = ir.model.active_params * whatIf.dtypeBytes;
  const totalTraffic = weightReadBytes + kvBytes;
  const arithmeticIntensity = totalTraffic > 0 ? flops / totalTraffic : 0;
  return {
    totalParams: ir.model.total_params,
    activeParams: ir.model.active_params,
    flops,
    linearFlops,
    attentionFlops,
    weightReadBytes,
    kvBytes,
    arithmeticIntensity,
    bottleneck: flops > 0 ? (arithmeticIntensity >= 120 ? 'compute' : 'memory') : 'neutral',
  };
}

export function evalSymbolicShape(
  spec: TensorSpec,
  whatIf: WhatIfState,
  tracedBatch: number,
  tracedSeq: number
): string {
  const S = whatIf.execMode === 'decode' ? 1 : whatIf.seqLen;
  const B = whatIf.batchSize;
  const syms = spec.sym_shape?.length ? spec.sym_shape : spec.shape;
  if (!syms.length) return '';

  const names: string[] = [];
  const nums: number[] = [];

  for (let i = 0; i < syms.length; i++) {
    const s = syms[i];
    const orig = spec.shape[i];
    if (s === 'B') {
      names.push('B');
      nums.push(B);
    } else if (s === 'S') {
      names.push(whatIf.execMode === 'decode' ? '1' : 'S');
      nums.push(S);
    } else if (s === 'S_dec') {
      names.push('S_dec');
      nums.push(whatIf.execMode === 'decode' ? 1 : Math.max(1, Math.round(S / 2)));
    } else if (typeof s === 'string' && s.includes('(')) {
      const [axis, rest] = s.split('(');
      names.push(axis);
      nums.push(parseInt(rest, 10) || orig || 0);
    } else if (typeof s === 'number') {
      names.push(String(s));
      // Catch un-symbolized batch/seq fallback
      if (i === 0 && orig === tracedBatch && syms.length >= 2) {
        nums.push(B);
      } else if (orig === tracedSeq && i > 0 && i < syms.length - 1) {
        nums.push(S);
      } else {
        nums.push(s);
      }
    } else {
      names.push(String(s));
      nums.push(orig || 0);
    }
  }

  const hasSym = syms.some((x) => typeof x === 'string');
  if (hasSym) {
    return `(${names.join(', ')}) = (${nums.join(', ')})`;
  }
  return `(${nums.join(', ')})`;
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
    const dt = p.checkpoint_dtype || p.meta_dtype;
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
