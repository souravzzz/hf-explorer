import React from 'react';
import { Database, Layers, X } from 'lucide-react';
import type { GraphNode, ModelIR, WhatIfState } from '../types/ir';
import {
  evalNodeCost,
  evalSymbolicShape,
  formatBytes,
  formatCount,
  formatFlops,
} from '../lib/metricsEval';

interface InspectorDrawerProps {
  ir: ModelIR;
  node: GraphNode | null;
  whatIf: WhatIfState;
  onClose: () => void;
}

export const InspectorDrawer: React.FC<InspectorDrawerProps> = ({
  ir,
  node,
  whatIf,
  onClose,
}) => {
  if (!node) return null;

  const cost = evalNodeCost(node, whatIf);

  return (
    <div
      data-testid="inspector-drawer"
      className="border-t border-[var(--border-strong)] bg-[var(--bg-chrome)] max-h-[42%] overflow-y-auto shrink-0"
    >
      <div className="px-3.5 py-2 border-b border-[var(--border-hairline)] bg-white flex items-center justify-between sticky top-0 z-10">
        <div className="flex items-center gap-2 min-w-0">
          <Layers className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
          <span className="font-display font-semibold text-sm text-[var(--ink-primary)] truncate">
            {node.label}
          </span>
          {node.module_class && (
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
              {node.module_class}
            </span>
          )}
          {node.module_path && (
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)] truncate hidden sm:inline">
              {node.module_path}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
          aria-label="Close inspector"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="p-3.5 space-y-3 text-xs">
        {/* Metrics Grid (Live Prefill / Decode) */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              Parameters
            </div>
            <div className="font-mono-code font-semibold text-[13px] mt-0.5">
              {formatCount(cost.totalParams)}
              {cost.activeParams < cost.totalParams * 0.9 && (
                <span className="text-[11px] font-normal text-[#b45309] ml-1">
                  ({formatCount(cost.activeParams)} act)
                </span>
              )}
            </div>
          </div>

          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              {whatIf.execMode === 'decode' ? 'Decode Step FLOPs' : 'Prefill FLOPs'}
            </div>
            <div className="font-mono-code font-semibold text-[13px] mt-0.5">
              {formatFlops(cost.flops)}
            </div>
          </div>

          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              {whatIf.execMode === 'decode' ? 'KV Read / Step' : 'KV Write'}
            </div>
            <div className="font-mono-code font-semibold text-[13px] mt-0.5">
              {cost.kvBytes > 0 ? formatBytes(cost.kvBytes) : '—'}
            </div>
          </div>

          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              Intensity
            </div>
            <div className="font-mono-code font-semibold text-[13px] mt-0.5">
              {cost.arithmeticIntensity > 0
                ? `${cost.arithmeticIntensity < 10 ? cost.arithmeticIntensity.toFixed(1) : Math.round(cost.arithmeticIntensity)} F/B`
                : '—'}
              {cost.bottleneck !== 'neutral' && (
                <span
                  className={`ml-1.5 text-[10px] px-1 py-0.2 rounded font-medium ${
                    cost.bottleneck === 'compute'
                      ? 'bg-[#eff6ff] text-[#1d4ed8]'
                      : 'bg-[#fff7ed] text-[#b45309]'
                  }`}
                >
                  {cost.bottleneck === 'compute' ? 'Compute' : 'Mem'}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Live Tensor Shapes */}
        {(node.inputs.length > 0 || node.outputs.length > 0) && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {node.inputs.length > 0 && (
              <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                  Inputs ({whatIf.execMode})
                </div>
                <div className="space-y-0.5 font-mono-code text-[11px]">
                  {node.inputs.slice(0, 4).map((t, idx) => (
                    <div key={`${t.tensor_id}_${idx}`} className="truncate">
                      <span className="text-[var(--ink-primary)]">
                        {evalSymbolicShape(t, whatIf, ir.model.batch_size, ir.model.seq_len)}
                      </span>{' '}
                      <span className="text-[var(--ink-muted)]">{t.dtype}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {node.outputs.length > 0 && (
              <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                  Outputs ({whatIf.execMode})
                </div>
                <div className="space-y-0.5 font-mono-code text-[11px]">
                  {node.outputs.slice(0, 4).map((t, idx) => (
                    <div key={`${t.tensor_id}_${idx}`} className="truncate">
                      <span className="text-[var(--ink-primary)]">
                        {evalSymbolicShape(t, whatIf, ir.model.batch_size, ir.model.seq_len)}
                      </span>{' '}
                      <span className="text-[var(--ink-muted)]">{t.dtype}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Safetensors Checkpoint / Direct Parameters Table */}
        {node.parameters.length > 0 && (
          <div className="rounded-md bg-white border border-[var(--border-hairline)] overflow-hidden">
            <div className="px-2.5 py-1.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex items-center justify-between text-[10.5px] font-medium text-[var(--ink-secondary)]">
              <span className="inline-flex items-center gap-1.5">
                <Database className="w-3 h-3" />
                Parameters & Safetensors Metadata
              </span>
              <span className="font-mono-code">
                {ir.model.checkpoint.available
                  ? `${ir.model.checkpoint.num_shards} shard(s)`
                  : 'meta config only'}
              </span>
            </div>
            <table className="w-full text-left font-mono-code text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[10px] text-[var(--ink-muted)]">
                  <th className="px-2.5 py-1 font-medium">Tensor</th>
                  <th className="px-2 py-1 font-medium">Shape</th>
                  <th className="px-2 py-1 font-medium">Dtype</th>
                  <th className="px-2 py-1 font-medium">Shard / Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {node.parameters.map((p) => (
                  <tr key={p.name}>
                    <td className="px-2.5 py-1 text-[var(--ink-primary)] truncate max-w-[200px]" title={p.name}>
                      {p.name.split('.').slice(-2).join('.')}
                    </td>
                    <td className="px-2 py-1 text-[var(--ink-secondary)]">
                      [{p.shape.join('×')}]
                    </td>
                    <td className="px-2 py-1">
                      <span
                        className={`px-1.5 py-0.2 rounded text-[10px] ${
                          p.checkpoint_dtype
                            ? 'bg-[#ecfeff] text-[#0e7490]'
                            : 'bg-[var(--bg-subtle)] text-[var(--ink-secondary)]'
                        }`}
                      >
                        {p.checkpoint_dtype || p.meta_dtype}
                      </span>
                    </td>
                    <td className="px-2 py-1 text-[var(--ink-muted)] truncate max-w-[160px]" title={p.shard || p.tied_to || ''}>
                      {p.tied_to ? `tied → ${p.tied_to}` : p.shard || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
