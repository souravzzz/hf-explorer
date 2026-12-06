import React from 'react';
import { ArrowRight, Code2, Database, Layers, Share2, X } from 'lucide-react';
import type { GraphEdge, GraphNode, ModelIR, WhatIfState } from '../types/ir';
import {
  evalNodeCost,
  evalSymbolicShape,
  evalTensorBytes,
  formatBytes,
  formatCount,
  formatFlops,
} from '../lib/metricsEval';

interface InspectorDrawerProps {
  ir: ModelIR;
  node: GraphNode | null;
  edge: GraphEdge | null;
  whatIf: WhatIfState;
  codeOpen: boolean;
  onSelectNode: (nodeId: string) => void;
  onOpenCodeForNode: (nodeId: string) => void;
  onClose: () => void;
}

export const InspectorDrawer: React.FC<InspectorDrawerProps> = ({
  ir,
  node,
  edge,
  whatIf,
  codeOpen,
  onSelectNode,
  onOpenCodeForNode,
  onClose,
}) => {
  if (!node && !edge) return null;

  // --- Activation / Edge Inspection Mode ---
  if (edge && !node) {
    const srcNode = ir.nodes.find((n) => n.id === edge.source);
    const dstNode = ir.nodes.find((n) => n.id === edge.target);
    const shapeStr = evalSymbolicShape({ shape: edge.shape, sym_shape: edge.sym_shape }, whatIf);
    const { numel, bytes } = evalTensorBytes(edge.shape, edge.sym_shape, edge.dtype, whatIf);

    return (
      <div
        data-testid="inspector-drawer"
        className="border-t border-[var(--border-strong)] bg-[var(--bg-chrome)] max-h-[38%] overflow-y-auto shrink-0"
      >
        <div className="px-3.5 py-2 border-b border-[var(--border-hairline)] bg-white flex items-center justify-between sticky top-0 z-10">
          <div className="flex items-center gap-2 min-w-0">
            <Share2 className="w-3.5 h-3.5 text-[#2563eb] shrink-0" />
            <span className="font-display font-semibold text-sm text-[var(--ink-primary)] truncate">
              Activation Tensor{edge.arg_name ? `: ${edge.arg_name}` : ''}
            </span>
            <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
              {edge.kind}
            </span>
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

        <div className="p-3.5 space-y-2.5 text-xs">
          <div className="flex items-center flex-wrap gap-2 bg-white p-2 rounded-md border border-[var(--border-hairline)] font-mono-code text-[11px]">
            <button
              type="button"
              onClick={() => srcNode && onSelectNode(srcNode.id)}
              className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] hover:bg-[#dbeafe] text-[var(--ink-primary)] font-medium"
            >
              {srcNode?.label || edge.source}
              {edge.source_port ? ` [${edge.source_port}]` : ''}
            </button>
            <ArrowRight className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
            <button
              type="button"
              onClick={() => dstNode && onSelectNode(dstNode.id)}
              className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] hover:bg-[#dbeafe] text-[var(--ink-primary)] font-medium"
            >
              {dstNode?.label || edge.target}
              {edge.target_port ? ` [${edge.target_port}]` : ''}
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)] sm:col-span-2">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Shape ({whatIf.execMode})
              </div>
              <div className="font-mono-code font-semibold text-[12px] mt-0.5 truncate" title={shapeStr}>
                {shapeStr || '—'}
              </div>
            </div>
            <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Dtype</div>
              <div className="font-mono-code font-semibold text-[12px] mt-0.5">
                {edge.dtype || '—'}
              </div>
            </div>
            <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Activation Size
              </div>
              <div className="font-mono-code font-semibold text-[12px] mt-0.5">
                {bytes > 0 ? `${formatBytes(bytes)} (${formatCount(numel)} el)` : '—'}
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!node) return null;
  const cost = evalNodeCost(node, whatIf);
  const kvOrStateBytes = cost.kvBytes + cost.stateBytes;

  return (
    <div
      data-testid="inspector-drawer"
      className="border-t border-[var(--border-strong)] bg-[var(--bg-chrome)] max-h-[44%] overflow-y-auto shrink-0"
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
          {node.op_name && !node.module_class && (
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
              {node.op_name}
            </span>
          )}
          {node.module_path && (
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)] truncate hidden sm:inline">
              {node.module_path}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {!codeOpen && node.source_refs.length > 0 && (
            <button
              type="button"
              onClick={() => onOpenCodeForNode(node.id)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[#e5e7eb] text-[11px] font-medium text-[var(--ink-primary)]"
              title="Open HF source code at this node (C)"
            >
              <Code2 className="w-3 h-3" />
              <span>View Code</span>
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
            aria-label="Close inspector"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="p-3.5 space-y-3 text-xs">
        {/* Strictly HW-Independent Structural Metrics Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              Parameters
            </div>
            <div className="font-mono-code font-semibold text-[12.5px] mt-0.5">
              {formatCount(cost.totalParams)}
              {cost.activeParams < cost.totalParams * 0.95 && cost.activeParams > 0 && (
                <span className="text-[10.5px] font-normal text-[#b45309] ml-1">
                  ({formatCount(cost.activeParams)} act)
                </span>
              )}
            </div>
          </div>

          <div
            className="p-2 rounded-md bg-white border border-[var(--border-hairline)]"
            title={`Linear: ${formatFlops(cost.linearFlops)} · Attention: ${formatFlops(cost.attentionFlops)}`}
          >
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              {whatIf.execMode === 'decode' ? 'Decode FLOPs' : 'Prefill FLOPs'}
            </div>
            <div className="font-mono-code font-semibold text-[12.5px] mt-0.5">
              {cost.flops > 0 ? formatFlops(cost.flops) : '—'}
            </div>
          </div>

          <div
            className="p-2 rounded-md bg-white border border-[var(--border-hairline)]"
            title={`Owned storage: ${formatBytes(cost.ownedWeightBytes)} · Weight read this step: ${formatBytes(cost.weightReadBytes)}`}
          >
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              Weight Read
            </div>
            <div className="font-mono-code font-semibold text-[12.5px] mt-0.5">
              {cost.weightReadBytes > 0 ? formatBytes(cost.weightReadBytes) : '—'}
            </div>
          </div>

          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              {cost.stateBytes > 0 && cost.kvBytes === 0 ? 'SSM State' : 'KV / State'}
            </div>
            <div className="font-mono-code font-semibold text-[12.5px] mt-0.5">
              {kvOrStateBytes > 0 ? formatBytes(kvOrStateBytes) : '—'}
              {node.metrics.kv_window_size && cost.kvBytes > 0 && (
                <span className="text-[10px] font-normal text-[var(--ink-muted)] ml-1">
                  (win {node.metrics.kv_window_size})
                </span>
              )}
            </div>
          </div>

          <div
            className="p-2 rounded-md bg-white border border-[var(--border-hairline)]"
            title={`HW-independent FLOPs / (Weight Read + KV/State Bytes). Activation output: ${formatBytes(cost.activationBytes)}`}
          >
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              FLOPs / Byte
            </div>
            <div className="font-mono-code font-semibold text-[12.5px] mt-0.5">
              {cost.arithmeticIntensity > 0
                ? cost.arithmeticIntensity < 10
                  ? `${cost.arithmeticIntensity.toFixed(2)} F/B`
                  : `${Math.round(cost.arithmeticIntensity)} F/B`
                : '—'}
            </div>
          </div>
        </div>

        {/* Exact GEMM / MatMul Geometry */}
        {node.metrics.gemm_shapes.length > 0 && (
          <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
              GEMM / MatMul Geometry
            </div>
            <div className="space-y-0.5 font-mono-code text-[11px] text-[var(--ink-primary)]">
              {node.metrics.gemm_shapes.map((g, idx) => (
                <div key={idx} className="flex items-center justify-between gap-2">
                  <span className="truncate">
                    {g.name ? (
                      <>
                        <span className="font-semibold text-[var(--ink-primary)]">{g.name}</span>{' '}
                        <span className="text-[var(--ink-muted)]">({g.op}):</span>{' '}
                      </>
                    ) : (
                      <span className="text-[var(--ink-muted)]">{g.op}: </span>
                    )}
                    {g.groups > 1 ? `G=${g.groups}${g.active_groups < g.groups ? ` (top-${g.active_groups})` : ''} · ` : ''}
                    M={g.m_expr} × K={g.k} × N={g.n}
                  </span>
                  {g.dtype && (
                    <span className="text-[10px] px-1.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                      {g.dtype}
                    </span>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Live Tensor Inputs & Outputs (with authentic arg/port names) */}
        {(node.inputs.length > 0 || node.outputs.length > 0) && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {node.inputs.length > 0 && (
              <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                  Inputs ({whatIf.execMode})
                </div>
                <div className="space-y-0.5 font-mono-code text-[11px]">
                  {node.inputs.slice(0, 6).map((t, idx) => {
                    const port = node.input_ports.find((p) => p.tensor_id === t.tensor_id);
                    const lbl = port?.name || t.name;
                    return (
                      <div key={`${t.tensor_id}_${idx}`} className="truncate">
                        {lbl && <span className="text-[#2563eb] mr-1">{lbl}:</span>}
                        <span className="text-[var(--ink-primary)]">
                          {evalSymbolicShape(t, whatIf)}
                        </span>{' '}
                        <span className="text-[var(--ink-muted)]">{t.dtype}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
            {node.outputs.length > 0 && (
              <div className="p-2 rounded-md bg-white border border-[var(--border-hairline)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                  Outputs ({whatIf.execMode})
                </div>
                <div className="space-y-0.5 font-mono-code text-[11px]">
                  {node.outputs.slice(0, 6).map((t, idx) => {
                    const port = node.output_ports.find((p) => p.tensor_id === t.tensor_id);
                    const lbl = port?.name || t.name;
                    return (
                      <div key={`${t.tensor_id}_${idx}`} className="truncate">
                        {lbl && <span className="text-[#0f766e] mr-1">{lbl}:</span>}
                        <span className="text-[var(--ink-primary)]">
                          {evalSymbolicShape(t, whatIf)}
                        </span>{' '}
                        <span className="text-[var(--ink-muted)]">{t.dtype}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Direct Parameters & Packed Storage Table */}
        {node.parameters.length > 0 && (
          <div className="rounded-md bg-white border border-[var(--border-hairline)] overflow-hidden">
            <div className="px-2.5 py-1.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex items-center justify-between text-[10.5px] font-medium text-[var(--ink-secondary)]">
              <span className="inline-flex items-center gap-1.5">
                <Database className="w-3 h-3" />
                Parameters, Packing & Storage
              </span>
              <span className="font-mono-code">
                {ir.model.checkpoint.available
                  ? `${ir.model.checkpoint.num_shards} shard(s)`
                  : `source: ${ir.model.dtype_source}`}
              </span>
            </div>
            <table className="w-full text-left font-mono-code text-[10.5px]">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[10px] text-[var(--ink-muted)]">
                  <th className="px-2.5 py-1 font-medium">Tensor</th>
                  <th className="px-2 py-1 font-medium">Logical</th>
                  <th className="px-2 py-1 font-medium">Storage / Packing</th>
                  <th className="px-2 py-1 font-medium">Bytes (b/w)</th>
                  <th className="px-2 py-1 font-medium">Source / Tied</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {node.parameters.map((p) => {
                  const isPacked = p.pack_factor > 1 || p.aux_bytes > 0;
                  return (
                    <tr key={p.name}>
                      <td className="px-2.5 py-1 text-[var(--ink-primary)] truncate max-w-[160px]" title={p.name}>
                        {p.name.split('.').slice(-2).join('.')}
                      </td>
                      <td className="px-2 py-1 text-[var(--ink-secondary)]">
                        [{p.shape.join('×')}] <span className="text-[var(--ink-primary)] font-medium">{p.logical_dtype}</span>
                      </td>
                      <td className="px-2 py-1 text-[var(--ink-secondary)]">
                        {isPacked ? (
                          <span>
                            [{p.storage_shape.join('×')}] {p.storage_dtype}
                            {p.pack_factor > 1 ? ` (${p.pack_factor}×)` : ''}
                            {p.group_size ? ` g${p.group_size}` : ''}
                            {p.aux_bytes > 0 ? ` +${formatBytes(p.aux_bytes)} aux` : ''}
                          </span>
                        ) : (
                          <span>{p.storage_dtype} (unpacked)</span>
                        )}
                      </td>
                      <td className="px-2 py-1 text-[var(--ink-primary)]">
                        {formatBytes(p.total_bytes)}{' '}
                        <span className="text-[var(--ink-muted)]">
                          ({p.effective_bits_per_elem % 1 === 0 ? p.effective_bits_per_elem : p.effective_bits_per_elem.toFixed(2)}b)
                        </span>
                      </td>
                      <td className="px-2 py-1 text-[var(--ink-muted)] truncate max-w-[140px]" title={p.shard || p.tied_to || p.dtype_source}>
                        {p.tied_to ? `tied → ${p.tied_to}` : p.shard || p.dtype_source}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
