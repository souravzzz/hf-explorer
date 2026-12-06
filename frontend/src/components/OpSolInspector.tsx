import React, { useMemo, useState } from 'react';
import {
  Activity,
  Check,
  Code2,
  Copy,
  GitMerge,
  Layers,
  Sparkles,
} from 'lucide-react';
import type { ModelIR } from '../types/ir';
import type { EvalResult, HardwareSpec, OpCost } from '../types/perf';
import { boundColor, isSyntheticCollective } from '../lib/perfApi';
import { formatBytes, formatFlops } from '../lib/metricsEval';
import { copyToClipboard } from '../lib/clipboard';

interface OpSolInspectorProps {
  ir: ModelIR;
  evalResult: EvalResult | null;
  hardwareSpec: HardwareSpec | null;
  selectedOp: OpCost | null;
  stageLabel: string | null;
  repeatCount: number;
  onRevealOpInXRay: (op: OpCost) => void;
  onRevealOriginNode: (nodeId: string) => void;
  onOpenCodeForOp: (op: OpCost) => void;
}

function peakTflopsForDtype(hw: HardwareSpec | null, computeDtype: string): number | null {
  if (!hw?.peak_tflops) return null;
  const dt = computeDtype.toLowerCase();
  if (dt.includes('fp4') || dt.includes('mxfp4') || dt.includes('nvfp4') || dt.includes('int4')) {
    return hw.peak_tflops.fp4 ?? hw.peak_tflops.fp8 ?? hw.peak_tflops.bf16 ?? null;
  }
  if (dt.includes('fp8') || dt.includes('int8')) {
    return hw.peak_tflops.fp8 ?? hw.peak_tflops.bf16 ?? null;
  }
  if (dt.includes('fp32') || dt.includes('float32')) {
    return hw.peak_tflops.fp32 ?? hw.peak_tflops.bf16 ?? null;
  }
  return hw.peak_tflops.bf16 ?? hw.peak_tflops.fp16 ?? null;
}

export const OpSolInspector: React.FC<OpSolInspectorProps> = ({
  ir,
  evalResult,
  hardwareSpec,
  selectedOp,
  stageLabel,
  repeatCount,
  onRevealOpInXRay,
  onRevealOriginNode,
  onOpenCodeForOp,
}) => {
  const [copiedFormula, setCopiedFormula] = useState(false);

  const nodesById = useMemo(() => new Map(ir.nodes.map((n) => [n.id, n])), [ir.nodes]);

  if (!evalResult || !selectedOp) {
    return (
      <div className="h-full overflow-y-auto p-4 flex flex-col items-center justify-center text-center gap-2 text-[var(--ink-muted)]">
        <Activity className="w-6 h-6 opacity-50" />
        <div className="text-[12.5px] font-medium text-[var(--ink-primary)]">
          No Operator Selected
        </div>
        <p className="text-[11.5px] max-w-[260px] leading-relaxed">
          Click any dot on the Hardware Roofline, a non-FLOP collective pill, or a row in the Operator Bottlenecks table to inspect its exact per-rank geometry, sharding, SoL formula, and fusion lineage.
        </p>
      </div>
    );
  }

  const totalStepS = Math.max(evalResult.step?.t_step_s ?? 1e-12, 1e-12);
  const opTotalS = selectedOp.t_total_s * repeatCount;
  const pctStep = (opTotalS / totalStepS) * 100;
  const bc = boundColor(selectedOp.bound_by);
  const shard = evalResult.shard_plan[selectedOp.exec_op_id] ?? null;
  const fusionRecord =
    evalResult.fusions.find((f) => f.fused_op_id === selectedOp.exec_op_id) ?? null;

  const peakTf = peakTflopsForDtype(hardwareSpec, selectedOp.compute_dtype);
  const attainedPct =
    peakTf && peakTf > 0 && selectedOp.attained_tflops > 0
      ? Math.min(100, (selectedOp.attained_tflops / peakTf) * 100)
      : null;

  const totalHbmPerCall =
    selectedOp.weight_bytes +
    selectedOp.kv_bytes +
    selectedOp.state_bytes +
    selectedOp.act_io_bytes;

  const boundRows = [
    { key: 'compute', label: 'Compute', s: selectedOp.t_compute_s },
    { key: 'memory', label: 'HBM Memory', s: selectedOp.t_memory_s },
    { key: 'comm', label: 'Collective', s: selectedOp.t_comm_s },
    { key: 'launch', label: 'Launch Floor', s: selectedOp.t_launch_s },
  ];
  const maxBoundS = Math.max(selectedOp.t_total_s, 1e-12);

  const handleCopyFormula = async () => {
    if (!selectedOp.formula) return;
    const ok = await copyToClipboard(selectedOp.formula);
    if (ok) {
      setCopiedFormula(true);
      window.setTimeout(() => setCopiedFormula(false), 1600);
    }
  };

  const hasOrigins = selectedOp.origin_node_ids.length > 0;
  const isSynthComm = isSyntheticCollective(selectedOp);

  return (
    <div
      data-testid="op-sol-inspector"
      className="h-full overflow-y-auto divide-y divide-[var(--border-hairline)] text-[11.5px]"
    >
      {/* Op Identity & Drill Actions */}
      <div className="p-3.5 space-y-2.5 bg-[var(--bg-surface)]">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <h3 className="font-display font-semibold text-[14px] text-[var(--ink-primary)] truncate">
                {selectedOp.display_label}
              </h3>
              {repeatCount > 1 && (
                <span className="font-mono-code text-[10.5px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
                  ×{repeatCount} layers
                </span>
              )}
            </div>
            <div className="font-mono-code text-[10.5px] text-[var(--ink-muted)] mt-0.5 flex flex-wrap items-center gap-1.5">
              <span>{selectedOp.role}</span>
              <span>·</span>
              <span>{selectedOp.kind}</span>
              {stageLabel && (
                <>
                  <span>·</span>
                  <span>{stageLabel}</span>
                </>
              )}
            </div>
          </div>

          <span
            className="px-2 py-0.5 rounded text-[10px] font-mono-code font-semibold uppercase shrink-0"
            style={{ background: bc.bg, color: bc.text }}
          >
            {selectedOp.bound_by}
          </span>
        </div>

        {/* Headline Timing Strip */}
        <div className="grid grid-cols-3 gap-2 font-mono-code">
          <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] px-2 py-1.5">
            <div className="text-[9.5px] font-sans uppercase text-[var(--ink-muted)]">Step Share</div>
            <div className="text-[13px] font-semibold text-[var(--ink-primary)]">{pctStep.toFixed(1)}%</div>
            <div className="text-[10px] text-[var(--ink-secondary)]">{(opTotalS * 1e3).toFixed(3)} ms</div>
          </div>
          <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] px-2 py-1.5">
            <div className="text-[9.5px] font-sans uppercase text-[var(--ink-muted)]">Attained</div>
            <div className="text-[13px] font-semibold text-[var(--ink-primary)]">
              {selectedOp.attained_tflops > 0 ? `${selectedOp.attained_tflops.toFixed(1)} TF` : '—'}
            </div>
            <div className="text-[10px] text-[var(--ink-secondary)]">
              {attainedPct != null ? `${attainedPct.toFixed(1)}% of ${peakTf} TF` : selectedOp.compute_dtype}
            </div>
          </div>
          <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] px-2 py-1.5">
            <div className="text-[9.5px] font-sans uppercase text-[var(--ink-muted)]">Intensity</div>
            <div className="text-[13px] font-semibold text-[var(--ink-primary)]">
              {selectedOp.arithmetic_intensity > 0
                ? `${selectedOp.arithmetic_intensity.toFixed(1)}`
                : '—'}
            </div>
            <div className="text-[10px] text-[var(--ink-secondary)]">FLOPs / Byte</div>
          </div>
        </div>

        {/* Cross-tab Drill-Down Actions */}
        {isSynthComm ? (
          <div className="space-y-1.5">
            <div className="px-2.5 py-1.5 rounded bg-[var(--bg-subtle)] text-[10.5px] text-[var(--ink-muted)]">
              Synthetic distributed collective inserted by <code className="font-mono-code">ParallelismCompiler</code> (no single-GPU line in Hugging Face <code className="font-mono-code">modeling_*.py</code>).
            </div>
            {hasOrigins && (
              <button
                type="button"
                data-testid="op-reveal-xray-btn"
                onClick={() => onRevealOpInXRay(selectedOp)}
                className="w-full h-7 px-2.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-primary)] inline-flex items-center justify-center gap-1.5"
                title="Highlight the ModelIR boundary where this collective is inserted (G)"
              >
                <Layers className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
                <span>View Insertion Anchor in X-Ray (G)</span>
              </button>
            )}
          </div>
        ) : hasOrigins ? (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="op-reveal-xray-btn"
              onClick={() => onRevealOpInXRay(selectedOp)}
              className="flex-1 h-7 px-2.5 rounded-md bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium inline-flex items-center justify-center gap-1.5 hover:opacity-90"
              title="Jump to Architecture X-Ray with Latency overlay and fused peers highlighted (G)"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Reveal in X-Ray (G)</span>
            </button>
            <button
              type="button"
              data-testid="op-open-code-btn"
              onClick={() => onOpenCodeForOp(selectedOp)}
              className="flex-1 h-7 px-2.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-primary)] inline-flex items-center justify-center gap-1.5"
              title="Jump to synced Hugging Face Python source (C)"
            >
              <Code2 className="w-3.5 h-3.5 text-[var(--accent-amber)]" />
              <span>HF Source (C)</span>
            </button>
          </div>
        ) : (
          <div className="px-2.5 py-1.5 rounded bg-[var(--bg-subtle)] text-[10.5px] text-[var(--ink-muted)]">
            Synthetic op with no direct ModelIR node mapping.
          </div>
        )}
      </div>

      {/* Per-Rank Geometry & Sharding Assignment */}
      <div className="p-3.5 space-y-2 bg-[var(--bg-surface)]">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
          Per-Rank Geometry &amp; Sharding ({evalResult.strategy_label} · {evalResult.total_gpus} GPU)
        </div>
        <div className="space-y-1.5 font-mono-code text-[11px]">
          <div className="flex items-start justify-between gap-2">
            <span className="font-sans text-[var(--ink-muted)]">Per-Rank Shape</span>
            <span className="text-right text-[var(--ink-primary)] font-medium break-all">
              {selectedOp.per_rank_shape || '—'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="font-sans text-[var(--ink-muted)]">Compute Dtype</span>
            <span className="px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)]">
              {selectedOp.compute_dtype}
            </span>
          </div>
          <div className="flex items-start justify-between gap-2">
            <span className="font-sans text-[var(--ink-muted)]">Sharding Rule</span>
            <span className="text-right text-[var(--ink-primary)]">
              {shard ? (
                <>
                  <strong>{shard.rule}</strong>
                  {shard.divisor > 1 && ` (/${shard.divisor})`}
                  {shard.axis && ` on ${shard.axis}`}
                </>
              ) : (
                'replicated / unsharded'
              )}
            </span>
          </div>
          {shard?.note && (
            <div className="font-sans text-[10.5px] text-[var(--ink-muted)] bg-[var(--bg-chrome)] px-2 py-1 rounded">
              {shard.note}
            </div>
          )}
        </div>
      </div>

      {/* 4-Bound Speed-of-Light Decomposition */}
      <div className="p-3.5 space-y-2 bg-[var(--bg-surface)]">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            4-Bound Roofline (per call)
          </span>
          <span className="font-mono-code text-[10.5px] text-[var(--ink-secondary)]">
            max = {(selectedOp.t_total_s * 1e6).toFixed(1)} µs
          </span>
        </div>
        <div className="space-y-1.5">
          {boundRows.map((b) => {
            const pct = Math.min(100, (b.s / maxBoundS) * 100);
            const isWin = selectedOp.bound_by === b.key;
            const c = boundColor(b.key);
            return (
              <div key={b.key} className="space-y-0.5">
                <div className="flex items-center justify-between text-[10.5px] font-mono-code">
                  <span
                    className={`font-sans ${
                      isWin ? 'font-semibold text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'
                    }`}
                  >
                    {b.label} {isWin ? '(binding)' : ''}
                  </span>
                  <span className={isWin ? 'font-semibold text-[var(--ink-primary)]' : 'text-[var(--ink-muted)]'}>
                    {(b.s * 1e6).toFixed(1)} µs
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                  <div
                    style={{ width: `${pct}%`, background: c.hex, opacity: isWin ? 1 : 0.45 }}
                    className="h-full rounded-full"
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Traffic & Compute Breakdown (All Layers) */}
      <div className="p-3.5 space-y-2 bg-[var(--bg-surface)]">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
          Compute &amp; Memory Traffic {repeatCount > 1 ? `(×${repeatCount} total)` : '(per step)'}
        </div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono-code text-[10.5px]">
          <div className="flex justify-between">
            <span className="font-sans text-[var(--ink-muted)]">FLOPs</span>
            <span className="text-[var(--ink-primary)]">
              {selectedOp.flops > 0 ? formatFlops(selectedOp.flops * repeatCount) : '—'}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-[var(--ink-muted)]">HBM Total</span>
            <span className="text-[var(--ink-primary)]">
              {totalHbmPerCall > 0 ? formatBytes(totalHbmPerCall * repeatCount) : '—'}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-[var(--ink-muted)]">Weight Read</span>
            <span className="text-[var(--ink-secondary)]">
              {selectedOp.weight_bytes > 0 ? formatBytes(selectedOp.weight_bytes * repeatCount) : '—'}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-[var(--ink-muted)]">Act I/O</span>
            <span className="text-[var(--ink-secondary)]">
              {selectedOp.act_io_bytes > 0 ? formatBytes(selectedOp.act_io_bytes * repeatCount) : '—'}
            </span>
          </div>
          {selectedOp.kv_bytes > 0 && (
            <div className="flex justify-between">
              <span className="font-sans text-[var(--ink-muted)]">KV Cache Read</span>
              <span className="text-[var(--ink-secondary)]">
                {formatBytes(selectedOp.kv_bytes * repeatCount)}
              </span>
            </div>
          )}
          {selectedOp.state_bytes > 0 && (
            <div className="flex justify-between">
              <span className="font-sans text-[var(--ink-muted)]">SSM State</span>
              <span className="text-[var(--ink-secondary)]">
                {formatBytes(selectedOp.state_bytes * repeatCount)}
              </span>
            </div>
          )}
          {selectedOp.comm_bytes > 0 && (
            <div className="flex justify-between col-span-2">
              <span className="font-sans text-[var(--ink-muted)]">Collective Wire Bytes</span>
              <span className="text-[var(--accent-purple)] font-semibold">
                {formatBytes(selectedOp.comm_bytes * repeatCount)}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Full Untruncated Copyable SoL Formula */}
      <div className="p-3.5 space-y-1.5 bg-[var(--bg-surface)]">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            Analytical SoL Formula
          </span>
          <button
            type="button"
            onClick={handleCopyFormula}
            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-[10px] text-[var(--ink-secondary)]"
            title="Copy exact SoL formula"
          >
            {copiedFormula ? <Check className="w-3 h-3 text-[#0f766e]" /> : <Copy className="w-3 h-3" />}
            <span>{copiedFormula ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
        <pre className="p-2.5 rounded-md bg-[var(--bg-chrome)] border border-[var(--border-hairline)] font-mono-code text-[10.5px] text-[var(--ink-primary)] whitespace-pre-wrap break-words leading-relaxed select-text">
          {selectedOp.formula || 'No formula available'}
        </pre>
      </div>

      {/* Fusion Lineage & Constituent ModelIR Nodes */}
      {(fusionRecord || selectedOp.origin_node_ids.length > 0) && (
        <div className="p-3.5 space-y-2 bg-[var(--bg-surface)]">
          <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            {fusionRecord ? (
              <>
                <GitMerge className="w-3.5 h-3.5 text-[var(--accent-teal)]" />
                <span>Fusion Lineage ({fusionRecord.rule_name})</span>
              </>
            ) : (
              <>
                <Sparkles className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                <span>Traced ModelIR Origin</span>
              </>
            )}
          </div>

          {fusionRecord?.note && (
            <div className="text-[11px] text-[var(--ink-secondary)] bg-[var(--fam-linear-fill)]/60 border border-[var(--accent-teal)]/20 rounded px-2.5 py-1.5">
              {fusionRecord.note}
            </div>
          )}

          {selectedOp.origin_node_ids.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] text-[var(--ink-muted)]">
                {isSynthComm
                  ? `Insertion boundary anchor (${selectedOp.origin_node_ids.length}):`
                  : `Constituent ModelIR nodes (${selectedOp.origin_node_ids.length}):`}
              </div>
              <div className="space-y-1">
                {selectedOp.origin_node_ids.map((oid) => {
                  const node = nodesById.get(oid);
                  return (
                    <button
                      key={oid}
                      type="button"
                      onClick={() => onRevealOriginNode(oid)}
                      className="w-full text-left px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:border-[var(--accent-blue)] hover:bg-[var(--accent-blue-soft)]/50 transition-colors flex items-center justify-between gap-2"
                      title="Jump directly to this node in Architecture X-Ray"
                    >
                      <span className="truncate font-medium text-[11px] text-[var(--ink-primary)]">
                        {node?.label ?? oid}
                      </span>
                      <span className="font-mono-code text-[10px] text-[var(--ink-muted)] truncate max-w-[150px]">
                        {node?.module_path ?? node?.op_name ?? oid}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {fusionRecord && fusionRecord.absorbed_op_ids.length > 0 && (
            <div className="pt-1">
              <div className="text-[10px] text-[var(--ink-muted)] mb-1">
                Absorbed ExecutionIR ops ({fusionRecord.absorbed_op_ids.length}):
              </div>
              <div className="flex flex-wrap gap-1">
                {fusionRecord.absorbed_op_ids.map((aid) => (
                  <span
                    key={aid}
                    className="px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] font-mono-code text-[9.5px] text-[var(--ink-secondary)]"
                  >
                    {aid.split('.').slice(-1)[0]}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
