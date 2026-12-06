import React from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowUpRight,
  PanelRight,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type { OverlayMode, WhatIfState } from '../types/ir';
import type { EvalResult, OpCost, PerfDeploymentState } from '../types/perf';
import { boundColor, formatParallelShort } from '../lib/perfApi';
import {
  BATCH_PRESETS,
  BufferedNumberControl,
  SEQ_PRESETS,
} from './BufferedNumberControl';

interface XRayLocalToolbarProps {
  whatIf: WhatIfState;
  onWhatIfChange: (next: WhatIfState) => void;
  overlay: OverlayMode;
  onOverlayChange: (mode: OverlayMode) => void;
  rawOps: boolean;
  onRawOpsChange: (raw: boolean) => void;
  inspectorOpen: boolean;
  onToggleInspectorOpen: () => void;
  deployment: PerfDeploymentState;
  perfEval: EvalResult | null;
  drillFromOpLabel: string | null;
  matchedExecOp: OpCost | null;
  onBackToProfiler: () => void;
  onInspectMatchedOpInProfiler: (op: OpCost) => void;
}

const OVERLAY_OPTIONS: { id: OverlayMode; label: string }[] = [
  { id: 'family', label: 'Family' },
  { id: 'params', label: 'Params' },
  { id: 'flops', label: 'FLOPs' },
  { id: 'kv', label: 'KV / State' },
  { id: 'dtype', label: 'Dtype' },
  { id: 'latency', label: 'Latency (SoL)' },
  { id: 'bound', label: 'Bound-By (SoL)' },
];

export const XRayLocalToolbar: React.FC<XRayLocalToolbarProps> = ({
  whatIf,
  onWhatIfChange,
  overlay,
  onOverlayChange,
  rawOps,
  onRawOpsChange,
  inspectorOpen,
  onToggleInspectorOpen,
  deployment,
  perfEval,
  drillFromOpLabel,
  matchedExecOp,
  onBackToProfiler,
  onInspectMatchedOpInProfiler,
}) => {
  const step = perfEval?.step ?? null;
  const refusal = perfEval?.refusal ?? null;
  const strategyShort = formatParallelShort(deployment.parallel);
  const bc = boundColor(step?.dominant_bound ?? 'zero');

  return (
    <div
      data-testid="xray-local-toolbar"
      className="h-9 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]/85 flex items-center justify-between gap-2 shrink-0 select-none overflow-x-auto"
    >
      {/* Left: Drill-down Breadcrumb + B / S|KV Controls */}
      <div className="flex items-center gap-2 shrink-0">
        {matchedExecOp ? (
          <button
            type="button"
            data-testid="xray-profile-selected-op"
            onClick={() => onInspectMatchedOpInProfiler(matchedExecOp)}
            className="h-6 px-2 rounded border border-[var(--accent-blue)]/40 bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] text-[11px] font-medium inline-flex items-center gap-1 hover:opacity-90"
            title={`Jump to "${matchedExecOp.display_label}" in Perf & Roofline Profiler`}
          >
            <Activity className="w-3 h-3 shrink-0" />
            <span className="truncate max-w-[190px]">Profile {matchedExecOp.display_label}</span>
            <ArrowUpRight className="w-3 h-3 shrink-0" />
          </button>
        ) : drillFromOpLabel ? (
          <button
            type="button"
            data-testid="xray-back-to-profiler"
            onClick={onBackToProfiler}
            className="h-6 px-2 rounded border border-[var(--accent-blue)]/40 bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] text-[11px] font-medium inline-flex items-center gap-1 hover:opacity-90"
            title="Return to Perf & Roofline Profiler (2)"
          >
            <ArrowLeft className="w-3 h-3" />
            <span className="truncate max-w-[180px]">Profiler ({drillFromOpLabel})</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={onBackToProfiler}
            className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-[11px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] inline-flex items-center gap-1"
            title="Open Perf & Roofline Profiler (2)"
          >
            <ArrowLeft className="w-3 h-3" />
            <span>Profiler</span>
          </button>
        )}

        <div className="w-px h-4 bg-[var(--border-hairline)]" />

        <div className="flex items-center gap-2 font-mono-code bg-[var(--bg-surface)] border border-[var(--border-hairline)] rounded px-2 h-6">
          <BufferedNumberControl
            label="B"
            title="Batch size (synced across Perf & X-Ray)"
            value={whatIf.batchSize}
            min={1}
            max={1024}
            widthClass="w-8"
            presets={BATCH_PRESETS}
            onCommit={(batchSize) => onWhatIfChange({ ...whatIf, batchSize })}
          />
          <span className="text-[var(--border-strong)]">|</span>
          {whatIf.execMode === 'prefill' ? (
            <BufferedNumberControl
              label="S"
              title="Prompt sequence length (up to 1M)"
              value={whatIf.seqLen}
              min={1}
              max={1048576}
              widthClass="w-14"
              presets={SEQ_PRESETS}
              onCommit={(seqLen) => onWhatIfChange({ ...whatIf, seqLen })}
            />
          ) : (
            <BufferedNumberControl
              label="KV"
              title="Cached KV context length (S=1 generated token; up to 1M)"
              value={whatIf.kvLen}
              min={1}
              max={1048576}
              widthClass="w-14"
              presets={SEQ_PRESETS}
              onCommit={(kvLen) => onWhatIfChange({ ...whatIf, kvLen })}
            />
          )}
        </div>

        {/* Active HW / Strategy Chip (clickable to edit in Profiler) */}
        <button
          type="button"
          onClick={onBackToProfiler}
          className="hidden lg:inline-flex items-center gap-1.5 h-6 px-2 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-[10.5px] font-mono-code text-[var(--ink-secondary)] transition-colors"
          title="Active hardware & strategy powering Latency/Bound-By overlays — click to edit in Profiler"
        >
          <Activity className="w-3 h-3 text-[var(--ink-muted)]" />
          <strong className="text-[var(--ink-primary)]">{deployment.hardwareId.toUpperCase()}</strong>
          <span>· {strategyShort}</span>
          {refusal ? (
            <span className="text-[#991b1b] font-semibold">· {refusal.code.toUpperCase()}</span>
          ) : step ? (
            <>
              <span>
                ·{' '}
                {step.tpot_ms != null
                  ? `TPOT ${step.tpot_ms.toFixed(1)}ms`
                  : `TTFT ${(step.ttft_ms ?? step.t_step_s * 1e3).toFixed(1)}ms`}
              </span>
              <span
                className="px-1 py-[0.5px] rounded text-[9px] font-semibold uppercase"
                style={{ background: bc.bg, color: bc.text }}
              >
                {step.dominant_bound}
              </span>
            </>
          ) : null}
          <span className="font-sans text-[10px] text-[var(--accent-blue)] ml-0.5">Edit</span>
        </button>
      </div>

      {/* Right: Overlay + Clean/Raw Ops + Inspector Toggle */}
      <div className="flex items-center gap-1.5 shrink-0">
        <div className="flex items-center gap-1 bg-[var(--bg-surface)] border border-[var(--border-hairline)] rounded px-2 h-6">
          <Sparkles className="w-3 h-3 text-[var(--ink-muted)]" />
          <select
            data-testid="overlay-select"
            value={overlay}
            onChange={(e) => onOverlayChange(e.target.value as OverlayMode)}
            className="text-[11px] font-medium bg-transparent text-[var(--ink-primary)] focus:outline-none cursor-pointer"
            title="Diagram X-Ray heatmap or SoL overlay"
          >
            {OVERLAY_OPTIONS.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          data-testid="raw-ops-toggle"
          onClick={() => onRawOpsChange(!rawOps)}
          className={`h-6 px-2 rounded border text-[11px] font-medium inline-flex items-center gap-1 transition-colors ${
            rawOps
              ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
              : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
          }`}
          title="Toggle low-level tensor plumbing ops (view, transpose, mask prep)"
        >
          <SlidersHorizontal className="w-3 h-3" />
          <span>{rawOps ? 'Raw Ops' : 'Clean'}</span>
        </button>

        <button
          type="button"
          data-testid="inspector-toggle-btn"
          onClick={onToggleInspectorOpen}
          className={`h-6 px-2 rounded border text-[11px] font-medium inline-flex items-center gap-1 transition-colors ${
            inspectorOpen
              ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
              : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
          }`}
          title="Toggle Right Inspector (])"
        >
          <PanelRight className="w-3 h-3" />
          <span>Inspector</span>
        </button>
      </div>
    </div>
  );
};
