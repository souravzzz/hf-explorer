import React from 'react';
import {
  ChevronDown,
  Download,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  ExecMode,
  ModelIR,
  OverlayMode,
  WhatIfState,
} from '../types/ir';
import {
  evalModelTotals,
  exportPerfTableCsv,
  formatBytes,
  formatCount,
  formatFlops,
} from '../lib/metricsEval';

interface WhatIfBarProps {
  ir: ModelIR | null;
  loading: boolean;
  whatIf: WhatIfState;
  onWhatIfChange: (next: WhatIfState) => void;
  overlay: OverlayMode;
  onOverlayChange: (mode: OverlayMode) => void;
  rawOps: boolean;
  onRawOpsChange: (raw: boolean) => void;
  onOpenPicker: () => void;
}

const OVERLAY_OPTIONS: { id: OverlayMode; label: string }[] = [
  { id: 'family', label: 'Family' },
  { id: 'params', label: 'Params' },
  { id: 'flops', label: 'FLOPs' },
  { id: 'kv', label: 'KV / State' },
  { id: 'dtype', label: 'Dtype' },
];

export const WhatIfBar: React.FC<WhatIfBarProps> = ({
  ir,
  loading,
  whatIf,
  onWhatIfChange,
  overlay,
  onOverlayChange,
  rawOps,
  onRawOpsChange,
  onOpenPicker,
}) => {
  const totals = ir ? evalModelTotals(ir, whatIf) : null;

  const setExecMode = (mode: ExecMode) => {
    if (mode === 'decode') {
      onWhatIfChange({
        ...whatIf,
        execMode: 'decode',
        kvLen: whatIf.kvLen > 0 ? whatIf.kvLen : Math.max(512, whatIf.seqLen),
      });
    } else {
      onWhatIfChange({
        ...whatIf,
        execMode: 'prefill',
        seqLen: whatIf.seqLen > 1 ? whatIf.seqLen : 2048,
      });
    }
  };

  const handleExportCsv = () => {
    if (!ir) return;
    const csv = exportPerfTableCsv(ir, whatIf);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${ir.model.id.replace(/[^a-zA-Z0-9_-]/g, '_')}_${whatIf.execMode}_B${whatIf.batchSize}_S${whatIf.execMode === 'decode' ? whatIf.kvLen : whatIf.seqLen}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportJson = () => {
    if (!ir) return;
    const blob = new Blob([JSON.stringify(ir, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${ir.model.id.replace(/[^a-zA-Z0-9_-]/g, '_')}_ir.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <header className="h-12 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0 select-none">
      {/* Left: Brand + Model Picker Trigger */}
      <div className="flex items-center gap-2 min-w-0">
        <div className="flex items-center gap-1.5 pr-2 border-r border-[var(--border-hairline)]">
          <div className="w-6 h-6 rounded-md bg-[#111827] text-white flex items-center justify-center font-display text-xs font-bold tracking-tight">
            X
          </div>
          <span className="font-display font-semibold text-sm tracking-tight text-[var(--ink-primary)] hidden sm:inline">
            hf-explorer
          </span>
        </div>

        <button
          type="button"
          onClick={onOpenPicker}
          data-testid="model-picker-btn"
          className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-white border border-[var(--border-strong)] hover:border-[#111827] text-left transition-colors min-w-0 max-w-[280px]"
          title="Switch Hugging Face model (Hub repo, local path, or preset)"
        >
          <span className="truncate font-display font-semibold text-[13px] text-[var(--ink-primary)]">
            {loading ? 'Tracing model…' : ir ? ir.model.display_name : 'Select model'}
          </span>
          {ir && !loading && (
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
              {formatCount(ir.model.total_params)}
              {ir.model.active_params < ir.model.total_params * 0.9
                ? ` · ${formatCount(ir.model.active_params)} act`
                : ''}
            </span>
          )}
          <ChevronDown className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
        </button>
      </div>

      {/* Center: Prefill/Decode + B / S / KV + Authentic Precision & HW-Independent Telemetry */}
      <div className="flex items-center gap-2 overflow-x-auto">
        <div
          className="inline-flex rounded-md border border-[var(--border-hairline)] bg-white p-0.5"
          role="group"
          aria-label="Execution phase"
        >
          <button
            type="button"
            data-testid="mode-prefill"
            onClick={() => setExecMode('prefill')}
            className={`px-2 py-0.5 rounded text-[11.5px] font-medium transition-colors ${
              whatIf.execMode === 'prefill'
                ? 'bg-[#111827] text-white'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Prefill
          </button>
          <button
            type="button"
            data-testid="mode-decode"
            onClick={() => setExecMode('decode')}
            className={`px-2 py-0.5 rounded text-[11.5px] font-medium transition-colors ${
              whatIf.execMode === 'decode'
                ? 'bg-[#111827] text-white'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Decode
          </button>
        </div>

        <div className="flex items-center gap-1.5 text-[11.5px] font-mono-code bg-white border border-[var(--border-hairline)] rounded-md px-2 py-0.5">
          <label className="flex items-center gap-1 text-[var(--ink-muted)]">
            <span>B</span>
            <input
              type="number"
              min={1}
              max={256}
              value={whatIf.batchSize}
              onChange={(e) =>
                onWhatIfChange({
                  ...whatIf,
                  batchSize: Math.max(1, parseInt(e.target.value || '1', 10)),
                })
              }
              className="w-10 text-right text-[var(--ink-primary)] bg-transparent focus:outline-none border-b border-transparent focus:border-[#2563eb]"
            />
          </label>
          <span className="text-[var(--border-strong)]">|</span>
          {whatIf.execMode === 'prefill' ? (
            <label className="flex items-center gap-1 text-[var(--ink-muted)]">
              <span>S</span>
              <input
                type="number"
                min={1}
                max={131072}
                step={128}
                value={whatIf.seqLen}
                onChange={(e) =>
                  onWhatIfChange({
                    ...whatIf,
                    seqLen: Math.max(1, parseInt(e.target.value || '1', 10)),
                  })
                }
                className="w-14 text-right text-[var(--ink-primary)] bg-transparent focus:outline-none border-b border-transparent focus:border-[#2563eb]"
              />
            </label>
          ) : (
            <label
              className="flex items-center gap-1 text-[var(--ink-muted)]"
              title="Cached prompt + generated context length (S=1 token generated)"
            >
              <span>KV</span>
              <input
                type="number"
                min={1}
                max={131072}
                step={256}
                value={whatIf.kvLen}
                onChange={(e) =>
                  onWhatIfChange({
                    ...whatIf,
                    kvLen: Math.max(1, parseInt(e.target.value || '1', 10)),
                  })
                }
                className="w-14 text-right text-[var(--ink-primary)] bg-transparent focus:outline-none border-b border-transparent focus:border-[#2563eb]"
              />
            </label>
          )}
        </div>

        {/* Authentic Per-Model Precision Readout (no misleading single-precision override!) */}
        {ir && (
          <div
            className="hidden lg:flex items-center gap-1.5 text-[10.5px] font-mono-code px-2 py-1 rounded-md bg-white border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
            title={`Authentic model precision (source: ${ir.model.dtype_source}). Weights: ${ir.model.weight_dtype_summary} (${formatBytes(ir.model.total_weight_bytes)} total); Activations: ${ir.model.activation_dtype}`}
          >
            <span className="text-[var(--ink-muted)]">W:</span>
            <span className="text-[var(--ink-primary)] font-medium truncate max-w-[160px]">
              {ir.model.weight_dtype_summary}
            </span>
            <span className="text-[var(--border-strong)]">·</span>
            <span className="text-[var(--ink-muted)]">A:</span>
            <span>{ir.model.activation_dtype}</span>
          </div>
        )}

        {/* Strictly HW-Independent Structural Telemetry */}
        {totals && (
          <div
            className="hidden xl:flex items-center gap-2 text-[11px] font-mono-code px-2.5 py-1 rounded-md bg-white border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
            data-testid="telemetry-pill"
          >
            <span title={`Linear: ${formatFlops(totals.linearFlops)} · Attn: ${formatFlops(totals.attentionFlops)}`}>
              {formatFlops(totals.flops)}
            </span>
            <span className="text-[var(--border-strong)]">·</span>
            <span
              title={`Weight Read: ${formatBytes(totals.weightReadBytes)} · KV: ${formatBytes(totals.kvBytes)} · SSM State: ${formatBytes(totals.stateBytes)}`}
            >
              Read {formatBytes(totals.totalMemoryBytes)}
            </span>
            <span className="text-[var(--border-strong)]">·</span>
            <span
              className="px-1.5 py-0.2 rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] font-semibold"
              title="HW-independent Arithmetic Intensity: Step FLOPs / (Weight Read + KV + State Bytes)"
            >
              {totals.arithmeticIntensity < 10
                ? totals.arithmeticIntensity.toFixed(2)
                : Math.round(totals.arithmeticIntensity)}{' '}
              F/B
            </span>
          </div>
        )}
      </div>

      {/* Right: Overlay + Raw Ops + Export CSV/JSON */}
      <div className="flex items-center gap-1.5 shrink-0">
        <div className="flex items-center gap-1 bg-white border border-[var(--border-hairline)] rounded-md px-2 py-1">
          <Sparkles className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
          <select
            data-testid="overlay-select"
            value={overlay}
            onChange={(e) => onOverlayChange(e.target.value as OverlayMode)}
            className="text-[11.5px] font-medium bg-transparent text-[var(--ink-primary)] focus:outline-none cursor-pointer"
            title="Diagram X-Ray overlay"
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
          className={`flex items-center gap-1 px-2 py-1 rounded-md border text-[11.5px] font-medium transition-colors ${
            rawOps
              ? 'bg-[#111827] text-white border-[#111827]'
              : 'bg-white text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
          }`}
          title="Toggle low-level tensor plumbing ops (view, transpose, mask prep)"
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          <span className="hidden md:inline">{rawOps ? 'Raw Ops' : 'Clean'}</span>
        </button>

        {ir && (
          <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-white overflow-hidden text-[11px] font-mono-code">
            <button
              type="button"
              onClick={handleExportCsv}
              className="px-2 py-1 hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)] inline-flex items-center gap-1 border-r border-[var(--border-hairline)]"
              title="Export per-node HW-independent performance table as CSV"
            >
              <Download className="w-3 h-3" />
              <span>CSV</span>
            </button>
            <button
              type="button"
              onClick={handleExportJson}
              className="px-2 py-1 hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)]"
              title="Download full v2.0 Unified ModelIR JSON"
            >
              IR
            </button>
          </div>
        )}
      </div>
    </header>
  );
};
