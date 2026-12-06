import React from 'react';
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  Cpu,
  Layers,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  ExecMode,
  LayoutDirection,
  ModelIR,
  OverlayMode,
  WhatIfState,
} from '../types/ir';
import {
  evalModelTotals,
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
  direction: LayoutDirection;
  onDirectionChange: (dir: LayoutDirection) => void;
  onOpenPicker: () => void;
}

const OVERLAY_OPTIONS: { id: OverlayMode; label: string }[] = [
  { id: 'family', label: 'Family' },
  { id: 'params', label: 'Params' },
  { id: 'flops', label: 'FLOPs' },
  { id: 'kv', label: 'KV Cache' },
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
  direction,
  onDirectionChange,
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

  return (
    <header className="h-12 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0 select-none">
      {/* Left: Brand + Model Picker Trigger */}
      <div className="flex items-center gap-2.5 min-w-0">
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
          className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-white border border-[var(--border-strong)] hover:border-[#111827] text-left transition-colors min-w-0 max-w-[290px]"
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

      {/* Center: Prefill/Decode + Live B / S / KV / Precision What-If Controls */}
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
            <label className="flex items-center gap-1 text-[var(--ink-muted)]" title="Cached prompt + generated context length (S=1 token generated)">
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
          <span className="text-[var(--border-strong)]">|</span>
          <select
            value={whatIf.dtypeBytes}
            onChange={(e) =>
              onWhatIfChange({ ...whatIf, dtypeBytes: parseFloat(e.target.value) })
            }
            className="text-[11px] bg-transparent text-[var(--ink-primary)] focus:outline-none cursor-pointer"
            title="Weight & KV-cache precision for memory/intensity estimate"
          >
            <option value={2}>BF16</option>
            <option value={1}>FP8</option>
            <option value={0.5}>INT4</option>
            <option value={4}>FP32</option>
          </select>
        </div>

        {/* Live Telemetry Pill */}
        {totals && (
          <div
            className="hidden xl:flex items-center gap-2 text-[11px] font-mono-code px-2.5 py-1 rounded-md bg-white border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
            data-testid="telemetry-pill"
          >
            <span title="Estimated step FLOPs">{formatFlops(totals.flops)}</span>
            <span className="text-[var(--border-strong)]">·</span>
            <span title="KV Cache size at this context">
              KV {formatBytes(totals.kvBytes)}
            </span>
            <span className="text-[var(--border-strong)]">·</span>
            <span
              className={`inline-flex items-center gap-1 px-1.5 py-0.2 rounded font-medium ${
                totals.bottleneck === 'compute'
                  ? 'bg-[#eff6ff] text-[#1d4ed8]'
                  : 'bg-[#fff7ed] text-[#b45309]'
              }`}
              title={`Arithmetic intensity: ${totals.arithmeticIntensity.toFixed(1)} FLOPs/byte`}
            >
              <Cpu className="w-3 h-3" />
              {totals.bottleneck === 'compute' ? 'Compute' : 'Mem-bound'} (
              {totals.arithmeticIntensity < 10
                ? totals.arithmeticIntensity.toFixed(1)
                : Math.round(totals.arithmeticIntensity)}{' '}
              F/B)
            </span>
          </div>
        )}
      </div>

      {/* Right: Overlay + Raw Ops + Paper Direction */}
      <div className="flex items-center gap-1.5 shrink-0">
        <div className="flex items-center gap-1 bg-white border border-[var(--border-hairline)] rounded-md px-2 py-1">
          <Sparkles className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
          <select
            data-testid="overlay-select"
            value={overlay}
            onChange={(e) => onOverlayChange(e.target.value as OverlayMode)}
            className="text-[11.5px] font-medium bg-transparent text-[var(--ink-primary)] focus:outline-none cursor-pointer"
            title="Diagram X-Ray color overlay"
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

        <button
          type="button"
          data-testid="direction-toggle"
          onClick={() => onDirectionChange(direction === 'DOWN' ? 'UP' : 'DOWN')}
          className="flex items-center gap-1 px-2 py-1 rounded-md bg-white border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[11.5px] font-medium text-[var(--ink-secondary)]"
          title={
            direction === 'DOWN'
              ? 'Switch to Paper direction (bottom-up)'
              : 'Switch to Execution direction (top-down)'
          }
        >
          {direction === 'DOWN' ? (
            <ArrowDown className="w-3.5 h-3.5" />
          ) : (
            <ArrowUp className="w-3.5 h-3.5" />
          )}
          <span className="hidden lg:inline">
            {direction === 'DOWN' ? 'Top-Down' : 'Bottom-Up'}
          </span>
        </button>
      </div>
    </header>
  );
};
