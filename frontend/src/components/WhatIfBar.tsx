import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  Code2,
  Layers,
  PanelRight,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  ExecMode,
  ModelIR,
  OverlayMode,
  WhatIfState,
} from '../types/ir';
import type { InspectorTab } from './RightInspector';
import {
  evalModelTotals,
  formatArithmeticIntensity,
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
  inspectorOpen: boolean;
  inspectorTab: InspectorTab;
  onOpenInspectorTab: (tab: InspectorTab) => void;
  onToggleInspectorOpen: () => void;
  onOpenPicker: () => void;
  onGoHome?: () => void;
}

const OVERLAY_OPTIONS: { id: OverlayMode; label: string }[] = [
  { id: 'family', label: 'Family' },
  { id: 'params', label: 'Params' },
  { id: 'flops', label: 'FLOPs' },
  { id: 'kv', label: 'KV / State' },
  { id: 'dtype', label: 'Dtype' },
  { id: 'latency', label: 'Latency' },
  { id: 'bound', label: 'Bound-By' },
];

const BATCH_PRESETS = [1, 4, 8, 16, 32, 64, 128];
const SEQ_PRESETS: { label: string; value: number }[] = [
  { label: '512', value: 512 },
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '8K', value: 8192 },
  { label: '32K', value: 32768 },
  { label: '64K', value: 65536 },
  { label: '128K', value: 131072 },
];

/**
 * Buffered numeric field with optional power-of-2 sweep preset popover.
 * Avoids cursor/backspace fighting while typing custom values.
 */
const BufferedNumberControl: React.FC<{
  label: string;
  title?: string;
  value: number;
  min: number;
  max: number;
  widthClass?: string;
  presets: { label: string; value: number }[];
  onCommit: (val: number) => void;
}> = ({ label, title, value, min, max, widthClass = 'w-12', presets, onCommit }) => {
  const [draft, setDraft] = useState(String(value));
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuPos, setMenuPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const triggerRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setDraft(String(value));
  }, [value]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        menuRef.current?.contains(target) ||
        triggerRef.current?.contains(target)
      ) {
        return;
      }
      setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const commitDraft = (raw: string) => {
    const parsed = parseInt(raw.trim(), 10);
    if (Number.isFinite(parsed)) {
      const clamped = Math.max(min, Math.min(max, parsed));
      onCommit(clamped);
      setDraft(String(clamped));
    } else {
      setDraft(String(value));
    }
  };

  const toggleMenu = () => {
    if (!menuOpen && triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect();
      setMenuPos({ top: rect.bottom + 6, left: rect.left });
    }
    setMenuOpen((v) => !v);
  };

  return (
    <div ref={triggerRef} className="inline-flex items-center gap-0.5" title={title}>
      <label className="inline-flex items-center gap-1 text-[var(--ink-muted)]">
        <span>{label}</span>
        <input
          type="text"
          inputMode="numeric"
          value={draft}
          onChange={(e) => {
            const next = e.target.value.replace(/[^\d]/g, '');
            setDraft(next);
            const parsed = parseInt(next, 10);
            if (Number.isFinite(parsed) && parsed >= min && parsed <= max) {
              onCommit(parsed);
            }
          }}
          onBlur={() => commitDraft(draft)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              commitDraft(draft);
              (e.target as HTMLInputElement).blur();
            } else if (e.key === 'Escape') {
              setDraft(String(value));
              (e.target as HTMLInputElement).blur();
            }
          }}
          className={`${widthClass} text-right text-[var(--ink-primary)] bg-transparent focus:outline-none border-b border-transparent focus:border-[var(--accent-blue)]`}
        />
      </label>
      <button
        type="button"
        onClick={toggleMenu}
        className="p-0.5 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] transition-colors"
        aria-label={`Quick ${label} presets`}
        title={`Quick ${label} sweep presets`}
      >
        <ChevronDown className="w-3 h-3" />
      </button>

      {menuOpen && (
        <div
          ref={menuRef}
          style={{ top: menuPos.top, left: menuPos.left }}
          className="fixed z-50 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-lg p-1.5 min-w-[168px]"
        >
          <div className="px-1.5 pb-1 text-[10px] font-medium text-[var(--ink-muted)]">
            Sweep {label} presets
          </div>
          <div className="grid grid-cols-4 gap-1">
            {presets.map((p) => {
              const active = p.value === value;
              return (
                <button
                  key={p.value}
                  type="button"
                  onClick={() => {
                    onCommit(p.value);
                    setMenuOpen(false);
                  }}
                  className={`px-1.5 py-1 rounded text-[11px] font-mono-code transition-colors ${
                    active
                      ? 'bg-[var(--accent)] text-[var(--accent-fg)] font-semibold'
                      : 'bg-[var(--bg-chrome)] text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

export const WhatIfBar: React.FC<WhatIfBarProps> = ({
  ir,
  loading,
  whatIf,
  onWhatIfChange,
  overlay,
  onOverlayChange,
  rawOps,
  onRawOpsChange,
  inspectorOpen,
  inspectorTab,
  onOpenInspectorTab,
  onToggleInspectorOpen,
  onOpenPicker,
  onGoHome,
}) => {
  const totals = ir && !inspectorOpen ? evalModelTotals(ir, whatIf) : null;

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
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={ir && onGoHome ? onGoHome : undefined}
          className={`flex items-center gap-1.5 pr-2 border-r border-[var(--border-hairline)] shrink-0 ${
            ir && onGoHome ? 'hover:opacity-80 cursor-pointer' : 'cursor-default'
          }`}
          title={ir ? 'Back to Architecture Catalog (Launchpad)' : 'hf-explorer'}
        >
          <div className="w-6 h-6 rounded-md bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center font-display text-xs font-bold tracking-tight">
            X
          </div>
          <span className="font-display font-semibold text-sm tracking-tight text-[var(--ink-primary)] hidden sm:inline">
            hf-explorer
          </span>
        </button>

        {ir ? (
          <button
            type="button"
            onClick={onOpenPicker}
            data-testid="model-picker-btn"
            className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-[var(--bg-surface)] border border-[var(--border-strong)] hover:border-[var(--ink-primary)] text-left transition-colors min-w-0 max-w-[300px]"
            title="Switch or import Hugging Face model (⌘K / Ctrl+K)"
          >
            <span className="truncate font-display font-semibold text-[13px] text-[var(--ink-primary)]">
              {loading ? 'Tracing model…' : ir.model.display_name}
            </span>
            {!loading && (
              <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                {formatCount(ir.model.total_params)}
                {ir.model.active_params < ir.model.total_params * 0.9
                  ? ` · ${formatCount(ir.model.active_params)} act`
                  : ''}
              </span>
            )}
            <kbd className="hidden lg:inline-block font-mono-code text-[10px] px-1 py-[1px] rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] text-[var(--ink-muted)] shrink-0">
              ⌘K
            </kbd>
            <ChevronDown className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
          </button>
        ) : (
          <span className="text-xs text-[var(--ink-muted)] truncate">
            Verified semantic X-Ray, GEMM geometry, and HW-independent FLOPs/Byte for Hugging Face models
          </span>
        )}
      </div>

      {/* Center: Execution Phase + Buffered B / S / KV Sweep Controls (only when a model is loaded) */}
      {ir && (
      <div className="flex items-center gap-2">
        <div
          className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
          role="group"
          aria-label="Execution phase"
        >
          <button
            type="button"
            data-testid="mode-prefill"
            onClick={() => setExecMode('prefill')}
            className={`px-2 py-0.5 rounded text-[11.5px] font-medium transition-colors ${
              whatIf.execMode === 'prefill'
                ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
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
                ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Decode
          </button>
        </div>

        <div className="flex items-center gap-2 text-[11.5px] font-mono-code bg-[var(--bg-surface)] border border-[var(--border-hairline)] rounded-md px-2 py-0.5">
          <BufferedNumberControl
            label="B"
            title="Batch size (click arrow for sweep presets)"
            value={whatIf.batchSize}
            min={1}
            max={512}
            widthClass="w-8"
            presets={BATCH_PRESETS.map((v) => ({ label: String(v), value: v }))}
            onCommit={(batchSize) => onWhatIfChange({ ...whatIf, batchSize })}
          />
          <span className="text-[var(--border-strong)]">|</span>
          {whatIf.execMode === 'prefill' ? (
            <BufferedNumberControl
              label="S"
              title="Prompt sequence length (click arrow for sweep presets)"
              value={whatIf.seqLen}
              min={1}
              max={131072}
              widthClass="w-12"
              presets={SEQ_PRESETS}
              onCommit={(seqLen) => onWhatIfChange({ ...whatIf, seqLen })}
            />
          ) : (
            <BufferedNumberControl
              label="KV"
              title="Cached context length (S=1 generated token; click arrow for presets)"
              value={whatIf.kvLen}
              min={1}
              max={131072}
              widthClass="w-12"
              presets={SEQ_PRESETS}
              onCommit={(kvLen) => onWhatIfChange({ ...whatIf, kvLen })}
            />
          )}
        </div>

        {/* Compact Model Telemetry Pill shown ONLY when Right Inspector is hidden */}
        {totals && (
          <button
            type="button"
            onClick={() => onOpenInspectorTab('details')}
            className="hidden lg:flex items-center gap-2 text-[11px] font-mono-code px-2.5 py-1 rounded-md bg-[var(--bg-surface)] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] text-[var(--ink-secondary)] transition-colors"
            data-testid="telemetry-pill"
            title="Click to open full Model Overview in Inspector (I)"
          >
            <span>{formatFlops(totals.flops)}</span>
            <span className="text-[var(--border-strong)]">·</span>
            <span>{formatBytes(totals.totalMemoryBytes)}</span>
            <span className="text-[var(--border-strong)]">·</span>
            <span className="px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] font-semibold">
              {formatArithmeticIntensity(totals.arithmeticIntensity)}
            </span>
          </button>
        )}
      </div>
      )}

      {/* Right: Overlay + Raw Ops + Inspector Pane Controls (only when a model is loaded) */}
      {ir && (
      <div className="flex items-center gap-1.5 shrink-0">
        <div className="flex items-center gap-1 bg-[var(--bg-surface)] border border-[var(--border-hairline)] rounded-md px-2 py-1">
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
              ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
              : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
          }`}
          title="Toggle low-level tensor plumbing ops (view, transpose, mask prep)"
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          <span className="hidden md:inline">{rawOps ? 'Raw Ops' : 'Clean'}</span>
        </button>

        {ir && (
          inspectorOpen ? (
            <button
              type="button"
              data-testid="inspector-toggle-btn"
              onClick={onToggleInspectorOpen}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11.5px] font-medium bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)] hover:opacity-90 transition-opacity"
              title={`Hide Inspector pane (]) · Active: ${inspectorTab === 'code' ? 'Code' : 'Details'}`}
            >
              <PanelRight className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Inspector</span>
            </button>
          ) : (
            <div
              className="inline-flex items-center rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] p-0.5"
              role="group"
              aria-label="Open Inspector pane"
            >
              <button
                type="button"
                data-testid="open-details-btn"
                onClick={() => onOpenInspectorTab('details')}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11.5px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] transition-colors"
                title="Open Inspector at Details (I)"
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Details</span>
              </button>
              <button
                type="button"
                data-testid="code-pane-toggle"
                onClick={() => onOpenInspectorTab('code')}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11.5px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] transition-colors"
                title="Open Inspector at Code (C)"
              >
                <Code2 className="w-3.5 h-3.5" />
                <span>Code</span>
              </button>
            </div>
          )
        )}
      </div>
      )}
    </header>
  );
};
