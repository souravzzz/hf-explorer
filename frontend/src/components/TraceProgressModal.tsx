import React, { useEffect, useState } from 'react';
import { Check, Loader2, ShieldCheck } from 'lucide-react';
import type { TracePhase, TraceProgressEvent } from '../lib/traceStream';

export interface TraceProgressState {
  target: string;
  includeSafetensors: boolean;
  activePhase: TracePhase;
  seenPhases: TracePhase[];
  lastEvent: TraceProgressEvent | null;
  startedAt: number;
}

interface TraceProgressModalProps {
  state: TraceProgressState;
  onCancel: () => void;
}

const ORDERED_STEPS: { id: TracePhase; label: string }[] = [
  { id: 'resolve', label: 'Load model config & architecture' },
  { id: 'safetensors', label: 'Inspect checkpoint precision & shards' },
  { id: 'trace', label: 'Trace forward pass & tensor shapes' },
  { id: 'lift', label: 'Build diagram & compute metrics' },
  { id: 'validate', label: 'Verify parameter & shape accuracy' },
];

export const TraceProgressModal: React.FC<TraceProgressModalProps> = ({ state, onCancel }) => {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    const update = () => setElapsedSec((Date.now() - state.startedAt) / 1000);
    update();
    const id = window.setInterval(update, 100);
    return () => window.clearInterval(id);
  }, [state.startedAt]);

  const showSafetensors =
    state.includeSafetensors ||
    state.activePhase === 'safetensors' ||
    state.seenPhases.includes('safetensors');

  const steps = ORDERED_STEPS.filter((s) => s.id !== 'safetensors' || showSafetensors);
  const activeIdx = steps.findIndex((s) => s.id === state.activePhase);
  const isReadyOrCache = state.activePhase === 'ready' || state.activePhase === 'cache';

  const ev = state.lastEvent;
  const hasDeterminate =
    ev != null &&
    typeof ev.current === 'number' &&
    typeof ev.total === 'number' &&
    ev.total > 0;
  const pct = hasDeterminate
    ? Math.max(0, Math.min(100, Math.round(((ev!.current as number) / (ev!.total as number)) * 100)))
    : null;

  return (
    <div
      data-testid="loading-overlay"
      role="status"
      aria-live="polite"
      className="fixed inset-0 z-50 bg-black/25 backdrop-blur-[2px] flex items-center justify-center p-4"
    >
      <div className="bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-xl shadow-2xl max-w-md w-full overflow-hidden">
        {/* Header */}
        <div className="px-4 py-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <Loader2 className="w-4 h-4 text-[var(--accent-blue)] animate-spin shrink-0" />
            <div className="min-w-0">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] leading-none">
                Loading model architecture
              </div>
              <div className="font-display font-semibold text-[13.5px] text-[var(--ink-primary)] truncate mt-0.5">
                {state.target}
              </div>
            </div>
          </div>
          <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] tabular-nums shrink-0">
            {elapsedSec.toFixed(1)}s
          </span>
        </div>

        {/* Phase Checklist */}
        <div className="px-4 py-3.5 space-y-2.5" data-testid="trace-phase-list">
          {steps.map((step, idx) => {
            const isDone = isReadyOrCache || (activeIdx > -1 && idx < activeIdx);
            const isActive = !isReadyOrCache && step.id === state.activePhase;

            return (
              <div
                key={step.id}
                data-testid={`trace-step-${step.id}`}
                data-state={isDone ? 'done' : isActive ? 'active' : 'pending'}
                className="flex items-start gap-2.5"
              >
                {/* Step indicator */}
                <div className="mt-0.5 shrink-0 w-4 h-4 flex items-center justify-center">
                  {isDone ? (
                    <span className="w-4 h-4 rounded-full bg-[var(--fam-linear-fill)] text-[var(--accent-teal)] flex items-center justify-center">
                      <Check className="w-2.5 h-2.5 stroke-[2.75]" />
                    </span>
                  ) : isActive ? (
                    <Loader2 className="w-3.5 h-3.5 text-[var(--accent-blue)] animate-spin" />
                  ) : (
                    <span className="w-2 h-2 rounded-full border border-[var(--border-strong)] bg-[var(--bg-chrome)]" />
                  )}
                </div>

                {/* Step text + live progress */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-baseline justify-between gap-2">
                    <span
                      className={`text-xs leading-snug ${
                        isActive
                          ? 'font-semibold text-[var(--ink-primary)]'
                          : isDone
                          ? 'text-[var(--ink-secondary)]'
                          : 'text-[var(--ink-muted)]'
                      }`}
                    >
                      {step.label}
                    </span>
                    {isActive && hasDeterminate && (
                      <span className="font-mono-code text-[10.5px] text-[var(--accent-blue)] font-medium tabular-nums shrink-0">
                        {ev!.current} / {ev!.total}
                      </span>
                    )}
                  </div>

                  {isActive && ev && (
                    <div className="mt-1 space-y-1.5">
                      <div className="text-[11px] text-[var(--ink-secondary)] truncate">
                        {ev.message}
                        {ev.detail ? (
                          <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                            {' '}
                            · {ev.detail}
                          </span>
                        ) : null}
                      </div>

                      {pct !== null && (
                        <div className="flex items-center gap-2">
                          <div className="flex-1 h-1.5 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-150"
                              style={{
                                width: `${Math.max(4, pct)}%`,
                                background: 'var(--accent-blue)',
                              }}
                            />
                          </div>
                          <span className="font-mono-code text-[10px] text-[var(--ink-muted)] tabular-nums w-8 text-right">
                            {pct}%
                          </span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Footer */}
        <div className="px-4 py-2.5 border-t border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
            <ShieldCheck className="w-3.5 h-3.5 text-[var(--accent-teal)]" />
            No weights downloaded — metadata only
          </span>
          <button
            type="button"
            onClick={onCancel}
            data-testid="cancel-trace-btn"
            className="px-3 py-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] transition-colors"
          >
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
};
