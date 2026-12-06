import React from 'react';
import {
  Activity,
  ChevronDown,
  Layers,
  ScatterChart,
} from 'lucide-react';
import type { ExecMode, ModelIR, WhatIfState } from '../types/ir';
import type { PerfDeploymentState, WorkspaceTab } from '../types/perf';
import { formatCount } from '../lib/metricsEval';

interface GlobalWorkbenchHeaderProps {
  ir: ModelIR | null;
  loading: boolean;
  activeTab: WorkspaceTab;
  onChangeTab: (tab: WorkspaceTab) => void;
  whatIf: WhatIfState;
  onWhatIfChange: (next: WhatIfState) => void;
  deployment: PerfDeploymentState;
  onChangeDeployment: (next: PerfDeploymentState) => void;
  onOpenPicker: () => void;
  onGoHome?: () => void;
}

export const GlobalWorkbenchHeader: React.FC<GlobalWorkbenchHeaderProps> = ({
  ir,
  loading,
  activeTab,
  onChangeTab,
  whatIf,
  onWhatIfChange,
  deployment,
  onChangeDeployment,
  onOpenPicker,
  onGoHome,
}) => {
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

  const tabs: { id: WorkspaceTab; keyNum: string; label: string; icon: React.ReactNode }[] = [
    { id: 'sweep', keyNum: '1', label: 'Sweep & Pareto', icon: <ScatterChart className="w-3.5 h-3.5" /> },
    { id: 'perf', keyNum: '2', label: 'Perf & Roofline', icon: <Activity className="w-3.5 h-3.5" /> },
    { id: 'xray', keyNum: '3', label: 'X-Ray', icon: <Layers className="w-3.5 h-3.5" /> },
  ];

  return (
    <header
      data-testid="global-workbench-header"
      className="h-11 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0 select-none overflow-x-auto"
    >
      {/* Left: Brand + Model Picker */}
      <div className="flex items-center gap-2 min-w-0 shrink-0">
        <button
          type="button"
          onClick={ir && onGoHome ? onGoHome : undefined}
          className={`flex items-center gap-1.5 pr-2 border-r border-[var(--border-hairline)] shrink-0 ${
            ir && onGoHome ? 'hover:opacity-80 cursor-pointer' : 'cursor-default'
          }`}
          title={ir ? 'Back to Model Catalog Launchpad' : 'hf-explorer'}
        >
          <div className="w-6 h-6 rounded-md bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center font-display text-xs font-bold tracking-tight">
            X
          </div>
          <span className="font-display font-semibold text-[13.5px] tracking-tight text-[var(--ink-primary)] hidden sm:inline">
            hf-explorer
          </span>
        </button>

        {ir ? (
          <button
            type="button"
            onClick={onOpenPicker}
            data-testid="model-picker-btn"
            className="flex items-center gap-1.5 px-2 py-1 rounded-md bg-[var(--bg-surface)] border border-[var(--border-strong)] hover:border-[var(--ink-primary)] text-left transition-colors min-w-0 max-w-[220px] xl:max-w-[280px]"
            title="Switch or import Hugging Face model (⌘K / Ctrl+K)"
          >
            <span className="truncate font-display font-semibold text-[12.5px] text-[var(--ink-primary)]">
              {loading ? 'Tracing…' : ir.model.display_name}
            </span>
            {!loading && (
              <span className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                {formatCount(ir.model.total_params)}
                {ir.model.active_params < ir.model.total_params * 0.9
                  ? `·${formatCount(ir.model.active_params)}`
                  : ''}
              </span>
            )}
            <kbd className="hidden xl:inline-block font-mono-code text-[9.5px] px-1 py-[1px] rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] text-[var(--ink-muted)] shrink-0">
              ⌘K
            </kbd>
            <ChevronDown className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
          </button>
        ) : (
          <span className="text-xs text-[var(--ink-muted)] truncate">
            LLM Performance Modeling &amp; Architecture X-Ray Workbench — Sweep &amp; Pareto · SoL Roofline · Verified ModelIR
          </span>
        )}
      </div>

      {/* Center: Macro → Meso → Micro Navigation Tabs */}
      {ir && (
        <div
          role="tablist"
          aria-label="Workbench stages"
          className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 shrink-0"
        >
          {tabs.map((t) => {
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`workspace-tab-${t.id}`}
                onClick={() => onChangeTab(t.id)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11.5px] font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
                title={`${t.label} (${t.keyNum})`}
              >
                <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">{t.keyNum}</span>
                {t.icon}
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Right: 100% Global Controls (Live on ALL 3 Tabs) */}
      {ir && (
        <div className="flex items-center gap-1.5 shrink-0">
          {/* Phase toggle */}
          <div
            className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
            role="group"
            aria-label="Execution phase"
          >
            <button
              type="button"
              data-testid="mode-prefill"
              onClick={() => setExecMode('prefill')}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                whatIf.execMode === 'prefill'
                  ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
              title="Prompt Prefill phase (TTFT)"
            >
              Prefill
            </button>
            <button
              type="button"
              data-testid="mode-decode"
              onClick={() => setExecMode('decode')}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                whatIf.execMode === 'decode'
                  ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
              title="Autoregressive Decode phase (TPOT)"
            >
              Decode
            </button>
          </div>

          {/* Runtime engine toggle */}
          <div
            className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
            role="group"
            aria-label="Runtime engine"
          >
            {(['vllm', 'eager'] as const).map((eng) => (
              <button
                key={eng}
                type="button"
                data-testid={`perf-engine-${eng}`}
                onClick={() => onChangeDeployment({ ...deployment, engine: eng })}
                className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                  deployment.engine === eng
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                }`}
                title="Toggle vLLM fused runtime vs Eager unfused baseline (F on Tabs 1–2)"
              >
                {eng === 'vllm' ? 'vLLM' : 'Eager'}
              </button>
            ))}
          </div>

          {/* KV Cache Dtype */}
          <select
            aria-label="KV Cache Dtype"
            data-testid="kv-dtype-select"
            value={deployment.kvDtype ?? 'auto'}
            onChange={(e) =>
              onChangeDeployment({
                ...deployment,
                kvDtype: e.target.value === 'auto' ? null : e.target.value,
              })
            }
            className="h-7 px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] text-[11px] font-medium focus:outline-none focus:border-[var(--accent-blue)] cursor-pointer"
            title="KV cache storage dtype override"
          >
            <option value="auto">KV: Auto</option>
            <option value="fp8_e4m3">KV: FP8</option>
            <option value="bfloat16">KV: BF16</option>
          </select>
        </div>
      )}
    </header>
  );
};
