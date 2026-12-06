import React from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  GitBranch,
  Layers,
  Loader2,
  ScatterChart,
} from 'lucide-react';
import type {
  EvalResult,
  HardwareSpec,
  ParallelConfig,
  PerfDeploymentState,
  WorkspaceTab,
} from '../types/perf';
import { boundColor, formatParallelShort } from '../lib/perfApi';

interface PerfContextStripProps {
  activeTab: WorkspaceTab;
  onChangeTab: (tab: WorkspaceTab) => void;
  hardwareList: HardwareSpec[];
  deployment: PerfDeploymentState;
  onChangeDeployment: (next: PerfDeploymentState) => void;
  isMoE: boolean;
  evalResult: EvalResult | null;
  evalLoading: boolean;
}

interface StrategyPreset {
  label: string;
  parallel: ParallelConfig;
  moeOnly?: boolean;
}

const STRATEGY_PRESETS: StrategyPreset[] = [
  {
    label: '1x',
    parallel: { tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 1, dp_attn: 1, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
  },
  {
    label: 'TP2',
    parallel: { tp_attn: 2, tp_ffn: 2, tp_moe: 2, ep: 1, dp_attn: 1, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
  },
  {
    label: 'TP4',
    parallel: { tp_attn: 4, tp_ffn: 4, tp_moe: 4, ep: 1, dp_attn: 1, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
  },
  {
    label: 'TP8',
    parallel: { tp_attn: 8, tp_ffn: 8, tp_moe: 8, ep: 1, dp_attn: 1, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
  },
  {
    label: 'ADP4·EP4',
    parallel: { tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 4, dp_attn: 4, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
    moeOnly: true,
  },
  {
    label: 'ADP8·EP8',
    parallel: { tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 8, dp_attn: 8, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
    moeOnly: true,
  },
  {
    label: 'ADP2·TP4·EP8',
    parallel: { tp_attn: 4, tp_ffn: 4, tp_moe: 1, ep: 8, dp_attn: 2, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
    moeOnly: true,
  },
  {
    label: 'ADP16·EP16',
    parallel: { tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 16, dp_attn: 16, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
    moeOnly: true,
  },
  {
    label: 'PP2·TP4',
    parallel: { tp_attn: 4, tp_ffn: 4, tp_moe: 4, ep: 1, dp_attn: 1, pp: 2, dp_replicas: 1, sequence_parallel: false, shard_overrides: {} },
  },
];

export const PerfContextStrip: React.FC<PerfContextStripProps> = ({
  activeTab,
  onChangeTab,
  hardwareList,
  deployment,
  onChangeDeployment,
  isMoE,
  evalResult,
  evalLoading,
}) => {
  const visiblePresets = STRATEGY_PRESETS.filter((p) => !p.moeOnly || isMoE);
  const currentStrategyLabel = formatParallelShort(deployment.parallel);
  const matchingPreset = visiblePresets.find((p) => formatParallelShort(p.parallel) === currentStrategyLabel);

  const tabs: { id: WorkspaceTab; keyNum: string; label: string; icon: React.ReactNode }[] = [
    { id: 'xray', keyNum: '1', label: 'X-Ray', icon: <Layers className="w-3.5 h-3.5" /> },
    { id: 'perf', keyNum: '2', label: 'Perf & Roofline', icon: <Activity className="w-3.5 h-3.5" /> },
    { id: 'sweep', keyNum: '3', label: 'Sweep & Pareto', icon: <ScatterChart className="w-3.5 h-3.5" /> },
  ];

  const step = evalResult?.step ?? null;
  const refusal = evalResult?.refusal ?? null;
  const domBound = step?.dominant_bound ?? 'zero';
  const bc = boundColor(domBound);

  return (
    <div
      data-testid="perf-context-strip"
      className="h-9 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0 select-none overflow-x-auto"
    >
      {/* Left: Workspace Tabs */}
      <div className="flex items-center gap-2 shrink-0">
        <div
          role="tablist"
          aria-label="Workbench views"
          className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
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
                className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded text-[11.5px] font-medium transition-colors ${
                  active
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
                title={`${t.label} (${t.keyNum})`}
              >
                {t.icon}
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        <div className="w-px h-4 bg-[var(--border-hairline)]" />

        {/* Shared Deployment Controls */}
        <div className="flex items-center gap-1.5 text-[11.5px]">
          <span className="inline-flex items-center gap-1 text-[var(--ink-muted)]" title="Target Accelerator">
            <Cpu className="w-3.5 h-3.5" />
          </span>
          <select
            aria-label="Hardware"
            data-testid="perf-hw-select"
            value={deployment.hardwareId}
            onChange={(e) => onChangeDeployment({ ...deployment, hardwareId: e.target.value })}
            className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] text-[11.5px] font-medium focus:outline-none focus:border-[var(--accent-blue)]"
          >
            {(hardwareList.length
              ? hardwareList
              : [
                  { id: 'b200', display_name: 'NVIDIA B200 (SXM)' },
                  { id: 'mi355x', display_name: 'AMD Instinct MI355X' },
                ]
            ).map((h) => (
              <option key={h.id} value={h.id}>
                {h.display_name}
              </option>
            ))}
          </select>

          {/* Engine toggle (vLLM vs Eager) */}
          <div className="inline-flex items-center rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
            {(['vllm', 'eager'] as const).map((eng) => (
              <button
                key={eng}
                type="button"
                data-testid={`perf-engine-${eng}`}
                onClick={() => onChangeDeployment({ ...deployment, engine: eng })}
                className={`px-1.5 py-0.2 rounded text-[10.5px] font-medium transition-colors ${
                  deployment.engine === eng
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                }`}
                title="Toggle vLLM fusion vs Eager baseline (F)"
              >
                {eng === 'vllm' ? 'vLLM' : 'Eager'}
              </button>
            ))}
          </div>

          {/* Parallelism preset picker */}
          <span className="inline-flex items-center gap-1 text-[var(--ink-muted)] ml-0.5" title="Parallelism strategy">
            <GitBranch className="w-3 h-3" />
          </span>
          <select
            aria-label="Parallelism Strategy"
            data-testid="perf-strategy-select"
            value={matchingPreset ? matchingPreset.label : '__custom__'}
            onChange={(e) => {
              const found = visiblePresets.find((p) => p.label === e.target.value);
              if (found) {
                onChangeDeployment({ ...deployment, parallel: found.parallel });
              }
            }}
            className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] font-mono-code text-[11px] focus:outline-none focus:border-[var(--accent-blue)]"
          >
            {!matchingPreset && <option value="__custom__">{currentStrategyLabel}</option>}
            {visiblePresets.map((p) => (
              <option key={p.label} value={p.label}>
                {p.label}
              </option>
            ))}
          </select>

          {/* KV Dtype Override */}
          <select
            aria-label="KV Cache Dtype"
            value={deployment.kvDtype ?? 'auto'}
            onChange={(e) =>
              onChangeDeployment({
                ...deployment,
                kvDtype: e.target.value === 'auto' ? null : e.target.value,
              })
            }
            className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] text-[11px] focus:outline-none focus:border-[var(--accent-blue)]"
            title="KV cache storage dtype override"
          >
            <option value="auto">KV: Auto</option>
            <option value="fp8_e4m3">KV: FP8</option>
            <option value="bfloat16">KV: BF16</option>
          </select>
        </div>
      </div>

      {/* Right: Live Peripheral KPI Summary Pill */}
      <div className="flex items-center gap-2 shrink-0 text-[11px] font-mono-code">
        {evalLoading && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--ink-muted)]" />}
        {refusal ? (
          <button
            type="button"
            onClick={() => onChangeTab('perf')}
            className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-[#fef2f2] border border-[#fecaca] text-[#991b1b] text-[10.5px] font-medium hover:bg-[#fee2e2]"
            title={refusal.message}
          >
            <AlertTriangle className="w-3 h-3" />
            <span>{refusal.code.toUpperCase()}</span>
          </button>
        ) : step ? (
          <button
            type="button"
            onClick={() => onChangeTab('perf')}
            className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] transition-colors"
            title="Open Perf & Roofline Profiler (2)"
          >
            <span className="text-[var(--ink-primary)] font-semibold">
              {step.tpot_ms != null
                ? `TPOT ${step.tpot_ms.toFixed(2)}ms`
                : `TTFT ${(step.ttft_ms ?? step.t_step_s * 1e3).toFixed(1)}ms`}
            </span>
            <span className="text-[var(--ink-muted)]">·</span>
            <span className="text-[var(--ink-secondary)]">{step.tok_s_per_user.toFixed(1)} tok/s/u</span>
            <span className="text-[var(--ink-muted)]">·</span>
            <span className="text-[var(--ink-secondary)]">{step.tok_s_per_gpu.toFixed(0)} tok/s/GPU</span>
            <span className="text-[var(--ink-muted)]">·</span>
            <span className="text-[var(--ink-secondary)]">
              HBM {evalResult?.capacity.utilization_pct.toFixed(0)}%
            </span>
            <span
              className="px-1.5 py-[1px] rounded text-[9.5px] font-semibold uppercase tracking-wide"
              style={{ background: bc.bg, color: bc.text }}
            >
              {domBound}
            </span>
          </button>
        ) : null}
      </div>
    </div>
  );
};
