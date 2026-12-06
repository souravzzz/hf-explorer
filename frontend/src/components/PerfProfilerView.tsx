import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Code2,
  Copy,
  Flame,
  Layers,
  Loader2,
  Sparkles,
  Terminal,
} from 'lucide-react';
import type {
  EvalResult,
  HardwareSpec,
  OpCost,
  ParallelConfig,
  PerfDeploymentState,
} from '../types/perf';
import { boundColor, buildPerfCliCommand } from '../lib/perfApi';
import { formatBytes, formatFlops } from '../lib/metricsEval';

interface PerfProfilerViewProps {
  evalResult: EvalResult | null;
  loading: boolean;
  error: string | null;
  hardwareSpec: HardwareSpec | null;
  deployment: PerfDeploymentState;
  isMoE: boolean;
  selectedExecOpId: string | null;
  onSelectOp: (op: OpCost) => void;
  onRevealInXRay: (originNodeId: string) => void;
  onOpenCodeForNode: (originNodeId: string) => void;
  onQuickApplyParallel: (parallel: ParallelConfig) => void;
  onQuickSwitchHardware: (hwId: string) => void;
  onToggleEngine: () => void;
}

interface FlatOpRow {
  op: OpCost;
  stageId: string;
  stageLabel: string;
  repeatCount: number;
  totalTimeMs: number;
  pctStep: number;
  totalFlops: number;
  totalHbmBytes: number;
  totalCommBytes: number;
  shardingLabel: string;
}

const fmtGiB = (bytes: number): string => `${(bytes / 1024 ** 3).toFixed(1)} GiB`;

export const PerfProfilerView: React.FC<PerfProfilerViewProps> = ({
  evalResult,
  loading,
  error,
  hardwareSpec,
  deployment,
  isMoE,
  selectedExecOpId,
  onSelectOp,
  onRevealInXRay,
  onOpenCodeForNode,
  onQuickApplyParallel,
  onQuickSwitchHardware,
  onToggleEngine,
}) => {
  const [boundFilter, setBoundFilter] = useState<'all' | 'compute' | 'memory' | 'comm' | 'launch'>('all');
  const [sortBy, setSortBy] = useState<'time' | 'flops' | 'hbm' | 'comm'>('time');
  const [hoveredRow, setHoveredRow] = useState<FlatOpRow | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);

  const flatRows: FlatOpRow[] = useMemo(() => {
    if (!evalResult?.step) return [];
    const totalStepS = Math.max(evalResult.step.t_step_s, 1e-12);
    const rows: FlatOpRow[] = [];
    for (const sc of evalResult.stages) {
      const rep = sc.repeat_count;
      for (const op of sc.op_costs) {
        const tS = op.t_total_s * rep;
        const shard = evalResult.shard_plan[op.exec_op_id];
        let shardingLabel = shard ? shard.rule : '—';
        if (shard && shard.divisor > 1) {
          shardingLabel = shard.ep_divisor > 1
            ? `EP${shard.ep_divisor}${shard.tp_divisor > 1 ? `·TP${shard.tp_divisor}` : ''}`
            : `${shard.rule === 'col_parallel' ? 'Col' : shard.rule === 'row_parallel' ? 'Row' : shard.rule} /${shard.divisor}`;
        }
        rows.push({
          op,
          stageId: sc.stage_id,
          stageLabel: sc.label,
          repeatCount: rep,
          totalTimeMs: tS * 1e3,
          pctStep: (tS / totalStepS) * 100,
          totalFlops: op.flops * rep,
          totalHbmBytes: (op.weight_bytes + op.kv_bytes + op.state_bytes + op.act_io_bytes) * rep,
          totalCommBytes: op.comm_bytes * rep,
          shardingLabel,
        });
      }
    }
    return rows;
  }, [evalResult]);

  const filteredRows = useMemo(() => {
    const base = boundFilter === 'all' ? flatRows : flatRows.filter((r) => r.op.bound_by === boundFilter);
    return [...base].sort((a, b) => {
      if (sortBy === 'flops') return b.totalFlops - a.totalFlops;
      if (sortBy === 'hbm') return b.totalHbmBytes - a.totalHbmBytes;
      if (sortBy === 'comm') return b.totalCommBytes - a.totalCommBytes;
      return b.totalTimeMs - a.totalTimeMs;
    });
  }, [flatRows, boundFilter, sortBy]);

  const handleCopyCli = () => {
    if (!evalResult) return;
    const cmd = buildPerfCliCommand({
      modelId: evalResult.model_id,
      hardwareId: evalResult.hardware_id,
      engine: evalResult.engine,
      parallel: evalResult.parallel,
      workload: evalResult.workload,
    });
    navigator.clipboard?.writeText(cmd);
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1800);
  };

  if (error) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div className="max-w-md rounded-lg border border-[#fecaca] bg-[#fef2f2] p-4 text-xs text-[#991b1b]">
          <div className="font-semibold mb-1">Performance Evaluation Error</div>
          <div>{error}</div>
        </div>
      </div>
    );
  }

  if (!evalResult) {
    return (
      <div className="h-full flex items-center justify-center gap-2 text-xs text-[var(--ink-muted)]">
        <Loader2 className="w-4 h-4 animate-spin" />
        <span>Computing Speed-of-Light projection…</span>
      </div>
    );
  }

  const cap = evalResult.capacity;
  const step = evalResult.step;
  const fd = evalResult.fusion_delta;

  // Roofline SVG plot coordinates (log-log)
  const roofW = 460;
  const roofH = 210;
  const padL = 48;
  const padR = 18;
  const padT = 16;
  const padB = 30;
  const innerW = roofW - padL - padR;
  const innerH = roofH - padT - padB;
  const minLogX = -1; // 0.1 FLOPs/B
  const maxLogX = 4;  // 10,000 FLOPs/B
  const minLogY = 0;  // 1 TFLOP/s
  const maxLogY = 4.2; // ~15,800 TFLOP/s
  const xPos = (ai: number) => {
    const lx = Math.max(minLogX, Math.min(maxLogX, Math.log10(Math.max(0.1, ai))));
    return padL + ((lx - minLogX) / (maxLogX - minLogX)) * innerW;
  };
  const yPos = (tflops: number) => {
    const ly = Math.max(minLogY, Math.min(maxLogY, Math.log10(Math.max(1, tflops))));
    return padT + innerH - ((ly - minLogY) / (maxLogY - minLogY)) * innerH;
  };

  const hbmBwTbs = (hardwareSpec?.hbm_bw_gbps ?? 8000) / 1000; // TB/s = TFLOP/s at AI=1
  const ceilings = [
    { label: 'FP4', peak: hardwareSpec?.peak_tflops?.fp4 ?? 9000, color: '#7c3aed' },
    { label: 'FP8', peak: hardwareSpec?.peak_tflops?.fp8 ?? 4500, color: '#2563eb' },
    { label: 'BF16', peak: hardwareSpec?.peak_tflops?.bf16 ?? 2250, color: '#0f766e' },
  ].filter((c) => c.peak > 0);

  const roofOps = flatRows.filter((r) => r.op.flops > 0 && r.op.arithmetic_intensity > 0 && r.op.attained_tflops > 0);

  return (
    <div
      data-testid="perf-profiler-view"
      className="h-full w-full overflow-y-auto bg-[var(--bg-canvas)] p-4 space-y-4"
    >
      {/* Top Action Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-[14px] font-semibold text-[var(--ink-primary)] flex items-center gap-2">
            <span>{evalResult.display_name}</span>
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
              {evalResult.total_gpus}× {evalResult.hardware_name}
            </span>
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--accent-blue-soft)] text-[var(--accent-blue)]">
              {evalResult.strategy_label}
            </span>
            {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--ink-muted)]" />}
          </h2>
          <p className="text-[11px] text-[var(--ink-muted)] mt-0.5">
            Analytical Speed-of-Light ({evalResult.cost_model}) · engine={evalResult.engine} ·{' '}
            {evalResult.workload.phase === 'decode'
              ? `Decode B=${evalResult.workload.batch_size}, KV=${evalResult.workload.kv_len}`
              : `Prefill B=${evalResult.workload.batch_size}, S=${evalResult.workload.seq_len}`}
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleEngine}
            className="h-7 px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11.5px] font-medium text-[var(--ink-primary)] inline-flex items-center gap-1.5"
            title="Switch between vLLM fused and Eager unfused (F)"
          >
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent-amber)]" />
            <span>{deployment.engine === 'vllm' ? 'Compare Eager' : 'Switch to vLLM'}</span>
          </button>
          <button
            type="button"
            onClick={handleCopyCli}
            className="h-7 px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11.5px] font-medium text-[var(--ink-secondary)] inline-flex items-center gap-1.5"
            title="Copy exact reproducible hf-explorer perf CLI command"
          >
            {copiedCli ? <Check className="w-3.5 h-3.5 text-[#0f766e]" /> : <Terminal className="w-3.5 h-3.5" />}
            <span>{copiedCli ? 'Copied CLI' : 'Copy CLI'}</span>
          </button>
        </div>
      </div>

      {/* Structured OOM / Legality Refusal Banner with 1-Click Quick-Fix Pills */}
      {evalResult.refusal && (
        <div
          data-testid="perf-refusal-banner"
          className="rounded-lg border border-[#fecaca] bg-[#fef2f2] p-4 space-y-2.5"
        >
          <div className="flex items-start gap-2.5 text-[#991b1b]">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
            <div className="space-y-1">
              <div className="text-[12.5px] font-semibold">
                Configuration Infeasible [{evalResult.refusal.code}]
              </div>
              <div className="text-[12px]">{evalResult.refusal.message}</div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 pl-6">
            <span className="text-[11px] text-[#7f1d1d] mr-1">Quick fixes:</span>
            {isMoE ? (
              <>
                <button
                  type="button"
                  onClick={() =>
                    onQuickApplyParallel({
                      tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 8, dp_attn: 8, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {},
                    })
                  }
                  className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                >
                  Use ADP8·EP8 (8 GPUs)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onQuickApplyParallel({
                      tp_attn: 1, tp_ffn: 1, tp_moe: 1, ep: 4, dp_attn: 4, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {},
                    })
                  }
                  className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                >
                  Use ADP4·EP4 (4 GPUs)
                </button>
              </>
            ) : null}
            <button
              type="button"
              onClick={() =>
                onQuickApplyParallel({
                  tp_attn: 8, tp_ffn: 8, tp_moe: 8, ep: 1, dp_attn: 1, pp: 1, dp_replicas: 1, sequence_parallel: false, shard_overrides: {},
                })
              }
              className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
            >
              Use TP8 (8 GPUs)
            </button>
            {evalResult.hardware_id !== 'mi355x' && (
              <button
                type="button"
                onClick={() => onQuickSwitchHardware('mi355x')}
                className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
              >
                Switch to MI355X (288 GB HBM)
              </button>
            )}
          </div>
        </div>
      )}

      {/* Executive KPI Cards */}
      {step && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3" title={step.formula}>
            <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              {step.tpot_ms != null ? 'TPOT (SoL)' : 'TTFT (SoL)'}
            </div>
            <div className="text-[20px] font-semibold font-mono-code text-[var(--ink-primary)] mt-0.5">
              {(step.tpot_ms ?? step.ttft_ms ?? step.t_step_s * 1e3).toFixed(2)}
              <span className="text-[11px] font-normal text-[var(--ink-muted)] ml-1">ms</span>
            </div>
            <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-0.5">
              {step.launches_per_step} kernel launches
            </div>
          </div>

          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
            <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Interactivity
            </div>
            <div className="text-[20px] font-semibold font-mono-code text-[var(--ink-primary)] mt-0.5">
              {step.tok_s_per_user.toFixed(1)}
              <span className="text-[11px] font-normal text-[var(--ink-muted)] ml-1">tok/s/u</span>
            </div>
            <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-0.5">
              AI: {step.arithmetic_intensity.toFixed(1)} FLOPs/B
            </div>
          </div>

          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
            <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Throughput / GPU
            </div>
            <div className="text-[20px] font-semibold font-mono-code text-[var(--ink-primary)] mt-0.5">
              {step.tok_s_per_gpu >= 1000
                ? `${(step.tok_s_per_gpu / 1000).toFixed(2)}K`
                : step.tok_s_per_gpu.toFixed(1)}
              <span className="text-[11px] font-normal text-[var(--ink-muted)] ml-1">tok/s</span>
            </div>
            <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-0.5">
              Cluster: {step.cluster_tok_s.toFixed(0)} tok/s ({evalResult.total_gpus} GPU)
            </div>
          </div>

          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
            <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Dominant Bound
            </div>
            <div className="mt-1 flex items-center gap-2">
              <span
                className="px-2 py-0.5 rounded text-[12px] font-semibold uppercase tracking-wide"
                style={{
                  background: boundColor(step.dominant_bound).bg,
                  color: boundColor(step.dominant_bound).text,
                }}
              >
                {step.dominant_bound}
              </span>
              <span className="text-[11px] font-mono-code text-[var(--ink-secondary)]">
                {((step.time_by_bound_s[step.dominant_bound] ?? 0) / Math.max(step.t_step_s, 1e-12) * 100).toFixed(0)}%
              </span>
            </div>
            <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-1">
              {formatFlops(step.total_flops)} · {formatBytes(step.total_hbm_bytes)}
            </div>
          </div>
        </div>
      )}

      {/* Segmented Per-Rank HBM Capacity Bar */}
      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
          <div className="font-semibold text-[var(--ink-primary)]">
            Per-Rank HBM Budget ({fmtGiB(cap.total_used_bytes)} / {fmtGiB(cap.total_hbm_bytes)} · {cap.utilization_pct.toFixed(1)}%)
          </div>
          <div className="font-mono-code text-[11px] text-[var(--ink-secondary)] flex items-center gap-3">
            <span>Max Decode B: <strong className="text-[var(--ink-primary)]">{cap.max_decode_batch_total}</strong></span>
            <span>Max Prefill B/rank: <strong className="text-[var(--ink-primary)]">{cap.max_prefill_batch_per_rank}</strong></span>
            <span>KV/req: <strong className="text-[var(--ink-primary)]">{formatBytes(cap.kv_bytes_per_request_per_rank)}</strong></span>
          </div>
        </div>
        <div className="relative h-3.5 w-full rounded bg-[var(--bg-subtle)] overflow-hidden flex">
          {[
            { label: 'Weights', bytes: cap.resident_weight_bytes, color: '#2563eb' },
            { label: 'KV Cache', bytes: cap.kv_cache_bytes, color: '#0f766e' },
            { label: 'SSM State', bytes: cap.recurrent_state_bytes, color: '#0e7490' },
            { label: 'Act Peak', bytes: cap.activation_peak_bytes, color: '#d97706' },
          ].map((seg) => {
            const pct = Math.min(100, (seg.bytes / Math.max(cap.total_hbm_bytes, 1)) * 100);
            if (pct <= 0.1) return null;
            return (
              <div
                key={seg.label}
                style={{ width: `${pct}%`, background: seg.color }}
                title={`${seg.label}: ${fmtGiB(seg.bytes)} (${pct.toFixed(1)}%)`}
                className="h-full"
              />
            );
          })}
          {/* 90% usable marker */}
          <div
            style={{ left: '90%' }}
            className="absolute top-0 bottom-0 w-px bg-[#dc2626] opacity-75"
            title="90% usable HBM budget (vLLM default)"
          />
        </div>
        <div className="flex flex-wrap items-center gap-4 text-[10.5px] font-mono-code text-[var(--ink-secondary)]">
          <span className="inline-flex items-center gap-1"><i className="w-2 h-2 rounded-xs bg-[#2563eb]" />Weights {fmtGiB(cap.resident_weight_bytes)}</span>
          <span className="inline-flex items-center gap-1"><i className="w-2 h-2 rounded-xs bg-[#0f766e]" />KV {fmtGiB(cap.kv_cache_bytes)}</span>
          {cap.recurrent_state_bytes > 0 && (
            <span className="inline-flex items-center gap-1"><i className="w-2 h-2 rounded-xs bg-[#0e7490]" />SSM {fmtGiB(cap.recurrent_state_bytes)}</span>
          )}
          <span className="inline-flex items-center gap-1"><i className="w-2 h-2 rounded-xs bg-[#d97706]" />Act Peak {fmtGiB(cap.activation_peak_bytes)}</span>
          <span className="text-[var(--ink-muted)]">Headroom {fmtGiB(Math.max(0, cap.free_headroom_bytes))}</span>
        </div>
      </div>

      {/* Middle Split: Interactive SVG Roofline + Step Bound Waterfall & Fusion Diff */}
      {step && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
          {/* Left: Log-Log Hardware Roofline */}
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 flex flex-col">
            <div className="flex items-center justify-between mb-1.5">
              <div className="text-[12px] font-semibold text-[var(--ink-primary)]">
                Hardware SoL Roofline ({evalResult.hardware_name})
              </div>
              <div className="text-[10px] font-mono-code text-[var(--ink-muted)]">
                Dot area ∝ % step time · Click op to inspect
              </div>
            </div>
            <div className="relative flex-1">
              <svg viewBox={`0 0 ${roofW} ${roofH}`} className="w-full h-auto overflow-visible">
                {/* Gridlines */}
                {[-1, 0, 1, 2, 3, 4].map((lx) => {
                  const x = padL + ((lx - minLogX) / (maxLogX - minLogX)) * innerW;
                  return (
                    <g key={`gx-${lx}`}>
                      <line x1={x} y1={padT} x2={x} y2={padT + innerH} stroke="var(--border-hairline)" strokeDasharray="2 2" />
                      <text x={x} y={padT + innerH + 13} textAnchor="middle" fontSize="9" fill="var(--ink-muted)" className="font-mono-code">
                        {10 ** lx >= 1000 ? `${10 ** lx / 1000}K` : String(10 ** lx)}
                      </text>
                    </g>
                  );
                })}
                {[0, 1, 2, 3, 4].map((ly) => {
                  const y = padT + innerH - ((ly - minLogY) / (maxLogY - minLogY)) * innerH;
                  return (
                    <g key={`gy-${ly}`}>
                      <line x1={padL} y1={y} x2={padL + innerW} y2={y} stroke="var(--border-hairline)" strokeDasharray="2 2" />
                      <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9" fill="var(--ink-muted)" className="font-mono-code">
                        {10 ** ly >= 1000 ? `${10 ** ly / 1000}K` : String(10 ** ly)}
                      </text>
                    </g>
                  );
                })}

                {/* Roofline curves (FP4, FP8, BF16) */}
                {ceilings.map((c) => {
                  const ridgeAi = c.peak / hbmBwTbs;
                  const x0 = xPos(0.1);
                  const y0 = yPos(0.1 * hbmBwTbs);
                  const xr = xPos(ridgeAi);
                  const yr = yPos(c.peak);
                  const xEnd = xPos(10000);
                  return (
                    <g key={c.label}>
                      <polyline
                        fill="none"
                        stroke={c.color}
                        strokeWidth={1.5}
                        strokeOpacity={0.7}
                        points={`${x0},${y0} ${xr},${yr} ${xEnd},${yr}`}
                      />
                      <text x={xEnd - 2} y={yr - 3} textAnchor="end" fontSize="8.5" fill={c.color} className="font-mono-code font-semibold">
                        {c.label} {c.peak} TF
                      </text>
                    </g>
                  );
                })}

                {/* Op scatter points */}
                {roofOps.map((row) => {
                  const cx = xPos(row.op.arithmetic_intensity);
                  const cy = yPos(row.op.attained_tflops);
                  const r = Math.max(3.5, Math.min(12, 3 + Math.sqrt(row.pctStep) * 1.4));
                  const isSel = row.op.exec_op_id === selectedExecOpId;
                  const color = boundColor(row.op.bound_by).hex;
                  return (
                    <circle
                      key={row.op.exec_op_id}
                      cx={cx}
                      cy={cy}
                      r={r}
                      fill={color}
                      fillOpacity={isSel ? 0.95 : 0.72}
                      stroke={isSel ? 'var(--ink-primary)' : '#ffffff'}
                      strokeWidth={isSel ? 2 : 1}
                      className="cursor-pointer transition-all"
                      onMouseEnter={() => setHoveredRow(row)}
                      onMouseLeave={() => setHoveredRow(null)}
                      onClick={() => onSelectOp(row.op)}
                    />
                  );
                })}

                {/* Axis Titles */}
                <text x={padL + innerW / 2} y={roofH - 3} textAnchor="middle" fontSize="9.5" fill="var(--ink-secondary)">
                  Arithmetic Intensity (FLOPs / Byte)
                </text>
                <text
                  x={11}
                  y={padT + innerH / 2}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--ink-secondary)"
                  transform={`rotate(-90, 11, ${padT + innerH / 2})`}
                >
                  TFLOP/s
                </text>
              </svg>

              {/* FormulaHover Footer */}
              <div className="mt-1 min-h-[28px] px-2 py-1 rounded bg-[var(--bg-subtle)] text-[10.5px] font-mono-code text-[var(--ink-secondary)] truncate">
                {hoveredRow ? (
                  <>
                    <strong className="text-[var(--ink-primary)]">{hoveredRow.op.display_label}</strong>{' '}
                    ({hoveredRow.pctStep.toFixed(1)}% · {hoveredRow.totalTimeMs.toFixed(3)}ms) — {hoveredRow.op.formula}
                  </>
                ) : (
                  <span className="text-[var(--ink-muted)]">Hover an operator dot to inspect its exact SoL formula.</span>
                )}
              </div>
            </div>
          </div>

          {/* Right: Step Breakdown Waterfall & Eager-vs-vLLM Fusion Diff */}
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 flex flex-col justify-between space-y-3">
            <div className="space-y-2">
              <div className="text-[12px] font-semibold text-[var(--ink-primary)] flex items-center gap-1.5">
                <Flame className="w-3.5 h-3.5 text-[var(--accent-amber)]" />
                <span>Step Time Breakdown by Bottleneck</span>
              </div>
              <div className="h-6 w-full rounded bg-[var(--bg-subtle)] overflow-hidden flex">
                {(['compute', 'memory', 'comm', 'launch'] as const).map((k) => {
                  const v = step.time_by_bound_s[k] ?? 0;
                  const pct = (v / Math.max(step.t_step_s, 1e-12)) * 100;
                  if (pct <= 0.2) return null;
                  return (
                    <div
                      key={k}
                      style={{ width: `${pct}%`, background: boundColor(k).hex }}
                      className="h-full flex items-center justify-center text-[10px] font-mono-code font-semibold text-white overflow-hidden"
                      title={`${k}: ${(v * 1e3).toFixed(3)} ms (${pct.toFixed(1)}%)`}
                    >
                      {pct >= 11 ? `${k.toUpperCase()} ${pct.toFixed(0)}%` : ''}
                    </div>
                  );
                })}
              </div>
              <div className="grid grid-cols-4 gap-2 text-[11px] font-mono-code">
                {(['compute', 'memory', 'comm', 'launch'] as const).map((k) => {
                  const v = step.time_by_bound_s[k] ?? 0;
                  const pct = (v / Math.max(step.t_step_s, 1e-12)) * 100;
                  return (
                    <div key={k} className="rounded border border-[var(--border-hairline)] px-2 py-1">
                      <div className="text-[9.5px] uppercase text-[var(--ink-muted)] flex items-center gap-1">
                        <i className="w-2 h-2 rounded-xs" style={{ background: boundColor(k).hex }} />
                        {k}
                      </div>
                      <div className="font-semibold text-[var(--ink-primary)]">{(v * 1e3).toFixed(2)} ms</div>
                      <div className="text-[10px] text-[var(--ink-muted)]">{pct.toFixed(1)}%</div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Eager vs vLLM Fusion Savings Panel */}
            {fd ? (
              <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 space-y-1.5">
                <div className="flex items-center justify-between text-[11.5px]">
                  <span className="font-semibold text-[var(--ink-primary)]">
                    vLLM Fusion Savings (vs. Eager)
                  </span>
                  {fd.latency_saved_ms != null && (
                    <span className="font-mono-code font-semibold text-[#0f766e]">
                      {fd.latency_saved_ms >= 0 ? `-${fd.latency_saved_ms.toFixed(2)} ms` : `+${Math.abs(fd.latency_saved_ms).toFixed(2)} ms`}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-2 text-[10.5px] font-mono-code text-[var(--ink-secondary)]">
                  <div>HBM Traffic: <strong className="text-[var(--ink-primary)]">-{fd.hbm_bytes_saved_pct.toFixed(1)}%</strong> ({formatBytes(fd.hbm_bytes_saved)})</div>
                  <div>Launches: <strong className="text-[var(--ink-primary)]">-{fd.launches_saved}</strong> ({fd.eager_launches}→{fd.fused_launches})</div>
                  <div>Act Peak: <strong className="text-[var(--ink-primary)]">{formatBytes(fd.eager_act_peak_bytes)} → {formatBytes(fd.fused_act_peak_bytes)}</strong></div>
                </div>
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {Object.entries(fd.rules_applied).map(([rule, count]) => (
                    <span
                      key={rule}
                      className="px-1.5 py-0.5 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] font-mono-code text-[9.5px] text-[var(--ink-secondary)]"
                    >
                      {rule} ×{count}
                    </span>
                  ))}
                </div>
              </div>
            ) : (
              <div className="rounded-md border border-dashed border-[var(--border-strong)] p-2.5 text-[11px] text-[var(--ink-muted)]">
                Viewing unfused <strong>Eager</strong> baseline. Click <strong>Switch to vLLM</strong> to inspect fusion savings.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Bottom: Sortable Per-Op Bottleneck Table with Cross-Tab X-Ray & Code Links */}
      {step && (
        <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-3 py-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex flex-wrap items-center justify-between gap-2">
            <div className="text-[12px] font-semibold text-[var(--ink-primary)]">
              Operator Bottlenecks ({filteredRows.length} lowered ops across {evalResult.stages.length} stage templates)
            </div>
            <div className="flex items-center gap-2 text-[11px]">
              <div className="inline-flex rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
                {(['all', 'compute', 'memory', 'comm', 'launch'] as const).map((b) => (
                  <button
                    key={b}
                    type="button"
                    onClick={() => setBoundFilter(b)}
                    className={`px-2 py-0.5 rounded text-[10.5px] capitalize ${
                      boundFilter === b
                        ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] font-medium shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    {b}
                  </button>
                ))}
              </div>
              <select
                aria-label="Sort operators by"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as 'time' | 'flops' | 'hbm' | 'comm')}
                className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px] text-[var(--ink-secondary)]"
              >
                <option value="time">Sort: Time</option>
                <option value="flops">Sort: FLOPs</option>
                <option value="hbm">Sort: HBM Bytes</option>
                <option value="comm">Sort: Comm Bytes</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto max-h-[380px]">
            <table className="w-full text-left border-collapse text-[11.5px]">
              <thead className="sticky top-0 bg-[var(--bg-chrome)] text-[10px] uppercase tracking-wider text-[var(--ink-muted)] border-b border-[var(--border-hairline)]">
                <tr>
                  <th className="py-1.5 px-2.5">Operator</th>
                  <th className="py-1.5 px-2">Role</th>
                  <th className="py-1.5 px-2">Shard</th>
                  <th className="py-1.5 px-2">Per-Rank Shape</th>
                  <th className="py-1.5 px-2 text-right">FLOPs</th>
                  <th className="py-1.5 px-2 text-right">HBM</th>
                  <th className="py-1.5 px-2 text-right">Comm</th>
                  <th className="py-1.5 px-2 text-right">Time</th>
                  <th className="py-1.5 px-2 text-right">%</th>
                  <th className="py-1.5 px-2">Bound</th>
                  <th className="py-1.5 px-2 text-right">Jump</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code">
                {filteredRows.map((row) => {
                  const isSel = row.op.exec_op_id === selectedExecOpId;
                  const bc = boundColor(row.op.bound_by);
                  const primaryOrigin = row.op.origin_node_ids[0] ?? null;
                  return (
                    <tr
                      key={row.op.exec_op_id}
                      onClick={() => onSelectOp(row.op)}
                      title={row.op.formula}
                      className={`cursor-pointer transition-colors ${
                        isSel
                          ? 'bg-[var(--accent-blue-soft)]'
                          : 'hover:bg-[var(--bg-hover)]'
                      }`}
                    >
                      <td className="py-1.5 px-2.5 font-sans font-medium text-[var(--ink-primary)] whitespace-nowrap">
                        {row.op.display_label}
                        {row.repeatCount > 1 && (
                          <span className="ml-1.5 text-[10px] font-mono-code text-[var(--ink-muted)]">
                            ×{row.repeatCount}
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-secondary)]">{row.op.role}</td>
                      <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-muted)] whitespace-nowrap">{row.shardingLabel}</td>
                      <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-secondary)] whitespace-nowrap">{row.op.per_rank_shape || '—'}</td>
                      <td className="py-1.5 px-2 text-right text-[10.5px]">{row.totalFlops > 0 ? formatFlops(row.totalFlops) : '—'}</td>
                      <td className="py-1.5 px-2 text-right text-[10.5px]">{row.totalHbmBytes > 0 ? formatBytes(row.totalHbmBytes) : '—'}</td>
                      <td className="py-1.5 px-2 text-right text-[10.5px]">{row.totalCommBytes > 0 ? formatBytes(row.totalCommBytes) : '—'}</td>
                      <td className="py-1.5 px-2 text-right font-semibold text-[var(--ink-primary)]">{row.totalTimeMs.toFixed(3)}ms</td>
                      <td className="py-1.5 px-2 text-right text-[var(--ink-secondary)]">{row.pctStep.toFixed(1)}%</td>
                      <td className="py-1.5 px-2">
                        <span
                          className="px-1.5 py-[1px] rounded text-[9.5px] font-semibold uppercase"
                          style={{ background: bc.bg, color: bc.text }}
                        >
                          {row.op.bound_by}
                        </span>
                      </td>
                      <td className="py-1.5 px-2 text-right whitespace-nowrap">
                        {primaryOrigin ? (
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onRevealInXRay(primaryOrigin);
                              }}
                              className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--accent-blue)]"
                              title="Reveal in X-Ray diagram (G)"
                            >
                              <Layers className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenCodeForNode(primaryOrigin);
                              }}
                              className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--accent-amber)]"
                              title="Jump to synced HF Python source (C)"
                            >
                              <Code2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        ) : (
                          <span className="text-[10px] text-[var(--ink-muted)]">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
