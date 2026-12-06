import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Cpu,
  Crosshair,
  Flame,
  Hand,
  Layers,
  Loader2,
  Maximize2,
  Minus,
  PanelRight,
  Pin,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Terminal,
  X,
} from 'lucide-react';
import type { WhatIfState } from '../types/ir';
import type {
  EvalResult,
  HardwareSpec,
  OpCost,
  PerfDeploymentState,
  SweepPoint,
} from '../types/perf';
import {
  boundColor,
  buildPerfCliCommand,
  isSyntheticCollective,
  pinCompositeKey,
} from '../lib/perfApi';
import { formatBytes, formatFlops } from '../lib/metricsEval';
import { copyToClipboard } from '../lib/clipboard';
import {
  formatLogTick,
  useLogPlotViewport,
  type LogDomain,
} from '../lib/useLogPlotViewport';
import {
  BATCH_PRESETS,
  BufferedNumberControl,
  PREFIX_PRESETS,
  SEQ_PRESETS,
} from './BufferedNumberControl';
import { StrategyPopover } from './StrategyPopover';

interface PerfProfilerViewProps {
  evalResult: EvalResult | null;
  loading: boolean;
  error: string | null;
  hardwareList: HardwareSpec[];
  hardwareSpec: HardwareSpec | null;
  deployment: PerfDeploymentState;
  whatIf: WhatIfState;
  isMoE: boolean;
  selectedExecOpId: string | null;
  pinnedPts: SweepPoint[];
  inspectorOpen: boolean;
  onChangeDeployment: (next: PerfDeploymentState) => void;
  onWhatIfChange: (next: WhatIfState) => void;
  onBackToPareto: () => void;
  onApplyPinnedPoint: (pt: SweepPoint) => void;
  onSelectOp: (op: OpCost) => void;
  onRevealOpInXRay: (op: OpCost, preferBoundOverlay: boolean) => void;
  onOpenCodeForOp: (op: OpCost) => void;
  onToggleInspector: () => void;
  onRetry: () => void;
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

interface ClusterPopoverState {
  svgX: number;
  svgY: number;
  rows: FlatOpRow[];
}

const fmtGiB = (bytes: number): string => `${(bytes / 1024 ** 3).toFixed(1)} GiB`;

const ROOF_LAYOUT = {
  width: 480,
  height: 235,
  padL: 48,
  padR: 18,
  padT: 18,
  padB: 32,
};

export const PerfProfilerView: React.FC<PerfProfilerViewProps> = ({
  evalResult,
  loading,
  error,
  hardwareList,
  hardwareSpec,
  deployment,
  whatIf,
  isMoE,
  selectedExecOpId,
  pinnedPts,
  inspectorOpen,
  onChangeDeployment,
  onWhatIfChange,
  onBackToPareto,
  onApplyPinnedPoint,
  onSelectOp,
  onRevealOpInXRay,
  onOpenCodeForOp,
  onToggleInspector,
  onRetry,
}) => {
  const [boundFilter, setBoundFilter] = useState<'all' | 'compute' | 'memory' | 'comm' | 'launch'>('all');
  const [opQuery, setOpQuery] = useState<string>('');
  const [sortBy, setSortBy] = useState<'time' | 'flops' | 'hbm' | 'comm'>('time');
  const [nonFlopExpanded, setNonFlopExpanded] = useState<boolean>(false);
  const [hoveredRow, setHoveredRow] = useState<FlatOpRow | null>(null);
  const [clusterPopover, setClusterPopover] = useState<ClusterPopoverState | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);
  const [pinsOpen, setPinsOpen] = useState(false);
  const [pinsPos, setPinsPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const pinsBtnRef = useRef<HTMLButtonElement | null>(null);
  const pinsPopRef = useRef<HTMLDivElement | null>(null);
  const clusterRef = useRef<HTMLDivElement | null>(null);
  const opSearchRef = useRef<HTMLInputElement | null>(null);
  const tableBodyRef = useRef<HTMLTableSectionElement | null>(null);

  // `/` shortcut focuses operator search on Tab 2
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable ||
          target.closest('.cm-editor'))
      ) {
        return;
      }
      if (e.key === '/') {
        e.preventDefault();
        opSearchRef.current?.focus();
        opSearchRef.current?.select();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Scroll newly selected op row into view in the Operator Bottlenecks table
  useEffect(() => {
    if (!selectedExecOpId || !tableBodyRef.current) return;
    const rowEl = tableBodyRef.current.querySelector<HTMLElement>(
      `[data-op-id="${CSS.escape(selectedExecOpId)}"]`
    );
    rowEl?.scrollIntoView({ block: 'nearest' });
  }, [selectedExecOpId]);

  // Dismiss cluster popover on evalResult change or Escape/outside click
  useEffect(() => {
    setClusterPopover(null);
  }, [evalResult]);

  useEffect(() => {
    if (!clusterPopover) return;
    const onDown = (e: MouseEvent) => {
      if (clusterRef.current?.contains(e.target as Node)) return;
      setClusterPopover(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setClusterPopover(null);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [clusterPopover]);

  useEffect(() => {
    if (!pinsOpen) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (pinsPopRef.current?.contains(target) || pinsBtnRef.current?.contains(target)) return;
      setPinsOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinsOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [pinsOpen]);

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
          shardingLabel =
            shard.ep_divisor > 1
              ? `EP${shard.ep_divisor}${shard.tp_divisor > 1 ? `·TP${shard.tp_divisor}` : ''}`
              : `${
                  shard.rule === 'col_parallel'
                    ? 'Col'
                    : shard.rule === 'row_parallel'
                    ? 'Row'
                    : shard.rule
                } /${shard.divisor}`;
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

  const trimmedOpQuery = opQuery.trim().toLowerCase();

  const matchesOpQuery = useMemo(() => {
    if (!trimmedOpQuery) return () => true;
    return (r: FlatOpRow) => {
      const hay = `${r.op.display_label} ${r.op.role} ${r.op.exec_op_id} ${r.stageLabel} ${r.op.per_rank_shape}`.toLowerCase();
      return hay.includes(trimmedOpQuery);
    };
  }, [trimmedOpQuery]);

  const filteredRows = useMemo(() => {
    const base = flatRows.filter(
      (r) => (boundFilter === 'all' || r.op.bound_by === boundFilter) && matchesOpQuery(r)
    );
    return [...base].sort((a, b) => {
      if (sortBy === 'flops') return b.totalFlops - a.totalFlops;
      if (sortBy === 'hbm') return b.totalHbmBytes - a.totalHbmBytes;
      if (sortBy === 'comm') return b.totalCommBytes - a.totalCommBytes;
      return b.totalTimeMs - a.totalTimeMs;
    });
  }, [flatRows, boundFilter, matchesOpQuery, sortBy]);

  // Top-5 bottleneck contributors across the full step (for Step Breakdown card)
  const topContributors = useMemo(
    () => [...flatRows].sort((a, b) => b.totalTimeMs - a.totalTimeMs).slice(0, 5),
    [flatRows]
  );

  // Split ops into FLOP Roofline scatter ops vs Non-FLOP Collective / Launch strip ops
  const roofOps = useMemo(
    () =>
      flatRows
        .filter((r) => r.op.flops > 0 && r.op.arithmetic_intensity > 0 && r.op.attained_tflops > 0)
        // Largest-radius-first z-order so small dots render ON TOP and remain clickable!
        .sort((a, b) => b.pctStep - a.pctStep),
    [flatRows]
  );

  const nonFlopOps = useMemo(
    () =>
      flatRows
        .filter(
          (r) =>
            r.totalTimeMs > 0 &&
            (r.op.flops <= 0 || r.op.arithmetic_intensity <= 0 || r.op.attained_tflops <= 0) &&
            matchesOpQuery(r)
        )
        .sort((a, b) => b.pctStep - a.pctStep),
    [flatRows, matchesOpQuery]
  );

  const hbmBwTbs = (hardwareSpec?.hbm_bw_gbps ?? 8000) / 1000;
  const ceilings = useMemo(
    () =>
      [
        { label: 'FP4', peak: hardwareSpec?.peak_tflops?.fp4 ?? 9000, color: '#7c3aed' },
        { label: 'FP8', peak: hardwareSpec?.peak_tflops?.fp8 ?? 4500, color: '#2563eb' },
        { label: 'BF16', peak: hardwareSpec?.peak_tflops?.bf16 ?? 2250, color: '#0f766e' },
      ].filter((c) => c.peak > 0),
    [hardwareSpec]
  );

  // Dynamic default Roofline domain so low-AI ops NEVER silently clamp to the wall
  const defaultRoofDomain: LogDomain = useMemo(() => {
    let xMin = -1;
    let xMax = 4;
    let yMin = 0;
    let yMax = Math.max(4.15, Math.log10(Math.max(100, ...(ceilings.map((c) => c.peak) || [9000]))) + 0.2);
    for (const r of roofOps) {
      const lx = Math.log10(Math.max(1e-4, r.op.arithmetic_intensity));
      const ly = Math.log10(Math.max(1e-3, r.op.attained_tflops));
      if (lx - 0.25 < xMin) xMin = Math.max(-3, Math.floor((lx - 0.2) * 2) / 2);
      if (lx + 0.25 > xMax) xMax = Math.min(5.5, Math.ceil((lx + 0.2) * 2) / 2);
      if (ly - 0.25 < yMin) yMin = Math.max(-2, Math.floor((ly - 0.2) * 2) / 2);
      if (ly + 0.25 > yMax) yMax = Math.ceil((ly + 0.2) * 2) / 2;
    }
    return { xMin, xMax, yMin, yMax };
  }, [roofOps, ceilings]);

  const innerW = ROOF_LAYOUT.width - ROOF_LAYOUT.padL - ROOF_LAYOUT.padR;
  const innerH = ROOF_LAYOUT.height - ROOF_LAYOUT.padT - ROOF_LAYOUT.padB;

  const viewport = useLogPlotViewport({
    layout: ROOF_LAYOUT,
    defaultDomain: defaultRoofDomain,
    resetKey: `${evalResult?.model_id ?? ''}:${deployment.hardwareId}:${whatIf.execMode}`,
    onViewportChange: () => setClusterPopover(null),
  });

  // Top-4 bottleneck (or search-matched) op auto-labels (collision-checked)
  const topOpLabels = useMemo(() => {
    const placed: { id: string; x: number; y: number; text: string; color: string }[] = [];
    const candidates = trimmedOpQuery ? roofOps.filter(matchesOpQuery) : roofOps.slice(0, 8);
    for (const row of candidates) {
      if (placed.length >= 4) break;
      const cx = viewport.toSvgX(row.op.arithmetic_intensity);
      const cy = viewport.toSvgY(row.op.attained_tflops);
      if (
        cx < ROOF_LAYOUT.padL + 8 ||
        cx > ROOF_LAYOUT.padL + innerW - 8 ||
        cy < ROOF_LAYOUT.padT + 12 ||
        cy > ROOF_LAYOUT.padT + innerH - 8
      ) {
        continue;
      }
      const r = Math.max(3.5, Math.min(12, 3 + Math.sqrt(row.pctStep) * 1.4));
      const ly = cy - r - 4;
      const overlaps = placed.some((p) => Math.abs(p.x - cx) < 68 && Math.abs(p.y - ly) < 12);
      if (!overlaps) {
        const shortName =
          row.op.display_label.length > 16
            ? `${row.op.display_label.slice(0, 15)}…`
            : row.op.display_label;
        placed.push({
          id: row.op.exec_op_id,
          x: cx,
          y: ly,
          text: `${shortName} (${row.pctStep.toFixed(0)}%)`,
          color: boundColor(row.op.bound_by).text,
        });
      }
    }
    return placed;
  }, [roofOps, trimmedOpQuery, matchesOpQuery, viewport.toSvgX, viewport.toSvgY, innerW, innerH]);

  const handleRoofDotClick = (e: React.MouseEvent, clickedRow: FlatOpRow) => {
    e.stopPropagation();
    if (viewport.consumeDidDrag()) return;
    const cx = viewport.toSvgX(clickedRow.op.arithmetic_intensity);
    const cy = viewport.toSvgY(clickedRow.op.attained_tflops);
    // Find all ops within 8px SVG radius of the clicked dot
    const nearby = roofOps
      .filter((r) => {
        const rx = viewport.toSvgX(r.op.arithmetic_intensity);
        const ry = viewport.toSvgY(r.op.attained_tflops);
        return Math.hypot(rx - cx, ry - cy) <= 8;
      })
      .sort((a, b) => b.pctStep - a.pctStep);

    if (nearby.length >= 2) {
      setClusterPopover({ svgX: cx, svgY: cy, rows: nearby });
    } else {
      setClusterPopover(null);
      onSelectOp(clickedRow.op);
    }
  };

  const handleCopyCli = async () => {
    if (!evalResult) return;
    const cmd = buildPerfCliCommand({
      modelId: evalResult.model_id,
      hardwareId: evalResult.hardware_id,
      engine: evalResult.engine,
      parallel: evalResult.parallel,
      workload: evalResult.workload,
    });
    const ok = await copyToClipboard(cmd);
    if (ok) {
      setCopiedCli(true);
      window.setTimeout(() => setCopiedCli(false), 1800);
    }
  };

  const cap = evalResult?.capacity ?? null;
  const step = evalResult?.step ?? null;
  const fd = evalResult?.fusion_delta ?? null;
  const refusal = evalResult?.refusal ?? null;
  const domBound = step?.dominant_bound ?? 'zero';
  const domBc = boundColor(domBound);

  const togglePinsMenu = () => {
    if (!pinsOpen && pinsBtnRef.current) {
      const rect = pinsBtnRef.current.getBoundingClientRect();
      const popW = 310;
      const clampedLeft = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left));
      setPinsPos({ top: rect.bottom + 6, left: clampedLeft });
    }
    setPinsOpen((v) => !v);
  };

  return (
    <div
      data-testid="perf-profiler-view"
      className="h-full w-full flex flex-col min-h-0 overflow-hidden bg-[var(--bg-canvas)]"
    >
      {/* Persistent 36px Tab-Local Operating-Point Bar */}
      <div
        data-testid="perf-local-bar"
        className="h-9 px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]/85 flex items-center justify-between gap-2 shrink-0 select-none overflow-x-auto"
      >
        <div className="flex items-center gap-1.5 shrink-0">
          {/* Breadcrumb back to Pareto */}
          <button
            type="button"
            onClick={onBackToPareto}
            className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-[11px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] inline-flex items-center gap-1 transition-colors"
            title="Return to Sweep & Pareto (1)"
          >
            <ArrowLeft className="w-3 h-3" />
            <span>Pareto</span>
          </button>

          {/* Pinned Points 1-click A/B Switcher */}
          {pinnedPts.length > 0 && (
            <>
              <button
                ref={pinsBtnRef}
                type="button"
                data-testid="perf-pinned-switcher"
                onClick={togglePinsMenu}
                className="h-6 px-2 rounded border border-[var(--accent-blue)]/40 bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] text-[11px] font-medium inline-flex items-center gap-1 hover:opacity-90"
                title="Switch between pinned Pareto operating points"
              >
                <Pin className="w-3 h-3" />
                <span>Pinned ({pinnedPts.length})</span>
                <ChevronDown className="w-3 h-3" />
              </button>

              {pinsOpen && (
                <div
                  ref={pinsPopRef}
                  style={{ top: pinsPos.top, left: pinsPos.left }}
                  className="fixed z-50 w-[310px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-xl p-2 space-y-1"
                >
                  <div className="px-1.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] flex items-center justify-between">
                    <span>Pinned Pareto Configs</span>
                    <button
                      type="button"
                      onClick={() => {
                        setPinsOpen(false);
                        onBackToPareto();
                      }}
                      className="text-[var(--accent-blue)] normal-case font-medium hover:underline"
                    >
                      Manage in Sweep
                    </button>
                  </div>
                  {pinnedPts.map((pt) => (
                    <button
                      key={pinCompositeKey(pt)}
                      type="button"
                      onClick={() => {
                        onApplyPinnedPoint(pt);
                        setPinsOpen(false);
                      }}
                      className="w-full text-left px-2 py-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] hover:border-[var(--border-strong)] transition-colors space-y-0.5"
                    >
                      <div className="flex items-center justify-between text-[11px] font-mono-code">
                        <strong className="text-[var(--ink-primary)]">
                          {pt.hardware_id.toUpperCase()} · {pt.strategy_label} ({pt.total_gpus}G)
                        </strong>
                        <span className="text-[10px] uppercase text-[var(--ink-muted)]">{pt.engine}</span>
                      </div>
                      <div className="flex items-center justify-between text-[10.5px] font-mono-code text-[var(--ink-secondary)]">
                        <span>
                          B={pt.batch_size} · {pt.phase === 'decode' ? `KV=${pt.kv_len}` : `S=${pt.seq_len}`}
                        </span>
                        <span className="text-[var(--ink-primary)] font-semibold">
                          {(pt.tpot_ms ?? pt.ttft_ms ?? pt.t_step_ms).toFixed(2)}ms · {pt.tok_s_per_gpu.toFixed(0)} tok/s/G
                        </span>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </>
          )}

          <div className="w-px h-4 bg-[var(--border-hairline)] mx-0.5" />

          {/* Target Hardware */}
          <div className="inline-flex items-center gap-1">
            <Cpu className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
            <select
              aria-label="Hardware"
              data-testid="perf-hw-select"
              value={deployment.hardwareId}
              onChange={(e) => onChangeDeployment({ ...deployment, hardwareId: e.target.value })}
              className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] text-[11px] font-medium focus:outline-none focus:border-[var(--accent-blue)] cursor-pointer"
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
          </div>

          {/* Strategy Popover (Presets + Custom TP/EP/PP/SP) */}
          <StrategyPopover
            parallel={deployment.parallel}
            isMoE={isMoE}
            onChange={(parallel) => onChangeDeployment({ ...deployment, parallel })}
          />

          {/* Operating Point B / S|KV / Prefix */}
          <div className="flex items-center gap-2 font-mono-code bg-[var(--bg-surface)] border border-[var(--border-hairline)] rounded px-2 h-6">
            <BufferedNumberControl
              label="B"
              title="Global batch size"
              value={whatIf.batchSize}
              min={1}
              max={1024}
              widthClass="w-8"
              presets={BATCH_PRESETS}
              onCommit={(batchSize) => onWhatIfChange({ ...whatIf, batchSize })}
            />
            <span className="text-[var(--border-strong)]">|</span>
            {whatIf.execMode === 'prefill' ? (
              <>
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
                <span className="text-[var(--border-strong)]">|</span>
                <BufferedNumberControl
                  label="Prefix"
                  title="Cached prefix tokens (skipped during prefill compute)"
                  value={deployment.prefixLen}
                  min={0}
                  max={Math.max(0, whatIf.seqLen - 1)}
                  widthClass="w-10"
                  presets={PREFIX_PRESETS}
                  onCommit={(prefixLen) => onChangeDeployment({ ...deployment, prefixLen })}
                />
              </>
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
        </div>

        {/* Right: Live KPI Pill + Copy CLI + Inspector Toggle */}
        <div className="flex items-center gap-1.5 shrink-0">
          {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-blue)]" />}
          {refusal ? (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#fef2f2] border border-[#fecaca] text-[#991b1b] text-[10.5px] font-mono-code font-semibold">
              <AlertTriangle className="w-3 h-3" />
              {refusal.code.toUpperCase()}
            </span>
          ) : step && cap ? (
            <span className="hidden lg:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10.5px] font-mono-code">
              <strong className="text-[var(--ink-primary)]">
                {step.tpot_ms != null
                  ? `TPOT ${step.tpot_ms.toFixed(2)}ms`
                  : `TTFT ${(step.ttft_ms ?? step.t_step_s * 1e3).toFixed(1)}ms`}
              </strong>
              <span className="text-[var(--ink-muted)]">·</span>
              <span className="text-[var(--ink-secondary)]">HBM {cap.utilization_pct.toFixed(0)}%</span>
              <span
                className="px-1.5 py-[1px] rounded text-[9px] font-semibold uppercase"
                style={{ background: domBc.bg, color: domBc.text }}
              >
                {domBound}
              </span>
            </span>
          ) : null}

          <button
            type="button"
            onClick={handleCopyCli}
            disabled={!evalResult}
            className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-secondary)] inline-flex items-center gap-1 disabled:opacity-40"
            title="Copy exact reproducible hf-explorer perf CLI command"
          >
            {copiedCli ? <Check className="w-3 h-3 text-[#0f766e]" /> : <Terminal className="w-3 h-3" />}
            <span>{copiedCli ? 'Copied' : 'Copy CLI'}</span>
          </button>

          <button
            type="button"
            data-testid="perf-inspector-toggle"
            onClick={onToggleInspector}
            className={`h-6 px-2 rounded border text-[11px] font-medium inline-flex items-center gap-1 transition-colors ${
              inspectorOpen
                ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
            }`}
            title="Toggle contextual Op SoL | HF Source drawer (])"
          >
            <PanelRight className="w-3 h-3" />
            <span>Op SoL</span>
          </button>
        </div>
      </div>

      {/* Main Scrollable Profiler Canvas (@container aware!) */}
      <div className="flex-1 min-h-0 overflow-y-auto @container">
        {error ? (
          <div className="h-full flex items-center justify-center p-6">
            <div className="max-w-md rounded-lg border border-[#fecaca] bg-[#fef2f2] p-4 text-xs text-[#991b1b] space-y-3">
              <div>
                <div className="font-semibold mb-1">Performance Evaluation Error</div>
                <div>{error}</div>
              </div>
              <button
                type="button"
                onClick={onRetry}
                className="px-3 py-1.5 rounded bg-white border border-[#fca5a5] text-[11.5px] font-medium text-[#991b1b] hover:bg-[#fee2e2] inline-flex items-center gap-1.5"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Retry Evaluation</span>
              </button>
            </div>
          </div>
        ) : !evalResult ? (
          <div className="h-full flex items-center justify-center gap-2 text-xs text-[var(--ink-muted)]">
            <Loader2 className="w-4 h-4 animate-spin text-[var(--accent-blue)]" />
            <span>Computing Speed-of-Light projection…</span>
          </div>
        ) : (
          <div className="p-4 space-y-3.5">
            {/* Structured OOM / Legality Refusal Banner with Context-Aware 1-Click Quick-Fix Pills */}
            {evalResult.refusal && cap && (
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
                  {evalResult.refusal.code === 'kv_oom' && (
                    <>
                      {cap.max_decode_batch_total >= 1 && cap.max_decode_batch_total < whatIf.batchSize && (
                        <button
                          type="button"
                          onClick={() =>
                            onWhatIfChange({ ...whatIf, batchSize: cap.max_decode_batch_total })
                          }
                          className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                        >
                          Set B = {cap.max_decode_batch_total} (Max Fit)
                        </button>
                      )}
                      {deployment.kvDtype !== 'fp8_e4m3' && (
                        <button
                          type="button"
                          onClick={() =>
                            onChangeDeployment({ ...deployment, kvDtype: 'fp8_e4m3' })
                          }
                          className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                        >
                          Switch KV → FP8
                        </button>
                      )}
                    </>
                  )}
                  {isMoE && (
                    <>
                      <button
                        type="button"
                        onClick={() =>
                          onChangeDeployment({
                            ...deployment,
                            parallel: {
                              tp_attn: 1,
                              tp_ffn: 1,
                              tp_moe: 1,
                              ep: 8,
                              dp_attn: 8,
                              pp: 1,
                              dp_replicas: 1,
                              sequence_parallel: false,
                              shard_overrides: {},
                            },
                          })
                        }
                        className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                      >
                        Use ADP8·EP8 (8 GPUs)
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          onChangeDeployment({
                            ...deployment,
                            parallel: {
                              tp_attn: 1,
                              tp_ffn: 1,
                              tp_moe: 1,
                              ep: 4,
                              dp_attn: 4,
                              pp: 1,
                              dp_replicas: 1,
                              sequence_parallel: false,
                              shard_overrides: {},
                            },
                          })
                        }
                        className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                      >
                        Use ADP4·EP4 (4 GPUs)
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      onChangeDeployment({
                        ...deployment,
                        parallel: {
                          tp_attn: 8,
                          tp_ffn: 8,
                          tp_moe: 8,
                          ep: 1,
                          dp_attn: 1,
                          pp: 1,
                          dp_replicas: 1,
                          sequence_parallel: false,
                          shard_overrides: {},
                        },
                      })
                    }
                    className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                  >
                    Use TP8 (8 GPUs)
                  </button>
                  {evalResult.hardware_id !== 'mi355x' && (
                    <button
                      type="button"
                      onClick={() => onChangeDeployment({ ...deployment, hardwareId: 'mi355x' })}
                      className="px-2 py-0.5 rounded bg-white border border-[#fca5a5] text-[11px] font-mono-code text-[#991b1b] hover:bg-[#fee2e2]"
                    >
                      Switch to MI355X (288 GB HBM)
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* 4 Executive KPI Cards (@container responsive) */}
            {step && (
              <div className="grid grid-cols-2 @[640px]:grid-cols-4 gap-2.5">
                <div
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
                  title={step.formula}
                >
                  <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
                    {step.tpot_ms != null ? 'TPOT (SoL)' : 'TTFT (SoL)'}
                  </div>
                  <div className="text-[20px] font-semibold font-mono-code text-[var(--ink-primary)] mt-0.5">
                    {(step.tpot_ms ?? step.ttft_ms ?? step.t_step_s * 1e3).toFixed(2)}
                    <span className="text-[11px] font-normal text-[var(--ink-muted)] ml-1">ms</span>
                  </div>
                  <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-0.5">
                    {step.launches_per_step} kernel launches · {evalResult.engine}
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
                    Step AI: {step.arithmetic_intensity.toFixed(1)} FLOPs/B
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
                    Cluster: {step.cluster_tok_s.toFixed(0)} tok/s ({evalResult.total_gpus}G)
                  </div>
                </div>

                <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
                  <div className="text-[10.5px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
                    Dominant Bound
                  </div>
                  <div className="mt-1 flex items-center gap-2">
                    <span
                      className="px-2 py-0.5 rounded text-[12px] font-semibold uppercase tracking-wide"
                      style={{ background: domBc.bg, color: domBc.text }}
                    >
                      {step.dominant_bound}
                    </span>
                    <span className="text-[11px] font-mono-code text-[var(--ink-secondary)]">
                      {(((step.time_by_bound_s[step.dominant_bound] ?? 0) / Math.max(step.t_step_s, 1e-12)) * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="text-[10.5px] text-[var(--ink-secondary)] font-mono-code mt-1">
                    {formatFlops(step.total_flops)} · {formatBytes(step.total_hbm_bytes)}
                  </div>
                </div>
              </div>
            )}

            {/* Segmented Per-Rank HBM Capacity Bar */}
            {cap && (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Per-Rank HBM Budget ({fmtGiB(cap.total_used_bytes)} / {fmtGiB(cap.total_hbm_bytes)} ·{' '}
                    {cap.utilization_pct.toFixed(1)}%)
                  </div>
                  <div className="font-mono-code text-[11px] text-[var(--ink-secondary)] flex flex-wrap items-center gap-3">
                    <span>
                      Max Decode B: <strong className="text-[var(--ink-primary)]">{cap.max_decode_batch_total}</strong>
                    </span>
                    <span>
                      Max Prefill B/rank:{' '}
                      <strong className="text-[var(--ink-primary)]">{cap.max_prefill_batch_per_rank}</strong>
                    </span>
                    <span>
                      KV/req:{' '}
                      <strong className="text-[var(--ink-primary)]">
                        {formatBytes(cap.kv_bytes_per_request_per_rank)}
                      </strong>
                    </span>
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
                  <div
                    style={{ left: '90%' }}
                    className="absolute top-0 bottom-0 w-px bg-[#dc2626] opacity-75"
                    title="90% usable HBM budget (vLLM default)"
                  />
                </div>
                <div className="flex flex-wrap items-center gap-4 text-[10.5px] font-mono-code text-[var(--ink-secondary)]">
                  <span className="inline-flex items-center gap-1">
                    <i className="w-2 h-2 rounded-xs bg-[#2563eb]" />
                    Weights {fmtGiB(cap.resident_weight_bytes)}
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <i className="w-2 h-2 rounded-xs bg-[#0f766e]" />
                    KV {fmtGiB(cap.kv_cache_bytes)}
                  </span>
                  {cap.recurrent_state_bytes > 0 && (
                    <span className="inline-flex items-center gap-1">
                      <i className="w-2 h-2 rounded-xs bg-[#0e7490]" />
                      SSM {fmtGiB(cap.recurrent_state_bytes)}
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1">
                    <i className="w-2 h-2 rounded-xs bg-[#d97706]" />
                    Act Peak {fmtGiB(cap.activation_peak_bytes)}
                  </span>
                  <span className="text-[var(--ink-muted)]">
                    Headroom {fmtGiB(Math.max(0, cap.free_headroom_bytes))}
                  </span>
                </div>
              </div>
            )}

            {/* Middle Split (@[920px]:grid-cols-2): Zoomable Roofline + Waterfall & A/B Fusion Delta */}
            {step && (
              <div className="grid grid-cols-1 @[920px]:grid-cols-2 gap-3">
                {/* Left: Zoomable Log-Log Hardware Roofline + Non-FLOP Comm/Launch Strip */}
                <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 flex flex-col gap-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[12px] font-semibold text-[var(--ink-primary)]">
                        Hardware SoL Roofline ({evalResult.hardware_name})
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-[9.5px] font-mono-code text-[var(--ink-muted)] mt-0.5">
                        {(['compute', 'memory', 'comm', 'launch'] as const).map((k) => (
                          <span key={k} className="inline-flex items-center gap-1 capitalize">
                            <i className="w-2 h-2 rounded-full" style={{ background: boundColor(k).hex }} />
                            {k}
                          </span>
                        ))}
                        <span>· Area ∝ % step</span>
                      </div>
                    </div>

                    {/* Roofline Zoom Toolbar */}
                    <div className="inline-flex items-center rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-0.5">
                      <button
                        type="button"
                        onClick={viewport.zoomIn}
                        className="p-1 rounded hover:bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        title="Zoom in"
                        aria-label="Zoom in Roofline"
                      >
                        <Plus className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={viewport.zoomOut}
                        className="p-1 rounded hover:bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        title="Zoom out"
                        aria-label="Zoom out Roofline"
                      >
                        <Minus className="w-3 h-3" />
                      </button>
                      <div className="w-px h-3 bg-[var(--border-hairline)] mx-0.5" />
                      <button
                        type="button"
                        onClick={() => viewport.setMode('box')}
                        className={`px-1.5 py-0.5 rounded text-[10px] font-medium inline-flex items-center gap-0.5 ${
                          viewport.mode === 'box'
                            ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                            : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                        }`}
                        title="Marquee box-zoom into dense op clusters"
                      >
                        <Crosshair className="w-2.5 h-2.5" />
                        <span>Box</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => viewport.setMode('pan')}
                        className={`px-1.5 py-0.5 rounded text-[10px] font-medium inline-flex items-center gap-0.5 ${
                          viewport.mode === 'pan'
                            ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                            : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                        }`}
                        title="Drag to pan (or Shift+drag in Box mode)"
                      >
                        <Hand className="w-2.5 h-2.5" />
                        <span>Pan</span>
                      </button>
                      <div className="w-px h-3 bg-[var(--border-hairline)] mx-0.5" />
                      <button
                        type="button"
                        onClick={() =>
                          viewport.fitToPoints(
                            roofOps.map((r) => r.op.arithmetic_intensity),
                            roofOps.map((r) => r.op.attained_tflops)
                          )
                        }
                        className="px-1.5 py-0.5 rounded text-[10px] text-[var(--ink-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--ink-primary)] inline-flex items-center gap-0.5"
                        title="Zoom tightly to plotted operators"
                      >
                        <Maximize2 className="w-2.5 h-2.5" />
                        <span>Fit</span>
                      </button>
                      {viewport.isZoomed && (
                        <button
                          type="button"
                          onClick={viewport.reset}
                          className="px-1.5 py-0.5 rounded text-[10px] text-[var(--accent-blue)] font-medium hover:bg-[var(--bg-surface)] inline-flex items-center gap-0.5"
                          title="Reset Roofline zoom"
                        >
                          <RotateCcw className="w-2.5 h-2.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Roofline SVG + Overlapping-Dot Cluster Picker */}
                  <div className="relative">
                    <svg
                      ref={viewport.svgRef}
                      viewBox={`0 0 ${ROOF_LAYOUT.width} ${ROOF_LAYOUT.height}`}
                      className={`w-full h-auto select-none touch-none ${
                        viewport.mode === 'pan'
                          ? viewport.isDragging
                            ? 'cursor-grabbing'
                            : 'cursor-grab'
                          : 'cursor-crosshair'
                      }`}
                      {...viewport.handlers}
                    >
                      <defs>
                        <clipPath id="roofline-plot-clip">
                          <rect
                            x={ROOF_LAYOUT.padL}
                            y={ROOF_LAYOUT.padT}
                            width={innerW}
                            height={innerH}
                          />
                        </clipPath>
                      </defs>

                      {/* Gridlines & Stride-Based Log Ticks */}
                      {viewport.xTicks.map((val) => {
                        const x = viewport.toSvgX(val);
                        if (x < ROOF_LAYOUT.padL - 1 || x > ROOF_LAYOUT.padL + innerW + 1) return null;
                        return (
                          <g key={`rgx-${val}`}>
                            <line
                              x1={x}
                              y1={ROOF_LAYOUT.padT}
                              x2={x}
                              y2={ROOF_LAYOUT.padT + innerH}
                              stroke="var(--border-hairline)"
                              strokeDasharray="2 2"
                            />
                            <text
                              x={x}
                              y={ROOF_LAYOUT.padT + innerH + 13}
                              textAnchor="middle"
                              fontSize="9"
                              fill="var(--ink-muted)"
                              className="font-mono-code"
                            >
                              {formatLogTick(val)}
                            </text>
                          </g>
                        );
                      })}
                      {viewport.yTicks.map((val) => {
                        const y = viewport.toSvgY(val);
                        if (y < ROOF_LAYOUT.padT - 1 || y > ROOF_LAYOUT.padT + innerH + 1) return null;
                        return (
                          <g key={`rgy-${val}`}>
                            <line
                              x1={ROOF_LAYOUT.padL}
                              y1={y}
                              x2={ROOF_LAYOUT.padL + innerW}
                              y2={y}
                              stroke="var(--border-hairline)"
                              strokeDasharray="2 2"
                            />
                            <text
                              x={ROOF_LAYOUT.padL - 5}
                              y={y + 3}
                              textAnchor="end"
                              fontSize="9"
                              fill="var(--ink-muted)"
                              className="font-mono-code"
                            >
                              {formatLogTick(val)}
                            </text>
                          </g>
                        );
                      })}

                      {/* Clipped Roofline Curves, Ridge Guides, Scatter Dots & Labels */}
                      <g clipPath="url(#roofline-plot-clip)">
                        {ceilings.map((c) => {
                          const ridgeAi = c.peak / Math.max(0.01, hbmBwTbs);
                          const xLowVal = 10 ** (viewport.domain.xMin - 0.5);
                          const xHiVal = 10 ** (viewport.domain.xMax + 0.5);
                          const x0 = viewport.toSvgX(xLowVal);
                          const y0 = viewport.toSvgY(xLowVal * hbmBwTbs);
                          const xr = viewport.toSvgX(ridgeAi);
                          const yr = viewport.toSvgY(c.peak);
                          const xEnd = viewport.toSvgX(xHiVal);
                          return (
                            <g key={c.label}>
                              {/* Ridge vertical guide */}
                              <line
                                x1={xr}
                                y1={yr}
                                x2={xr}
                                y2={ROOF_LAYOUT.padT + innerH}
                                stroke={c.color}
                                strokeWidth={0.8}
                                strokeOpacity={0.28}
                                strokeDasharray="3 3"
                              />
                              <polyline
                                fill="none"
                                stroke={c.color}
                                strokeWidth={1.5}
                                strokeOpacity={0.75}
                                points={`${x0},${y0} ${xr},${yr} ${xEnd},${yr}`}
                              />
                              <text
                                x={Math.min(ROOF_LAYOUT.padL + innerW - 4, Math.max(ROOF_LAYOUT.padL + 60, xr + 4))}
                                y={yr - 3}
                                textAnchor="start"
                                fontSize="8"
                                fill={c.color}
                                className="font-mono-code font-semibold pointer-events-none"
                              >
                                {c.label} {c.peak} TF (AI {ridgeAi.toFixed(0)})
                              </text>
                            </g>
                          );
                        })}

                        {/* Scatter Dots (sorted largest-radius-first; dims non-matches when searching) */}
                        {roofOps.map((row) => {
                          const cx = viewport.toSvgX(row.op.arithmetic_intensity);
                          const cy = viewport.toSvgY(row.op.attained_tflops);
                          const r = Math.max(3.5, Math.min(12, 3 + Math.sqrt(row.pctStep) * 1.4));
                          const isSel = row.op.exec_op_id === selectedExecOpId;
                          const isMatch = matchesOpQuery(row);
                          const color = boundColor(row.op.bound_by).hex;
                          const opacity = isSel
                            ? 0.98
                            : trimmedOpQuery
                            ? isMatch
                              ? 0.94
                              : 0.14
                            : 0.74;
                          return (
                            <circle
                              key={row.op.exec_op_id}
                              cx={cx}
                              cy={cy}
                              r={r}
                              fill={color}
                              fillOpacity={opacity}
                              stroke={
                                isSel
                                  ? 'var(--ink-primary)'
                                  : trimmedOpQuery && isMatch
                                  ? 'var(--ink-primary)'
                                  : '#ffffff'
                              }
                              strokeWidth={isSel ? 2.2 : trimmedOpQuery && isMatch ? 1.5 : 1}
                              className="cursor-pointer"
                              onMouseEnter={() => setHoveredRow(row)}
                              onMouseLeave={() => setHoveredRow(null)}
                              onClick={(e) => handleRoofDotClick(e, row)}
                            />
                          );
                        })}

                        {/* Top-4 Bottleneck Auto-Labels */}
                        {topOpLabels.map((lbl) => (
                          <text
                            key={`rlbl-${lbl.id}`}
                            x={lbl.x}
                            y={lbl.y}
                            textAnchor="middle"
                            fontSize="8"
                            fill={lbl.color}
                            className="font-mono-code font-semibold pointer-events-none"
                          >
                            {lbl.text}
                          </text>
                        ))}

                        {/* Marquee Box */}
                        {viewport.marquee && (
                          <rect
                            x={viewport.marquee.x}
                            y={viewport.marquee.y}
                            width={viewport.marquee.width}
                            height={viewport.marquee.height}
                            fill="var(--accent-blue)"
                            fillOpacity={0.14}
                            stroke="var(--accent-blue)"
                            strokeWidth={1.2}
                            strokeDasharray="3 2"
                          />
                        )}
                      </g>

                      {/* Axes Frame */}
                      <line
                        x1={ROOF_LAYOUT.padL}
                        y1={ROOF_LAYOUT.padT + innerH}
                        x2={ROOF_LAYOUT.padL + innerW}
                        y2={ROOF_LAYOUT.padT + innerH}
                        stroke="var(--border-strong)"
                      />
                      <line
                        x1={ROOF_LAYOUT.padL}
                        y1={ROOF_LAYOUT.padT}
                        x2={ROOF_LAYOUT.padL}
                        y2={ROOF_LAYOUT.padT + innerH}
                        stroke="var(--border-strong)"
                      />

                      {/* Axis Titles */}
                      <text
                        x={ROOF_LAYOUT.padL + innerW / 2}
                        y={ROOF_LAYOUT.height - 4}
                        textAnchor="middle"
                        fontSize="9.5"
                        fill="var(--ink-secondary)"
                      >
                        Arithmetic Intensity (FLOPs / Byte)
                      </text>
                      <text
                        x={11}
                        y={ROOF_LAYOUT.padT + innerH / 2}
                        textAnchor="middle"
                        fontSize="9.5"
                        fill="var(--ink-secondary)"
                        transform={`rotate(-90, 11, ${ROOF_LAYOUT.padT + innerH / 2})`}
                      >
                        Attained TFLOP/s
                      </text>
                    </svg>

                    {/* Overlapping-Dot Cluster Picker Popover */}
                    {clusterPopover && (
                      <div
                        ref={clusterRef}
                        data-testid="roofline-cluster-picker"
                        style={{
                          left: `${Math.min(62, Math.max(4, (clusterPopover.svgX / ROOF_LAYOUT.width) * 100))}%`,
                          top: `${Math.min(58, Math.max(6, (clusterPopover.svgY / ROOF_LAYOUT.height) * 100))}%`,
                        }}
                        className="absolute z-30 w-60 max-h-48 overflow-y-auto rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-xl p-1.5 space-y-1"
                      >
                        <div className="flex items-center justify-between px-1.5 pb-1 border-b border-[var(--border-hairline)] text-[10px] font-semibold text-[var(--ink-muted)]">
                          <span>{clusterPopover.rows.length} overlapping ops — pick one</span>
                          <button
                            type="button"
                            onClick={() => setClusterPopover(null)}
                            className="p-0.5 hover:text-[var(--ink-primary)]"
                            aria-label="Close cluster picker"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </div>
                        {clusterPopover.rows.map((r) => {
                          const bc = boundColor(r.op.bound_by);
                          return (
                            <button
                              key={r.op.exec_op_id}
                              type="button"
                              onClick={() => {
                                setClusterPopover(null);
                                onSelectOp(r.op);
                              }}
                              className="w-full text-left px-1.5 py-1 rounded hover:bg-[var(--bg-hover)] flex items-center justify-between gap-2 text-[10.5px]"
                            >
                              <span className="inline-flex items-center gap-1.5 min-w-0">
                                <i className="w-2 h-2 rounded-full shrink-0" style={{ background: bc.hex }} />
                                <span className="truncate font-medium text-[var(--ink-primary)]">
                                  {r.op.display_label}
                                </span>
                              </span>
                              <span className="font-mono-code text-[10px] text-[var(--ink-secondary)] shrink-0">
                                {r.pctStep.toFixed(1)}% · AI {r.op.arithmetic_intensity.toFixed(1)}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Collapsible Compact Non-FLOP Collective / Launch Bar */}
                  {nonFlopOps.length > 0 && (
                    <div
                      data-testid="roofline-nonflop-strip"
                      className="rounded bg-[var(--bg-chrome)] border border-[var(--border-hairline)] overflow-hidden"
                    >
                      <div className="px-2 py-1 flex items-center justify-between gap-2 text-[10px]">
                        <button
                          type="button"
                          onClick={() => setNonFlopExpanded((v) => !v)}
                          className="inline-flex items-center gap-1 font-semibold text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] shrink-0"
                        >
                          {nonFlopExpanded ? (
                            <ChevronDown className="w-3 h-3" />
                          ) : (
                            <ChevronRight className="w-3 h-3" />
                          )}
                          <span>Non-FLOP Ops ({nonFlopOps.length})</span>
                          <span className="font-mono-code font-normal text-[var(--ink-muted)]">
                            · {nonFlopOps.reduce((s, r) => s + r.pctStep, 0).toFixed(1)}%
                          </span>
                        </button>

                        {!nonFlopExpanded && (
                          <div className="flex items-center gap-1 min-w-0 overflow-hidden">
                            {nonFlopOps.slice(0, 2).map((row) => {
                              const bc = boundColor(row.op.bound_by);
                              const isSel = row.op.exec_op_id === selectedExecOpId;
                              return (
                                <button
                                  key={row.op.exec_op_id}
                                  type="button"
                                  onClick={() => onSelectOp(row.op)}
                                  className={`px-1.5 py-[1px] rounded border text-[9.5px] font-mono-code inline-flex items-center gap-1 truncate max-w-[130px] ${
                                    isSel
                                      ? 'border-[var(--ink-primary)] ring-1 ring-[var(--ink-primary)]'
                                      : 'border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                                  }`}
                                  style={{ background: bc.bg, color: bc.text }}
                                  title={`${row.op.display_label}: ${row.totalTimeMs.toFixed(3)}ms (${row.pctStep.toFixed(1)}%)`}
                                >
                                  <span className="truncate font-semibold">{row.op.display_label}</span>
                                  <span className="shrink-0">{row.pctStep.toFixed(1)}%</span>
                                </button>
                              );
                            })}
                            {nonFlopOps.length > 2 && (
                              <button
                                type="button"
                                onClick={() => setNonFlopExpanded(true)}
                                className="px-1.5 py-[1px] rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[9.5px] font-mono-code text-[var(--ink-muted)] hover:text-[var(--ink-primary)] shrink-0"
                              >
                                +{nonFlopOps.length - 2}
                              </button>
                            )}
                          </div>
                        )}
                      </div>

                      {nonFlopExpanded && (
                        <div className="border-t border-[var(--border-hairline)] max-h-[116px] overflow-y-auto divide-y divide-[var(--border-hairline)]/60">
                          {nonFlopOps.map((row) => {
                            const bc = boundColor(row.op.bound_by);
                            const isSel = row.op.exec_op_id === selectedExecOpId;
                            return (
                              <button
                                key={row.op.exec_op_id}
                                type="button"
                                onClick={() => onSelectOp(row.op)}
                                className={`w-full px-2.5 py-1 flex items-center justify-between gap-2 text-left text-[10.5px] transition-colors ${
                                  isSel
                                    ? 'bg-[var(--accent-blue-soft)]'
                                    : 'hover:bg-[var(--bg-hover)]'
                                }`}
                              >
                                <span className="inline-flex items-center gap-1.5 min-w-0">
                                  <i className="w-2 h-2 rounded-full shrink-0" style={{ background: bc.hex }} />
                                  <span className="truncate font-medium text-[var(--ink-primary)]">
                                    {row.op.display_label}
                                  </span>
                                  {row.repeatCount > 1 && (
                                    <span className="font-mono-code text-[9.5px] text-[var(--ink-muted)] shrink-0">
                                      ×{row.repeatCount}
                                    </span>
                                  )}
                                </span>
                                <span className="font-mono-code text-[10px] text-[var(--ink-secondary)] shrink-0">
                                  {row.totalTimeMs.toFixed(3)}ms ({row.pctStep.toFixed(1)}%)
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Compact Hover Readout */}
                  <div className="min-h-[24px] px-2 py-1 rounded bg-[var(--bg-subtle)] text-[10px] font-mono-code text-[var(--ink-secondary)] truncate">
                    {hoveredRow ? (
                      <>
                        <strong className="text-[var(--ink-primary)]">{hoveredRow.op.display_label}</strong>{' '}
                        ({hoveredRow.pctStep.toFixed(1)}% · {hoveredRow.totalTimeMs.toFixed(3)}ms · AI{' '}
                        {hoveredRow.op.arithmetic_intensity.toFixed(1)}) — Click dot for full formula &amp; fusion lineage
                      </>
                    ) : (
                      <span className="text-[var(--ink-muted)] font-sans">
                        Drag box to zoom dense clusters · Click any dot or non-FLOP pill to open the Op SoL Inspector.
                      </span>
                    )}
                  </div>
                </div>

                {/* Right: Step Breakdown Waterfall + Top-5 Contributors + HBM Traffic Mix + Fusion Delta */}
                <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 flex flex-col gap-3">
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
                    <div className="grid grid-cols-2 @[440px]:grid-cols-4 gap-2 text-[11px] font-mono-code">
                      {(['compute', 'memory', 'comm', 'launch'] as const).map((k) => {
                        const v = step.time_by_bound_s[k] ?? 0;
                        const pct = (v / Math.max(step.t_step_s, 1e-12)) * 100;
                        return (
                          <button
                            key={k}
                            type="button"
                            onClick={() => setBoundFilter((prev) => (prev === k ? 'all' : k))}
                            className={`text-left rounded border px-2 py-1.5 transition-colors ${
                              boundFilter === k
                                ? 'border-[var(--accent-blue)] bg-[var(--accent-blue-soft)]'
                                : 'border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                            }`}
                            title={`Filter operator table to ${k}-bound ops`}
                          >
                            <div className="text-[9.5px] uppercase text-[var(--ink-muted)] flex items-center gap-1">
                              <i className="w-2 h-2 rounded-xs" style={{ background: boundColor(k).hex }} />
                              {k}
                            </div>
                            <div className="font-semibold text-[var(--ink-primary)]">{(v * 1e3).toFixed(2)} ms</div>
                            <div className="text-[10px] text-[var(--ink-muted)]">{pct.toFixed(1)}%</div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Top-5 Critical-Path Operator Contributors (1-click inspect in Op SoL) */}
                  {topContributors.length > 0 && (
                    <div className="space-y-1.5 pt-2 border-t border-[var(--border-hairline)]">
                      <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        <span>Top Bottleneck Operators</span>
                        <span className="font-mono-code">
                          Top {topContributors.length} ={' '}
                          {topContributors.reduce((s, r) => s + r.pctStep, 0).toFixed(0)}% of step
                        </span>
                      </div>
                      <div className="space-y-1">
                        {topContributors.map((row) => {
                          const bc = boundColor(row.op.bound_by);
                          const isSel = row.op.exec_op_id === selectedExecOpId;
                          return (
                            <button
                              key={row.op.exec_op_id}
                              type="button"
                              onClick={() => onSelectOp(row.op)}
                              className={`w-full text-left px-2 py-1 rounded transition-colors ${
                                isSel
                                  ? 'bg-[var(--accent-blue-soft)]'
                                  : 'hover:bg-[var(--bg-hover)]'
                              }`}
                              title={`${row.op.display_label} (${row.op.bound_by}): ${row.totalTimeMs.toFixed(3)} ms — Click to open Op SoL`}
                            >
                              <div className="flex items-center justify-between gap-2 text-[10.5px]">
                                <span className="inline-flex items-center gap-1.5 min-w-0">
                                  <i className="w-2 h-2 rounded-full shrink-0" style={{ background: bc.hex }} />
                                  <span className="truncate font-medium text-[var(--ink-primary)]">
                                    {row.op.display_label}
                                  </span>
                                  {row.repeatCount > 1 && (
                                    <span className="font-mono-code text-[9.5px] text-[var(--ink-muted)] shrink-0">
                                      ×{row.repeatCount}
                                    </span>
                                  )}
                                </span>
                                <span className="font-mono-code text-[10px] text-[var(--ink-secondary)] shrink-0">
                                  <strong className="text-[var(--ink-primary)]">{row.pctStep.toFixed(1)}%</strong>{' '}
                                  ({row.totalTimeMs.toFixed(2)}ms)
                                </span>
                              </div>
                              <div className="mt-0.5 h-1 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                                <div
                                  style={{
                                    width: `${Math.max(2, Math.min(100, row.pctStep))}%`,
                                    background: bc.hex,
                                  }}
                                  className="h-full rounded-full"
                                />
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Step HBM Traffic Mix (Weights | KV | SSM | Act I/O) */}
                  {step.total_hbm_bytes > 0 && (
                    <div className="space-y-1 pt-2 border-t border-[var(--border-hairline)]">
                      <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        <span>Step HBM Traffic Mix</span>
                        <span className="font-mono-code text-[var(--ink-secondary)]">
                          {formatBytes(step.total_hbm_bytes)}
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden flex">
                        {[
                          { label: 'Weights', bytes: step.total_weight_bytes, color: '#2563eb' },
                          { label: 'KV Read', bytes: step.total_kv_bytes, color: '#0f766e' },
                          { label: 'SSM State', bytes: step.total_state_bytes, color: '#0e7490' },
                          { label: 'Act I/O', bytes: step.total_act_io_bytes, color: '#d97706' },
                        ].map((seg) => {
                          const pct = (seg.bytes / Math.max(step.total_hbm_bytes, 1)) * 100;
                          if (pct <= 0.3) return null;
                          return (
                            <div
                              key={seg.label}
                              style={{ width: `${pct}%`, background: seg.color }}
                              title={`${seg.label}: ${formatBytes(seg.bytes)} (${pct.toFixed(1)}%)`}
                            />
                          );
                        })}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[10px] font-mono-code text-[var(--ink-secondary)]">
                        {step.total_weight_bytes > 0 && (
                          <span className="inline-flex items-center gap-1">
                            <i className="w-1.5 h-1.5 rounded-full bg-[#2563eb]" />
                            W {((step.total_weight_bytes / step.total_hbm_bytes) * 100).toFixed(0)}%
                          </span>
                        )}
                        {step.total_kv_bytes > 0 && (
                          <span className="inline-flex items-center gap-1">
                            <i className="w-1.5 h-1.5 rounded-full bg-[#0f766e]" />
                            KV {((step.total_kv_bytes / step.total_hbm_bytes) * 100).toFixed(0)}%
                          </span>
                        )}
                        {step.total_state_bytes > 0 && (
                          <span className="inline-flex items-center gap-1">
                            <i className="w-1.5 h-1.5 rounded-full bg-[#0e7490]" />
                            SSM {((step.total_state_bytes / step.total_hbm_bytes) * 100).toFixed(0)}%
                          </span>
                        )}
                        {step.total_act_io_bytes > 0 && (
                          <span className="inline-flex items-center gap-1">
                            <i className="w-1.5 h-1.5 rounded-full bg-[#d97706]" />
                            Act {((step.total_act_io_bytes / step.total_hbm_bytes) * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Always-Visible vLLM vs Eager A/B Fusion Delta Card (both modes!) */}
                  {fd ? (
                    <div
                      data-testid="fusion-delta-card"
                      className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-[var(--ink-primary)]">
                            vLLM vs. Eager Fusion Delta
                          </span>
                          <span
                            className={`px-1.5 py-[1px] rounded text-[9.5px] font-mono-code font-semibold uppercase ${
                              deployment.engine === 'vllm'
                                ? 'bg-[var(--fam-linear-fill)] text-[var(--accent-teal)]'
                                : 'bg-[var(--accent-amber-soft)] text-[var(--accent-amber)]'
                            }`}
                          >
                            Viewing: {deployment.engine === 'vllm' ? 'vLLM Fused' : 'Eager Unfused'}
                          </span>
                        </div>
                        {fd.latency_saved_ms != null && (
                          <span className="font-mono-code font-semibold text-[#0f766e]">
                            {fd.latency_saved_ms >= 0
                              ? `vLLM saves ${fd.latency_saved_ms.toFixed(2)} ms`
                              : `+${Math.abs(fd.latency_saved_ms).toFixed(2)} ms`}
                          </span>
                        )}
                      </div>

                      <div className="grid grid-cols-3 gap-2 text-[10.5px] font-mono-code text-[var(--ink-secondary)]">
                        <div>
                          HBM Traffic:{' '}
                          <strong className="text-[var(--ink-primary)]">-{fd.hbm_bytes_saved_pct.toFixed(1)}%</strong>{' '}
                          ({formatBytes(fd.hbm_bytes_saved)})
                        </div>
                        <div>
                          Launches:{' '}
                          <strong className="text-[var(--ink-primary)]">-{fd.launches_saved}</strong> ({fd.eager_launches}→
                          {fd.fused_launches})
                        </div>
                        <div>
                          Act Peak:{' '}
                          <strong className="text-[var(--ink-primary)]">
                            {formatBytes(fd.eager_act_peak_bytes)} → {formatBytes(fd.fused_act_peak_bytes)}
                          </strong>
                        </div>
                      </div>

                      {Object.keys(fd.rules_applied).length > 0 && (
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
                      )}
                    </div>
                  ) : (
                    <div className="rounded-md border border-dashed border-[var(--border-strong)] p-2.5 text-[11px] text-[var(--ink-muted)]">
                      No runtime fusion delta available for this configuration.
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Full-Width Sortable Operator Bottlenecks Table */}
            {step && (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
                <div className="px-3 py-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex flex-wrap items-center justify-between gap-2">
                  <div className="text-[12px] font-semibold text-[var(--ink-primary)]">
                    Operator Bottlenecks ({filteredRows.length}
                    {filteredRows.length !== flatRows.length ? ` of ${flatRows.length}` : ''} lowered ops ·{' '}
                    {evalResult.stages.length} stages)
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    {/* Operator Search Input (also highlights Roofline dots; `/` shortcut) */}
                    <div className="relative flex items-center">
                      <Search className="w-3 h-3 text-[var(--ink-muted)] absolute left-2 pointer-events-none" />
                      <input
                        ref={opSearchRef}
                        type="text"
                        data-testid="perf-op-search"
                        value={opQuery}
                        onChange={(e) => setOpQuery(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && filteredRows.length > 0) {
                            onSelectOp(filteredRows[0].op);
                          } else if (e.key === 'Escape') {
                            setOpQuery('');
                            (e.target as HTMLInputElement).blur();
                          }
                        }}
                        placeholder="Find op (/)…"
                        aria-label="Find operator by name, role, or stage"
                        className="h-6 w-44 pl-6 pr-5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px] font-mono-code text-[var(--ink-primary)] placeholder:font-sans placeholder:text-[var(--ink-muted)] focus:outline-none focus:border-[var(--accent-blue)]"
                      />
                      {opQuery && (
                        <button
                          type="button"
                          onClick={() => setOpQuery('')}
                          className="absolute right-1 p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                          aria-label="Clear operator search"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      )}
                    </div>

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
                    <tbody ref={tableBodyRef} className="divide-y divide-[var(--border-hairline)] font-mono-code">
                      {filteredRows.length === 0 ? (
                        <tr>
                          <td colSpan={11} className="py-6 text-center font-sans text-xs text-[var(--ink-muted)]">
                            No operators match &ldquo;{opQuery}&rdquo;
                            {boundFilter !== 'all' ? ` in ${boundFilter}-bound filter` : ''}.
                          </td>
                        </tr>
                      ) : (
                      filteredRows.map((row) => {
                        const isSel = row.op.exec_op_id === selectedExecOpId;
                        const bc = boundColor(row.op.bound_by);
                        const hasOrigins = row.op.origin_node_ids.length > 0;
                        const isSynthComm = isSyntheticCollective(row.op);
                        return (
                          <tr
                            key={row.op.exec_op_id}
                            data-op-id={row.op.exec_op_id}
                            onClick={() => onSelectOp(row.op)}
                            title={row.op.formula}
                            className={`cursor-pointer transition-colors ${
                              isSel ? 'bg-[var(--accent-blue-soft)]' : 'hover:bg-[var(--bg-hover)]'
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
                            <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-secondary)]">
                              {row.op.role}
                            </td>
                            <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-muted)] whitespace-nowrap">
                              {row.shardingLabel}
                            </td>
                            <td className="py-1.5 px-2 text-[10.5px] text-[var(--ink-secondary)] whitespace-nowrap">
                              {row.op.per_rank_shape || '—'}
                            </td>
                            <td className="py-1.5 px-2 text-right text-[10.5px]">
                              {row.totalFlops > 0 ? formatFlops(row.totalFlops) : '—'}
                            </td>
                            <td className="py-1.5 px-2 text-right text-[10.5px]">
                              {row.totalHbmBytes > 0 ? formatBytes(row.totalHbmBytes) : '—'}
                            </td>
                            <td className="py-1.5 px-2 text-right text-[10.5px]">
                              {row.totalCommBytes > 0 ? formatBytes(row.totalCommBytes) : '—'}
                            </td>
                            <td className="py-1.5 px-2 text-right font-semibold text-[var(--ink-primary)]">
                              {row.totalTimeMs.toFixed(3)}ms
                            </td>
                            <td className="py-1.5 px-2 text-right text-[var(--ink-secondary)]">
                              {row.pctStep.toFixed(1)}%
                            </td>
                            <td className="py-1.5 px-2">
                              <span
                                className="px-1.5 py-[1px] rounded text-[9.5px] font-semibold uppercase"
                                style={{ background: bc.bg, color: bc.text }}
                              >
                                {row.op.bound_by}
                              </span>
                            </td>
                            <td className="py-1.5 px-2 text-right whitespace-nowrap">
                              {hasOrigins ? (
                                <div className="inline-flex items-center gap-1">
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      onRevealOpInXRay(row.op, boundFilter !== 'all');
                                    }}
                                    className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--accent-blue)]"
                                    title={
                                      isSynthComm
                                        ? 'Reveal collective insertion anchor in X-Ray (G)'
                                        : 'Reveal in Architecture X-Ray (G)'
                                    }
                                  >
                                    <Layers className="w-3.5 h-3.5" />
                                  </button>
                                  {!isSynthComm && (
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        onOpenCodeForOp(row.op);
                                      }}
                                      className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--accent-amber)]"
                                      title="Open synced HF Python source (C)"
                                    >
                                      <Code2 className="w-3.5 h-3.5" />
                                    </button>
                                  )}
                                </div>
                              ) : (
                                <span
                                  className="text-[10px] text-[var(--ink-muted)]"
                                  title="Synthetic collective op inserted by ParallelismCompiler"
                                >
                                  —
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
