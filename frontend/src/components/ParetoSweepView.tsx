import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Loader2,
  Pin,
  X,
} from 'lucide-react';
import type {
  HardwareSpec,
  SweepPoint,
  SweepResult,
  SweepSpec,
} from '../types/perf';
import {
  boundColor,
  buildSweepYaml,
  runPerfSweep,
  sweepPointsToCsv,
} from '../lib/perfApi';

interface ParetoSweepViewProps {
  modelId: string;
  revision: string;
  isMoE: boolean;
  phase: 'prefill' | 'decode';
  engine: 'vllm' | 'eager';
  kvDtype: string | null;
  hardwareList: HardwareSpec[];
  onInspectPoint: (point: SweepPoint, targetTab: 'perf' | 'xray') => void;
}

const GPU_OPTIONS = [1, 2, 4, 8, 16, 32];
const CONTEXT_OPTIONS = [
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '16K', value: 16384 },
  { label: '32K', value: 32768 },
];

const HW_COLORS: Record<string, string> = {
  b200: '#0f766e',
  mi355x: '#e11d48',
};

function hwColor(hwId: string, idx: number): string {
  if (HW_COLORS[hwId]) return HW_COLORS[hwId];
  const palette = ['#2563eb', '#d97706', '#7c3aed', '#0891b2'];
  return palette[idx % palette.length];
}

export const ParetoSweepView: React.FC<ParetoSweepViewProps> = ({
  modelId,
  revision,
  isMoE,
  phase,
  engine,
  kvDtype,
  hardwareList,
  onInspectPoint,
}) => {
  const [selectedHws, setSelectedHws] = useState<string[]>(['b200', 'mi355x']);
  const [selectedGpus, setSelectedGpus] = useState<number[]>([1, 2, 4, 8, 16]);
  const [selectedStrategies, setSelectedStrategies] = useState<('tp' | 'dp_ep' | 'tp_ep' | 'pp')[]>(
    isMoE ? ['tp', 'dp_ep', 'tp_ep'] : ['tp', 'pp']
  );
  const [contextLen, setContextLen] = useState<number>(4096);
  const [maxLatencyMs, setMaxLatencyMs] = useState<string>('');
  const [showDominated, setShowDominated] = useState<boolean>(true);
  const [showPruned, setShowPruned] = useState<boolean>(false);

  const [result, setResult] = useState<SweepResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [hoveredPt, setHoveredPt] = useState<SweepPoint | null>(null);
  const [focusedPt, setFocusedPt] = useState<SweepPoint | null>(null);
  const [pinnedPts, setPinnedPts] = useState<SweepPoint[]>([]);
  const [copiedYaml, setCopiedYaml] = useState<boolean>(false);

  // Keep strategy defaults synced when switching between Dense and MoE models
  useEffect(() => {
    setSelectedStrategies(isMoE ? ['tp', 'dp_ep', 'tp_ep'] : ['tp', 'pp']);
    setPinnedPts([]);
    setFocusedPt(null);
  }, [modelId, isMoE]);

  const sweepSpec: SweepSpec = useMemo(() => {
    const parsedMax = parseFloat(maxLatencyMs);
    const sla =
      Number.isFinite(parsedMax) && parsedMax > 0
        ? phase === 'decode'
          ? { max_tpot_ms: parsedMax }
          : { max_ttft_ms: parsedMax }
        : null;
    return {
      hardware_ids: selectedHws.length ? selectedHws : ['b200'],
      engine,
      cost_model: 'sol_roofline',
      phase,
      gpus: selectedGpus.length ? selectedGpus : [1, 8],
      strategies: selectedStrategies.length ? selectedStrategies : ['tp'],
      batches: phase === 'decode' ? [1, 4, 8, 16, 32, 64, 128, 256, 'max'] : [1, 2, 4, 8, 'max'],
      seq_lens: [contextLen],
      kv_lens: [contextLen],
      prefix_len: 0,
      output_tokens: 512,
      kv_dtype: kvDtype,
      sla,
      shard_overrides: {},
      cap_tp_to_node: true,
    };
  }, [selectedHws, engine, phase, selectedGpus, selectedStrategies, contextLen, kvDtype, maxLatencyMs]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    runPerfSweep({ target: modelId, revision, spec: sweepSpec, signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) {
          setResult(res);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [modelId, revision, sweepSpec]);

  const toggleItem = <T,>(list: T[], item: T, setter: (next: T[]) => void) => {
    if (list.includes(item)) {
      if (list.length > 1) setter(list.filter((x) => x !== item));
    } else {
      setter([...list, item]);
    }
  };

  const handlePinPoint = (pt: SweepPoint) => {
    setPinnedPts((prev) => {
      if (prev.some((p) => p.point_id === pt.point_id)) {
        return prev.filter((p) => p.point_id !== pt.point_id);
      }
      return [...prev, pt].slice(-4);
    });
  };

  const handleCopyYaml = () => {
    navigator.clipboard?.writeText(buildSweepYaml(modelId, sweepSpec));
    setCopiedYaml(true);
    window.setTimeout(() => setCopiedYaml(false), 1800);
  };

  const handleDownloadCsv = () => {
    if (!result) return;
    const csv = sweepPointsToCsv(result.points, false);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${modelId.replace(/[^a-zA-Z0-9_-]/g, '_')}_sweep.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Pareto SVG layout (log-log or linear-adaptive)
  const plotW = 760;
  const plotH = 380;
  const padL = 62;
  const padR = 24;
  const padT = 22;
  const padB = 42;
  const innerW = plotW - padL - padR;
  const innerH = plotH - padT - padB;

  const visiblePoints = useMemo(() => {
    if (!result) return [];
    return showDominated ? result.points : result.points.filter((p) => p.is_pareto);
  }, [result, showDominated]);

  const bounds = useMemo(() => {
    const pts = result?.points ?? [];
    if (!pts.length) return { minX: 1, maxX: 1000, minY: 1, maxY: 10000 };
    const xs = pts.map((p) => Math.max(0.1, p.tok_s_per_user));
    const ys = pts.map((p) => Math.max(0.1, p.tok_s_per_gpu));
    return {
      minX: Math.min(...xs) * 0.8,
      maxX: Math.max(...xs) * 1.2,
      minY: Math.min(...ys) * 0.8,
      maxY: Math.max(...ys) * 1.25,
    };
  }, [result]);

  const logX = (v: number) => {
    const lo = Math.log10(Math.max(0.1, bounds.minX));
    const hi = Math.log10(Math.max(bounds.minX * 1.1, bounds.maxX));
    const lv = Math.log10(Math.max(0.1, v));
    return padL + ((lv - lo) / Math.max(0.01, hi - lo)) * innerW;
  };
  const logY = (v: number) => {
    const lo = Math.log10(Math.max(0.1, bounds.minY));
    const hi = Math.log10(Math.max(bounds.minY * 1.1, bounds.maxY));
    const lv = Math.log10(Math.max(0.1, v));
    return padT + innerH - ((lv - lo) / Math.max(0.01, hi - lo)) * innerH;
  };

  const paretoCurves = useMemo(() => {
    if (!result) return [];
    const byHw = new Map<string, SweepPoint[]>();
    for (const pt of result.points) {
      if (!pt.is_pareto) continue;
      const arr = byHw.get(pt.hardware_id) ?? [];
      arr.push(pt);
      byHw.set(pt.hardware_id, arr);
    }
    return Array.from(byHw.entries()).map(([hwId, pts], idx) => ({
      hwId,
      color: hwColor(hwId, idx),
      pts: [...pts].sort((a, b) => a.tok_s_per_user - b.tok_s_per_user),
    }));
  }, [result]);

  // SLA interactivity cutoff line on X axis (for decode: min tok/s/u = 1000 / max_tpot_ms)
  const slaMinX = useMemo(() => {
    const v = parseFloat(maxLatencyMs);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (phase === 'decode') return 1000 / v;
    return contextLen / (v / 1000);
  }, [maxLatencyMs, phase, contextLen]);

  const xTicks = useMemo(() => {
    const lo = Math.floor(Math.log10(Math.max(0.1, bounds.minX)));
    const hi = Math.ceil(Math.log10(Math.max(1, bounds.maxX)));
    const out: number[] = [];
    for (let p = lo; p <= hi; p++) {
      for (const m of [1, 2, 5]) {
        const val = m * 10 ** p;
        if (val >= bounds.minX && val <= bounds.maxX) out.push(val);
      }
    }
    return out.slice(0, 8);
  }, [bounds]);

  const yTicks = useMemo(() => {
    const lo = Math.floor(Math.log10(Math.max(0.1, bounds.minY)));
    const hi = Math.ceil(Math.log10(Math.max(1, bounds.maxY)));
    const out: number[] = [];
    for (let p = lo; p <= hi; p++) {
      for (const m of [1, 2, 5]) {
        const val = m * 10 ** p;
        if (val >= bounds.minY && val <= bounds.maxY) out.push(val);
      }
    }
    return out.slice(0, 7);
  }, [bounds]);

  const renderMarker = (pt: SweepPoint, cx: number, cy: number, color: string) => {
    const isFocused = focusedPt?.point_id === pt.point_id;
    const isPinned = pinnedPts.some((p) => p.point_id === pt.point_id);
    const opacity = pt.is_pareto ? 0.95 : pt.meets_sla ? 0.32 : 0.14;
    const sz = pt.is_pareto ? (isFocused ? 7 : 5.5) : 3.5;
    const stroke = isFocused || isPinned ? 'var(--ink-primary)' : '#ffffff';
    const sw = isFocused || isPinned ? 2 : 1;

    if (pt.strategy_family === 'dp_ep') {
      return (
        <polygon
          points={`${cx},${cy - sz} ${cx + sz},${cy} ${cx},${cy + sz} ${cx - sz},${cy}`}
          fill={color}
          fillOpacity={opacity}
          stroke={stroke}
          strokeWidth={sw}
        />
      );
    }
    if (pt.strategy_family === 'tp_ep') {
      return (
        <polygon
          points={`${cx},${cy - sz} ${cx + sz},${cy + sz} ${cx - sz},${cy + sz}`}
          fill={color}
          fillOpacity={opacity}
          stroke={stroke}
          strokeWidth={sw}
        />
      );
    }
    if (pt.strategy_family === 'pp') {
      return (
        <rect
          x={cx - sz * 0.85}
          y={cy - sz * 0.85}
          width={sz * 1.7}
          height={sz * 1.7}
          fill={color}
          fillOpacity={opacity}
          stroke={stroke}
          strokeWidth={sw}
        />
      );
    }
    return (
      <circle
        cx={cx}
        cy={cy}
        r={sz}
        fill={color}
        fillOpacity={opacity}
        stroke={stroke}
        strokeWidth={sw}
      />
    );
  };

  return (
    <div data-testid="pareto-sweep-view" className="h-full w-full flex min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* Left Filter Rail */}
      <aside className="w-[240px] shrink-0 border-r border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-3 overflow-y-auto space-y-4 text-[11.5px]">
        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            Hardware Compare
          </div>
          <div className="space-y-1">
            {(hardwareList.length
              ? hardwareList
              : [
                  { id: 'b200', display_name: 'NVIDIA B200 (SXM)', hbm_gb: 192 },
                  { id: 'mi355x', display_name: 'AMD Instinct MI355X', hbm_gb: 288 },
                ]
            ).map((hw, idx) => {
              const checked = selectedHws.includes(hw.id);
              return (
                <label
                  key={hw.id}
                  className="flex items-center justify-between gap-2 px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] cursor-pointer hover:border-[var(--border-strong)]"
                >
                  <span className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleItem(selectedHws, hw.id, setSelectedHws)}
                    />
                    <i className="w-2.5 h-2.5 rounded-full" style={{ background: hwColor(hw.id, idx) }} />
                    <span className="font-medium text-[var(--ink-primary)]">{hw.id.toUpperCase()}</span>
                  </span>
                  <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">{hw.hbm_gb}GB</span>
                </label>
              );
            })}
          </div>
        </div>

        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            GPU Counts
          </div>
          <div className="flex flex-wrap gap-1">
            {GPU_OPTIONS.map((g) => {
              const active = selectedGpus.includes(g);
              return (
                <button
                  key={g}
                  type="button"
                  onClick={() => toggleItem(selectedGpus, g, setSelectedGpus)}
                  className={`px-2 py-0.5 rounded font-mono-code text-[11px] border transition-colors ${
                    active
                      ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                      : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                  }`}
                >
                  {g}×
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            Parallelism Strategies
          </div>
          <div className="grid grid-cols-2 gap-1">
            {(
              [
                { id: 'tp', label: '● TP', moeOnly: false },
                { id: 'dp_ep', label: '◆ DP+EP', moeOnly: true },
                { id: 'tp_ep', label: '▲ TP+EP', moeOnly: true },
                { id: 'pp', label: '■ PP', moeOnly: false },
              ] as const
            )
              .filter((s) => !s.moeOnly || isMoE)
              .map((s) => {
                const active = selectedStrategies.includes(s.id);
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => toggleItem(selectedStrategies, s.id, setSelectedStrategies)}
                    className={`px-2 py-1 rounded text-[11px] font-mono-code border text-left transition-colors ${
                      active
                        ? 'bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] border-[var(--accent-blue)]/40 font-semibold'
                        : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)]'
                    }`}
                  >
                    {s.label}
                  </button>
                );
              })}
          </div>
        </div>

        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            {phase === 'decode' ? 'KV Context Length' : 'Prefill Prompt Length'}
          </div>
          <div className="flex flex-wrap gap-1">
            {CONTEXT_OPTIONS.map((c) => (
              <button
                key={c.value}
                type="button"
                onClick={() => setContextLen(c.value)}
                className={`px-2 py-0.5 rounded font-mono-code text-[11px] border ${
                  contextLen === c.value
                    ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                    : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)]'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            Optional SLA Cutoff ({phase === 'decode' ? 'Max TPOT ms' : 'Max TTFT ms'})
          </div>
          <input
            type="number"
            min="0"
            step="5"
            placeholder={phase === 'decode' ? 'e.g. 30 ms' : 'e.g. 2000 ms'}
            value={maxLatencyMs}
            onChange={(e) => setMaxLatencyMs(e.target.value)}
            className="w-full h-7 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] font-mono-code text-[11.5px] text-[var(--ink-primary)] focus:outline-none focus:border-[var(--accent-blue)]"
          />
        </div>

        <label className="flex items-center gap-2 text-[11px] text-[var(--ink-secondary)] cursor-pointer">
          <input
            type="checkbox"
            checked={showDominated}
            onChange={(e) => setShowDominated(e.target.checked)}
          />
          <span>Show dominated configs</span>
        </label>

        <div className="pt-2 border-t border-[var(--border-hairline)] space-y-1.5">
          <button
            type="button"
            onClick={handleCopyYaml}
            className="w-full h-7 px-2.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-primary)] inline-flex items-center justify-center gap-1.5"
          >
            {copiedYaml ? <Check className="w-3.5 h-3.5 text-[#0f766e]" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copiedYaml ? 'Copied YAML Spec' : 'Copy Experiment YAML'}</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadCsv}
            disabled={!result}
            className="w-full h-7 px-2.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-secondary)] inline-flex items-center justify-center gap-1.5 disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Sweep CSV</span>
          </button>
        </div>
      </aside>

      {/* Main Pareto Canvas + Action Bar + Compare Tray + Pruned Drawer */}
      <section className="flex-1 min-w-0 overflow-y-auto p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-[14px] font-semibold text-[var(--ink-primary)] flex items-center gap-2">
              <span>Parallelism Strategy Sweep & 2D Pareto Frontier</span>
              {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--ink-muted)]" />}
            </h2>
            {result && (
              <p className="text-[11px] text-[var(--ink-muted)] font-mono-code mt-0.5">
                {result.cells_compiled} cells · {result.points_evaluated} points in {result.elapsed_ms.toFixed(0)} ms ·{' '}
                <strong className="text-[var(--ink-primary)]">{result.pareto_ids.length} Pareto</strong> /{' '}
                {result.points.length} feasible / {result.pruned.length} pruned
              </p>
            )}
          </div>

          <div className="flex items-center gap-3 text-[11px] font-mono-code">
            {paretoCurves.map((c) => (
              <span key={c.hwId} className="inline-flex items-center gap-1.5">
                <i className="w-3 h-0.5 inline-block" style={{ background: c.color }} />
                <strong style={{ color: c.color }}>{c.hwId.toUpperCase()}</strong>
              </span>
            ))}
          </div>
        </div>

        {error && (
          <div className="rounded-lg border border-[#fecaca] bg-[#fef2f2] p-3 text-xs text-[#991b1b]">
            {error}
          </div>
        )}

        {/* Interactive 2D Pareto Chart */}
        <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
          <svg viewBox={`0 0 ${plotW} ${plotH}`} className="w-full h-auto max-h-[420px] overflow-visible">
            {/* SLA Shaded Feasible Region */}
            {slaMinX != null && slaMinX >= bounds.minX && slaMinX <= bounds.maxX && (
              <g>
                <rect
                  x={logX(slaMinX)}
                  y={padT}
                  width={Math.max(0, padL + innerW - logX(slaMinX))}
                  height={innerH}
                  fill="#10b981"
                  fillOpacity={0.07}
                />
                <line
                  x1={logX(slaMinX)}
                  y1={padT}
                  x2={logX(slaMinX)}
                  y2={padT + innerH}
                  stroke="#059669"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                />
                <text
                  x={logX(slaMinX) + 4}
                  y={padT + 12}
                  fontSize="9.5"
                  fill="#047857"
                  className="font-mono-code font-semibold"
                >
                  SLA ≤ {maxLatencyMs}ms
                </text>
              </g>
            )}

            {/* Gridlines */}
            {xTicks.map((val) => {
              const x = logX(val);
              return (
                <g key={`px-${val}`}>
                  <line x1={x} y1={padT} x2={x} y2={padT + innerH} stroke="var(--border-hairline)" strokeDasharray="2 2" />
                  <text x={x} y={padT + innerH + 15} textAnchor="middle" fontSize="9.5" fill="var(--ink-muted)" className="font-mono-code">
                    {val >= 1000 ? `${(val / 1000).toFixed(0)}K` : String(val)}
                  </text>
                </g>
              );
            })}
            {yTicks.map((val) => {
              const y = logY(val);
              return (
                <g key={`py-${val}`}>
                  <line x1={padL} y1={y} x2={padL + innerW} y2={y} stroke="var(--border-hairline)" strokeDasharray="2 2" />
                  <text x={padL - 7} y={y + 3} textAnchor="end" fontSize="9.5" fill="var(--ink-muted)" className="font-mono-code">
                    {val >= 1000 ? `${(val / 1000).toFixed(val % 1000 === 0 ? 0 : 1)}K` : String(val)}
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <line x1={padL} y1={padT + innerH} x2={padL + innerW} y2={padT + innerH} stroke="var(--border-strong)" />
            <line x1={padL} y1={padT} x2={padL} y2={padT + innerH} stroke="var(--border-strong)" />

            {/* Pareto Envelope Polylines */}
            {paretoCurves.map((curve) => (
              <polyline
                key={`curve-${curve.hwId}`}
                fill="none"
                stroke={curve.color}
                strokeWidth={2}
                strokeOpacity={0.85}
                points={curve.pts.map((p) => `${logX(p.tok_s_per_user)},${logY(p.tok_s_per_gpu)}`).join(' ')}
              />
            ))}

            {/* Points */}
            {visiblePoints.map((pt) => {
              const hwIdx = selectedHws.indexOf(pt.hardware_id);
              const color = hwColor(pt.hardware_id, Math.max(0, hwIdx));
              const cx = logX(pt.tok_s_per_user);
              const cy = logY(pt.tok_s_per_gpu);
              return (
                <g
                  key={pt.point_id}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredPt(pt)}
                  onMouseLeave={() => setHoveredPt(null)}
                  onClick={(e) => {
                    setFocusedPt(pt);
                    if (e.shiftKey) {
                      onInspectPoint(pt, 'xray');
                    }
                  }}
                >
                  {renderMarker(pt, cx, cy, color)}
                </g>
              );
            })}

            {/* Axis Labels */}
            <text x={padL + innerW / 2} y={plotH - 6} textAnchor="middle" fontSize="10.5" fill="var(--ink-secondary)">
              Interactivity — tok/s per user (higher is faster)
            </text>
            <text
              x={14}
              y={padT + innerH / 2}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--ink-secondary)"
              transform={`rotate(-90, 14, ${padT + innerH / 2})`}
            >
              Throughput — tok/s per GPU (higher is cheaper)
            </text>
          </svg>

          {/* Hover / Focused Point Action Strip */}
          {(() => {
            const active = hoveredPt ?? focusedPt;
            if (!active) {
              return (
                <div className="mt-2 px-3 py-1.5 rounded bg-[var(--bg-subtle)] text-[11px] text-[var(--ink-muted)]">
                  Click any Pareto dot to inspect it in the Perf Profiler (or Shift+Click to jump straight into X-Ray).
                </div>
              );
            }
            const bc = boundColor(active.dominant_bound);
            return (
              <div className="mt-2 px-3 py-2 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-code">
                <div className="flex flex-wrap items-center gap-2">
                  <strong className="text-[var(--ink-primary)]">{active.hardware_id.toUpperCase()}</strong>
                  <span className="px-1.5 py-0.5 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--ink-primary)]">
                    {active.strategy_label} ({active.total_gpus} GPU)
                  </span>
                  <span>B={active.batch_size}</span>
                  <span>
                    {active.tpot_ms != null
                      ? `TPOT ${active.tpot_ms.toFixed(2)}ms`
                      : `TTFT ${(active.ttft_ms ?? active.t_step_ms).toFixed(1)}ms`}
                  </span>
                  <span className="text-[var(--ink-primary)] font-semibold">{active.tok_s_per_user.toFixed(1)} tok/s/u</span>
                  <span className="text-[var(--ink-primary)] font-semibold">{active.tok_s_per_gpu.toFixed(0)} tok/s/GPU</span>
                  <span>HBM {active.memory_utilization_pct.toFixed(0)}%</span>
                  <span>Comm {active.comm_share_pct.toFixed(0)}%</span>
                  <span className="px-1.5 py-0.2 rounded text-[9.5px] uppercase font-semibold" style={{ background: bc.bg, color: bc.text }}>
                    {active.dominant_bound}
                  </span>
                </div>
                {focusedPt && (
                  <div className="flex items-center gap-1.5 font-sans">
                    <button
                      type="button"
                      onClick={() => handlePinPoint(focusedPt)}
                      className="h-6 px-2 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] inline-flex items-center gap-1"
                    >
                      <Pin className="w-3 h-3" />
                      <span>{pinnedPts.some((p) => p.point_id === focusedPt.point_id) ? 'Unpin' : 'Pin'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onInspectPoint(focusedPt, 'perf')}
                      className="h-6 px-2.5 rounded bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium inline-flex items-center gap-1"
                    >
                      <Activity className="w-3 h-3" />
                      <span>Inspect in Profiler</span>
                    </button>
                  </div>
                )}
              </div>
            );
          })()}
        </div>

        {/* Pinned Side-by-Side Compare Tray */}
        {pinnedPts.length > 0 && (
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 space-y-2">
            <div className="flex items-center justify-between text-[11.5px]">
              <span className="font-semibold text-[var(--ink-primary)]">
                Pinned Comparison ({pinnedPts.length}/4)
              </span>
              <button
                type="button"
                onClick={() => setPinnedPts([])}
                className="text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                Clear pins
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
              {pinnedPts.map((pt) => (
                <div
                  key={pt.point_id}
                  className="rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-2.5 text-[11px] font-mono-code space-y-1 relative"
                >
                  <button
                    type="button"
                    onClick={() => handlePinPoint(pt)}
                    className="absolute top-1.5 right-1.5 p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                    title="Unpin"
                  >
                    <X className="w-3 h-3" />
                  </button>
                  <div className="font-sans font-semibold text-[var(--ink-primary)]">
                    {pt.hardware_id.toUpperCase()} · {pt.strategy_label}
                  </div>
                  <div className="text-[10.5px] text-[var(--ink-secondary)]">
                    {pt.total_gpus} GPU · B={pt.batch_size} · KV={pt.kv_len}
                  </div>
                  <div className="pt-1 border-t border-[var(--border-hairline)] space-y-0.5 text-[10.5px]">
                    <div>Lat: <strong>{(pt.tpot_ms ?? pt.ttft_ms ?? pt.t_step_ms).toFixed(2)} ms</strong></div>
                    <div>User: <strong>{pt.tok_s_per_user.toFixed(1)} tok/s</strong></div>
                    <div>GPU: <strong>{pt.tok_s_per_gpu.toFixed(0)} tok/s</strong></div>
                    <div>HBM: {pt.memory_utilization_pct.toFixed(0)}% · Comm: {pt.comm_share_pct.toFixed(0)}%</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onInspectPoint(pt, 'perf')}
                    className="w-full mt-1 h-6 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] font-sans text-[10.5px] font-medium"
                  >
                    Open in Profiler →
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Collapsible "Why Pruned?" Refusal Ledger */}
        {result && result.pruned.length > 0 && (
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
            <button
              type="button"
              onClick={() => setShowPruned((v) => !v)}
              className="w-full px-3 py-2 bg-[var(--bg-chrome)] flex items-center justify-between text-[11.5px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <span className="inline-flex items-center gap-1.5">
                {showPruned ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <AlertTriangle className="w-3.5 h-3.5 text-[var(--accent-amber)]" />
                <span>Why Pruned? ({result.pruned.length} infeasible deployment cells)</span>
              </span>
            </button>
            {showPruned && (
              <div className="divide-y divide-[var(--border-hairline)] max-h-[200px] overflow-y-auto text-[11px] font-mono-code">
                {result.pruned.map((pr, i) => (
                  <div key={`${pr.hardware_id}-${pr.strategy_label}-${i}`} className="px-3 py-1.5 flex items-center justify-between gap-3">
                    <span className="text-[var(--ink-primary)] shrink-0">
                      {pr.hardware_id.toUpperCase()} · {pr.strategy_label} ({pr.total_gpus} GPU)
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-[#fef2f2] text-[#991b1b] text-[10px] shrink-0">
                      {pr.refusal.code}
                    </span>
                    <span className="font-sans text-[var(--ink-muted)] truncate flex-1">{pr.refusal.message}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
