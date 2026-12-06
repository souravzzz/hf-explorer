import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Crosshair,
  Download,
  Hand,
  ImageDown,
  Info,
  Loader2,
  Maximize2,
  Minus,
  MoveUpRight,
  Pin,
  Plus,
  RefreshCw,
  RotateCcw,
  ScatterChart,
  Table2,
  Trash2,
  X,
} from 'lucide-react';
import type { ModelMeta, WhatIfState } from '../types/ir';
import type {
  HardwareSpec,
  PrunedCell,
  SweepPoint,
  SweepResult,
  SweepSpec,
} from '../types/perf';
import {
  boundColor,
  buildSweepYaml,
  pinCompositeKey,
  runPerfSweep,
  sweepPointsToCsv,
} from '../lib/perfApi';
import {
  formatLogTick,
  useLogPlotViewport,
  type LogDomain,
} from '../lib/useLogPlotViewport';
import { BufferedNumberControl, SEQ_PRESETS } from './BufferedNumberControl';
import { copyToClipboard } from '../lib/clipboard';

interface ParetoSweepViewProps {
  isActive: boolean;
  modelId: string;
  displayName?: string;
  revision: string;
  fetchSafetensors: boolean;
  isMoE: boolean;
  taskArchetype: ModelMeta['task_archetype'];
  declaredMaxContext?: number | null;
  whatIf: WhatIfState;
  onWhatIfChange: (next: WhatIfState) => void;
  engine: 'vllm' | 'eager';
  kvDtype: string | null;
  prefixLen: number;
  hardwareList: HardwareSpec[];
  pinnedPts: SweepPoint[];
  onTogglePin: (pt: SweepPoint) => void;
  onClearPins: () => void;
  onInspectPoint: (point: SweepPoint, targetTab: 'perf' | 'xray') => void;
}

interface SpeedupArrow {
  id: string;
  fromId: string;
  toId: string;
  fromPt: SweepPoint;
  toPt: SweepPoint;
}

const GPU_OPTIONS = [1, 2, 4, 8, 16, 32];
const CONTEXT_QUICK = [
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '32K', value: 32768 },
  { label: '128K', value: 131072 },
  { label: '1M', value: 1048576 },
];

function formatCompactCtx(n: number): string {
  if (n >= 1048576 && n % 1048576 === 0) return `${n / 1048576}M`;
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 10_000) return `${(n / 1000).toFixed(0)}K`;
  return String(n);
}

function formatArrowSpeedup(fromPt: SweepPoint, toPt: SweepPoint): {
  label: string;
  isGain: boolean;
} {
  const gpuRatio = toPt.tok_s_per_gpu / Math.max(1e-9, fromPt.tok_s_per_gpu);
  const formatted =
    gpuRatio >= 10
      ? gpuRatio.toFixed(1)
      : gpuRatio.toFixed(2).replace(/0$/, '');
  return { label: `${formatted}×`, isGain: gpuRatio >= 1 };
}

const HW_COLORS: Record<string, string> = {
  b200: '#0f766e',
  mi355x: '#e11d48',
};

function hwColor(hwId: string, idx: number): string {
  if (HW_COLORS[hwId]) return HW_COLORS[hwId];
  const palette = ['#2563eb', '#d97706', '#7c3aed', '#0891b2'];
  return palette[idx % palette.length];
}

const PLOT_LAYOUT = {
  width: 780,
  height: 390,
  padL: 62,
  padR: 24,
  padT: 24,
  padB: 42,
};

export const ParetoSweepView: React.FC<ParetoSweepViewProps> = ({
  isActive,
  modelId,
  displayName,
  revision,
  fetchSafetensors,
  isMoE,
  taskArchetype,
  declaredMaxContext = null,
  whatIf,
  onWhatIfChange,
  engine,
  kvDtype,
  prefixLen,
  hardwareList,
  pinnedPts,
  onTogglePin,
  onClearPins,
  onInspectPoint,
}) => {
  const phase = whatIf.execMode;
  const contextLen = phase === 'decode' ? whatIf.kvLen : whatIf.seqLen;

  const [selectedHws, setSelectedHws] = useState<string[]>(['b200', 'mi355x']);
  const [selectedGpus, setSelectedGpus] = useState<number[]>([1, 2, 4, 8, 16]);
  const [selectedStrategies, setSelectedStrategies] = useState<('tp' | 'dp_ep' | 'tp_ep' | 'pp')[]>(
    isMoE ? ['tp', 'dp_ep', 'tp_ep'] : ['tp', 'pp']
  );
  const [maxLatencyMs, setMaxLatencyMs] = useState<string>('');
  const [showDominated, setShowDominated] = useState<boolean>(true);
  const [showPruned, setShowPruned] = useState<boolean>(false);
  const [prunedCodeFilter, setPrunedCodeFilter] = useState<string>('all');
  const [viewMode, setViewMode] = useState<'chart' | 'table'>('chart');
  const [tableSort, setTableSort] = useState<'user' | 'gpu' | 'lat' | 'hbm'>('user');

  const [result, setResult] = useState<SweepResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [hoveredPt, setHoveredPt] = useState<SweepPoint | null>(null);
  const [focusedPt, setFocusedPt] = useState<SweepPoint | null>(null);
  const [copiedYaml, setCopiedYaml] = useState<boolean>(false);
  const [reevalNonce, setReevalNonce] = useState<number>(0);

  // Speedup arrow annotations (executive comparison mode — snaps strictly to hovered points!)
  const [arrowMode, setArrowMode] = useState<boolean>(false);
  const [speedupArrows, setSpeedupArrows] = useState<SpeedupArrow[]>([]);
  const [draftArrow, setDraftArrow] = useState<{
    fromPt: SweepPoint;
    toPt: SweepPoint | null;
    cursorX: number;
    cursorY: number;
  } | null>(null);
  const draftArrowRef = useRef(draftArrow);
  draftArrowRef.current = draftArrow;
  const [exportingPng, setExportingPng] = useState<boolean>(false);

  const lastFetchedKeyRef = useRef<string | null>(null);
  const bypassNextRef = useRef<boolean>(false);

  // Reset strategies & local focus when model changes
  useEffect(() => {
    setSelectedStrategies(isMoE ? ['tp', 'dp_ep', 'tp_ep'] : ['tp', 'pp']);
    setFocusedPt(null);
    setHoveredPt(null);
    setSpeedupArrows([]);
    setDraftArrow(null);
    setResult(null);
    setError(null);
    lastFetchedKeyRef.current = null;
  }, [modelId, isMoE]);

  // Clear arrows if phase/context changes so annotations never reference stale coordinates
  useEffect(() => {
    setSpeedupArrows([]);
    setDraftArrow(null);
  }, [phase, contextLen]);

  const setContextLen = useCallback(
    (nextVal: number) => {
      if (phase === 'decode') {
        onWhatIfChange({ ...whatIf, kvLen: nextVal });
      } else {
        onWhatIfChange({ ...whatIf, seqLen: nextVal });
      }
    },
    [phase, whatIf, onWhatIfChange]
  );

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
      prefix_len: phase === 'prefill' ? Math.min(prefixLen, Math.max(0, contextLen - 1)) : 0,
      output_tokens: 512,
      kv_dtype: kvDtype,
      sla,
      shard_overrides: {},
      cap_tp_to_node: true,
    };
  }, [
    selectedHws,
    engine,
    phase,
    selectedGpus,
    selectedStrategies,
    contextLen,
    prefixLen,
    kvDtype,
    maxLatencyMs,
  ]);

  const requestKey = useMemo(
    () => JSON.stringify({ modelId, revision, fetchSafetensors, sweepSpec, reevalNonce }),
    [modelId, revision, fetchSafetensors, sweepSpec, reevalNonce]
  );

  // Lazy fetch: only fires when Tab 1 is active AND spec/model changed since last fetch
  useEffect(() => {
    if (!isActive) return;
    if (lastFetchedKeyRef.current === requestKey) return;
    const controller = new AbortController();
    const bypassCache = bypassNextRef.current;
    bypassNextRef.current = false;

    setLoading(true);
    setError(null);
    runPerfSweep({
      target: modelId,
      revision,
      fetchSafetensors,
      bypassCache,
      spec: sweepSpec,
      signal: controller.signal,
    })
      .then((res) => {
        if (!controller.signal.aborted) {
          lastFetchedKeyRef.current = requestKey;
          setResult(res);
          setLoading(false);
          // Auto-expand pruned ledger if every cell was pruned
          if (res.points.length === 0 && res.pruned.length > 0) {
            setShowPruned(true);
          }
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [isActive, requestKey, modelId, revision, fetchSafetensors, sweepSpec]);

  const triggerReeval = (bypassCache: boolean) => {
    bypassNextRef.current = bypassCache;
    lastFetchedKeyRef.current = null;
    setReevalNonce((n) => n + 1);
  };

  const toggleItem = <T,>(list: T[], item: T, setter: (next: T[]) => void) => {
    if (list.includes(item)) {
      if (list.length > 1) setter(list.filter((x) => x !== item));
    } else {
      setter([...list, item]);
    }
  };

  const handleCopyYaml = async () => {
    const ok = await copyToClipboard(buildSweepYaml(modelId, sweepSpec));
    if (ok) {
      setCopiedYaml(true);
      window.setTimeout(() => setCopiedYaml(false), 1800);
    }
  };

  const handleDownloadCsv = () => {
    if (!result) return;
    const csv = sweepPointsToCsv(result.points, false);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${modelId.replace(/[^a-zA-Z0-9_-]/g, '_')}_${phase}_sweep.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const innerW = PLOT_LAYOUT.width - PLOT_LAYOUT.padL - PLOT_LAYOUT.padR;
  const innerH = PLOT_LAYOUT.height - PLOT_LAYOUT.padT - PLOT_LAYOUT.padB;

  const visiblePoints = useMemo(() => {
    if (!result) return [];
    return showDominated ? result.points : result.points.filter((p) => p.is_pareto);
  }, [result, showDominated]);

  // Open fitted directly to the Pareto frontier curves (falling back to all feasible points if 0 Pareto)
  const defaultDomain: LogDomain = useMemo(() => {
    const allPts = result?.points ?? [];
    if (!allPts.length) return { xMin: 0, xMax: 3, yMin: 0, yMax: 4 };
    const frontPts = allPts.filter((p) => p.is_pareto);
    const pts = frontPts.length >= 2 ? frontPts : allPts;
    const xs = pts.map((p) => Math.max(0.05, p.tok_s_per_user));
    const ys = pts.map((p) => Math.max(0.05, p.tok_s_per_gpu));
    const minLx = Math.log10(Math.min(...xs));
    const maxLx = Math.log10(Math.max(...xs));
    const minLy = Math.log10(Math.min(...ys));
    const maxLy = Math.log10(Math.max(...ys));
    const padX = Math.max(0.12, (maxLx - minLx) * 0.14);
    const padY = Math.max(0.12, (maxLy - minLy) * 0.18);
    return {
      xMin: minLx - padX,
      xMax: maxLx + padX,
      yMin: minLy - padY,
      yMax: maxLy + padY,
    };
  }, [result]);

  const viewport = useLogPlotViewport({
    layout: PLOT_LAYOUT,
    defaultDomain,
    resetKey: `${modelId}:${phase}:${contextLen}`,
  });

  const pointsById = useMemo(() => {
    const m = new Map<string, SweepPoint>();
    for (const p of result?.points ?? []) m.set(p.point_id, p);
    return m;
  }, [result?.points]);

  // Track pointer movement & release while dragging a speedup arrow (no SVG pointer capture so
  // child point hover events fire directly and accurately!)
  const isDrawingArrow = draftArrow !== null;
  useEffect(() => {
    if (!isDrawingArrow) return;
    const onMove = (e: PointerEvent) => {
      const pt = viewport.clientToSvg(e.clientX, e.clientY);
      if (!pt) return;
      setDraftArrow((prev) => (prev ? { ...prev, cursorX: pt.x, cursorY: pt.y } : null));
    };
    const onUp = () => {
      const cur = draftArrowRef.current;
      if (cur?.toPt && cur.toPt.point_id !== cur.fromPt.point_id) {
        const fromPt = cur.fromPt;
        const toPt = cur.toPt;
        setSpeedupArrows((prev) => [
          ...prev,
          {
            id: `${fromPt.point_id}->${toPt.point_id}:${Date.now()}`,
            fromId: fromPt.point_id,
            toId: toPt.point_id,
            fromPt,
            toPt,
          },
        ]);
      }
      setDraftArrow(null);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
  }, [isDrawingArrow, viewport.clientToSvg]);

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

  // Export executive-ready 2× HiDPI PNG (clean light canvas + title + HW legend + drawn speedup arrows)
  const handleDownloadChartPng = useCallback(() => {
    const svgEl = viewport.svgRef.current;
    if (!svgEl || !result) return;
    setExportingPng(true);
    try {
      const rootStyle = getComputedStyle(document.documentElement);
      const resolveVars = (raw: string) =>
        raw.replace(/var\((--[^)]+)\)/g, (_m, varName: string) => {
          const v = rootStyle.getPropertyValue(varName).trim();
          return v || '#334155';
        });

      const clone = svgEl.cloneNode(true) as SVGSVGElement;
      const headerH = 54;
      const exportW = PLOT_LAYOUT.width;
      const exportH = PLOT_LAYOUT.height + headerH;

      // Serialize inner SVG content with CSS variables resolved
      const innerMarkup = resolveVars(clone.innerHTML);
      const titleText = `${displayName || modelId} — 2D Pareto Frontier (${phase === 'decode' ? 'Decode' : 'Prefill'})`;
      const subtitleText = `${phase === 'decode' ? `KV=${formatCompactCtx(contextLen)}` : `S=${formatCompactCtx(contextLen)}`} · ${engine.toUpperCase()}${kvDtype ? ` · KV:${kvDtype}` : ''} · GPUs: [${selectedGpus.join(', ')}]`;
      const esc = (s: string) =>
        s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

      const legendItems = paretoCurves
        .map((c, idx) => {
          const lx = exportW - 24 - (paretoCurves.length - 1 - idx) * 86;
          return `<g transform="translate(${lx}, 26)">
            <line x1="-22" y1="0" x2="-6" y2="0" stroke="${c.color}" stroke-width="2.5" />
            <circle cx="-14" cy="0" r="3" fill="${c.color}" />
            <text x="0" y="3.5" font-family="ui-monospace, Menlo, monospace" font-size="11" font-weight="700" fill="${c.color}">${esc(c.hwId.toUpperCase())}</text>
          </g>`;
        })
        .join('');

      const fullSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="${exportW}" height="${exportH}" viewBox="0 0 ${exportW} ${exportH}">
        <style>
          text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
          .font-mono-code { font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace; }
        </style>
        <rect x="0" y="0" width="${exportW}" height="${exportH}" fill="#ffffff" />
        <text x="20" y="23" font-size="14" font-weight="700" fill="#111827">${esc(titleText)}</text>
        <text x="20" y="40" font-size="10.5" fill="#64748b" class="font-mono-code">${esc(subtitleText)}</text>
        ${legendItems}
        <line x1="20" y1="${headerH - 4}" x2="${exportW - 20}" y2="${headerH - 4}" stroke="#e2e6ec" stroke-width="1" />
        <g transform="translate(0, ${headerH})">${innerMarkup}</g>
      </svg>`;

      const blob = new Blob([fullSvg], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        const scale = 2;
        const canvas = document.createElement('canvas');
        canvas.width = exportW * scale;
        canvas.height = exportH * scale;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.scale(scale, scale);
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, exportW, exportH);
          ctx.drawImage(img, 0, 0, exportW, exportH);
          canvas.toBlob((pngBlob) => {
            if (pngBlob) {
              const pngUrl = URL.createObjectURL(pngBlob);
              const a = document.createElement('a');
              a.href = pngUrl;
              a.download = `${modelId.replace(/[^a-zA-Z0-9_-]/g, '_')}_${phase}_${formatCompactCtx(contextLen)}_pareto.png`;
              a.click();
              URL.revokeObjectURL(pngUrl);
            }
            setExportingPng(false);
          }, 'image/png');
        } else {
          setExportingPng(false);
        }
        URL.revokeObjectURL(url);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        setExportingPng(false);
      };
      img.src = url;
    } catch {
      setExportingPng(false);
    }
  }, [
    viewport.svgRef,
    result,
    displayName,
    modelId,
    phase,
    contextLen,
    engine,
    kvDtype,
    selectedGpus,
    paretoCurves,
  ]);

  // SLA diagnostics
  const parsedSlaMs = useMemo(() => {
    const v = parseFloat(maxLatencyMs);
    return Number.isFinite(v) && v > 0 ? v : null;
  }, [maxLatencyMs]);

  const slaMinX = useMemo(() => {
    if (parsedSlaMs == null) return null;
    return phase === 'decode' ? 1000 / parsedSlaMs : contextLen / (parsedSlaMs / 1000);
  }, [parsedSlaMs, phase, contextLen]);

  const slaStats = useMemo(() => {
    if (!result || parsedSlaMs == null) return null;
    const matching = result.points.filter((p) => p.meets_sla).length;
    const lats = result.points
      .map((p) => (phase === 'decode' ? p.tpot_ms : p.ttft_ms) ?? p.t_step_ms)
      .filter((v) => Number.isFinite(v) && v > 0);
    const bestMs = lats.length ? Math.min(...lats) : null;
    return { matching, total: result.points.length, bestMs };
  }, [result, parsedSlaMs, phase]);

  // Non-overlapping inline labels on key Pareto frontier knees
  const frontierLabels = useMemo(() => {
    const placed: { x: number; y: number; text: string; color: string; id: string }[] = [];
    for (const curve of paretoCurves) {
      const pts = curve.pts;
      if (!pts.length) continue;
      // Pick endpoints + highest-curvature interior knees first
      const candidates: SweepPoint[] = [];
      if (pts.length <= 4) {
        candidates.push(...pts);
      } else {
        candidates.push(pts[0], pts[pts.length - 1], pts[Math.floor(pts.length / 2)]);
        for (let i = 1; i < pts.length - 1; i++) {
          if (!candidates.includes(pts[i])) candidates.push(pts[i]);
        }
      }
      for (const pt of candidates) {
        const cx = viewport.toSvgX(pt.tok_s_per_user);
        const cy = viewport.toSvgY(pt.tok_s_per_gpu);
        if (
          cx < PLOT_LAYOUT.padL + 10 ||
          cx > PLOT_LAYOUT.padL + innerW - 10 ||
          cy < PLOT_LAYOUT.padT + 14 ||
          cy > PLOT_LAYOUT.padT + innerH - 10
        ) {
          continue;
        }
        const overlaps = placed.some(
          (p) => Math.abs(p.x - cx) < 76 && Math.abs(p.y - (cy - 10)) < 15
        );
        if (!overlaps && placed.length < 8) {
          placed.push({
            id: pt.point_id,
            x: cx,
            y: cy - 10,
            text: `${pt.strategy_label} B=${pt.batch_size}`,
            color: curve.color,
          });
        }
      }
    }
    return placed;
  }, [paretoCurves, viewport.toSvgX, viewport.toSvgY, innerW, innerH]);

  // Grouped "Why Pruned?" summary
  const prunedGroups = useMemo(() => {
    const byCode = new Map<string, PrunedCell[]>();
    for (const pr of result?.pruned ?? []) {
      const arr = byCode.get(pr.refusal.code) ?? [];
      arr.push(pr);
      byCode.set(pr.refusal.code, arr);
    }
    return Array.from(byCode.entries()).sort((a, b) => b[1].length - a[1].length);
  }, [result?.pruned]);

  const filteredPruned = useMemo(() => {
    const all = result?.pruned ?? [];
    if (prunedCodeFilter === 'all') return all;
    return all.filter((p) => p.refusal.code === prunedCodeFilter);
  }, [result?.pruned, prunedCodeFilter]);

  // Sortable table rows for [Table] view
  const tableRows = useMemo(() => {
    const base = showDominated
      ? (result?.points ?? [])
      : (result?.points ?? []).filter((p) => p.is_pareto);
    return [...base].sort((a, b) => {
      if (tableSort === 'gpu') return b.tok_s_per_gpu - a.tok_s_per_gpu;
      if (tableSort === 'lat') {
        const la = (a.tpot_ms ?? a.ttft_ms ?? a.t_step_ms);
        const lb = (b.tpot_ms ?? b.ttft_ms ?? b.t_step_ms);
        return la - lb;
      }
      if (tableSort === 'hbm') return b.memory_utilization_pct - a.memory_utilization_pct;
      return b.tok_s_per_user - a.tok_s_per_user;
    });
  }, [result?.points, showDominated, tableSort]);

  const pinnedKeys = useMemo(() => new Set(pinnedPts.map(pinCompositeKey)), [pinnedPts]);

  const renderMarker = (pt: SweepPoint, cx: number, cy: number, color: string) => {
    const isFocused = focusedPt?.point_id === pt.point_id;
    const isHovered = hoveredPt?.point_id === pt.point_id;
    const isPinned = pinnedKeys.has(pinCompositeKey(pt));
    const opacity = pt.is_pareto ? 0.96 : pt.meets_sla ? 0.34 : 0.15;
    const sz = pt.is_pareto ? (isFocused || isHovered ? 7.2 : 5.6) : (isFocused || isHovered ? 5 : 3.5);
    const stroke = isFocused || isPinned ? 'var(--ink-primary)' : '#ffffff';
    const sw = isFocused ? 2.2 : isPinned ? 1.8 : 1;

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

  const isNonCausal =
    taskArchetype !== 'causal_lm' && taskArchetype !== 'vlm';

  return (
    <div
      data-testid="pareto-sweep-view"
      className="h-full w-full flex min-h-0 overflow-hidden bg-[var(--bg-canvas)]"
    >
      {/* Left Sweep Configuration Rail */}
      <aside className="w-[244px] shrink-0 border-r border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-3 overflow-y-auto space-y-4 text-[11.5px]">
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

        <div className="space-y-1.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            {phase === 'decode' ? 'KV Context Length' : 'Prefill Prompt Length'}
          </div>
          <div className="flex flex-wrap gap-1">
            {CONTEXT_QUICK.map((c) => (
              <button
                key={c.value}
                type="button"
                onClick={() => setContextLen(c.value)}
                className={`px-2 py-0.5 rounded font-mono-code text-[11px] border ${
                  contextLen === c.value
                    ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                    : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
          <div className="px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] flex items-center justify-between">
            <BufferedNumberControl
              label={phase === 'decode' ? 'Custom KV' : 'Custom S'}
              title="Exact context length up to 1M (synced with Profiler & X-Ray)"
              value={contextLen}
              min={1}
              max={1048576}
              widthClass="w-20"
              presets={SEQ_PRESETS}
              onCommit={setContextLen}
            />
          </div>
          {declaredMaxContext != null && contextLen > declaredMaxContext && (
            <div className="text-[10px] text-[var(--ink-muted)] leading-snug">
              Exceeds config max ({formatCompactCtx(declaredMaxContext)}) — analytical extrapolation.
            </div>
          )}
        </div>

        <div>
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              SLA Cutoff ({phase === 'decode' ? 'Max TPOT ms' : 'Max TTFT ms'})
            </span>
            {maxLatencyMs && (
              <button
                type="button"
                onClick={() => setMaxLatencyMs('')}
                className="text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                Clear
              </button>
            )}
          </div>
          <input
            type="number"
            min="0"
            step="5"
            placeholder={phase === 'decode' ? 'e.g. 25 ms' : 'e.g. 2000 ms'}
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

      {/* Main Pareto Canvas + Decoupled Action Bar + Pinned Tray + Grouped Pruned Ledger */}
      <section className="flex-1 min-w-0 overflow-y-auto p-4 space-y-3">
        {/* Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-[14px] font-semibold text-[var(--ink-primary)] flex items-center gap-2">
              <span>Parallelism Strategy Sweep &amp; 2D Pareto Frontier</span>
              <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] uppercase">
                {phase} · {phase === 'decode' ? `KV=${contextLen}` : `S=${contextLen}`}
              </span>
              {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-blue)]" />}
            </h2>
            {result && (
              <p className="text-[11px] text-[var(--ink-muted)] font-mono-code mt-0.5">
                {result.cells_compiled} cells · {result.points_evaluated} pts in {result.elapsed_ms.toFixed(0)} ms ·{' '}
                <strong className="text-[var(--ink-primary)]">{result.pareto_ids.length} Pareto</strong> /{' '}
                {result.points.length} feasible / {result.pruned.length} pruned
              </p>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => triggerReeval(true)}
              disabled={loading}
              className="h-7 px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-secondary)] inline-flex items-center gap-1.5 disabled:opacity-45"
              title="Force fresh sweep evaluation bypassing PerfCache (?bypass_cache=true)"
            >
              <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
              <span>Re-eval</span>
            </button>

            <div
              className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
              role="group"
              aria-label="Sweep view mode"
            >
              <button
                type="button"
                onClick={() => setViewMode('chart')}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium ${
                  viewMode === 'chart'
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                }`}
              >
                <ScatterChart className="w-3 h-3" />
                <span>Chart</span>
              </button>
              <button
                type="button"
                onClick={() => setViewMode('table')}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium ${
                  viewMode === 'table'
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                }`}
              >
                <Table2 className="w-3 h-3" />
                <span>Frontier Table</span>
              </button>
            </div>
          </div>
        </div>

        {/* Non-causal info hint if user switched to decode */}
        {isNonCausal && phase === 'decode' && (
          <div className="rounded-lg border border-[#bfdbfe] bg-[#eff6ff] px-3 py-2 text-[11.5px] text-[#1e40af] flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5 shrink-0" />
              <span>
                This model is a <strong>{taskArchetype}</strong> architecture — Prefill throughput is typically primary over autoregressive Decode.
              </span>
            </span>
            <button
              type="button"
              onClick={() => onWhatIfChange({ ...whatIf, execMode: 'prefill' })}
              className="px-2 py-0.5 rounded bg-white border border-[#93c5fd] text-[11px] font-medium hover:bg-[#dbeafe] shrink-0"
            >
              Switch to Prefill
            </button>
          </div>
        )}

        {/* API Error Banner with Retry */}
        {error && (
          <div className="rounded-lg border border-[#fecaca] bg-[#fef2f2] p-3 text-xs text-[#991b1b] flex items-center justify-between gap-3">
            <span>{error}</span>
            <button
              type="button"
              onClick={() => triggerReeval(false)}
              className="px-2.5 py-1 rounded bg-white border border-[#fca5a5] text-[11px] font-medium hover:bg-[#fee2e2] shrink-0"
            >
              Retry
            </button>
          </div>
        )}

        {/* 0-SLA Match Guidance Banner */}
        {slaStats && slaStats.total > 0 && slaStats.matching === 0 && (
          <div
            data-testid="sla-empty-banner"
            className="rounded-lg border border-[#fcd34d] bg-[var(--accent-amber-soft)] px-3 py-2 text-[11.5px] text-[#92400e] flex flex-wrap items-center justify-between gap-2"
          >
            <span className="inline-flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>
                <strong>0 of {slaStats.total}</strong> feasible configs meet ≤ {parsedSlaMs} ms{' '}
                {phase === 'decode' ? 'TPOT' : 'TTFT'}
                {slaStats.bestMs != null
                  ? ` (fastest achieved: ${slaStats.bestMs.toFixed(2)} ms)`
                  : ''}
                . Relax the cutoff or add larger GPU counts.
              </span>
            </span>
            <button
              type="button"
              onClick={() => setMaxLatencyMs('')}
              className="px-2 py-0.5 rounded bg-white border border-[#f59e0b]/50 text-[11px] font-medium hover:bg-[#fef3c7] shrink-0"
            >
              Clear SLA
            </button>
          </div>
        )}

        {/* Main View: Zoomable 2D Pareto Chart OR Sortable Frontier Table */}
        {viewMode === 'chart' ? (
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 space-y-2">
            {/* Chart Toolbar: Zoom Controls + HW Legend */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1">
                <div className="inline-flex items-center rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-0.5">
                  <button
                    type="button"
                    onClick={viewport.zoomIn}
                    className="p-1 rounded hover:bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    title="Zoom in"
                    aria-label="Zoom in"
                  >
                    <Plus className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={viewport.zoomOut}
                    className="p-1 rounded hover:bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    title="Zoom out"
                    aria-label="Zoom out"
                  >
                    <Minus className="w-3.5 h-3.5" />
                  </button>
                  <div className="w-px h-3.5 bg-[var(--border-hairline)] mx-0.5" />
                  <button
                    type="button"
                    onClick={() => {
                      setArrowMode(false);
                      viewport.setMode('box');
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10.5px] font-medium inline-flex items-center gap-1 ${
                      !arrowMode && viewport.mode === 'box'
                        ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                    title="Drag a marquee box to zoom into Pareto knees"
                  >
                    <Crosshair className="w-3 h-3" />
                    <span>Box</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setArrowMode(false);
                      viewport.setMode('pan');
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10.5px] font-medium inline-flex items-center gap-1 ${
                      !arrowMode && viewport.mode === 'pan'
                        ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                    title="Drag to pan (or hold Shift+drag in Box mode)"
                  >
                    <Hand className="w-3 h-3" />
                    <span>Pan</span>
                  </button>
                  <button
                    type="button"
                    data-testid="pareto-arrow-mode-btn"
                    onClick={() => {
                      setArrowMode((v) => !v);
                      setDraftArrow(null);
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10.5px] font-medium inline-flex items-center gap-1 ${
                      arrowMode
                        ? 'bg-[var(--accent-blue)] text-white shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                    title="Drag directly from one hovered point to another to draw a vertical × speedup arrow"
                  >
                    <MoveUpRight className="w-3 h-3" />
                    <span>Arrow</span>
                  </button>
                  <div className="w-px h-3.5 bg-[var(--border-hairline)] mx-0.5" />
                  <button
                    type="button"
                    onClick={() => {
                      const src = result?.points ?? [];
                      viewport.fitToPoints(
                        src.map((p) => p.tok_s_per_user),
                        src.map((p) => p.tok_s_per_gpu)
                      );
                    }}
                    className="px-1.5 py-0.5 rounded text-[10.5px] text-[var(--ink-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--ink-primary)] inline-flex items-center gap-1"
                    title="Show all feasible points (including dominated)"
                  >
                    <Maximize2 className="w-3 h-3" />
                    <span>All</span>
                  </button>
                  {viewport.isZoomed && (
                    <button
                      type="button"
                      onClick={viewport.reset}
                      className="px-1.5 py-0.5 rounded text-[10.5px] text-[var(--accent-blue)] hover:bg-[var(--bg-surface)] font-medium inline-flex items-center gap-1"
                      title="Reset viewport to fitted Pareto frontier"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Fit</span>
                    </button>
                  )}
                </div>

                {speedupArrows.length > 0 && (
                  <button
                    type="button"
                    data-testid="pareto-clear-arrows-btn"
                    onClick={() => setSpeedupArrows([])}
                    className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[#fef2f2] hover:border-[#fca5a5] hover:text-[#991b1b] text-[10.5px] font-medium text-[var(--ink-secondary)] inline-flex items-center gap-1"
                    title="Clear all drawn speedup arrows"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>Clear ({speedupArrows.length})</span>
                  </button>
                )}

                <button
                  type="button"
                  data-testid="pareto-download-png-btn"
                  onClick={handleDownloadChartPng}
                  disabled={!result || result.points.length === 0 || exportingPng}
                  className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[10.5px] font-medium text-[var(--ink-primary)] inline-flex items-center gap-1 disabled:opacity-40"
                  title="Download 2× HiDPI PNG chart with title, legend, and drawn speedup arrows (ready to paste into slides)"
                >
                  <ImageDown className="w-3 h-3" />
                  <span>{exportingPng ? 'Saving…' : 'Save PNG'}</span>
                </button>

                <span className="hidden xl:inline text-[10px] text-[var(--ink-muted)] ml-1">
                  {arrowMode
                    ? 'Drag from one curve point to another to draw a speedup arrow · Click label to remove'
                    : 'Drag box to zoom · Shift+drag pan · ⌘/Ctrl+scroll'}
                </span>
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

            {/* Loading Skeleton / All-Pruned Empty State / Clipped SVG */}
            {!result && loading ? (
              <div className="h-[340px] flex flex-col items-center justify-center gap-2 text-xs text-[var(--ink-muted)] bg-[var(--bg-subtle)]/40 rounded border border-dashed border-[var(--border-hairline)]">
                <Loader2 className="w-5 h-5 animate-spin text-[var(--accent-blue)]" />
                <span>Compiling deployment cells &amp; computing 2D Pareto frontier…</span>
              </div>
            ) : result && result.points.length === 0 ? (
              <div
                data-testid="pareto-all-pruned-empty"
                className="h-[280px] flex flex-col items-center justify-center gap-2 text-center px-6 bg-[var(--bg-subtle)]/40 rounded border border-dashed border-[var(--border-strong)]"
              >
                <AlertTriangle className="w-5 h-5 text-[var(--accent-amber)]" />
                <div className="text-[13px] font-semibold text-[var(--ink-primary)]">
                  All {result.pruned.length} candidate deployment cells were pruned
                </div>
                <p className="text-[11.5px] text-[var(--ink-secondary)] max-w-md">
                  None of the selected GPU counts/strategies fit this model under current HBM or divisibility constraints. Try enabling 8×/16× GPUs, switching KV cache to FP8, or inspecting the &ldquo;Why Pruned?&rdquo; ledger below.
                </p>
              </div>
            ) : (
              <svg
                ref={viewport.svgRef}
                viewBox={`0 0 ${PLOT_LAYOUT.width} ${PLOT_LAYOUT.height}`}
                className={`w-full h-auto max-h-[430px] select-none touch-none ${
                  arrowMode
                    ? 'cursor-default'
                    : viewport.mode === 'pan'
                    ? viewport.isDragging
                      ? 'cursor-grabbing'
                      : 'cursor-grab'
                    : 'cursor-crosshair'
                }`}
                {...(arrowMode ? {} : viewport.handlers)}
              >
                <defs>
                  <clipPath id="pareto-plot-clip">
                    <rect
                      x={PLOT_LAYOUT.padL}
                      y={PLOT_LAYOUT.padT}
                      width={innerW}
                      height={innerH}
                    />
                  </clipPath>
                  <marker
                    id="speedup-arrow-gain"
                    markerWidth="8"
                    markerHeight="8"
                    refX="6.5"
                    refY="3.5"
                    orient="auto"
                    markerUnits="strokeWidth"
                  >
                    <path d="M0,0.5 L7,3.5 L0,6.5 z" fill="#059669" />
                  </marker>
                  <marker
                    id="speedup-arrow-loss"
                    markerWidth="8"
                    markerHeight="8"
                    refX="6.5"
                    refY="3.5"
                    orient="auto"
                    markerUnits="strokeWidth"
                  >
                    <path d="M0,0.5 L7,3.5 L0,6.5 z" fill="#e11d48" />
                  </marker>
                  <marker
                    id="speedup-arrow-draft"
                    markerWidth="8"
                    markerHeight="8"
                    refX="6.5"
                    refY="3.5"
                    orient="auto"
                    markerUnits="strokeWidth"
                  >
                    <path d="M0,0.5 L7,3.5 L0,6.5 z" fill="#2563eb" />
                  </marker>
                </defs>

                {/* Gridlines & Ticks */}
                {viewport.xTicks.map((val) => {
                  const x = viewport.toSvgX(val);
                  if (x < PLOT_LAYOUT.padL - 1 || x > PLOT_LAYOUT.padL + innerW + 1) return null;
                  return (
                    <g key={`px-${val}`}>
                      <line
                        x1={x}
                        y1={PLOT_LAYOUT.padT}
                        x2={x}
                        y2={PLOT_LAYOUT.padT + innerH}
                        stroke="var(--border-hairline)"
                        strokeDasharray="2 2"
                      />
                      <text
                        x={x}
                        y={PLOT_LAYOUT.padT + innerH + 15}
                        textAnchor="middle"
                        fontSize="9.5"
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
                  if (y < PLOT_LAYOUT.padT - 1 || y > PLOT_LAYOUT.padT + innerH + 1) return null;
                  return (
                    <g key={`py-${val}`}>
                      <line
                        x1={PLOT_LAYOUT.padL}
                        y1={y}
                        x2={PLOT_LAYOUT.padL + innerW}
                        y2={y}
                        stroke="var(--border-hairline)"
                        strokeDasharray="2 2"
                      />
                      <text
                        x={PLOT_LAYOUT.padL - 7}
                        y={y + 3}
                        textAnchor="end"
                        fontSize="9.5"
                        fill="var(--ink-muted)"
                        className="font-mono-code"
                      >
                        {formatLogTick(val)}
                      </text>
                    </g>
                  );
                })}

                {/* Clipped Plot Interior */}
                <g clipPath="url(#pareto-plot-clip)">
                  {/* SLA Shaded Feasible Region */}
                  {slaMinX != null && (
                    <g>
                      <rect
                        x={Math.max(PLOT_LAYOUT.padL, viewport.toSvgX(slaMinX))}
                        y={PLOT_LAYOUT.padT}
                        width={Math.max(
                          0,
                          PLOT_LAYOUT.padL +
                            innerW -
                            Math.max(PLOT_LAYOUT.padL, viewport.toSvgX(slaMinX))
                        )}
                        height={innerH}
                        fill="#10b981"
                        fillOpacity={0.07}
                      />
                      <line
                        x1={viewport.toSvgX(slaMinX)}
                        y1={PLOT_LAYOUT.padT}
                        x2={viewport.toSvgX(slaMinX)}
                        y2={PLOT_LAYOUT.padT + innerH}
                        stroke="#059669"
                        strokeWidth={1.5}
                        strokeDasharray="4 3"
                      />
                      <text
                        x={viewport.toSvgX(slaMinX) + 5}
                        y={PLOT_LAYOUT.padT + 13}
                        fontSize="9.5"
                        fill="#047857"
                        className="font-mono-code font-semibold"
                      >
                        SLA ≤ {maxLatencyMs}ms
                      </text>
                    </g>
                  )}

                  {/* Pareto Envelope Polylines */}
                  {paretoCurves.map((curve) => (
                    <polyline
                      key={`curve-${curve.hwId}`}
                      fill="none"
                      stroke={curve.color}
                      strokeWidth={2}
                      strokeOpacity={0.85}
                      points={curve.pts
                        .map((p) => `${viewport.toSvgX(p.tok_s_per_user)},${viewport.toSvgY(p.tok_s_per_gpu)}`)
                        .join(' ')}
                    />
                  ))}

                  {/* Scatter Points */}
                  {visiblePoints.map((pt) => {
                    const hwIdx = selectedHws.indexOf(pt.hardware_id);
                    const color = hwColor(pt.hardware_id, Math.max(0, hwIdx));
                    const cx = viewport.toSvgX(pt.tok_s_per_user);
                    const cy = viewport.toSvgY(pt.tok_s_per_gpu);
                    return (
                      <g
                        key={pt.point_id}
                        className="cursor-pointer"
                        onPointerEnter={() => {
                          setHoveredPt(pt);
                          if (arrowMode && draftArrowRef.current && pt.point_id !== draftArrowRef.current.fromPt.point_id) {
                            setDraftArrow((prev) => (prev ? { ...prev, toPt: pt } : null));
                          }
                        }}
                        onPointerLeave={() => {
                          setHoveredPt((prev) => (prev?.point_id === pt.point_id ? null : prev));
                          if (arrowMode && draftArrowRef.current?.toPt?.point_id === pt.point_id) {
                            setDraftArrow((prev) => (prev ? { ...prev, toPt: null } : null));
                          }
                        }}
                        onPointerDown={(e) => {
                          if (!arrowMode || e.button !== 0) return;
                          e.stopPropagation();
                          setDraftArrow({
                            fromPt: pt,
                            toPt: null,
                            cursorX: cx,
                            cursorY: cy,
                          });
                        }}
                        onClick={(e) => {
                          if (arrowMode) return;
                          e.stopPropagation();
                          if (viewport.consumeDidDrag()) return;
                          setFocusedPt(pt);
                          if (e.shiftKey) {
                            onInspectPoint(pt, 'xray');
                          }
                        }}
                      >
                        {/* Invisible hit target so hovering/snapping directly onto points is effortless */}
                        <circle cx={cx} cy={cy} r={10} fill="transparent" />
                        {renderMarker(pt, cx, cy, color)}
                      </g>
                    );
                  })}

                  {/* Non-overlapping Inline Frontier Knee Labels */}
                  {frontierLabels.map((lbl) => (
                    <text
                      key={`lbl-${lbl.id}`}
                      x={lbl.x}
                      y={lbl.y}
                      textAnchor="middle"
                      fontSize="8.5"
                      fill={lbl.color}
                      className="font-mono-code font-semibold pointer-events-none"
                    >
                      {lbl.text}
                    </text>
                  ))}

                  {/* Hover Snap Ring Halo in Arrow Mode (strictly on the exact hovered point!) */}
                  {arrowMode && hoveredPt && (
                    <circle
                      cx={viewport.toSvgX(hoveredPt.tok_s_per_user)}
                      cy={viewport.toSvgY(hoveredPt.tok_s_per_gpu)}
                      r={10.5}
                      fill="none"
                      stroke="#2563eb"
                      strokeWidth={1.75}
                      strokeDasharray="3 2"
                      className="pointer-events-none"
                    />
                  )}

                  {/* Committed Pure-Vertical Speedup Comparison Arrows (transparent text, no white box!) */}
                  {speedupArrows.map((arr) => {
                    const fPt = pointsById.get(arr.fromId) ?? arr.fromPt;
                    const tPt = pointsById.get(arr.toId) ?? arr.toPt;
                    const x1 = viewport.toSvgX(fPt.tok_s_per_user);
                    const y1 = viewport.toSvgY(fPt.tok_s_per_gpu);
                    const x2 = viewport.toSvgX(tPt.tok_s_per_user);
                    const y2 = viewport.toSvgY(tPt.tok_s_per_gpu);
                    const xArrow = x2;
                    const dy = y2 - y1;
                    const absDy = Math.max(1, Math.abs(dy));
                    const dirY = dy >= 0 ? 1 : -1;
                    const trimStart = Math.min(5, absDy * 0.15);
                    const trimEnd = Math.min(9, absDy * 0.22);
                    const sy = y1 + dirY * trimStart;
                    const ey = y2 - dirY * trimEnd;
                    const { label, isGain } = formatArrowSpeedup(fPt, tPt);
                    const strokeColor = isGain ? '#059669' : '#e11d48';
                    const markerId = isGain ? 'url(#speedup-arrow-gain)' : 'url(#speedup-arrow-loss)';
                    const my = (y1 + y2) / 2;
                    const placeLeft = xArrow > PLOT_LAYOUT.padL + innerW - 62;
                    const labelX = placeLeft ? xArrow - 6 : xArrow + 6;
                    const hitW = Math.max(36, label.length * 6.5 + 8);
                    return (
                      <g key={arr.id} data-testid="pareto-speedup-arrow">
                        {/* Subtle dashed horizontal anchor tick if fromPt & toPt differ in X */}
                        {Math.abs(x2 - x1) > 4 && (
                          <line
                            x1={x1}
                            y1={y1}
                            x2={xArrow}
                            y2={y1}
                            stroke={strokeColor}
                            strokeWidth={1}
                            strokeOpacity={0.45}
                            strokeDasharray="2.5 2.5"
                            className="pointer-events-none"
                          />
                        )}
                        {/* Pure vertical speedup shaft */}
                        <line
                          x1={xArrow}
                          y1={sy}
                          x2={xArrow}
                          y2={ey}
                          stroke={strokeColor}
                          strokeWidth={1.9}
                          markerEnd={markerId}
                          className="pointer-events-none"
                        />
                        {/* Transparent clickable speedup label (never hides close curves!) */}
                        <g
                          className="cursor-pointer"
                          onPointerDown={(e) => e.stopPropagation()}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSpeedupArrows((prev) => prev.filter((a) => a.id !== arr.id));
                          }}
                        >
                          <title>{`${fPt.hardware_id.toUpperCase()} ${fPt.strategy_label} B=${fPt.batch_size} → ${tPt.hardware_id.toUpperCase()} ${tPt.strategy_label} B=${tPt.batch_size}: ${label} throughput/GPU (Click to remove)`}</title>
                          <rect
                            x={placeLeft ? labelX - hitW : labelX - 2}
                            y={my - 9}
                            width={hitW}
                            height={18}
                            fill="transparent"
                          />
                          <text
                            x={labelX}
                            y={my + 3.5}
                            textAnchor={placeLeft ? 'end' : 'start'}
                            fontSize="10.5"
                            fontWeight="700"
                            fill={strokeColor}
                            className="font-mono-code"
                          >
                            {label}
                          </text>
                        </g>
                      </g>
                    );
                  })}

                  {/* Live Draft Pure-Vertical Speedup Arrow while Dragging */}
                  {draftArrow && (() => {
                    const x1 = viewport.toSvgX(draftArrow.fromPt.tok_s_per_user);
                    const y1 = viewport.toSvgY(draftArrow.fromPt.tok_s_per_gpu);
                    const x2 = draftArrow.toPt
                      ? viewport.toSvgX(draftArrow.toPt.tok_s_per_user)
                      : draftArrow.cursorX;
                    const y2 = draftArrow.toPt
                      ? viewport.toSvgY(draftArrow.toPt.tok_s_per_gpu)
                      : draftArrow.cursorY;
                    const xArrow = x2;
                    const preview = draftArrow.toPt
                      ? formatArrowSpeedup(draftArrow.fromPt, draftArrow.toPt)
                      : null;
                    const my = (y1 + y2) / 2;
                    const placeLeft = xArrow > PLOT_LAYOUT.padL + innerW - 62;
                    const labelX = placeLeft ? xArrow - 6 : xArrow + 6;
                    return (
                      <g className="pointer-events-none">
                        <circle
                          cx={x1}
                          cy={y1}
                          r={8.5}
                          fill="none"
                          stroke="#2563eb"
                          strokeWidth={1.75}
                        />
                        {Math.abs(x2 - x1) > 4 && (
                          <line
                            x1={x1}
                            y1={y1}
                            x2={xArrow}
                            y2={y1}
                            stroke="#2563eb"
                            strokeWidth={1}
                            strokeOpacity={0.5}
                            strokeDasharray="2.5 2.5"
                          />
                        )}
                        <line
                          x1={xArrow}
                          y1={y1}
                          x2={xArrow}
                          y2={y2}
                          stroke="#2563eb"
                          strokeWidth={1.9}
                          strokeDasharray="4 3"
                          markerEnd="url(#speedup-arrow-draft)"
                        />
                        {preview && (
                          <text
                            x={labelX}
                            y={my + 3.5}
                            textAnchor={placeLeft ? 'end' : 'start'}
                            fontSize="10.5"
                            fontWeight="700"
                            fill="#1d4ed8"
                            className="font-mono-code"
                          >
                            {preview.label}
                          </text>
                        )}
                      </g>
                    );
                  })()}

                  {/* Marquee Zoom Selection Box */}
                  {viewport.marquee && (
                    <rect
                      x={viewport.marquee.x}
                      y={viewport.marquee.y}
                      width={viewport.marquee.width}
                      height={viewport.marquee.height}
                      fill="var(--accent-blue)"
                      fillOpacity={0.12}
                      stroke="var(--accent-blue)"
                      strokeWidth={1.2}
                      strokeDasharray="3 2"
                    />
                  )}
                </g>

                {/* Axes Frame */}
                <line
                  x1={PLOT_LAYOUT.padL}
                  y1={PLOT_LAYOUT.padT + innerH}
                  x2={PLOT_LAYOUT.padL + innerW}
                  y2={PLOT_LAYOUT.padT + innerH}
                  stroke="var(--border-strong)"
                />
                <line
                  x1={PLOT_LAYOUT.padL}
                  y1={PLOT_LAYOUT.padT}
                  x2={PLOT_LAYOUT.padL}
                  y2={PLOT_LAYOUT.padT + innerH}
                  stroke="var(--border-strong)"
                />

                {/* Axis Titles */}
                <text
                  x={PLOT_LAYOUT.padL + innerW / 2}
                  y={PLOT_LAYOUT.height - 6}
                  textAnchor="middle"
                  fontSize="10.5"
                  fill="var(--ink-secondary)"
                >
                  Interactivity — tok/s per user (higher is faster)
                </text>
                <text
                  x={14}
                  y={PLOT_LAYOUT.padT + innerH / 2}
                  textAnchor="middle"
                  fontSize="10.5"
                  fill="var(--ink-secondary)"
                  transform={`rotate(-90, 14, ${PLOT_LAYOUT.padT + innerH / 2})`}
                >
                  Throughput — tok/s per GPU (higher is cheaper)
                </text>
              </svg>
            )}

            {/* DECOUPLED Hover Preview Readout (never alters Focused Action Bar!) */}
            <div className="min-h-[26px] px-2.5 py-1 rounded bg-[var(--bg-subtle)]/70 border border-[var(--border-hairline)]/60 flex flex-wrap items-center justify-between gap-2 text-[10.5px] font-mono-code">
              {hoveredPt ? (
                <div className="flex flex-wrap items-center gap-2 text-[var(--ink-secondary)]">
                  <span className="text-[9.5px] uppercase tracking-wider font-sans font-semibold text-[var(--ink-muted)]">
                    Hover
                  </span>
                  <strong className="text-[var(--ink-primary)]">{hoveredPt.hardware_id.toUpperCase()}</strong>
                  <span>
                    {hoveredPt.strategy_label} ({hoveredPt.total_gpus}G) · B={hoveredPt.batch_size}
                  </span>
                  <span>
                    {hoveredPt.tpot_ms != null
                      ? `TPOT ${hoveredPt.tpot_ms.toFixed(2)}ms`
                      : `TTFT ${(hoveredPt.ttft_ms ?? hoveredPt.t_step_ms).toFixed(1)}ms`}
                  </span>
                  <span className="text-[var(--ink-primary)] font-semibold">
                    {hoveredPt.tok_s_per_user.toFixed(1)} tok/s/u
                  </span>
                  <span className="text-[var(--ink-primary)] font-semibold">
                    {hoveredPt.tok_s_per_gpu.toFixed(0)} tok/s/GPU
                  </span>
                  <span>HBM {hoveredPt.memory_utilization_pct.toFixed(0)}%</span>
                  <span>Comm {hoveredPt.comm_share_pct.toFixed(0)}%</span>
                </div>
              ) : (
                <span className="font-sans text-[var(--ink-muted)]">
                  Hover any point to preview metrics · Click to lock focus for Pin / Profile (Shift+Click jumps to X-Ray).
                </span>
              )}
            </div>

            {/* DECOUPLED Focused Point Action Bar — buttons ALWAYS target focusedPt */}
            {focusedPt && (() => {
              const bc = boundColor(focusedPt.dominant_bound);
              const isPinned = pinnedKeys.has(pinCompositeKey(focusedPt));
              return (
                <div
                  data-testid="pareto-focused-bar"
                  className="px-3 py-2 rounded-md bg-[var(--accent-blue-soft)]/75 border border-[var(--accent-blue)]/30 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-code"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[9.5px] uppercase tracking-wider font-sans font-semibold px-1.5 py-0.5 rounded bg-[var(--accent-blue)] text-white">
                      Selected
                    </span>
                    <strong className="text-[var(--ink-primary)]">{focusedPt.hardware_id.toUpperCase()}</strong>
                    <span className="px-1.5 py-0.5 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--ink-primary)]">
                      {focusedPt.strategy_label} ({focusedPt.total_gpus} GPU)
                    </span>
                    <span>B={focusedPt.batch_size}</span>
                    <span>
                      {focusedPt.tpot_ms != null
                        ? `TPOT ${focusedPt.tpot_ms.toFixed(2)}ms`
                        : `TTFT ${(focusedPt.ttft_ms ?? focusedPt.t_step_ms).toFixed(1)}ms`}
                    </span>
                    <span className="text-[var(--ink-primary)] font-semibold">
                      {focusedPt.tok_s_per_user.toFixed(1)} tok/s/u
                    </span>
                    <span className="text-[var(--ink-primary)] font-semibold">
                      {focusedPt.tok_s_per_gpu.toFixed(0)} tok/s/GPU
                    </span>
                    <span>HBM {focusedPt.memory_utilization_pct.toFixed(0)}%</span>
                    <span
                      className="px-1.5 py-[1px] rounded text-[9.5px] uppercase font-semibold"
                      style={{ background: bc.bg, color: bc.text }}
                    >
                      {focusedPt.dominant_bound}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 font-sans">
                    <button
                      type="button"
                      onClick={() => onTogglePin(focusedPt)}
                      className="h-7 px-2.5 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-medium inline-flex items-center gap-1"
                    >
                      <Pin className="w-3 h-3" />
                      <span>{isPinned ? 'Unpin' : 'Pin'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onInspectPoint(focusedPt, 'perf')}
                      className="h-7 px-2.5 rounded bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium inline-flex items-center gap-1 hover:opacity-90"
                    >
                      <Activity className="w-3 h-3" />
                      <span>Profile in Tab 2 →</span>
                    </button>
                  </div>
                </div>
              );
            })()}
          </div>
        ) : (
          /* Frontier Table View */
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-3 py-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-[var(--ink-primary)]">
                {showDominated ? 'All Feasible Configurations' : 'Pareto Frontier Configurations'} ({tableRows.length})
              </span>
              <select
                aria-label="Sort frontier table"
                value={tableSort}
                onChange={(e) => setTableSort(e.target.value as 'user' | 'gpu' | 'lat' | 'hbm')}
                className="h-6 px-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px] text-[var(--ink-secondary)]"
              >
                <option value="user">Sort: Interactivity (tok/s/u)</option>
                <option value="gpu">Sort: Throughput (tok/s/GPU)</option>
                <option value="lat">Sort: Lowest Latency</option>
                <option value="hbm">Sort: HBM Utilization</option>
              </select>
            </div>
            <div className="overflow-x-auto max-h-[420px]">
              <table className="w-full text-left border-collapse text-[11.5px]">
                <thead className="sticky top-0 bg-[var(--bg-chrome)] text-[10px] uppercase tracking-wider text-[var(--ink-muted)] border-b border-[var(--border-hairline)]">
                  <tr>
                    <th className="py-1.5 px-2.5">HW</th>
                    <th className="py-1.5 px-2">Strategy</th>
                    <th className="py-1.5 px-2 text-right">GPUs</th>
                    <th className="py-1.5 px-2 text-right">B</th>
                    <th className="py-1.5 px-2 text-right">{phase === 'decode' ? 'TPOT' : 'TTFT'}</th>
                    <th className="py-1.5 px-2 text-right">tok/s/u</th>
                    <th className="py-1.5 px-2 text-right">tok/s/GPU</th>
                    <th className="py-1.5 px-2 text-right">HBM</th>
                    <th className="py-1.5 px-2 text-right">Comm</th>
                    <th className="py-1.5 px-2">Bound</th>
                    <th className="py-1.5 px-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code">
                  {tableRows.map((pt) => {
                    const bc = boundColor(pt.dominant_bound);
                    const isPinned = pinnedKeys.has(pinCompositeKey(pt));
                    const isSel = focusedPt?.point_id === pt.point_id;
                    return (
                      <tr
                        key={pt.point_id}
                        onClick={() => setFocusedPt(pt)}
                        className={`cursor-pointer ${
                          isSel ? 'bg-[var(--accent-blue-soft)]' : 'hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <td className="py-1.5 px-2.5 font-semibold text-[var(--ink-primary)]">
                          {pt.hardware_id.toUpperCase()}
                          {pt.is_pareto && (
                            <span className="ml-1.5 text-[9px] px-1 py-[1px] rounded bg-[var(--fam-linear-fill)] text-[var(--accent-teal)] font-sans">
                              Pareto
                            </span>
                          )}
                        </td>
                        <td className="py-1.5 px-2">{pt.strategy_label}</td>
                        <td className="py-1.5 px-2 text-right">{pt.total_gpus}</td>
                        <td className="py-1.5 px-2 text-right">{pt.batch_size}</td>
                        <td className="py-1.5 px-2 text-right">
                          {(pt.tpot_ms ?? pt.ttft_ms ?? pt.t_step_ms).toFixed(2)}ms
                        </td>
                        <td className="py-1.5 px-2 text-right font-semibold text-[var(--ink-primary)]">
                          {pt.tok_s_per_user.toFixed(1)}
                        </td>
                        <td className="py-1.5 px-2 text-right font-semibold text-[var(--ink-primary)]">
                          {pt.tok_s_per_gpu.toFixed(0)}
                        </td>
                        <td className="py-1.5 px-2 text-right">{pt.memory_utilization_pct.toFixed(0)}%</td>
                        <td className="py-1.5 px-2 text-right">{pt.comm_share_pct.toFixed(0)}%</td>
                        <td className="py-1.5 px-2">
                          <span
                            className="px-1.5 py-[1px] rounded text-[9.5px] font-semibold uppercase"
                            style={{ background: bc.bg, color: bc.text }}
                          >
                            {pt.dominant_bound}
                          </span>
                        </td>
                        <td className="py-1.5 px-2 text-right whitespace-nowrap font-sans">
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onTogglePin(pt);
                              }}
                              className={`px-1.5 py-0.5 rounded border text-[10.5px] ${
                                isPinned
                                  ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                                  : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                              }`}
                            >
                              {isPinned ? 'Pinned' : 'Pin'}
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onInspectPoint(pt, 'perf');
                              }}
                              className="px-2 py-0.5 rounded bg-[var(--accent)] text-[var(--accent-fg)] text-[10.5px] font-medium"
                            >
                              Profile →
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Pinned Side-by-Side Compare Tray (persisted across tab switches & reloads) */}
        {pinnedPts.length > 0 && (
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 space-y-2">
            <div className="flex items-center justify-between text-[11.5px]">
              <span className="font-semibold text-[var(--ink-primary)] flex items-center gap-1.5">
                <Pin className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
                <span>Pinned Comparison ({pinnedPts.length}/4) — synced with Profiler switcher</span>
              </span>
              <button
                type="button"
                onClick={onClearPins}
                className="text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                Clear pins
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
              {pinnedPts.map((pt) => {
                const key = pinCompositeKey(pt);
                return (
                  <div
                    key={key}
                    className="rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-2.5 text-[11px] font-mono-code space-y-1 relative"
                  >
                    <button
                      type="button"
                      onClick={() => onTogglePin(pt)}
                      className="absolute top-1.5 right-1.5 p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                      title="Unpin"
                      aria-label="Unpin configuration"
                    >
                      <X className="w-3 h-3" />
                    </button>
                    <div className="font-sans font-semibold text-[var(--ink-primary)] pr-5">
                      {pt.hardware_id.toUpperCase()} · {pt.strategy_label}
                    </div>
                    <div className="text-[10px] text-[var(--ink-secondary)] flex flex-wrap items-center gap-1">
                      <span>
                        {pt.total_gpus}G · B={pt.batch_size} ·{' '}
                        {pt.phase === 'decode' ? `KV=${pt.kv_len}` : `S=${pt.seq_len}`}
                      </span>
                      <span className="px-1 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)] uppercase">
                        {pt.engine}
                      </span>
                      {pt.kv_dtype && (
                        <span className="px-1 rounded bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
                          {pt.kv_dtype}
                        </span>
                      )}
                    </div>
                    <div className="pt-1 border-t border-[var(--border-hairline)] space-y-0.5 text-[10.5px]">
                      <div>
                        {pt.phase === 'decode' ? 'TPOT' : 'TTFT'}:{' '}
                        <strong>{(pt.tpot_ms ?? pt.ttft_ms ?? pt.t_step_ms).toFixed(2)} ms</strong>
                      </div>
                      <div>
                        User: <strong>{pt.tok_s_per_user.toFixed(1)} tok/s</strong>
                      </div>
                      <div>
                        GPU: <strong>{pt.tok_s_per_gpu.toFixed(0)} tok/s</strong>
                      </div>
                      <div>
                        HBM: {pt.memory_utilization_pct.toFixed(0)}% · Comm: {pt.comm_share_pct.toFixed(0)}%
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onInspectPoint(pt, 'perf')}
                      className="w-full mt-1 h-6 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] font-sans text-[10.5px] font-medium"
                    >
                      Open in Profiler →
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Collapsible "Why Pruned?" Refusal Ledger (Grouped by refusal.code with counts) */}
        {result && result.pruned.length > 0 && (
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-3 py-2 bg-[var(--bg-chrome)] flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setShowPruned((v) => !v)}
                className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              >
                {showPruned ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <AlertTriangle className="w-3.5 h-3.5 text-[var(--accent-amber)]" />
                <span>Why Pruned? ({result.pruned.length} infeasible deployment cells)</span>
              </button>
              <div className="flex flex-wrap items-center gap-1 font-mono-code text-[10px]">
                <button
                  type="button"
                  onClick={() => {
                    setPrunedCodeFilter('all');
                    setShowPruned(true);
                  }}
                  className={`px-1.5 py-0.5 rounded border ${
                    prunedCodeFilter === 'all'
                      ? 'bg-[var(--bg-surface)] border-[var(--border-strong)] text-[var(--ink-primary)] font-semibold'
                      : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  all ({result.pruned.length})
                </button>
                {prunedGroups.map(([code, items]) => (
                  <button
                    key={code}
                    type="button"
                    onClick={() => {
                      setPrunedCodeFilter(code);
                      setShowPruned(true);
                    }}
                    className={`px-1.5 py-0.5 rounded border ${
                      prunedCodeFilter === code
                        ? 'bg-[#fef2f2] border-[#fca5a5] text-[#991b1b] font-semibold'
                        : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] text-[#991b1b]/80 hover:border-[#fca5a5]'
                    }`}
                  >
                    {code} ({items.length})
                  </button>
                ))}
              </div>
            </div>
            {showPruned && (
              <div className="divide-y divide-[var(--border-hairline)] max-h-[220px] overflow-y-auto text-[11px] font-mono-code">
                {filteredPruned.map((pr, i) => (
                  <div
                    key={`${pr.hardware_id}-${pr.strategy_label}-${i}`}
                    className="px-3 py-1.5 flex items-center justify-between gap-3"
                  >
                    <span className="text-[var(--ink-primary)] shrink-0">
                      {pr.hardware_id.toUpperCase()} · {pr.strategy_label} ({pr.total_gpus} GPU)
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-[#fef2f2] text-[#991b1b] text-[10px] shrink-0">
                      {pr.refusal.code}
                    </span>
                    <span className="font-sans text-[var(--ink-muted)] truncate flex-1" title={pr.refusal.message}>
                      {pr.refusal.message}
                    </span>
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
