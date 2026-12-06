import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Code2, Layers, PanelRightOpen } from 'lucide-react';
import type {
  ExecMode,
  GraphEdge,
  ModelIR,
  OverlayMode,
  PresetsResponse,
  PresetSummary,
  RecentModelSummary,
  SourceRef,
  WhatIfState,
} from './types/ir';
import { GlobalWorkbenchHeader } from './components/GlobalWorkbenchHeader';
import { ModelPicker } from './components/ModelPicker';
import { ModelCatalog } from './components/ModelCatalog';
import { DiagramCanvas } from './components/DiagramCanvas';
import { XRayLocalToolbar } from './components/XRayLocalToolbar';
import { RightInspector, type InspectorTab } from './components/RightInspector';
import { PerfProfilerView } from './components/PerfProfilerView';
import { ParetoSweepView } from './components/ParetoSweepView';
import {
  TraceProgressModal,
  type TraceProgressState,
} from './components/TraceProgressModal';
import { getAncestorIds, mapCodeLineToNode, mapNodeToCode } from './lib/sourceSync';
import { streamTraceProgress, TraceStreamError } from './lib/traceStream';
import {
  evaluatePerf,
  fetchPerfMetadata,
  findMatchingExecOpsForNode,
  isSyntheticCollective,
  pinCompositeKey,
} from './lib/perfApi';
import {
  DEFAULT_PARALLEL_CONFIG,
  type EvalResult,
  type HardwareSpec,
  type OpCost,
  type ParallelConfig,
  type PerfDeploymentState,
  type SweepPoint,
  type WorkspaceTab,
} from './types/perf';

const RECENT_STORAGE_KEY = 'hf-explorer:recent-models:v1';
const PINNED_STORAGE_PREFIX = 'hf-explorer:pinned-pts:v1:';

const PHASE_ERROR_LABELS: Record<string, string> = {
  resolve: 'loading model config',
  safetensors: 'inspecting checkpoint precision',
  trace: 'tracing forward pass',
  lift: 'building diagram & metrics',
  validate: 'verifying parameter & shape accuracy',
};

function readLocalRecent(): RecentModelSummary[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(RECENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 10) : [];
  } catch {
    return [];
  }
}

function saveLocalRecent(entry: RecentModelSummary): RecentModelSummary[] {
  const existing = readLocalRecent().filter(
    (r) => !(r.target === entry.target && r.revision === entry.revision)
  );
  const next = [entry, ...existing].slice(0, 10);
  try {
    window.localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage quota failures
  }
  return next;
}

function removeLocalRecent(target: string, revision = 'main'): RecentModelSummary[] {
  const rev = (revision || 'main').trim() || 'main';
  const next = readLocalRecent().filter(
    (r) => !(r.target === target && (r.revision || 'main') === rev)
  );
  try {
    window.localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore
  }
  return next;
}

function clearLocalRecent(): void {
  try {
    window.localStorage.removeItem(RECENT_STORAGE_KEY);
  } catch {
    // ignore
  }
}

function readPinnedForModel(modelId: string): SweepPoint[] {
  if (typeof window === 'undefined' || !modelId) return [];
  try {
    const raw = window.localStorage.getItem(`${PINNED_STORAGE_PREFIX}${modelId}`);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((p) => p && typeof p.point_id === 'string' && typeof p.hardware_id === 'string' && p.parallel)
      .slice(0, 4);
  } catch {
    return [];
  }
}

function writePinnedForModel(modelId: string, pts: SweepPoint[]): void {
  if (typeof window === 'undefined' || !modelId) return;
  try {
    if (pts.length === 0) {
      window.localStorage.removeItem(`${PINNED_STORAGE_PREFIX}${modelId}`);
    } else {
      window.localStorage.setItem(`${PINNED_STORAGE_PREFIX}${modelId}`, JSON.stringify(pts.slice(0, 4)));
    }
  } catch {
    // ignore storage quota errors
  }
}

function mergeRecentLists(
  serverList: RecentModelSummary[],
  localList: RecentModelSummary[]
): RecentModelSummary[] {
  const byKey = new Map<string, RecentModelSummary>();
  for (const item of [...serverList, ...localList]) {
    const k = `${item.target}@${item.revision || 'main'}`;
    const prev = byKey.get(k);
    if (!prev || (item.updated_at || 0) > (prev.updated_at || 0)) {
      byKey.set(k, item);
    }
  }
  return Array.from(byKey.values())
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))
    .slice(0, 10);
}

function isAutoregressiveArchetype(arch: ModelIR['model']['task_archetype']): boolean {
  return arch === 'causal_lm' || arch === 'vlm';
}

function readInitialUrlParams(): {
  model: string | null;
  revision: string;
  whatIf: WhatIfState;
  tab: WorkspaceTab;
  hasExplicitTab: boolean;
  hasExplicitMode: boolean;
  hw: string;
  engine: 'vllm' | 'eager';
  parallel: ParallelConfig;
  prefixLen: number;
  kvDtype: string | null;
} {
  const defaults: WhatIfState = {
    execMode: 'decode',
    batchSize: 1,
    seqLen: 4096,
    kvLen: 4096,
  };
  if (typeof window === 'undefined') {
    return {
      model: null,
      revision: 'main',
      whatIf: defaults,
      tab: 'sweep',
      hasExplicitTab: false,
      hasExplicitMode: false,
      hw: 'b200',
      engine: 'vllm',
      parallel: DEFAULT_PARALLEL_CONFIG,
      prefixLen: 0,
      kvDtype: null,
    };
  }
  const sp = new URLSearchParams(window.location.search);
  const model = sp.get('model')?.trim() || null;
  const revision = sp.get('rev')?.trim() || 'main';
  const modeParam = sp.get('mode');
  const hasExplicitMode = modeParam === 'prefill' || modeParam === 'decode';
  const execMode: ExecMode = modeParam === 'prefill' ? 'prefill' : 'decode';
  const tabParam = sp.get('tab');
  const hasExplicitTab = tabParam === 'sweep' || tabParam === 'perf' || tabParam === 'xray';
  const tab: WorkspaceTab = hasExplicitTab ? tabParam : 'sweep';
  const hw = sp.get('hw')?.trim() || 'b200';
  const engine: 'vllm' | 'eager' = sp.get('eng') === 'eager' ? 'eager' : 'vllm';
  const parseClamped = (key: string, fallback: number, min: number, max: number) => {
    const v = parseInt(sp.get(key) || '', 10);
    return Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  };

  const tp = parseClamped('tp', 1, 1, 64);
  const ep = parseClamped('ep', 1, 1, 256);
  const adp = parseClamped('adp', 1, 1, 256);
  const pp = parseClamped('pp', 1, 1, 64);
  const defaultTpMoe = ep > 1 ? 1 : tp;
  const tpMoe = parseClamped('tp_moe', defaultTpMoe, 1, 64);
  const spFlag = sp.get('sp') === '1' || sp.get('sp') === 'true';
  const prefixLen = parseClamped('prefix', 0, 0, 1048575);
  const kvDtypeRaw = sp.get('kvdtype')?.trim() || '';
  const kvDtype = kvDtypeRaw && kvDtypeRaw !== 'auto' ? kvDtypeRaw : null;

  const parallel: ParallelConfig = {
    tp_attn: tp,
    tp_ffn: tp,
    tp_moe: tpMoe,
    ep,
    dp_attn: adp,
    pp,
    dp_replicas: 1,
    sequence_parallel: spFlag && tp > 1,
    shard_overrides: {},
  };

  return {
    model,
    revision,
    tab,
    hasExplicitTab,
    hasExplicitMode,
    hw,
    engine,
    parallel,
    prefixLen,
    kvDtype,
    whatIf: {
      execMode,
      batchSize: parseClamped('b', defaults.batchSize, 1, 1024),
      seqLen: parseClamped('s', defaults.seqLen, 1, 1048576),
      kvLen: parseClamped('kv', defaults.kvLen, 1, 1048576),
    },
  };
}

function computeDefaultInspectorWidth(): number {
  if (typeof window === 'undefined') return 460;
  return Math.round(Math.min(580, Math.max(380, window.innerWidth * 0.4)));
}

export const App: React.FC = () => {
  const initialUrl = useMemo(() => readInitialUrlParams(), []);
  const initialUrlConsumedRef = useRef<boolean>(false);

  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [recentModels, setRecentModels] = useState<RecentModelSummary[]>(() => readLocalRecent());
  const [transformersVersion, setTransformersVersion] = useState<string>('');
  const [ir, setIr] = useState<ModelIR | null>(null);
  const [activeRevision, setActiveRevision] = useState<string>(initialUrl.revision);
  const [activeFetchSafetensors, setActiveFetchSafetensors] = useState<boolean>(true);
  const [loading, setLoading] = useState(false);
  const [showProgressModal, setShowProgressModal] = useState(false);
  const [traceProgress, setTraceProgress] = useState<TraceProgressState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const modalDelayRef = useRef<number | null>(null);

  // Diagram state (Tab 3 X-Ray)
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [secondaryHighlightedNodeIds, setSecondaryHighlightedNodeIds] = useState<Set<string>>(
    () => new Set()
  );
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [focusOrigin, setFocusOrigin] = useState<'diagram' | 'code' | null>(null);
  const [rawOps, setRawOps] = useState(false);
  const [overlay, setOverlay] = useState<OverlayMode>('family');
  const [drillFromOpLabel, setDrillFromOpLabel] = useState<string | null>(null);

  // Per-tab Inspector state (Tab 2 defaults CLOSED; Tab 3 defaults OPEN)
  const [perfInspectorOpen, setPerfInspectorOpen] = useState<boolean>(false);
  const [xrayInspectorOpen, setXrayInspectorOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('details');
  const [inspectorWidth, setInspectorWidth] = useState<number>(computeDefaultInspectorWidth);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const draggingRef = useRef(false);

  // Synced Code browser state
  const [activeFile, setActiveFile] = useState<string>('');
  const [scrollToLine, setScrollToLine] = useState<number | null>(null);
  const [scrollNonce, setScrollNonce] = useState(0);
  const [lineMatchInfo, setLineMatchInfo] = useState<{
    current: number;
    total: number;
    line: number;
  } | null>(null);

  // Live Prefill / Decode What-If state
  const [whatIf, setWhatIf] = useState<WhatIfState>(initialUrl.whatIf);

  // Cross-tab Analytical Performance Workbench state
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>(initialUrl.tab);
  const [hardwareList, setHardwareList] = useState<HardwareSpec[]>([]);
  const [perfDeployment, setPerfDeployment] = useState<PerfDeploymentState>({
    hardwareId: initialUrl.hw,
    engine: initialUrl.engine,
    parallel: initialUrl.parallel,
    prefixLen: initialUrl.prefixLen,
    kvDtype: initialUrl.kvDtype,
  });
  const [perfEval, setPerfEval] = useState<EvalResult | null>(null);
  const [perfEvalLoading, setPerfEvalLoading] = useState<boolean>(false);
  const [perfEvalError, setPerfEvalError] = useState<string | null>(null);
  const [perfRetryNonce, setPerfRetryNonce] = useState<number>(0);
  const [selectedExecOpId, setSelectedExecOpId] = useState<string | null>(null);
  const [pinnedPts, setPinnedPts] = useState<SweepPoint[]>([]);
  const lastEvalKeyRef = useRef<string | null>(null);

  const inspectorOpen = workspaceTab === 'perf' ? perfInspectorOpen : xrayInspectorOpen;
  const setActiveInspectorOpen = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      if (workspaceTab === 'perf') {
        setPerfInspectorOpen(next);
      } else if (workspaceTab === 'xray') {
        setXrayInspectorOpen(next);
      }
    },
    [workspaceTab]
  );

  useEffect(() => {
    fetchPerfMetadata()
      .then((meta) => setHardwareList(meta.hardware))
      .catch(() => {
        // Non-fatal; fallback hardware list is built into views
      });
  }, []);

  const isCurrentModelMoE = useMemo(() => {
    if (!ir) return false;
    return (
      ir.model.named_axes.some((a) => a.symbol === 'E' && a.value > 1) ||
      ir.nodes.some((n) => n.metrics.moe_num_experts > 1)
    );
  }, [ir]);

  // Hydrate pinned configs per model from localStorage
  useEffect(() => {
    if (!ir?.model.id) {
      setPinnedPts([]);
      return;
    }
    setPinnedPts(readPinnedForModel(ir.model.id));
  }, [ir?.model.id]);

  const handleTogglePin = useCallback(
    (pt: SweepPoint) => {
      if (!ir?.model.id) return;
      const targetKey = pinCompositeKey(pt);
      setPinnedPts((prev) => {
        const exists = prev.some((p) => pinCompositeKey(p) === targetKey);
        const next = exists
          ? prev.filter((p) => pinCompositeKey(p) !== targetKey)
          : [...prev, pt].slice(-4);
        writePinnedForModel(ir.model.id, next);
        return next;
      });
    },
    [ir?.model.id]
  );

  const handleClearPins = useCallback(() => {
    if (!ir?.model.id) return;
    setPinnedPts([]);
    writePinnedForModel(ir.model.id, []);
  }, [ir?.model.id]);

  // Reset per-model deployment & selection when switching to a different model
  const prevModelIdRef = useRef<string | null>(null);
  useEffect(() => {
    const curId = ir?.model.id ?? null;
    if (curId && prevModelIdRef.current && curId !== prevModelIdRef.current) {
      setPerfDeployment((prev) => ({
        ...prev,
        parallel: DEFAULT_PARALLEL_CONFIG,
        prefixLen: 0,
      }));
      setSelectedExecOpId(null);
      setSecondaryHighlightedNodeIds(new Set());
      setDrillFromOpLabel(null);
      setPerfEval(null);
      lastEvalKeyRef.current = null;
    }
    prevModelIdRef.current = curId;
  }, [ir?.model.id]);

  // Debounced live single-point SoL evaluation (PAUSED while on Tab 1 Sweep!)
  const evalRequestKey = useMemo(() => {
    if (!ir) return null;
    return JSON.stringify({
      target: ir.model.id,
      revision: activeRevision,
      fetchSafetensors: activeFetchSafetensors,
      whatIf,
      perfDeployment,
      perfRetryNonce,
    });
  }, [ir, activeRevision, activeFetchSafetensors, whatIf, perfDeployment, perfRetryNonce]);

  useEffect(() => {
    if (!ir || !evalRequestKey) {
      setPerfEval(null);
      lastEvalKeyRef.current = null;
      return;
    }
    if (workspaceTab === 'sweep') return;
    if (lastEvalKeyRef.current === evalRequestKey) return;

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPerfEvalLoading(true);
      setPerfEvalError(null);
      evaluatePerf({
        target: ir.model.id,
        revision: activeRevision,
        fetchSafetensors: activeFetchSafetensors,
        hardwareId: perfDeployment.hardwareId,
        engine: perfDeployment.engine,
        parallel: perfDeployment.parallel,
        workload: {
          phase: whatIf.execMode,
          batch_size: whatIf.batchSize,
          seq_len: whatIf.seqLen,
          kv_len: whatIf.kvLen,
          prefix_len:
            whatIf.execMode === 'prefill'
              ? Math.min(perfDeployment.prefixLen, Math.max(0, whatIf.seqLen - 1))
              : 0,
          output_tokens: 512,
          kv_dtype: perfDeployment.kvDtype,
          ep_load_factor: 1.0,
          gpu_memory_fraction: 0.9,
        },
        includeFusionDelta: true,
        signal: controller.signal,
      })
        .then((res) => {
          if (!controller.signal.aborted) {
            lastEvalKeyRef.current = evalRequestKey;
            setPerfEval(res);
            setPerfEvalLoading(false);
          }
        })
        .catch((err) => {
          if (!controller.signal.aborted) {
            setPerfEvalError(err instanceof Error ? err.message : String(err));
            setPerfEvalLoading(false);
          }
        });
    }, 80);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    ir,
    evalRequestKey,
    workspaceTab,
    activeRevision,
    activeFetchSafetensors,
    whatIf,
    perfDeployment,
  ]);

  // Single Unified URL Serializer (shareable operating point + clean Launchpad URL)
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const url = new URL(window.location.href);
    const managedKeys = [
      'model',
      'rev',
      'tab',
      'mode',
      'b',
      's',
      'kv',
      'prefix',
      'hw',
      'eng',
      'kvdtype',
      'tp',
      'tp_moe',
      'ep',
      'adp',
      'pp',
      'sp',
    ];
    if (!ir) {
      for (const k of managedKeys) url.searchParams.delete(k);
      window.history.replaceState({}, '', url.toString());
      return;
    }

    url.searchParams.set('model', ir.model.id);
    if (activeRevision && activeRevision !== 'main') {
      url.searchParams.set('rev', activeRevision);
    } else {
      url.searchParams.delete('rev');
    }
    url.searchParams.set('tab', workspaceTab);
    url.searchParams.set('mode', whatIf.execMode);
    url.searchParams.set('b', String(whatIf.batchSize));
    if (whatIf.execMode === 'decode') {
      url.searchParams.set('kv', String(whatIf.kvLen));
      url.searchParams.delete('s');
      url.searchParams.delete('prefix');
    } else {
      url.searchParams.set('s', String(whatIf.seqLen));
      url.searchParams.delete('kv');
      if (perfDeployment.prefixLen > 0) {
        url.searchParams.set('prefix', String(perfDeployment.prefixLen));
      } else {
        url.searchParams.delete('prefix');
      }
    }

    url.searchParams.set('hw', perfDeployment.hardwareId);
    if (perfDeployment.engine !== 'vllm') {
      url.searchParams.set('eng', perfDeployment.engine);
    } else {
      url.searchParams.delete('eng');
    }
    if (perfDeployment.kvDtype) {
      url.searchParams.set('kvdtype', perfDeployment.kvDtype);
    } else {
      url.searchParams.delete('kvdtype');
    }

    const p = perfDeployment.parallel;
    const setIntOrDel = (k: string, val: number, def: number) => {
      if (val !== def) url.searchParams.set(k, String(val));
      else url.searchParams.delete(k);
    };
    setIntOrDel('tp', p.tp_attn, 1);
    setIntOrDel('ep', p.ep, 1);
    setIntOrDel('adp', p.dp_attn, 1);
    setIntOrDel('pp', p.pp, 1);
    setIntOrDel('tp_moe', p.tp_moe, p.ep > 1 ? 1 : p.tp_attn);
    if (p.sequence_parallel) url.searchParams.set('sp', '1');
    else url.searchParams.delete('sp');

    window.history.replaceState({}, '', url.toString());
  }, [ir, activeRevision, workspaceTab, whatIf, perfDeployment]);

  const refreshCatalogMeta = useCallback(async () => {
    try {
      const res = await fetch('/api/presets');
      if (!res.ok) return null;
      const data: PresetsResponse = await res.json();
      setPresets(data.presets);
      setTransformersVersion(data.transformers_version || '');
      setRecentModels(mergeRecentLists(data.recent || [], readLocalRecent()));
      return data;
    } catch {
      return null;
    }
  }, []);

  const handleRemoveCachedModel = useCallback(
    async (target: string, revision = 'main') => {
      const rev = (revision || 'main').trim() || 'main';
      const params = new URLSearchParams({ target, revision: rev });
      try {
        await fetch(`/api/cache?${params.toString()}`, { method: 'DELETE' });
      } catch {
        // still clean up local recent entry
      }
      removeLocalRecent(target, rev);
      setRecentModels((prev) =>
        prev.filter((r) => !(r.target === target && (r.revision || 'main') === rev))
      );
      await refreshCatalogMeta();
    },
    [refreshCatalogMeta]
  );

  const handleClearCache = useCallback(async () => {
    try {
      await fetch('/api/cache', { method: 'DELETE' });
    } catch {
      // ignore
    }
    clearLocalRecent();
    setRecentModels([]);
    await refreshCatalogMeta();
  }, [refreshCatalogMeta]);

  const clearModalDelay = useCallback(() => {
    if (modalDelayRef.current !== null) {
      window.clearTimeout(modalDelayRef.current);
      modalDelayRef.current = null;
    }
  }, []);

  const cancelLoading = useCallback(() => {
    clearModalDelay();
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setLoading(false);
    setShowProgressModal(false);
    setTraceProgress(null);
  }, [clearModalDelay]);

  const loadModel = useCallback(
    async (target: string, fetchSafetensors = true, revision = 'main') => {
      clearModalDelay();
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;
      const rev = (revision || 'main').trim() || 'main';
      const displayTarget = rev !== 'main' ? `${target}@${rev}` : target;

      setLoading(true);
      setShowProgressModal(false);
      setTraceProgress({
        target: displayTarget,
        includeSafetensors: fetchSafetensors,
        activePhase: 'resolve',
        seenPhases: ['resolve'],
        lastEvent: {
          phase: 'resolve',
          message: 'Connecting to local backend…',
        },
        startedAt: Date.now(),
      });
      modalDelayRef.current = window.setTimeout(() => {
        if (!controller.signal.aborted) {
          setShowProgressModal(true);
        }
      }, 140);
      setError(null);

      try {
        const ready = await streamTraceProgress({
          target,
          revision: rev,
          batchSize: 1,
          seqLen: 16,
          fetchSafetensorsMeta: fetchSafetensors,
          signal: controller.signal,
          onProgress: (ev) => {
            if (controller.signal.aborted) return;
            setTraceProgress((prev) => {
              if (!prev) return prev;
              const seen = prev.seenPhases.includes(ev.phase)
                ? prev.seenPhases
                : [...prev.seenPhases, ev.phase];
              return {
                ...prev,
                activePhase: ev.phase,
                seenPhases: seen,
                lastEvent: ev,
              };
            });
          },
        });
        if (controller.signal.aborted) return;

        setTraceProgress((prev) =>
          prev
            ? {
                ...prev,
                activePhase: 'ready',
                lastEvent: { phase: 'ready', message: 'Loading verified ModelIR…' },
              }
            : prev
        );

        const res = await fetch('/api/models/trace', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            target: ready.target,
            revision: ready.revision,
            batch_size: 1,
            seq_len: 16,
            fetch_safetensors_meta: fetchSafetensors,
          }),
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(body.detail || `HTTP ${res.status}`);
        }
        const data: ModelIR = await res.json();
        if (controller.signal.aborted) return;

        // Smart default landing tab & execution mode based on model archetype
        const isFirstLoad = !initialUrlConsumedRef.current;
        initialUrlConsumedRef.current = true;
        const autoregressive = isAutoregressiveArchetype(data.model.task_archetype);

        if (!isFirstLoad || !initialUrl.hasExplicitTab) {
          setWorkspaceTab(autoregressive ? 'sweep' : 'xray');
        }
        if (!isFirstLoad || !initialUrl.hasExplicitMode) {
          setWhatIf((prev) => ({
            ...prev,
            execMode: autoregressive ? 'decode' : 'prefill',
          }));
        }

        setIr(data);
        setActiveRevision(ready.revision);
        setActiveFetchSafetensors(fetchSafetensors);
        setExpandedIds(new Set());
        setSelectedNodeId(null);
        setSecondaryHighlightedNodeIds(new Set());
        setSelectedEdge(null);
        setFocusOrigin(null);
        setLineMatchInfo(null);
        setDrillFromOpLabel(null);
        setPerfInspectorOpen(false);
        const primary =
          Object.values(data.sources).find((s) => s.is_primary)?.file_id ||
          Object.keys(data.sources)[0] ||
          '';
        setActiveFile(primary);
        setScrollToLine(null);

        const nextLocal = saveLocalRecent({
          target: data.model.id,
          revision: ready.revision,
          display_name: data.model.display_name,
          source_kind: data.model.source_kind,
          total_params: data.model.total_params,
          active_params: data.model.active_params,
          weight_dtype_summary: data.model.weight_dtype_summary,
          fetch_safetensors_meta: fetchSafetensors,
          updated_at: Date.now() / 1000,
        });
        setRecentModels((prev) => mergeRecentLists(prev, nextLocal));
        void refreshCatalogMeta();
      } catch (e) {
        if (e instanceof DOMException && e.name === 'AbortError') {
          return;
        }
        if (e instanceof TraceStreamError && e.phase) {
          const stage = PHASE_ERROR_LABELS[e.phase] || e.phase;
          setError(`Failed while ${stage} (${e.phase}): ${e.message}`);
        } else {
          setError(e instanceof Error ? e.message : String(e));
        }
      } finally {
        clearModalDelay();
        if (abortRef.current === controller) {
          abortRef.current = null;
          setLoading(false);
          setShowProgressModal(false);
          setTraceProgress(null);
        }
      }
    },
    [clearModalDelay, refreshCatalogMeta, initialUrl.hasExplicitTab, initialUrl.hasExplicitMode]
  );

  // Initial catalog fetch: auto-trace only if URL ?model= or CLI initial_model was given
  useEffect(() => {
    (async () => {
      try {
        const data = await refreshCatalogMeta();
        if (!data) throw new Error('Failed to reach hf-explorer backend');
        const presetIds = new Set(data.presets.map((p) => p.id));
        const explicitTarget = initialUrl.model || data.initial_model;
        if (explicitTarget) {
          const isPreset = presetIds.has(explicitTarget);
          await loadModel(explicitTarget, !isPreset, initialUrl.revision);
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [initialUrl.model, initialUrl.revision, loadModel, refreshCatalogMeta]);

  // Global Cmd/Ctrl+K shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (ir) {
          setPickerOpen((prev) => !prev);
        } else {
          const input = document.querySelector<HTMLInputElement>('[data-testid="model-omni-input"]');
          input?.focus();
          input?.select();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [ir]);

  const handleGoHome = useCallback(() => {
    cancelLoading();
    setIr(null);
    setPerfEval(null);
    lastEvalKeyRef.current = null;
    setSelectedNodeId(null);
    setSecondaryHighlightedNodeIds(new Set());
    setSelectedEdge(null);
    setSelectedExecOpId(null);
    setDrillFromOpLabel(null);
    setError(null);
    setPickerOpen(false);
  }, [cancelLoading]);

  // Draggable vertical splitter for Right Inspector
  useEffect(() => {
    const clampWidth = (w: number) => {
      const maxW = Math.max(420, Math.round(window.innerWidth * 0.62));
      return Math.max(340, Math.min(maxW, Math.round(w)));
    };
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      setInspectorWidth(clampWidth(window.innerWidth - e.clientX));
    };
    const onUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      setIsDraggingSplit(false);
      document.body.style.cursor = '';
    };
    const onResize = () => setInspectorWidth((cur) => clampWidth(cur));
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('resize', onResize);
    };
  }, []);

  const codeSync = useMemo(() => {
    if (!ir || !selectedNodeId) {
      return {
        primaryFile: null,
        linesByFile: {} as Record<string, Set<number>>,
        scrollLine: null,
        callChain: [] as SourceRef[],
      };
    }
    return mapNodeToCode(ir, selectedNodeId);
  }, [ir, selectedNodeId]);

  const syncCodeToNode = useCallback(
    (nodeId: string) => {
      if (!ir) return;
      const mapped = mapNodeToCode(ir, nodeId);
      if (mapped.primaryFile) setActiveFile(mapped.primaryFile);
      if (mapped.scrollLine != null) {
        setScrollToLine(mapped.scrollLine);
        setScrollNonce((n) => n + 1);
      }
    },
    [ir]
  );

  const handleSelectNodeFromDiagram = useCallback(
    (nodeId: string | null) => {
      setSelectedEdge(null);
      setSelectedNodeId(nodeId);
      setSecondaryHighlightedNodeIds(new Set());
      setDrillFromOpLabel(null);
      setFocusOrigin(nodeId ? 'diagram' : null);
      setLineMatchInfo(null);
      if (nodeId) {
        syncCodeToNode(nodeId);
      }
    },
    [syncCodeToNode]
  );

  const handleSelectEdge = useCallback((edge: GraphEdge | null) => {
    setSelectedEdge(edge);
    setLineMatchInfo(null);
    if (edge) {
      setSelectedNodeId(null);
      setSecondaryHighlightedNodeIds(new Set());
      setFocusOrigin(null);
    }
  }, []);

  const handleClearSelection = useCallback(() => {
    setSelectedNodeId(null);
    setSecondaryHighlightedNodeIds(new Set());
    setSelectedEdge(null);
    setFocusOrigin(null);
    setLineMatchInfo(null);
  }, []);

  const handleJumpToNode = useCallback(
    (nodeId: string, extraHighlightIds: string[] = []) => {
      if (!ir) return;
      const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));
      const allIds = [nodeId, ...extraHighlightIds];
      const toExpand = new Set<string>();
      for (const nid of allIds) {
        for (const anc of getAncestorIds(nodesById, nid)) {
          toExpand.add(anc);
        }
      }
      if (toExpand.size > 0) {
        setExpandedIds((prev) => {
          const next = new Set(prev);
          for (const anc of toExpand) next.add(anc);
          return next;
        });
      }
      setSelectedEdge(null);
      setSelectedNodeId(nodeId);
      setSecondaryHighlightedNodeIds(
        new Set(extraHighlightIds.filter((id) => id !== nodeId))
      );
      setFocusOrigin('code');
      setLineMatchInfo(null);
      syncCodeToNode(nodeId);
    },
    [ir, syncCodeToNode]
  );

  const handleClickCodeLine = useCallback(
    (fileId: string, lineNumber: number, colOffset?: number) => {
      if (!ir) return;
      const hit = mapCodeLineToNode(ir, fileId, lineNumber, rawOps, colOffset, selectedNodeId);
      if (!hit) return;
      setExpandedIds((prev) => {
        const next = new Set(prev);
        for (const anc of hit.ancestorsToOpen) next.add(anc);
        return next;
      });
      setSelectedEdge(null);
      setSelectedNodeId(hit.nodeId);
      setSecondaryHighlightedNodeIds(new Set());
      setFocusOrigin('code');
      const idx = Math.max(0, hit.allMatches.indexOf(hit.nodeId));
      setLineMatchInfo(
        hit.allMatches.length > 1
          ? { current: idx + 1, total: hit.allMatches.length, line: lineNumber }
          : null
      );
    },
    [ir, rawOps, selectedNodeId]
  );

  const handleOpenInspectorTab = useCallback(
    (tab: InspectorTab) => {
      setActiveInspectorOpen(true);
      setInspectorTab(tab);
      if (tab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
    },
    [setActiveInspectorOpen, selectedNodeId, syncCodeToNode]
  );

  const handleToggleInspectorTab = useCallback(
    (tab: InspectorTab) => {
      if (inspectorOpen && inspectorTab === tab) {
        setActiveInspectorOpen(false);
        return;
      }
      setActiveInspectorOpen(true);
      setInspectorTab(tab);
      if (tab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
    },
    [inspectorOpen, inspectorTab, setActiveInspectorOpen, selectedNodeId, syncCodeToNode]
  );

  const handleToggleInspectorOpen = useCallback(() => {
    setActiveInspectorOpen((prev) => {
      const next = !prev;
      if (next && inspectorTab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
      return next;
    });
  }, [setActiveInspectorOpen, inspectorTab, selectedNodeId, syncCodeToNode]);

  const handleFlipInspectorTab = useCallback(() => {
    const nextTab: InspectorTab = inspectorTab === 'details' ? 'code' : 'details';
    setActiveInspectorOpen(true);
    setInspectorTab(nextTab);
    if (nextTab === 'code' && selectedNodeId) {
      syncCodeToNode(selectedNodeId);
    }
  }, [inspectorTab, setActiveInspectorOpen, selectedNodeId, syncCodeToNode]);

  const handleOpenCodeForNode = useCallback(
    (nodeId: string) => {
      setActiveInspectorOpen(true);
      setInspectorTab('code');
      syncCodeToNode(nodeId);
    },
    [setActiveInspectorOpen, syncCodeToNode]
  );

  const handleJumpToCodeRef = useCallback(
    (ref: SourceRef) => {
      setActiveInspectorOpen(true);
      setInspectorTab('code');
      setActiveFile(ref.file);
      setScrollToLine(ref.start_line);
      setScrollNonce((n) => n + 1);
    },
    [setActiveInspectorOpen]
  );

  const handleToggleExpand = useCallback((nodeId: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) next.delete(nodeId);
      else next.add(nodeId);
      return next;
    });
  }, []);

  const handleCollapseContainer = useCallback((nodeId: string) => {
    setExpandedIds((prev) => {
      if (!prev.has(nodeId)) return prev;
      const next = new Set(prev);
      next.delete(nodeId);
      return next;
    });
  }, []);

  const handleExpandOneLevel = useCallback(() => {
    if (!ir) return;
    setExpandedIds((prev) => {
      const next = new Set(prev);
      for (const n of ir.nodes) {
        if (!n.is_expandable) continue;
        const parentVisible = n.parent_id == null || prev.has(n.parent_id);
        if (parentVisible && !prev.has(n.id)) next.add(n.id);
      }
      return next;
    });
  }, [ir]);

  const handleCollapseAll = useCallback(() => {
    setExpandedIds(new Set());
  }, []);

  // Resolve full OpCost + stage metadata for selectedExecOpId
  const selectedExecOpEntry = useMemo(() => {
    if (!perfEval || !selectedExecOpId) return null;
    for (const sc of perfEval.stages) {
      for (const op of sc.op_costs) {
        if (op.exec_op_id === selectedExecOpId) {
          return { op, stageLabel: sc.label, repeatCount: sc.repeat_count };
        }
      }
    }
    return null;
  }, [perfEval, selectedExecOpId]);

  // Cross-tab investigation handlers
  const handleSelectPerfOp = useCallback(
    (op: OpCost) => {
      setSelectedExecOpId(op.exec_op_id);
      setPerfInspectorOpen(true);
      setInspectorTab('details');
      // Pure synthetic collectives (AllReduce/AllToAll/P2P) have no HF source line — clear
      // selectedNodeId & scrollToLine so HF Source never highlights unrelated lines!
      if (isSyntheticCollective(op)) {
        setSelectedEdge(null);
        setSelectedNodeId(null);
        setScrollToLine(null);
        setLineMatchInfo(null);
        return;
      }
      const origin = op.origin_node_ids[0];
      if (origin && ir) {
        setSelectedEdge(null);
        setSelectedNodeId(origin);
        setFocusOrigin('diagram');
        syncCodeToNode(origin);
      } else {
        setSelectedNodeId(null);
        setScrollToLine(null);
      }
    },
    [ir, syncCodeToNode]
  );

  const handleInspectExecOpInProfiler = useCallback(
    (op: OpCost) => {
      setSelectedExecOpId(op.exec_op_id);
      setInspectorTab('details');
      setWorkspaceTab('perf');
    },
    []
  );

  const handleRevealOpInXRay = useCallback(
    (op: OpCost, preferBoundOverlay = false) => {
      const primary = op.origin_node_ids[0];
      if (!primary) return;
      setSelectedExecOpId(op.exec_op_id);
      setDrillFromOpLabel(op.display_label);
      setOverlay(preferBoundOverlay ? 'bound' : 'latency');
      setWorkspaceTab('xray');
      handleJumpToNode(primary, op.origin_node_ids.slice(1));
    },
    [handleJumpToNode]
  );

  const handleOpenCodeForOp = useCallback(
    (op: OpCost) => {
      setSelectedExecOpId(op.exec_op_id);
      setPerfInspectorOpen(true);
      setInspectorTab('code');
      if (isSyntheticCollective(op)) {
        setSelectedNodeId(null);
        setScrollToLine(null);
        setLineMatchInfo(null);
        return;
      }
      const origin = op.origin_node_ids[0];
      if (!origin) {
        setSelectedNodeId(null);
        setScrollToLine(null);
        return;
      }
      setSelectedNodeId(origin);
      syncCodeToNode(origin);
    },
    [syncCodeToNode]
  );

  const applySweepPointState = useCallback((pt: SweepPoint) => {
    setPerfDeployment((prev) => ({
      ...prev,
      hardwareId: pt.hardware_id,
      engine: pt.engine === 'eager' ? 'eager' : 'vllm',
      parallel: pt.parallel,
      kvDtype: pt.kv_dtype,
      prefixLen: pt.prefix_len ?? 0,
    }));
    setWhatIf((prev) => ({
      ...prev,
      execMode: pt.phase,
      batchSize: Math.max(1, pt.batch_size),
      seqLen: pt.seq_len,
      kvLen: pt.kv_len,
    }));
  }, []);

  const handleInspectSweepPoint = useCallback(
    (pt: SweepPoint, targetTab: 'perf' | 'xray') => {
      applySweepPointState(pt);
      setWorkspaceTab(targetTab);
    },
    [applySweepPointState]
  );

  const handleToggleEngine = useCallback(() => {
    setPerfDeployment((prev) => ({ ...prev, engine: prev.engine === 'vllm' ? 'eager' : 'vllm' }));
  }, []);

  // Global cross-tab keyboard shortcuts (1=Sweep, 2=Perf, 3=X-Ray; ]/[I/C on Tabs 2–3; F on Tabs 1–2; G on Tab 2)
  useEffect(() => {
    if (!ir) return;
    const onKeyDown = (e: KeyboardEvent) => {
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
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key;
      if (k === '1') {
        setWorkspaceTab('sweep');
      } else if (k === '2') {
        setWorkspaceTab('perf');
      } else if (k === '3') {
        setWorkspaceTab('xray');
      } else if ((k === 'f' || k === 'F') && workspaceTab !== 'xray') {
        e.preventDefault();
        handleToggleEngine();
      } else if ((k === 'g' || k === 'G') && workspaceTab === 'perf' && selectedExecOpEntry?.op) {
        if (selectedExecOpEntry.op.origin_node_ids.length > 0) {
          e.preventDefault();
          handleRevealOpInXRay(selectedExecOpEntry.op, false);
        }
      } else if (workspaceTab === 'perf' || workspaceTab === 'xray') {
        if (k === ']') {
          e.preventDefault();
          handleToggleInspectorOpen();
        } else if (k === '[') {
          e.preventDefault();
          handleFlipInspectorTab();
        } else if (k === 'i' || k === 'I') {
          e.preventDefault();
          handleToggleInspectorTab('details');
        } else if (k === 'c' || k === 'C') {
          e.preventDefault();
          handleToggleInspectorTab('code');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    ir,
    workspaceTab,
    selectedExecOpEntry,
    handleToggleEngine,
    handleRevealOpInXRay,
    handleToggleInspectorOpen,
    handleFlipInspectorTab,
    handleToggleInspectorTab,
  ]);

  const activeHardwareSpec = useMemo(
    () => hardwareList.find((h) => h.id === perfDeployment.hardwareId) ?? null,
    [hardwareList, perfDeployment.hardwareId]
  );

  const selectedNode = useMemo(() => {
    if (!ir || !selectedNodeId) return null;
    return ir.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [ir, selectedNodeId]);

  const matchedExecOpForXRay = useMemo(() => {
    if (workspaceTab !== 'xray' || !selectedNodeId) return null;
    const hits = findMatchingExecOpsForNode(ir, perfEval, selectedNodeId);
    return hits[0]?.op ?? null;
  }, [workspaceTab, ir, perfEval, selectedNodeId]);

  const highlightedLines = useMemo(() => {
    return codeSync.linesByFile[activeFile] || new Set<number>();
  }, [codeSync, activeFile]);

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-[var(--bg-canvas)]">
      {/* Unified 44px Global Chrome (100% live across all 3 stages) */}
      <GlobalWorkbenchHeader
        ir={ir}
        loading={loading}
        activeTab={workspaceTab}
        onChangeTab={setWorkspaceTab}
        whatIf={whatIf}
        onWhatIfChange={setWhatIf}
        deployment={perfDeployment}
        onChangeDeployment={setPerfDeployment}
        onOpenPicker={() => setPickerOpen(true)}
        onGoHome={handleGoHome}
      />

      {error && (
        <div className="px-4 py-2 bg-[#fef2f2] border-b border-[#fecaca] text-xs text-[#991b1b] flex items-center justify-between shrink-0">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="underline font-medium ml-4"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Workspace (1. Sweep & Pareto → 2. Perf & Roofline → 3. Architecture X-Ray) */}
      <main className="flex-1 flex min-h-0 overflow-hidden relative">
        {ir ? (
          <>
            {/* Tab 1: Sweep & Pareto (KEPT ALIVE via CSS hidden so pins, SLA, filters & zoom persist!) */}
            <div
              className={
                workspaceTab === 'sweep'
                  ? 'flex-1 flex min-h-0 min-w-0 overflow-hidden'
                  : 'hidden'
              }
            >
              <ParetoSweepView
                isActive={workspaceTab === 'sweep'}
                modelId={ir.model.id}
                displayName={ir.model.display_name}
                revision={activeRevision}
                fetchSafetensors={activeFetchSafetensors}
                isMoE={isCurrentModelMoE}
                taskArchetype={ir.model.task_archetype}
                declaredMaxContext={
                  (() => {
                    const cfg = ir.model.config || {};
                    const tc = (cfg.text_config as Record<string, unknown> | undefined) || {};
                    const raw =
                      tc.max_position_embeddings ??
                      cfg.max_position_embeddings ??
                      tc.max_seq_len ??
                      cfg.max_seq_len ??
                      null;
                    return typeof raw === 'number' && raw > 0 ? raw : null;
                  })()
                }
                whatIf={whatIf}
                onWhatIfChange={setWhatIf}
                engine={perfDeployment.engine}
                kvDtype={perfDeployment.kvDtype}
                prefixLen={perfDeployment.prefixLen}
                hardwareList={hardwareList}
                pinnedPts={pinnedPts}
                onTogglePin={handleTogglePin}
                onClearPins={handleClearPins}
                onInspectPoint={handleInspectSweepPoint}
              />
            </div>

            {/* Tab 2 & Tab 3 Workspace + Contextual Right Inspector */}
            {workspaceTab !== 'sweep' && (
              <>
                <section className="flex-1 h-full min-w-0 flex flex-col overflow-hidden">
                  {workspaceTab === 'perf' ? (
                    <PerfProfilerView
                      evalResult={perfEval}
                      loading={perfEvalLoading}
                      error={perfEvalError}
                      hardwareList={hardwareList}
                      hardwareSpec={activeHardwareSpec}
                      deployment={perfDeployment}
                      whatIf={whatIf}
                      isMoE={isCurrentModelMoE}
                      selectedExecOpId={selectedExecOpId}
                      pinnedPts={pinnedPts}
                      inspectorOpen={perfInspectorOpen}
                      onChangeDeployment={setPerfDeployment}
                      onWhatIfChange={setWhatIf}
                      onBackToPareto={() => setWorkspaceTab('sweep')}
                      onApplyPinnedPoint={applySweepPointState}
                      onSelectOp={handleSelectPerfOp}
                      onRevealOpInXRay={handleRevealOpInXRay}
                      onOpenCodeForOp={handleOpenCodeForOp}
                      onToggleInspector={handleToggleInspectorOpen}
                      onRetry={() => {
                        lastEvalKeyRef.current = null;
                        setPerfRetryNonce((n) => n + 1);
                      }}
                    />
                  ) : (
                    <>
                      <XRayLocalToolbar
                        whatIf={whatIf}
                        onWhatIfChange={setWhatIf}
                        overlay={overlay}
                        onOverlayChange={setOverlay}
                        rawOps={rawOps}
                        onRawOpsChange={setRawOps}
                        inspectorOpen={xrayInspectorOpen}
                        onToggleInspectorOpen={handleToggleInspectorOpen}
                        deployment={perfDeployment}
                        perfEval={perfEval}
                        drillFromOpLabel={drillFromOpLabel}
                        matchedExecOp={matchedExecOpForXRay}
                        onBackToProfiler={() => setWorkspaceTab('perf')}
                        onInspectMatchedOpInProfiler={handleInspectExecOpInProfiler}
                      />
                      <div className="flex-1 min-h-0 overflow-hidden">
                        <DiagramCanvas
                          ir={ir}
                          expandedIds={expandedIds}
                          selectedNodeId={selectedNodeId}
                          secondaryHighlightedNodeIds={secondaryHighlightedNodeIds}
                          selectedEdge={selectedEdge}
                          focusOrigin={focusOrigin}
                          rawOps={rawOps}
                          overlay={overlay}
                          whatIf={whatIf}
                          perfEval={perfEval}
                          inspectorOpen={xrayInspectorOpen}
                          disabled={loading}
                          onSelectNode={handleSelectNodeFromDiagram}
                          onSelectEdge={handleSelectEdge}
                          onJumpToNode={(nid) => handleJumpToNode(nid)}
                          onToggleExpand={handleToggleExpand}
                          onCollapseContainer={handleCollapseContainer}
                          onOpenInspectorTab={handleOpenInspectorTab}
                          onExpandAll={handleExpandOneLevel}
                          onCollapseAll={handleCollapseAll}
                        />
                      </div>
                    </>
                  )}
                </section>

                {inspectorOpen ? (
                  <>
                    {/* Draggable Vertical Splitter */}
                    <div
                      role="separator"
                      aria-orientation="vertical"
                      aria-label="Resize workspace and Inspector panes"
                      onMouseDown={() => {
                        draggingRef.current = true;
                        setIsDraggingSplit(true);
                        document.body.style.cursor = 'col-resize';
                      }}
                      onDoubleClick={() => setInspectorWidth(computeDefaultInspectorWidth())}
                      className={`w-1.5 cursor-col-resize transition-colors shrink-0 relative group ${
                        isDraggingSplit
                          ? 'bg-[var(--accent-blue)]'
                          : 'bg-[var(--border-hairline)] hover:bg-[var(--accent-blue)]/60'
                      }`}
                      title="Drag to resize · Double-click to reset"
                    >
                      <div className="absolute inset-y-0 -left-1 -right-1" />
                    </div>

                    {/* Right Pane: Contextual Inspector (Op SoL | HF Source on Tab 2; Details | HF Source on Tab 3) */}
                    <div
                      style={{ width: `${inspectorWidth}px` }}
                      className="h-full shrink-0 min-w-[340px] max-w-[62vw] overflow-hidden"
                    >
                      <RightInspector
                        mode={workspaceTab === 'perf' ? 'perf' : 'xray'}
                        ir={ir}
                        activeTab={inspectorTab}
                        onChangeTab={handleOpenInspectorTab}
                        onCollapse={() => setActiveInspectorOpen(false)}
                        selectedNode={selectedNode}
                        selectedEdge={selectedEdge}
                        whatIf={whatIf}
                        perfEval={perfEval}
                        hardwareSpec={activeHardwareSpec}
                        selectedExecOp={selectedExecOpEntry}
                        activeFile={activeFile}
                        onSelectFile={setActiveFile}
                        highlightedLines={highlightedLines}
                        callChain={codeSync.callChain}
                        scrollToLine={scrollToLine}
                        scrollNonce={scrollNonce}
                        lineMatchInfo={lineMatchInfo}
                        onSelectNode={(nid) => {
                          if (workspaceTab === 'perf') {
                            setDrillFromOpLabel(selectedExecOpEntry?.op.display_label ?? null);
                            setOverlay('latency');
                            setWorkspaceTab('xray');
                          }
                          handleJumpToNode(nid);
                        }}
                        onClearSelection={handleClearSelection}
                        onOpenCodeForNode={handleOpenCodeForNode}
                        onClickCodeLine={handleClickCodeLine}
                        onJumpToCodeRef={handleJumpToCodeRef}
                        onRevealOpInXRay={(op) => handleRevealOpInXRay(op, false)}
                        onOpenCodeForOp={handleOpenCodeForOp}
                        onInspectExecOpInProfiler={handleInspectExecOpInProfiler}
                      />
                    </div>
                  </>
                ) : (
                  /* Docked Right-Edge Re-Expand Rail when Inspector is Hidden */
                  <div
                    data-testid="inspector-collapsed-rail"
                    className="w-9 h-full border-l border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex flex-col items-center py-2.5 gap-1.5 shrink-0 select-none"
                  >
                    <button
                      type="button"
                      onClick={handleToggleInspectorOpen}
                      className="p-1.5 rounded-md text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] transition-colors"
                      title="Expand Inspector pane (])"
                      aria-label="Expand Inspector pane"
                    >
                      <PanelRightOpen className="w-4 h-4" />
                    </button>
                    <div className="w-4 h-px bg-[var(--border-hairline)] my-0.5" />
                    <button
                      type="button"
                      onClick={() => handleOpenInspectorTab('details')}
                      className="p-1.5 rounded-md text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] transition-colors"
                      title={workspaceTab === 'perf' ? 'Open Op SoL view (I)' : 'Open Details view (I)'}
                      aria-label={workspaceTab === 'perf' ? 'Open Op SoL view' : 'Open Details view'}
                    >
                      {workspaceTab === 'perf' ? (
                        <Activity className="w-4 h-4" />
                      ) : (
                        <Layers className="w-4 h-4" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleOpenInspectorTab('code')}
                      className="p-1.5 rounded-md text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] transition-colors"
                      title="Open HF Source view (C)"
                      aria-label="Open HF Source view"
                    >
                      <Code2 className="w-4 h-4" />
                    </button>
                  </div>
                )}
              </>
            )}
          </>
        ) : (
          <ModelCatalog
            mode="launchpad"
            presets={presets}
            recent={recentModels}
            transformersVersion={transformersVersion}
            currentModelId={null}
            onSelectModel={loadModel}
            onRemoveCachedModel={handleRemoveCachedModel}
            onClearCache={handleClearCache}
          />
        )}

        {/* Live SSE Progress Modal (delayed 140ms so cached loads never flicker) */}
        {loading && showProgressModal && traceProgress && (
          <TraceProgressModal state={traceProgress} onCancel={cancelLoading} />
        )}
      </main>

      <ModelPicker
        open={pickerOpen}
        presets={presets}
        recent={recentModels}
        transformersVersion={transformersVersion}
        currentModelId={ir?.model.id ?? null}
        onClose={() => setPickerOpen(false)}
        onSelectModel={loadModel}
        onRemoveCachedModel={handleRemoveCachedModel}
        onClearCache={handleClearCache}
      />
    </div>
  );
};
