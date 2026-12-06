import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Code2, Layers, PanelRightOpen } from 'lucide-react';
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
import { WhatIfBar } from './components/WhatIfBar';
import { ModelPicker } from './components/ModelPicker';
import { ModelCatalog } from './components/ModelCatalog';
import { DiagramCanvas } from './components/DiagramCanvas';
import { RightInspector, type InspectorTab } from './components/RightInspector';
import { PerfContextStrip } from './components/PerfContextStrip';
import { PerfProfilerView } from './components/PerfProfilerView';
import { ParetoSweepView } from './components/ParetoSweepView';
import {
  TraceProgressModal,
  type TraceProgressState,
} from './components/TraceProgressModal';
import { getAncestorIds, mapCodeLineToNode, mapNodeToCode } from './lib/sourceSync';
import { streamTraceProgress, TraceStreamError } from './lib/traceStream';
import { evaluatePerf, fetchPerfMetadata } from './lib/perfApi';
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

function readInitialUrlParams(): {
  model: string | null;
  revision: string;
  whatIf: WhatIfState;
  tab: WorkspaceTab;
  hw: string;
  engine: 'vllm' | 'eager';
} {
  const defaults: WhatIfState = {
    execMode: 'prefill',
    batchSize: 1,
    seqLen: 4096,
    kvLen: 4096,
  };
  if (typeof window === 'undefined') {
    return { model: null, revision: 'main', whatIf: defaults, tab: 'xray', hw: 'b200', engine: 'vllm' };
  }
  const sp = new URLSearchParams(window.location.search);
  const model = sp.get('model')?.trim() || null;
  const revision = sp.get('rev')?.trim() || 'main';
  const modeParam = sp.get('mode');
  const execMode: ExecMode = modeParam === 'decode' ? 'decode' : 'prefill';
  const tabParam = sp.get('tab');
  const tab: WorkspaceTab = tabParam === 'perf' || tabParam === 'sweep' ? tabParam : 'xray';
  const hw = sp.get('hw')?.trim() || 'b200';
  const engine: 'vllm' | 'eager' = sp.get('eng') === 'eager' ? 'eager' : 'vllm';
  const parseClamped = (key: string, fallback: number, min: number, max: number) => {
    const v = parseInt(sp.get(key) || '', 10);
    return Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  };
  return {
    model,
    revision,
    tab,
    hw,
    engine,
    whatIf: {
      execMode,
      batchSize: parseClamped('b', defaults.batchSize, 1, 512),
      seqLen: parseClamped('s', defaults.seqLen, 1, 131072),
      kvLen: parseClamped('kv', defaults.kvLen, 1, 131072),
    },
  };
}

function computeDefaultInspectorWidth(): number {
  if (typeof window === 'undefined') return 480;
  return Math.round(Math.min(620, Math.max(400, window.innerWidth * 0.43)));
}

export const App: React.FC = () => {
  const initialUrl = useMemo(() => readInitialUrlParams(), []);
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [recentModels, setRecentModels] = useState<RecentModelSummary[]>(() => readLocalRecent());
  const [transformersVersion, setTransformersVersion] = useState<string>('');
  const [ir, setIr] = useState<ModelIR | null>(null);
  const [activeRevision, setActiveRevision] = useState<string>(initialUrl.revision);
  const [loading, setLoading] = useState(false);
  const [showProgressModal, setShowProgressModal] = useState(false);
  const [traceProgress, setTraceProgress] = useState<TraceProgressState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const modalDelayRef = useRef<number | null>(null);

  // Diagram state (permanently Top-Down execution order)
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [focusOrigin, setFocusOrigin] = useState<'diagram' | 'code' | null>(null);
  const [rawOps, setRawOps] = useState(false);
  const [overlay, setOverlay] = useState<OverlayMode>('family');

  // Unified Right Inspector state (default OPEN on Details / Model Overview)
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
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

  // Live Prefill / Decode What-If state (no global weight precision override!)
  const [whatIf, setWhatIf] = useState<WhatIfState>(initialUrl.whatIf);

  // Cross-tab Analytical Performance Workbench state
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>(initialUrl.tab);
  const [hardwareList, setHardwareList] = useState<HardwareSpec[]>([]);
  const [perfDeployment, setPerfDeployment] = useState<PerfDeploymentState>({
    hardwareId: initialUrl.hw,
    engine: initialUrl.engine,
    parallel: DEFAULT_PARALLEL_CONFIG,
    prefixLen: 0,
    kvDtype: null,
  });
  const [perfEval, setPerfEval] = useState<EvalResult | null>(null);
  const [perfEvalLoading, setPerfEvalLoading] = useState<boolean>(false);
  const [perfEvalError, setPerfEvalError] = useState<string | null>(null);
  const [selectedExecOpId, setSelectedExecOpId] = useState<string | null>(null);

  useEffect(() => {
    fetchPerfMetadata()
      .then((meta) => setHardwareList(meta.hardware))
      .catch(() => {
        // Non-fatal; fallback hardware list is built into PerfContextStrip
      });
  }, []);

  const isCurrentModelMoE = useMemo(() => {
    if (!ir) return false;
    return (
      ir.model.named_axes.some((a) => a.symbol === 'E' && a.value > 1) ||
      ir.nodes.some((n) => n.metrics.moe_num_experts > 1)
    );
  }, [ir]);

  // Reset parallelism to 1x when switching to a different model so stale EP/TP doesn't confuse a dense model
  const prevModelIdRef = useRef<string | null>(null);
  useEffect(() => {
    const curId = ir?.model.id ?? null;
    if (curId && prevModelIdRef.current && curId !== prevModelIdRef.current) {
      setPerfDeployment((prev) => ({ ...prev, parallel: DEFAULT_PARALLEL_CONFIG }));
      setSelectedExecOpId(null);
    }
    prevModelIdRef.current = curId;
  }, [ir?.model.id]);

  // Debounced live single-point SoL evaluation against cached ModelIR
  useEffect(() => {
    if (!ir) {
      setPerfEval(null);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPerfEvalLoading(true);
      setPerfEvalError(null);
      evaluatePerf({
        target: ir.model.id,
        revision: activeRevision,
        hardwareId: perfDeployment.hardwareId,
        engine: perfDeployment.engine,
        parallel: perfDeployment.parallel,
        workload: {
          phase: whatIf.execMode,
          batch_size: whatIf.batchSize,
          seq_len: whatIf.seqLen,
          kv_len: whatIf.kvLen,
          prefix_len: perfDeployment.prefixLen,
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
    }, 90);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [ir, activeRevision, whatIf, perfDeployment]);

  // Sync workspace tab & hardware/engine into URL query string
  useEffect(() => {
    if (typeof window === 'undefined' || !ir) return;
    const url = new URL(window.location.href);
    if (workspaceTab !== 'xray') {
      url.searchParams.set('tab', workspaceTab);
    } else {
      url.searchParams.delete('tab');
    }
    url.searchParams.set('hw', perfDeployment.hardwareId);
    if (perfDeployment.engine !== 'vllm') {
      url.searchParams.set('eng', perfDeployment.engine);
    } else {
      url.searchParams.delete('eng');
    }
    window.history.replaceState({}, '', url.toString());
  }, [ir, workspaceTab, perfDeployment.hardwareId, perfDeployment.engine]);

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
        // still clean up local recent entry even if request fails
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

  const syncUrlParams = useCallback(
    (modelId: string | null, rev: string, wi: WhatIfState) => {
      if (typeof window === 'undefined') return;
      const url = new URL(window.location.href);
      if (modelId) {
        url.searchParams.set('model', modelId);
        if (rev && rev !== 'main') {
          url.searchParams.set('rev', rev);
        } else {
          url.searchParams.delete('rev');
        }
        url.searchParams.set('mode', wi.execMode);
        url.searchParams.set('b', String(wi.batchSize));
        if (wi.execMode === 'decode') {
          url.searchParams.set('kv', String(wi.kvLen));
          url.searchParams.delete('s');
        } else {
          url.searchParams.set('s', String(wi.seqLen));
          url.searchParams.delete('kv');
        }
      } else {
        url.searchParams.delete('model');
        url.searchParams.delete('rev');
        url.searchParams.delete('mode');
        url.searchParams.delete('b');
        url.searchParams.delete('s');
        url.searchParams.delete('kv');
      }
      window.history.replaceState({}, '', url.toString());
    },
    []
  );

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
      // Delay overlay reveal slightly so <140ms disk-cache hits never flicker a modal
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
        setIr(data);
        setActiveRevision(ready.revision);
        setExpandedIds(new Set());
        setSelectedNodeId(null);
        setSelectedEdge(null);
        setFocusOrigin(null);
        setLineMatchInfo(null);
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
    [clearModalDelay, refreshCatalogMeta]
  );

  // Sync active model + What-If parameters to URL search params
  useEffect(() => {
    syncUrlParams(ir?.model.id ?? null, activeRevision, whatIf);
  }, [ir, activeRevision, whatIf, syncUrlParams]);

  // Initial catalog fetch: ONLY auto-trace if URL ?model= or CLI initial_model was explicitly given!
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

  // Global Cmd/Ctrl+K shortcut to open Model Picker or focus Launchpad search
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
    setSelectedNodeId(null);
    setSelectedEdge(null);
    setError(null);
    setPickerOpen(false);
  }, [cancelLoading]);

  // Draggable vertical splitter for Right Inspector
  useEffect(() => {
    const clampWidth = (w: number) => {
      const maxW = Math.max(420, Math.round(window.innerWidth * 0.65));
      return Math.max(360, Math.min(maxW, Math.round(w)));
    };
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      const nextWidth = window.innerWidth - e.clientX;
      setInspectorWidth(clampWidth(nextWidth));
    };
    const onUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      setIsDraggingSplit(false);
      document.body.style.cursor = '';
    };
    const onResize = () => {
      setInspectorWidth((cur) => clampWidth(cur));
    };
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
      setFocusOrigin(null);
    }
  }, []);

  const handleClearSelection = useCallback(() => {
    setSelectedNodeId(null);
    setSelectedEdge(null);
    setFocusOrigin(null);
    setLineMatchInfo(null);
  }, []);

  // Jump to any node (e.g. from quick search `/`, Model Overview bottleneck, or edge Inspector), auto-expanding ancestors
  const handleJumpToNode = useCallback(
    (nodeId: string) => {
      if (!ir) return;
      const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));
      const ancestors = getAncestorIds(nodesById, nodeId);
      if (ancestors.length > 0) {
        setExpandedIds((prev) => {
          const next = new Set(prev);
          for (const anc of ancestors) next.add(anc);
          return next;
        });
      }
      setSelectedEdge(null);
      setSelectedNodeId(nodeId);
      setFocusOrigin('code');
      setLineMatchInfo(null);
      syncCodeToNode(nodeId);
    },
    [ir, syncCodeToNode]
  );

  // Code -> Diagram sync (supports sub-line col_offset & cycling multi-op lines)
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
      setInspectorOpen(true);
      setInspectorTab(tab);
      if (tab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
    },
    [selectedNodeId, syncCodeToNode]
  );

  const handleToggleInspectorTab = useCallback(
    (tab: InspectorTab) => {
      if (inspectorOpen && inspectorTab === tab) {
        setInspectorOpen(false);
        return;
      }
      setInspectorOpen(true);
      setInspectorTab(tab);
      if (tab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
    },
    [inspectorOpen, inspectorTab, selectedNodeId, syncCodeToNode]
  );

  const handleToggleInspectorOpen = useCallback(() => {
    setInspectorOpen((prev) => {
      const next = !prev;
      if (next && inspectorTab === 'code' && selectedNodeId) {
        syncCodeToNode(selectedNodeId);
      }
      return next;
    });
  }, [inspectorTab, selectedNodeId, syncCodeToNode]);

  const handleFlipInspectorTab = useCallback(() => {
    const nextTab: InspectorTab = inspectorTab === 'details' ? 'code' : 'details';
    setInspectorOpen(true);
    setInspectorTab(nextTab);
    if (nextTab === 'code' && selectedNodeId) {
      syncCodeToNode(selectedNodeId);
    }
  }, [inspectorTab, selectedNodeId, syncCodeToNode]);

  const handleOpenCodeForNode = useCallback(
    (nodeId: string) => {
      setInspectorOpen(true);
      setInspectorTab('code');
      syncCodeToNode(nodeId);
    },
    [syncCodeToNode]
  );

  const handleJumpToCodeRef = useCallback((ref: SourceRef) => {
    setInspectorOpen(true);
    setInspectorTab('code');
    setActiveFile(ref.file);
    setScrollToLine(ref.start_line);
    setScrollNonce((n) => n + 1);
  }, []);

  const handleToggleExpand = useCallback((nodeId: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) {
        next.delete(nodeId);
      } else {
        next.add(nodeId);
      }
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
        if (parentVisible && !prev.has(n.id)) {
          next.add(n.id);
        }
      }
      return next;
    });
  }, [ir]);

  const handleCollapseAll = useCallback(() => {
    setExpandedIds(new Set());
  }, []);

  // Cross-tab investigation handlers
  const handleSelectPerfOp = useCallback(
    (op: OpCost) => {
      setSelectedExecOpId(op.exec_op_id);
      const origin = op.origin_node_ids[0];
      if (origin && ir) {
        setSelectedEdge(null);
        setSelectedNodeId(origin);
        setFocusOrigin('diagram');
        syncCodeToNode(origin);
      }
    },
    [ir, syncCodeToNode]
  );

  const handleRevealInXRay = useCallback(
    (originNodeId: string) => {
      setWorkspaceTab('xray');
      handleJumpToNode(originNodeId);
    },
    [handleJumpToNode]
  );

  const handleOpenCodeForPerfNode = useCallback(
    (originNodeId: string) => {
      setSelectedNodeId(originNodeId);
      handleOpenCodeForNode(originNodeId);
    },
    [handleOpenCodeForNode]
  );

  const handleInspectSweepPoint = useCallback(
    (pt: SweepPoint, targetTab: 'perf' | 'xray') => {
      setPerfDeployment((prev) => ({
        ...prev,
        hardwareId: pt.hardware_id,
        engine: pt.engine === 'eager' ? 'eager' : 'vllm',
        parallel: pt.parallel,
        kvDtype: pt.kv_dtype,
      }));
      setWhatIf((prev) => ({
        ...prev,
        execMode: pt.phase,
        batchSize: Math.max(1, pt.batch_size),
        seqLen: pt.seq_len,
        kvLen: pt.kv_len,
      }));
      setWorkspaceTab(targetTab);
    },
    []
  );

  const handleQuickApplyParallel = useCallback((parallel: ParallelConfig) => {
    setPerfDeployment((prev) => ({ ...prev, parallel }));
  }, []);

  const handleQuickSwitchHardware = useCallback((hardwareId: string) => {
    setPerfDeployment((prev) => ({ ...prev, hardwareId }));
  }, []);

  const handleToggleEngine = useCallback(() => {
    setPerfDeployment((prev) => ({ ...prev, engine: prev.engine === 'vllm' ? 'eager' : 'vllm' }));
  }, []);

  // Global cross-tab keyboard shortcuts (1/2/3 tabs, F toggle vLLM/Eager, G reveal selected op in X-Ray)
  useEffect(() => {
    if (!ir) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === '1') {
        setWorkspaceTab('xray');
      } else if (e.key === '2') {
        setWorkspaceTab('perf');
      } else if (e.key === '3') {
        setWorkspaceTab('sweep');
      } else if (e.key === 'f' || e.key === 'F') {
        handleToggleEngine();
      } else if ((e.key === 'g' || e.key === 'G') && workspaceTab === 'perf' && selectedNodeId) {
        handleRevealInXRay(selectedNodeId);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [ir, workspaceTab, selectedNodeId, handleToggleEngine, handleRevealInXRay]);

  const activeHardwareSpec = useMemo(
    () => hardwareList.find((h) => h.id === perfDeployment.hardwareId) ?? null,
    [hardwareList, perfDeployment.hardwareId]
  );

  const selectedNode = useMemo(() => {
    if (!ir || !selectedNodeId) return null;
    return ir.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [ir, selectedNodeId]);

  const highlightedLines = useMemo(() => {
    return codeSync.linesByFile[activeFile] || new Set<number>();
  }, [codeSync, activeFile]);

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-[var(--bg-canvas)]">
      <WhatIfBar
        ir={ir}
        loading={loading}
        whatIf={whatIf}
        onWhatIfChange={setWhatIf}
        overlay={overlay}
        onOverlayChange={setOverlay}
        rawOps={rawOps}
        onRawOpsChange={setRawOps}
        inspectorOpen={inspectorOpen}
        inspectorTab={inspectorTab}
        onOpenInspectorTab={handleOpenInspectorTab}
        onToggleInspectorOpen={handleToggleInspectorOpen}
        onOpenPicker={() => setPickerOpen(true)}
        onGoHome={handleGoHome}
      />

      {ir && (
        <PerfContextStrip
          activeTab={workspaceTab}
          onChangeTab={setWorkspaceTab}
          hardwareList={hardwareList}
          deployment={perfDeployment}
          onChangeDeployment={setPerfDeployment}
          isMoE={isCurrentModelMoE}
          evalResult={perfEval}
          evalLoading={perfEvalLoading}
        />
      )}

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

      {/* Main Workspace (X-Ray | Perf & Roofline | Sweep & Pareto) */}
      <main className="flex-1 flex min-h-0 overflow-hidden relative">
        {ir ? (
          workspaceTab === 'sweep' ? (
            <ParetoSweepView
              modelId={ir.model.id}
              revision={activeRevision}
              isMoE={isCurrentModelMoE}
              phase={whatIf.execMode}
              engine={perfDeployment.engine}
              kvDtype={perfDeployment.kvDtype}
              hardwareList={hardwareList}
              onInspectPoint={handleInspectSweepPoint}
            />
          ) : (
            <>
              {/* Left Pane: Architecture X-Ray OR Perf & Roofline Profiler */}
              <section className="flex-1 h-full min-w-0 overflow-hidden">
                {workspaceTab === 'perf' ? (
                  <PerfProfilerView
                    evalResult={perfEval}
                    loading={perfEvalLoading}
                    error={perfEvalError}
                    hardwareSpec={activeHardwareSpec}
                    deployment={perfDeployment}
                    isMoE={isCurrentModelMoE}
                    selectedExecOpId={selectedExecOpId}
                    onSelectOp={handleSelectPerfOp}
                    onRevealInXRay={handleRevealInXRay}
                    onOpenCodeForNode={handleOpenCodeForPerfNode}
                    onQuickApplyParallel={handleQuickApplyParallel}
                    onQuickSwitchHardware={handleQuickSwitchHardware}
                    onToggleEngine={handleToggleEngine}
                  />
                ) : (
                  <DiagramCanvas
                    ir={ir}
                    expandedIds={expandedIds}
                    selectedNodeId={selectedNodeId}
                    selectedEdge={selectedEdge}
                    focusOrigin={focusOrigin}
                    rawOps={rawOps}
                    overlay={overlay}
                    whatIf={whatIf}
                    perfEval={perfEval}
                    inspectorOpen={inspectorOpen}
                    disabled={loading}
                    onSelectNode={handleSelectNodeFromDiagram}
                    onSelectEdge={handleSelectEdge}
                    onJumpToNode={handleJumpToNode}
                    onToggleExpand={handleToggleExpand}
                    onCollapseContainer={handleCollapseContainer}
                    onToggleInspectorOpen={handleToggleInspectorOpen}
                    onOpenInspectorTab={handleOpenInspectorTab}
                    onToggleInspectorTab={handleToggleInspectorTab}
                    onFlipInspectorTab={handleFlipInspectorTab}
                    onExpandAll={handleExpandOneLevel}
                    onCollapseAll={handleCollapseAll}
                  />
                )}
              </section>

            {inspectorOpen ? (
              <>
                {/* Draggable Vertical Splitter (double-click to reset width) */}
                <div
                  role="separator"
                  aria-orientation="vertical"
                  aria-label="Resize X-Ray and Inspector panes"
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

                {/* Right Pane: Full-Height Unified Inspector (Details | Code) */}
                <div
                  style={{ width: `${inspectorWidth}px` }}
                  className="h-full shrink-0 min-w-[340px] max-w-[65vw] overflow-hidden"
                >
                  <RightInspector
                    ir={ir}
                    activeTab={inspectorTab}
                    onChangeTab={handleOpenInspectorTab}
                    onCollapse={() => setInspectorOpen(false)}
                    selectedNode={selectedNode}
                    selectedEdge={selectedEdge}
                    whatIf={whatIf}
                    activeFile={activeFile}
                    onSelectFile={setActiveFile}
                    highlightedLines={highlightedLines}
                    callChain={codeSync.callChain}
                    scrollToLine={scrollToLine}
                    scrollNonce={scrollNonce}
                    lineMatchInfo={lineMatchInfo}
                    onSelectNode={handleJumpToNode}
                    onClearSelection={handleClearSelection}
                    onOpenCodeForNode={handleOpenCodeForNode}
                    onClickCodeLine={handleClickCodeLine}
                    onJumpToCodeRef={handleJumpToCodeRef}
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
                  title="Open Details view (I)"
                  aria-label="Open Details view"
                >
                  <Layers className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => handleOpenInspectorTab('code')}
                  className="p-1.5 rounded-md text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] transition-colors"
                  title="Open Code view (C)"
                  aria-label="Open Code view"
                >
                  <Code2 className="w-4 h-4" />
                </button>
              </div>
            )}
          </>
          )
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

        {/* Live SSE Progress Modal (delayed 140ms so cached <30ms loads never flicker) */}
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
