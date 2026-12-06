import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Code2, Layers, Loader2, PanelRightOpen } from 'lucide-react';
import type {
  GraphEdge,
  ModelIR,
  OverlayMode,
  PresetSummary,
  SourceRef,
  WhatIfState,
} from './types/ir';
import { WhatIfBar } from './components/WhatIfBar';
import { ModelPicker } from './components/ModelPicker';
import { DiagramCanvas } from './components/DiagramCanvas';
import { RightInspector, type InspectorTab } from './components/RightInspector';
import { getAncestorIds, mapCodeLineToNode, mapNodeToCode } from './lib/sourceSync';

function computeDefaultInspectorWidth(): number {
  if (typeof window === 'undefined') return 480;
  return Math.round(Math.min(620, Math.max(400, window.innerWidth * 0.43)));
}

export const App: React.FC = () => {
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [ir, setIr] = useState<ModelIR | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingTarget, setLoadingTarget] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);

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
  const [whatIf, setWhatIf] = useState<WhatIfState>({
    execMode: 'prefill',
    batchSize: 1,
    seqLen: 4096,
    kvLen: 4096,
  });

  const loadModel = useCallback(async (target: string, fetchSafetensors = true) => {
    setLoading(true);
    setLoadingTarget(target);
    setError(null);
    try {
      const res = await fetch('/api/models/trace', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target,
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
      setIr(data);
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
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
      setLoadingTarget(null);
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const res = await fetch('/api/presets');
        if (!res.ok) throw new Error('Failed to reach hf-explorer backend');
        const data: { initial_model: string | null; presets: PresetSummary[] } = await res.json();
        setPresets(data.presets);
        const firstTarget =
          data.initial_model ||
          data.presets.find((p) => p.id === 'qwen4-35b-a3b')?.id ||
          data.presets[0]?.id;
        if (firstTarget) {
          await loadModel(firstTarget, Boolean(data.initial_model));
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [loadModel]);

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

      {/* Main Two-Pane Vertical Split Workbench */}
      <main className="flex-1 flex min-h-0 overflow-hidden relative">
        {ir ? (
          <>
            {/* Left Pane: Full-Height Vertical Model X-Ray Canvas */}
            <section className="flex-1 h-full min-w-0 overflow-hidden">
              <DiagramCanvas
                ir={ir}
                expandedIds={expandedIds}
                selectedNodeId={selectedNodeId}
                selectedEdge={selectedEdge}
                focusOrigin={focusOrigin}
                rawOps={rawOps}
                overlay={overlay}
                whatIf={whatIf}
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
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center gap-3 text-[var(--ink-secondary)]">
            <div className="font-display text-lg font-semibold text-[var(--ink-primary)]">
              {loading
                ? 'Tracing Hugging Face model on meta device…'
                : 'Select a Hugging Face model to inspect'}
            </div>
            <p className="text-xs text-[var(--ink-muted)]">
              Zero weight downloads — verified shapes, packed dtypes, FLOPs/Byte, and multi-file
              code sync.
            </p>
            {!loading && (
              <button
                type="button"
                onClick={() => setPickerOpen(true)}
                className="mt-1 px-4 py-2 rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] text-sm font-medium hover:opacity-90 transition-opacity"
              >
                Open Model Picker
              </button>
            )}
          </div>
        )}

        {/* Blocking Loading Spinner Modal (disables canvas/interactions while tracing & verifying) */}
        {loading && (
          <div
            data-testid="loading-overlay"
            role="status"
            aria-live="polite"
            className="fixed inset-0 z-50 bg-black/25 backdrop-blur-[2px] flex items-center justify-center p-4"
          >
            <div className="bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-xl shadow-xl px-6 py-5 max-w-sm w-full flex flex-col items-center text-center gap-3">
              <Loader2 className="w-7 h-7 text-[var(--ink-primary)] animate-spin" />
              <div>
                <div className="font-display font-semibold text-sm text-[var(--ink-primary)]">
                  Tracing {loadingTarget || 'model'}…
                </div>
                <p className="text-[11.5px] text-[var(--ink-muted)] mt-1">
                  Resolving config, probing safetensors headers, running meta trace, and verifying
                  IR invariants.
                </p>
              </div>
            </div>
          </div>
        )}
      </main>

      <ModelPicker
        open={pickerOpen}
        presets={presets}
        currentModelId={ir?.model.id ?? null}
        onClose={() => setPickerOpen(false)}
        onSelectModel={loadModel}
      />
    </div>
  );
};
