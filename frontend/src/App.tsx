import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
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
import { CodePane } from './components/CodePane';
import { InspectorDrawer } from './components/InspectorDrawer';
import { getAncestorIds, mapCodeLineToNode, mapNodeToCode } from './lib/sourceSync';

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

  // Code pane state (hidden by default; opened via Code button or 'C' shortcut)
  const [codeOpen, setCodeOpen] = useState(false);
  const [activeFile, setActiveFile] = useState<string>('');
  const [scrollToLine, setScrollToLine] = useState<number | null>(null);
  const [scrollNonce, setScrollNonce] = useState(0);

  // Live Prefill / Decode What-If state (no global weight precision override!)
  const [whatIf, setWhatIf] = useState<WhatIfState>({
    execMode: 'prefill',
    batchSize: 1,
    seqLen: 4096,
    kvLen: 4096,
  });

  // Draggable split pane ratio
  const [splitPct, setSplitPct] = useState(52);
  const draggingRef = useRef(false);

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

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      const pct = (e.clientX / window.innerWidth) * 100;
      setSplitPct(Math.max(28, Math.min(72, pct)));
    };
    const onUp = () => {
      draggingRef.current = false;
      document.body.style.cursor = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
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

  const handleSelectNodeFromDiagram = useCallback(
    (nodeId: string | null) => {
      setSelectedEdge(null);
      setSelectedNodeId(nodeId);
      setFocusOrigin(nodeId ? 'diagram' : null);
      if (ir && nodeId) {
        const mapped = mapNodeToCode(ir, nodeId);
        if (mapped.primaryFile) setActiveFile(mapped.primaryFile);
        if (mapped.scrollLine != null) {
          setScrollToLine(mapped.scrollLine);
          setScrollNonce((n) => n + 1);
        }
      }
    },
    [ir]
  );

  const handleSelectEdge = useCallback(
    (edge: GraphEdge | null) => {
      setSelectedEdge(edge);
      if (edge) {
        setSelectedNodeId(null);
        setFocusOrigin(null);
      }
    },
    []
  );

  // Jump to any node (e.g. from quick search `/` or edge Inspector), auto-expanding ancestors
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
      const mapped = mapNodeToCode(ir, nodeId);
      if (mapped.primaryFile) setActiveFile(mapped.primaryFile);
      if (mapped.scrollLine != null) {
        setScrollToLine(mapped.scrollLine);
        setScrollNonce((n) => n + 1);
      }
    },
    [ir]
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
    },
    [ir, rawOps, selectedNodeId]
  );

  const handleOpenCodeForNode = useCallback(
    (nodeId: string) => {
      setCodeOpen(true);
      if (ir) {
        const mapped = mapNodeToCode(ir, nodeId);
        if (mapped.primaryFile) setActiveFile(mapped.primaryFile);
        if (mapped.scrollLine != null) {
          setScrollToLine(mapped.scrollLine);
          setScrollNonce((n) => n + 1);
        }
      }
    },
    [ir]
  );

  const handleToggleCodeOpen = useCallback(() => {
    setCodeOpen((prev) => {
      const next = !prev;
      if (next && ir && selectedNodeId) {
        const mapped = mapNodeToCode(ir, selectedNodeId);
        if (mapped.primaryFile) setActiveFile(mapped.primaryFile);
        if (mapped.scrollLine != null) {
          setScrollToLine(mapped.scrollLine);
          setScrollNonce((n) => n + 1);
        }
      }
      return next;
    });
  }, [ir, selectedNodeId]);

  const handleJumpToRef = useCallback((ref: SourceRef) => {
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
        codeOpen={codeOpen}
        onToggleCodeOpen={handleToggleCodeOpen}
        onOpenPicker={() => setPickerOpen(true)}
      />

      {error && (
        <div className="px-4 py-2 bg-[#fef2f2] border-b border-[#fecaca] text-xs text-[#991b1b] flex items-center justify-between">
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

      {/* Main Split Workbench */}
      <main className="flex-1 flex min-h-0 overflow-hidden relative">
        {ir ? (
          <>
            {/* Left Pane: Schematic SVG Canvas + Diagnostic Inspector */}
            <section
              style={{ width: codeOpen ? `${splitPct}%` : '100%' }}
              className="h-full flex flex-col min-w-0 overflow-hidden"
            >
              <div className="flex-1 min-h-0 overflow-hidden">
                <DiagramCanvas
                  ir={ir}
                  expandedIds={expandedIds}
                  selectedNodeId={selectedNodeId}
                  selectedEdge={selectedEdge}
                  focusOrigin={focusOrigin}
                  rawOps={rawOps}
                  overlay={overlay}
                  whatIf={whatIf}
                  disabled={loading}
                  onSelectNode={handleSelectNodeFromDiagram}
                  onSelectEdge={handleSelectEdge}
                  onJumpToNode={handleJumpToNode}
                  onToggleExpand={handleToggleExpand}
                  onCollapseContainer={handleCollapseContainer}
                  onToggleCodePane={handleToggleCodeOpen}
                  onExpandAll={handleExpandOneLevel}
                  onCollapseAll={handleCollapseAll}
                />
              </div>
              <InspectorDrawer
                ir={ir}
                node={selectedNode}
                edge={selectedEdge}
                whatIf={whatIf}
                codeOpen={codeOpen}
                onSelectNode={handleJumpToNode}
                onOpenCodeForNode={handleOpenCodeForNode}
                onClose={() => {
                  setSelectedNodeId(null);
                  setSelectedEdge(null);
                }}
              />
            </section>

            {codeOpen && (
              <>
                {/* Draggable Splitter */}
                <div
                  role="separator"
                  aria-orientation="vertical"
                  onMouseDown={() => {
                    draggingRef.current = true;
                    document.body.style.cursor = 'col-resize';
                  }}
                  className="w-1.5 bg-[var(--border-hairline)] hover:bg-[#2563eb]/50 cursor-col-resize transition-colors shrink-0"
                  title="Drag to resize diagram and code panes"
                />

                {/* Right Pane: Synced HF Reference Code (CodeMirror 6) */}
                <section
                  style={{ width: `${100 - splitPct}%` }}
                  className="h-full min-w-0 overflow-hidden"
                >
                  <CodePane
                    ir={ir}
                    activeFile={activeFile}
                    onSelectFile={setActiveFile}
                    highlightedLines={highlightedLines}
                    callChain={codeSync.callChain}
                    scrollToLine={scrollToLine}
                    scrollNonce={scrollNonce}
                    whatIf={whatIf}
                    onClickLine={handleClickCodeLine}
                    onJumpToRef={handleJumpToRef}
                  />
                </section>
              </>
            )}
          </>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center gap-3 text-[var(--ink-secondary)]">
            <div className="font-display text-lg font-semibold text-[var(--ink-primary)]">
              {loading ? 'Tracing Hugging Face model on meta device…' : 'Select a Hugging Face model to inspect'}
            </div>
            <p className="text-xs text-[var(--ink-muted)]">
              Zero weight downloads — verified shapes, packed dtypes, FLOPs/Byte, and multi-file code sync.
            </p>
            {!loading && (
              <button
                type="button"
                onClick={() => setPickerOpen(true)}
                className="mt-1 px-4 py-2 rounded-lg bg-[#111827] text-white text-sm font-medium hover:bg-[#1f2937]"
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
            <div className="bg-white border border-[var(--border-strong)] rounded-xl shadow-xl px-6 py-5 max-w-sm w-full flex flex-col items-center text-center gap-3">
              <Loader2 className="w-7 h-7 text-[#111827] animate-spin" />
              <div>
                <div className="font-display font-semibold text-sm text-[var(--ink-primary)]">
                  Tracing {loadingTarget || 'model'}…
                </div>
                <p className="text-[11.5px] text-[var(--ink-muted)] mt-1">
                  Resolving config, probing safetensors headers, running meta trace, and verifying IR invariants.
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
