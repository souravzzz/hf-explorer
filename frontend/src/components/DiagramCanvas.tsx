import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  HelpCircle,
  Layers,
  Maximize2,
  Minimize2,
  Minus,
  Plus,
  Search,
  Share2,
  Tag,
  X,
} from 'lucide-react';
import type {
  GraphEdge,
  GraphNode,
  ModelIR,
  OverlayMode,
  WhatIfState,
} from '../types/ir';
import type { EvalResult } from '../types/perf';
import { boundColor } from '../lib/perfApi';
import type { InspectorTab } from './RightInspector';
import {
  computeElkLayout,
  type LaidOutEdge,
  type LaidOutNode,
  type LayoutResult,
} from '../lib/elkLayout';
import {
  evalNodeCost,
  evalTensorBytes,
  formatArithmeticIntensity,
  formatBytes,
  formatCompactShape,
  formatCount,
  formatFlops,
  getDominantDtype,
  heatColor,
} from '../lib/metricsEval';

interface DiagramCanvasProps {
  ir: ModelIR;
  expandedIds: Set<string>;
  selectedNodeId: string | null;
  secondaryHighlightedNodeIds?: Set<string>;
  selectedEdge: GraphEdge | null;
  focusOrigin: 'diagram' | 'code' | null;
  rawOps: boolean;
  overlay: OverlayMode;
  whatIf: WhatIfState;
  perfEval?: EvalResult | null;
  inspectorOpen: boolean;
  disabled?: boolean;
  onSelectNode: (nodeId: string | null) => void;
  onSelectEdge: (edge: GraphEdge | null) => void;
  onJumpToNode: (nodeId: string) => void;
  onToggleExpand: (nodeId: string) => void;
  onCollapseContainer: (nodeId: string) => void;
  onOpenInspectorTab: (tab: InspectorTab) => void;
  onExpandAll: () => void;
  onCollapseAll: () => void;
}

function roundedOrthogonalPath(pts: { x: number; y: number }[], radius = 6): string {
  if (pts.length < 2) return '';
  let d = `M ${pts[0].x.toFixed(1)},${pts[0].y.toFixed(1)}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const next = pts[i + 1];
    const dx1 = curr.x - prev.x;
    const dy1 = curr.y - prev.y;
    const dx2 = next.x - curr.x;
    const dy2 = next.y - curr.y;
    const len1 = Math.hypot(dx1, dy1);
    const len2 = Math.hypot(dx2, dy2);
    if (len1 < 0.5 || len2 < 0.5) continue;
    const r = Math.min(radius, len1 / 2, len2 / 2);
    const p1x = curr.x - (dx1 / len1) * r;
    const p1y = curr.y - (dy1 / len1) * r;
    const p2x = curr.x + (dx2 / len2) * r;
    const p2y = curr.y + (dy2 / len2) * r;
    d += ` L ${p1x.toFixed(1)},${p1y.toFixed(1)} Q ${curr.x.toFixed(1)},${curr.y.toFixed(1)} ${p2x.toFixed(1)},${p2y.toFixed(1)}`;
  }
  const last = pts[pts.length - 1];
  d += ` L ${last.x.toFixed(1)},${last.y.toFixed(1)}`;
  return d;
}

function edgeLabelAnchor(pts: { x: number; y: number }[]): { x: number; y: number } | null {
  if (pts.length < 2) return null;
  let bestLen = -1;
  let bestMid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
  for (let i = 0; i < pts.length - 1; i++) {
    const len = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
    if (len > bestLen) {
      bestLen = len;
      bestMid = { x: (pts[i].x + pts[i + 1].x) / 2, y: (pts[i].y + pts[i + 1].y) / 2 };
    }
  }
  return bestMid;
}

function familyColors(family: GraphNode['family']): { fill: string; stroke: string } {
  if (family === 'param') {
    return { fill: 'var(--bg-chrome)', stroke: 'var(--border-strong)' };
  }
  return {
    fill: `var(--fam-${family}-fill)`,
    stroke: `var(--fam-${family}-stroke)`,
  };
}

const SCALE_STEPS = [0.25, 0.35, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 4];

const Kbd: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <kbd className="inline-flex items-center justify-center px-1 py-[1px] rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[9.5px] font-mono-code font-medium text-[var(--ink-primary)] leading-tight">
    {children}
  </kbd>
);

export const DiagramCanvas: React.FC<DiagramCanvasProps> = ({
  ir,
  expandedIds,
  selectedNodeId,
  secondaryHighlightedNodeIds,
  selectedEdge,
  focusOrigin,
  rawOps,
  overlay,
  whatIf,
  perfEval = null,
  inspectorOpen,
  disabled = false,
  onSelectNode,
  onSelectEdge,
  onJumpToNode,
  onToggleExpand,
  onCollapseContainer,
  onOpenInspectorTab,
  onExpandAll,
  onCollapseAll,
}) => {
  const [layout, setLayout] = useState<LayoutResult | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [fitScale, setFitScale] = useState<number>(1);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [showAllEdgeLabels, setShowAllEdgeLabels] = useState<boolean>(false);
  const [showValidationPanel, setShowValidationPanel] = useState<boolean>(false);
  const [showShortcutsPopover, setShowShortcutsPopover] = useState<boolean>(false);
  const [searchOpen, setSearchOpen] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [isPanning, setIsPanning] = useState<boolean>(false);

  const [containerSize, setContainerSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const anchorRef = useRef<{ id: string; top: number; scrollLeft: number } | null>(null);
  const panRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    scrollLeft: number;
    scrollTop: number;
  }>({ active: false, moved: false, startX: 0, startY: 0, scrollLeft: 0, scrollTop: 0 });

  // Track canvas container resizes (e.g. toggling Inspector or dragging splitter)
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const update = () => setContainerSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Run Top-Down ELK layout whenever graph visibility or expansion changes
  useEffect(() => {
    let cancelled = false;
    computeElkLayout(ir, expandedIds, rawOps).then((res) => {
      if (!cancelled) setLayout(res);
    });
    return () => {
      cancelled = true;
    };
  }, [ir, expandedIds, rawOps]);

  useEffect(() => {
    setZoom(1);
    setShowValidationPanel(false);
    setShowShortcutsPopover(false);
    setSearchOpen(false);
    setSearchQuery('');
  }, [ir.model.id]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el || !layout) return;
    const padX = 48;
    const availW = Math.max(240, (containerSize.w || el.clientWidth) - padX);
    // Fit the diagram's width cleanly to the viewport instead of letting tall vertical
    // top-down graphs shrink everything down to unreadable thumbnail scale.
    const widthFit = availW / Math.max(1, layout.width);
    setFitScale(Math.max(0.85, Math.min(1.4, widthFit)));
  }, [layout?.width, layout?.height, containerSize.w, containerSize.h]);

  // Scroll anchoring after expand/collapse
  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    const el = scrollRef.current;
    if (!anchor || !el) return;
    anchorRef.current = null;
    const nodeEl = el.querySelector(`[data-node-id="${CSS.escape(anchor.id)}"]`);
    if (!nodeEl) return;
    const rect = nodeEl.getBoundingClientRect();
    el.scrollBy({ top: rect.top - anchor.top, left: 0 });
  }, [layout]);

  const centerNodeInView = useCallback((nodeId: string) => {
    const el = scrollRef.current;
    if (!el) return;
    const nodeEl = el.querySelector(`[data-node-id="${CSS.escape(nodeId)}"]`);
    if (!nodeEl) return;
    const nr = nodeEl.getBoundingClientRect();
    const er = el.getBoundingClientRect();
    const dx = nr.left + nr.width / 2 - (er.left + er.width / 2);
    const dy = nr.top + nr.height / 2 - (er.top + er.height / 2);
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
      el.scrollBy({ left: dx, top: dy, behavior: 'smooth' });
    }
  }, []);

  const lastAutoZoomKeyRef = useRef<string | null>(null);

  // Zoom in comfortably and center node when drilled in from Profiler, code click, or bottleneck jump
  useEffect(() => {
    if (!selectedNodeId || focusOrigin !== 'code') {
      lastAutoZoomKeyRef.current = null;
      return;
    }
    if (!layout) return;
    const item = layout.nodes.find((n) => n.id === selectedNodeId);
    if (!item) return;

    const focusKey = `${ir.model.id}:${selectedNodeId}:${layout.width}x${layout.height}`;
    const alreadyZoomedForNode = lastAutoZoomKeyRef.current?.startsWith(`${ir.model.id}:${selectedNodeId}:`);

    if (!alreadyZoomedForNode) {
      const el = scrollRef.current;
      const availW = Math.max(320, (containerSize.w || el?.clientWidth || 800) - 64);
      const availH = Math.max(260, (containerSize.h || el?.clientHeight || 600) - 110);
      const isLargeContainer = item.width > 340 || item.height > 200;
      const safeFit = Math.max(0.1, fitScale);
      const desiredScale = isLargeContainer
        ? Math.max(safeFit, Math.min(1.35, (availW * 0.8) / item.width, (availH * 0.72) / item.height))
        : Math.max(safeFit, 1.35);
      setZoom((curZ) => {
        const curEff = curZ * safeFit;
        const targetEff = Math.max(curEff, desiredScale);
        return Math.min(3.0 / safeFit, targetEff / safeFit);
      });
    }
    lastAutoZoomKeyRef.current = focusKey;

    let raf2 = 0;
    const raf1 = window.requestAnimationFrame(() => {
      raf2 = window.requestAnimationFrame(() => {
        centerNodeInView(selectedNodeId);
      });
    });
    return () => {
      window.cancelAnimationFrame(raf1);
      if (raf2) window.cancelAnimationFrame(raf2);
    };
  }, [
    ir.model.id,
    selectedNodeId,
    focusOrigin,
    layout,
    fitScale,
    containerSize.w,
    containerSize.h,
    centerNodeInView,
  ]);

  const stepZoomIn = useCallback(() => {
    setZoom((z) => {
      const curScale = fitScale * z;
      const nextScale =
        SCALE_STEPS.find((s) => s > curScale + 0.02) ?? SCALE_STEPS[SCALE_STEPS.length - 1];
      return nextScale / Math.max(0.1, fitScale);
    });
  }, [fitScale]);

  const stepZoomOut = useCallback(() => {
    setZoom((z) => {
      const curScale = fitScale * z;
      const nextScale =
        [...SCALE_STEPS].reverse().find((s) => s < curScale - 0.02) ?? SCALE_STEPS[0];
      return nextScale / Math.max(0.1, fitScale);
    });
  }, [fitScale]);

  // Ctrl+wheel zoom (bounded by effectiveScale in [0.25, 4.0])
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (disabled) return;
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      setZoom((z) => {
        const nextScale = Math.max(
          0.25,
          Math.min(4.0, fitScale * z * Math.exp(-e.deltaY * 0.008))
        );
        return nextScale / Math.max(0.1, fitScale);
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [fitScale, disabled]);

  // Background click-drag panning
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const p = panRef.current;
      const el = scrollRef.current;
      if (!p.active || !el) return;
      const dx = e.clientX - p.startX;
      const dy = e.clientY - p.startY;
      if (!p.moved && Math.hypot(dx, dy) > 4) {
        p.moved = true;
        setIsPanning(true);
      }
      if (p.moved) {
        el.scrollLeft = p.scrollLeft - dx;
        el.scrollTop = p.scrollTop - dy;
      }
    };
    const onUp = () => {
      if (panRef.current.active) {
        panRef.current.active = false;
        setIsPanning(false);
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const triggerToggleExpand = useCallback(
    (nodeId: string) => {
      const el = scrollRef.current;
      const nodeEl = el?.querySelector(`[data-node-id="${CSS.escape(nodeId)}"]`);
      if (nodeEl && el) {
        anchorRef.current = {
          id: nodeId,
          top: nodeEl.getBoundingClientRect().top,
          scrollLeft: el.scrollLeft,
        };
      }
      onToggleExpand(nodeId);
    },
    [onToggleExpand]
  );

  // Build visible navigation maps (upstream, downstream, parallel siblings) for WASD/Arrow navigation
  const navGraph = useMemo(() => {
    const byId = new Map<string, LaidOutNode>();
    const outMap = new Map<string, string[]>();
    const inMap = new Map<string, string[]>();
    if (!layout) return { byId, outMap, inMap };

    for (const n of layout.nodes) byId.set(n.id, n);
    for (const e of layout.edges) {
      if (e.isTied || e.edge.is_boundary) continue;
      const outs = outMap.get(e.edge.source) || [];
      if (!outs.includes(e.edge.target)) outs.push(e.edge.target);
      outMap.set(e.edge.source, outs);
      const ins = inMap.get(e.edge.target) || [];
      if (!ins.includes(e.edge.source)) ins.push(e.edge.source);
      inMap.set(e.edge.target, ins);
    }
    return { byId, outMap, inMap };
  }, [layout]);

  const navigateDirection = useCallback(
    (dir: 'up' | 'down' | 'left' | 'right') => {
      if (!layout || !layout.nodes.length) return;
      if (!selectedNodeId) {
        const first = layout.nodes.find((n) => n.depth === 0) || layout.nodes[0];
        if (first) {
          onSelectNode(first.id);
          centerNodeInView(first.id);
        }
        return;
      }
      const cur = navGraph.byId.get(selectedNodeId);
      if (!cur) return;

      let nextId: string | null = null;
      const curCx = cur.x + cur.width / 2;
      const curCy = cur.y + cur.height / 2;

      if (dir === 'down') {
        if (cur.isExpandedContainer) {
          const kids = layout.nodes
            .filter((n) => n.node.parent_id === cur.id)
            .sort((a, b) => a.y - b.y || a.x - b.x);
          if (kids.length) nextId = kids[0].id;
        }
        if (!nextId) {
          const outs = (navGraph.outMap.get(cur.id) || [])
            .map((id) => navGraph.byId.get(id))
            .filter((n): n is LaidOutNode => Boolean(n && n.y >= cur.y - 4));
          if (outs.length) {
            outs.sort(
              (a, b) =>
                Math.abs(a.x + a.width / 2 - curCx) - Math.abs(b.x + b.width / 2 - curCx) ||
                a.y - b.y
            );
            nextId = outs[0].id;
          } else {
            const below = layout.nodes
              .filter(
                (n) =>
                  n.id !== cur.id && n.node.parent_id === cur.node.parent_id && n.y > cur.y + 8
              )
              .sort(
                (a, b) =>
                  a.y - b.y ||
                  Math.abs(a.x + a.width / 2 - curCx) - Math.abs(b.x + b.width / 2 - curCx)
              );
            if (below.length) {
              nextId = below[0].id;
            } else if (cur.node.parent_id) {
              const pOuts = navGraph.outMap.get(cur.node.parent_id) || [];
              if (pOuts.length) nextId = pOuts[0];
            }
          }
        }
      } else if (dir === 'up') {
        const ins = (navGraph.inMap.get(cur.id) || [])
          .map((id) => navGraph.byId.get(id))
          .filter((n): n is LaidOutNode => Boolean(n && n.y <= cur.y + 4));
        if (ins.length) {
          ins.sort(
            (a, b) =>
              Math.abs(a.x + a.width / 2 - curCx) - Math.abs(b.x + b.width / 2 - curCx) ||
              b.y - a.y
          );
          nextId = ins[0].id;
        } else {
          const above = layout.nodes
            .filter(
              (n) => n.id !== cur.id && n.node.parent_id === cur.node.parent_id && n.y < cur.y - 8
            )
            .sort(
              (a, b) =>
                b.y - a.y ||
                Math.abs(a.x + a.width / 2 - curCx) - Math.abs(b.x + b.width / 2 - curCx)
            );
          if (above.length) {
            nextId = above[0].id;
          } else if (cur.node.parent_id) {
            nextId = cur.node.parent_id;
          }
        }
      } else {
        const siblings = layout.nodes.filter(
          (n) =>
            n.id !== cur.id &&
            n.node.parent_id === cur.node.parent_id &&
            Math.abs(n.y + n.height / 2 - curCy) < Math.max(cur.height, n.height) * 1.4 &&
            (dir === 'left' ? n.x + n.width / 2 < curCx - 4 : n.x + n.width / 2 > curCx + 4)
        );
        if (siblings.length) {
          siblings.sort((a, b) =>
            dir === 'left'
              ? b.x + b.width / 2 - (a.x + a.width / 2)
              : a.x + a.width / 2 - (b.x + b.width / 2)
          );
          nextId = siblings[0].id;
        }
      }

      if (nextId) {
        onSelectNode(nextId);
        centerNodeInView(nextId);
      }
    },
    [layout, selectedNodeId, navGraph, onSelectNode, centerNodeInView]
  );

  // Global keyboard handler (conflict-free shortcuts for graph nav + unified Inspector)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (disabled) return;
      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (
          tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          target.closest('.cm-editor')
        ) {
          if (e.key === 'Escape' && searchOpen) {
            setSearchOpen(false);
            setSearchQuery('');
          }
          return;
        }
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const k = e.key;
      if (k === '/') {
        e.preventDefault();
        setSearchOpen(true);
        setTimeout(() => searchInputRef.current?.focus(), 0);
        return;
      }
      if (k === '?') {
        e.preventDefault();
        setShowShortcutsPopover((v) => !v);
        return;
      }
      if (k === 'Escape') {
        if (searchOpen) {
          setSearchOpen(false);
          setSearchQuery('');
        } else if (showShortcutsPopover) {
          setShowShortcutsPopover(false);
        } else if (showValidationPanel) {
          setShowValidationPanel(false);
        } else {
          onSelectNode(null);
          onSelectEdge(null);
        }
        return;
      }
      if (k === 'w' || k === 'W' || k === 'ArrowUp') {
        e.preventDefault();
        navigateDirection('up');
        return;
      }
      if (k === 's' || k === 'S' || k === 'ArrowDown') {
        e.preventDefault();
        navigateDirection('down');
        return;
      }
      if (k === 'a' || k === 'A' || k === 'ArrowLeft') {
        e.preventDefault();
        navigateDirection('left');
        return;
      }
      if (k === 'd' || k === 'D' || k === 'ArrowRight') {
        e.preventDefault();
        navigateDirection('right');
        return;
      }
      if ((k === 'Enter' && e.shiftKey) || k === 'Backspace' || k === 'q' || k === 'Q') {
        if (!selectedNodeId) return;
        const cur = navGraph.byId.get(selectedNodeId);
        if (!cur) return;
        e.preventDefault();
        if (cur.isExpandedContainer) {
          onCollapseContainer(cur.id);
        } else if (cur.node.parent_id && expandedIds.has(cur.node.parent_id)) {
          const parentId = cur.node.parent_id;
          onCollapseContainer(parentId);
          onSelectNode(parentId);
        }
        return;
      }
      if ((k === 'Enter' && !e.shiftKey) || k === 'e' || k === 'E') {
        if (!selectedNodeId) return;
        const cur = navGraph.byId.get(selectedNodeId);
        if (cur?.node.is_expandable) {
          e.preventDefault();
          triggerToggleExpand(selectedNodeId);
        }
        return;
      }
      if (k === 'f' || k === 'F') {
        if (selectedNodeId) {
          e.preventDefault();
          centerNodeInView(selectedNodeId);
        }
        return;
      }
      if (k === '+' || k === '=' || e.code === 'NumpadAdd') {
        e.preventDefault();
        stepZoomIn();
        return;
      }
      if (k === '-' || k === '_' || e.code === 'NumpadSubtract') {
        e.preventDefault();
        stepZoomOut();
        return;
      }
      if (k === '0') {
        e.preventDefault();
        setZoom(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    disabled,
    searchOpen,
    showShortcutsPopover,
    showValidationPanel,
    selectedNodeId,
    navGraph,
    expandedIds,
    navigateDirection,
    onSelectNode,
    onSelectEdge,
    onCollapseContainer,
    triggerToggleExpand,
    centerNodeInView,
    stepZoomIn,
    stepZoomOut,
  ]);

  // Quick search results
  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    return ir.nodes
      .filter((n) => {
        if (!rawOps && n.is_plumbing) return false;
        const hay =
          `${n.label} ${n.module_path || ''} ${n.module_class || ''} ${n.op_name || ''} ${n.id}`.toLowerCase();
        return hay.includes(q);
      })
      .slice(0, 12);
  }, [ir.nodes, searchQuery, rawOps]);

  const edgeDegrees = useMemo(() => {
    const inDeg = new Map<string, number>();
    const outDeg = new Map<string, number>();
    if (!layout) return { inDeg, outDeg };
    for (const e of layout.edges) {
      if (e.isTied || e.edge.is_boundary) continue;
      outDeg.set(e.edge.source, (outDeg.get(e.edge.source) || 0) + 1);
      inDeg.set(e.edge.target, (inDeg.get(e.edge.target) || 0) + 1);
    }
    return { inDeg, outDeg };
  }, [layout]);

  const perfByNodeId = useMemo(() => {
    const map = new Map<string, { timeMs: number; pctStep: number; boundBy: string }>();
    if (!perfEval?.step) return map;
    const totalStepS = Math.max(perfEval.step.t_step_s, 1e-12);
    const parentOf = new Map<string, string | null>();
    for (const n of ir.nodes) parentOf.set(n.id, n.parent_id ?? null);

    const acc = new Map<string, { timeS: number; byBound: Record<string, number> }>();
    const bump = (nid: string, tS: number, bound: string) => {
      let entry = acc.get(nid);
      if (!entry) {
        entry = { timeS: 0, byBound: {} };
        acc.set(nid, entry);
      }
      entry.timeS += tS;
      entry.byBound[bound] = (entry.byBound[bound] || 0) + tS;
    };

    for (const sc of perfEval.stages) {
      for (const oc of sc.op_costs) {
        const tS = oc.t_total_s * sc.repeat_count;
        if (tS <= 0 || !oc.origin_node_ids.length) continue;
        // Split leaf latency evenly across fused origins, while deduplicating ancestors so
        // parent container rollups conserve total step latency without double-counting!
        const leafShare = tS / oc.origin_node_ids.length;
        const ancestorsSeen = new Set<string>();
        const leafSet = new Set(oc.origin_node_ids);
        for (const oid of oc.origin_node_ids) {
          bump(oid, leafShare, oc.bound_by);
          let anc = parentOf.get(oid) ?? null;
          while (anc) {
            if (!leafSet.has(anc) && !ancestorsSeen.has(anc)) {
              ancestorsSeen.add(anc);
              bump(anc, tS, oc.bound_by);
            }
            anc = parentOf.get(anc) ?? null;
          }
        }
      }
    }

    for (const [nid, entry] of acc.entries()) {
      let dom = 'zero';
      let best = -1;
      for (const [b, v] of Object.entries(entry.byBound)) {
        if (v > best) {
          best = v;
          dom = b;
        }
      }
      map.set(nid, {
        timeMs: entry.timeS * 1e3,
        pctStep: (entry.timeS / totalStepS) * 100,
        boundBy: dom,
      });
    }
    return map;
  }, [ir.nodes, perfEval]);

  const overlayStats = useMemo(() => {
    if (!layout || overlay === 'family') return null;
    let maxParams = 0;
    let maxFlops = 0;
    let maxKv = 0;
    let maxLatency = 0;
    const costs = new Map<string, ReturnType<typeof evalNodeCost>>();
    for (const item of layout.nodes) {
      if (item.isExpandedContainer || item.node.kind === 'io' || item.node.kind === 'param')
        continue;
      const c = evalNodeCost(item.node, whatIf);
      costs.set(item.id, c);
      if (c.totalParams > maxParams) maxParams = c.totalParams;
      if (c.flops > maxFlops) maxFlops = c.flops;
      if (c.kvBytes + c.stateBytes > maxKv) maxKv = c.kvBytes + c.stateBytes;
      const pInfo = perfByNodeId.get(item.id);
      if (pInfo && pInfo.timeMs > maxLatency) maxLatency = pInfo.timeMs;
    }
    return {
      costs,
      maxParams: Math.max(1, maxParams),
      maxFlops: Math.max(1, maxFlops),
      maxKv: Math.max(1, maxKv),
      maxLatency: Math.max(1e-6, maxLatency),
      rawMaxParams: maxParams,
      rawMaxFlops: maxFlops,
      rawMaxKv: maxKv,
      rawMaxLatency: maxLatency,
    };
  }, [layout, overlay, whatIf, perfByNodeId]);

  const selectedNode = useMemo(() => {
    if (!selectedNodeId) return null;
    return ir.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [ir.nodes, selectedNodeId]);

  const selectedNodeCost = useMemo(() => {
    if (!selectedNode || inspectorOpen) return null;
    return evalNodeCost(selectedNode, whatIf);
  }, [selectedNode, inspectorOpen, whatIf]);

  const effectiveScale = fitScale * zoom;

  const getNodeStyle = (item: LaidOutNode) => {
    const isSelected = item.id === selectedNodeId;
    if (isSelected) {
      return focusOrigin === 'code'
        ? { fill: 'var(--hot-fill)', stroke: 'var(--hot-stroke)', strokeWidth: 2.2 }
        : { fill: 'var(--lit-fill)', stroke: 'var(--lit-stroke)', strokeWidth: 2.2 };
    }
    if (secondaryHighlightedNodeIds?.has(item.id)) {
      return { fill: 'var(--hot-fill)', stroke: 'var(--hot-stroke)', strokeWidth: 2.0 };
    }
    if (item.isExpandedContainer) {
      return {
        fill: 'var(--fam-container-bg)',
        stroke: familyColors(item.node.family).stroke,
        strokeWidth: 1.4,
      };
    }
    if (
      overlay !== 'family' &&
      overlayStats &&
      item.node.kind !== 'io' &&
      item.node.kind !== 'param'
    ) {
      const c = overlayStats.costs.get(item.id);
      if (overlay === 'params' && c) {
        return { ...heatColor(c.totalParams / overlayStats.maxParams, false), strokeWidth: 1.6 };
      }
      if (overlay === 'flops' && c) {
        return { ...heatColor(c.flops / overlayStats.maxFlops, false), strokeWidth: 1.6 };
      }
      if (overlay === 'kv' && c) {
        return {
          ...heatColor((c.kvBytes + c.stateBytes) / overlayStats.maxKv, false),
          strokeWidth: 1.6,
        };
      }
      if (overlay === 'dtype') {
        const dt = getDominantDtype(item.node);
        if (dt?.includes('4')) return { fill: '#fef2f2', stroke: '#dc2626', strokeWidth: 1.6 };
        if (dt?.includes('8')) return { fill: '#fef3c7', stroke: '#d97706', strokeWidth: 1.6 };
        if (dt?.includes('16')) return { fill: '#ecfeff', stroke: '#0e7490', strokeWidth: 1.6 };
        if (dt?.includes('32')) return { fill: '#eff6ff', stroke: '#2563eb', strokeWidth: 1.6 };
      }
      if (overlay === 'latency') {
        const pInfo = perfByNodeId.get(item.id);
        if (pInfo && pInfo.timeMs > 0) {
          return { ...heatColor(pInfo.timeMs / overlayStats.maxLatency, false), strokeWidth: 1.6 };
        }
      }
      if (overlay === 'bound') {
        const pInfo = perfByNodeId.get(item.id);
        if (pInfo && pInfo.boundBy !== 'zero') {
          const bc = boundColor(pInfo.boundBy);
          return { fill: bc.bg, stroke: bc.hex, strokeWidth: 1.8 };
        }
      }
    }
    return { ...familyColors(item.node.family), strokeWidth: 1.4 };
  };

  const getOverlayMetricTag = (item: LaidOutNode): string | null => {
    if (
      overlay === 'family' ||
      item.isExpandedContainer ||
      item.node.kind === 'io' ||
      item.node.kind === 'param'
    ) {
      return null;
    }
    if (overlay === 'dtype') return getDominantDtype(item.node);
    if (overlay === 'latency') {
      const pInfo = perfByNodeId.get(item.id);
      return pInfo && pInfo.timeMs > 0 ? `${pInfo.timeMs.toFixed(2)}ms` : null;
    }
    if (overlay === 'bound') {
      const pInfo = perfByNodeId.get(item.id);
      return pInfo && pInfo.boundBy !== 'zero' ? pInfo.boundBy.toUpperCase() : null;
    }
    const c = overlayStats?.costs.get(item.id);
    if (!c) return null;
    if (overlay === 'params' && c.totalParams > 0) return formatCount(c.totalParams);
    if (overlay === 'flops' && c.flops > 0) return formatFlops(c.flops);
    if (overlay === 'kv' && c.kvBytes + c.stateBytes > 0)
      return formatBytes(c.kvBytes + c.stateBytes);
    return null;
  };

  const formatEdgeInlineLabel = (e: LaidOutEdge): string | null => {
    if (e.isTied) return null;
    const isSel = selectedEdge?.id === e.id;
    const isHov = hoveredEdgeId === e.id;
    const isMultiIO =
      !e.edge.is_boundary &&
      ((edgeDegrees.inDeg.get(e.edge.target) || 0) > 1 ||
        (edgeDegrees.outDeg.get(e.edge.source) || 0) > 1);
    const shouldShow =
      isSel || isHov || showAllEdgeLabels || (isMultiIO && Boolean(e.edge.arg_name));
    if (!shouldShow) return null;

    const compactShape = formatCompactShape(e.edge.shape, e.edge.sym_shape, whatIf);
    if (isSel || isHov) {
      const parts = [e.edge.arg_name, compactShape, e.edge.dtype].filter(Boolean);
      return parts.join(' ') || null;
    }
    if (showAllEdgeLabels) {
      return compactShape || e.edge.arg_name || null;
    }
    return e.edge.arg_name || compactShape || null;
  };

  const valChecks = ir.validation?.checks || [];
  const passedCount = valChecks.filter((c) => c.passed).length;

  return (
    <div className="relative h-full w-full flex flex-col bg-[var(--bg-canvas)] overflow-hidden">
      {/* Main Canvas Viewport (Scrollable + Drag-to-Pan + Overlays) */}
      <div className="relative flex-1 min-h-0 overflow-hidden flex flex-col">
        {/* Top-Left: Invariant Trust Badge + Active Overlay Legend + Trace Warnings */}
        <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-1.5 pointer-events-none">
          <div className="flex items-center flex-wrap gap-1.5 pointer-events-auto">
            {valChecks.length > 0 && (
              <div className="relative">
                <button
                  type="button"
                  data-testid="validation-badge"
                  onClick={() => setShowValidationPanel((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-mono-code shadow-xs transition-colors ${
                    ir.validation.passed
                      ? 'bg-[var(--bg-surface)]/95 border-[#86efac] text-[#166534] hover:bg-[#f0fdf4]'
                      : 'bg-[#fef2f2]/95 border-[#fca5a5] text-[#991b1b] hover:bg-[#fee2e2]'
                  }`}
                  title="Click to inspect IR faithfulness invariants"
                >
                  {ir.validation.passed ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#16a34a]" />
                  ) : (
                    <AlertTriangle className="w-3.5 h-3.5 text-[#dc2626]" />
                  )}
                  <span>
                    {passedCount}/{valChecks.length} invariants
                  </span>
                </button>

                {showValidationPanel && (
                  <div className="mt-1.5 w-80 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-lg p-2.5 text-[11px] space-y-1.5">
                    <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-1">
                      <span className="font-display font-semibold text-xs text-[var(--ink-primary)]">
                        IR Faithfulness Invariants
                      </span>
                      <button
                        type="button"
                        onClick={() => setShowValidationPanel(false)}
                        className="p-0.5 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                        aria-label="Close invariants panel"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                    {valChecks.map((c) => (
                      <div key={c.name} className="space-y-0.5">
                        <div className="flex items-start gap-1.5">
                          <span
                            className={
                              c.passed ? 'text-[#16a34a] font-bold' : 'text-[#dc2626] font-bold'
                            }
                          >
                            {c.passed ? '✓' : '✗'}
                          </span>
                          <div className="min-w-0">
                            <span className="font-mono-code font-medium text-[var(--ink-primary)]">
                              {c.name}
                            </span>
                            <div className="text-[10.5px] text-[var(--ink-secondary)]">
                              {c.summary}
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Active Overlay Legend (Heatmap scale or Dtype key) */}
            {overlay !== 'family' && (
              <div
                data-testid="overlay-legend"
                className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 shadow-xs text-[10.5px] font-mono-code text-[var(--ink-secondary)]"
              >
                {overlay === 'dtype' ? (
                  <>
                    <span className="text-[var(--ink-muted)]">Dtype:</span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 rounded-full bg-[#dc2626]" /> 4b
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 rounded-full bg-[#d97706]" /> 8b
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 rounded-full bg-[#0e7490]" /> 16b
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 rounded-full bg-[#2563eb]" /> 32b
                    </span>
                  </>
                ) : overlay === 'bound' ? (
                  <>
                    <span className="text-[var(--ink-muted)]">Bound-By:</span>
                    {(['compute', 'memory', 'comm', 'launch'] as const).map((k) => (
                      <span key={k} className="inline-flex items-center gap-1 capitalize">
                        <span className="w-2 h-2 rounded-full" style={{ background: boundColor(k).hex }} />
                        {k}
                      </span>
                    ))}
                  </>
                ) : (
                  <>
                    <span className="text-[var(--ink-muted)]">
                      {overlay === 'flops'
                        ? 'FLOPs'
                        : overlay === 'params'
                        ? 'Params'
                        : overlay === 'latency'
                        ? 'Latency (SoL)'
                        : 'KV/State'}
                    </span>
                    <span>0</span>
                    <span
                      className="w-14 h-2 rounded-full border border-[var(--border-hairline)]"
                      style={{
                        background:
                          'linear-gradient(90deg, rgb(244,247,250) 0%, rgb(250,192,172) 50%, rgb(255,137,95) 100%)',
                      }}
                    />
                    <span className="text-[var(--ink-primary)] font-medium">
                      {overlay === 'flops'
                        ? formatFlops(overlayStats?.rawMaxFlops || 0)
                        : overlay === 'params'
                        ? formatCount(overlayStats?.rawMaxParams || 0)
                        : overlay === 'latency'
                        ? `${(overlayStats?.rawMaxLatency || 0).toFixed(2)}ms`
                        : formatBytes(overlayStats?.rawMaxKv || 0)}
                    </span>
                    <span className="text-[9.5px] text-[var(--ink-muted)]">(visible max)</span>
                  </>
                )}
              </div>
            )}
          </div>

          {ir.model.trace_warnings.length > 0 && (
            <div className="pointer-events-auto max-w-md px-2.5 py-1 rounded-md bg-[var(--accent-amber-soft)] border border-[#fcd34d] text-[10.5px] text-[#92400e]">
              {ir.model.trace_warnings[0]}
            </div>
          )}
        </div>

        {/* Quick Node Search Overlay (/) */}
        {searchOpen && (
          <div className="absolute bottom-14 left-1/2 -translate-x-1/2 z-30 w-80 max-w-[92%] bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-lg shadow-xl overflow-hidden">
            <div className="flex items-center gap-2 px-2.5 py-2 border-b border-[var(--border-hairline)]">
              <Search className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && searchMatches.length > 0) {
                    e.preventDefault();
                    onJumpToNode(searchMatches[0].id);
                    setSearchOpen(false);
                    setSearchQuery('');
                  } else if (e.key === 'Escape') {
                    setSearchOpen(false);
                    setSearchQuery('');
                  }
                }}
                placeholder="Jump to module, op, path (e.g. grouped_mm)…"
                className="flex-1 text-xs bg-transparent text-[var(--ink-primary)] focus:outline-none font-mono-code"
              />
              <button
                type="button"
                onClick={() => {
                  setSearchOpen(false);
                  setSearchQuery('');
                }}
                className="p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                aria-label="Close quick search"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            {searchMatches.length > 0 && (
              <div className="max-h-56 overflow-y-auto divide-y divide-[var(--border-hairline)]">
                {searchMatches.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      onJumpToNode(m.id);
                      setSearchOpen(false);
                      setSearchQuery('');
                    }}
                    className="w-full px-2.5 py-1.5 text-left hover:bg-[var(--bg-subtle)] flex items-center justify-between gap-2 text-xs"
                  >
                    <span className="font-medium text-[var(--ink-primary)] truncate">
                      {m.label}
                    </span>
                    <span className="font-mono-code text-[10px] text-[var(--ink-muted)] truncate max-w-[165px]">
                      {m.module_path || m.op_name || m.id}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Full Keyboard Shortcuts Popover (?) */}
        {showShortcutsPopover && (
          <div
            data-testid="shortcuts-popover"
            className="absolute bottom-14 right-3 z-30 w-72 bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-lg shadow-xl p-3 text-[11px]"
          >
            <div className="flex items-center justify-between pb-1.5 mb-2 border-b border-[var(--border-hairline)]">
              <span className="font-display font-semibold text-xs text-[var(--ink-primary)]">
                Keyboard Shortcuts
              </span>
              <button
                type="button"
                onClick={() => setShowShortcutsPopover(false)}
                className="p-0.5 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                aria-label="Close shortcuts"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="space-y-1.5 text-[var(--ink-secondary)]">
              {[
                ['Navigate blocks', 'W A S D / Arrows'],
                ['Expand selected block', 'Enter / E'],
                ['Collapse block / parent', 'Shift+Enter / ⌫ / Q'],
                ['Quick jump to node', '/'],
                ['Focus selected block', 'F'],
                ['Toggle Details view', 'I'],
                ['Toggle Code view', 'C'],
                ['Switch Details ↔ Code', '['],
                ['Show / hide Inspector', ']'],
                ['Zoom in / out / fit', '+ / − / 0'],
                ['Clear selection', 'Esc'],
              ].map(([desc, keys]) => (
                <div key={desc} className="flex items-center justify-between gap-2">
                  <span>{desc}</span>
                  <span className="font-mono-code text-[10px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] shrink-0">
                    {keys}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Floating Selection Pill (Shown ONLY when Right Inspector is hidden and a node/edge is selected) */}
        {!inspectorOpen && !searchOpen && (selectedNode || selectedEdge) && (
          <div
            data-testid="floating-selection-pill"
            className="absolute bottom-14 left-1/2 -translate-x-1/2 z-20 max-w-[92%] flex items-center gap-2 px-3 py-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-md text-[11.5px]"
          >
            {selectedNode && selectedNodeCost ? (
              <>
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ background: familyColors(selectedNode.family).stroke }}
                />
                <span className="font-display font-semibold text-[var(--ink-primary)] truncate max-w-[180px]">
                  {selectedNode.label}
                  {selectedNode.repeat_count > 1 ? ` ×${selectedNode.repeat_count}` : ''}
                </span>
                {selectedNodeCost.flops > 0 && (
                  <span className="font-mono-code text-[11px] text-[var(--ink-secondary)] shrink-0 hidden sm:inline">
                    {formatFlops(selectedNodeCost.flops)}
                  </span>
                )}
                {selectedNodeCost.arithmeticIntensity > 0 && (
                  <span className="font-mono-code text-[10.5px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] shrink-0">
                    {formatArithmeticIntensity(selectedNodeCost.arithmeticIntensity)}
                  </span>
                )}
                <div className="h-3.5 w-px bg-[var(--border-hairline)] mx-0.5 shrink-0" />
                <button
                  type="button"
                  onClick={() => onOpenInspectorTab('details')}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium hover:opacity-90 shrink-0"
                >
                  <Layers className="w-3 h-3" />
                  <span>Details</span>
                </button>
                {selectedNode.source_refs.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onOpenInspectorTab('code')}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-[var(--ink-primary)] text-[11px] font-medium shrink-0"
                  >
                    <Code2 className="w-3 h-3" />
                    <span>Code</span>
                  </button>
                )}
              </>
            ) : selectedEdge ? (
              (() => {
                const compact = formatCompactShape(
                  selectedEdge.shape,
                  selectedEdge.sym_shape,
                  whatIf
                );
                const { bytes } = evalTensorBytes(
                  selectedEdge.shape,
                  selectedEdge.sym_shape,
                  selectedEdge.dtype,
                  whatIf
                );
                return (
                  <>
                    <Share2
                      className="w-3.5 h-3.5 shrink-0"
                      style={{ color: 'var(--accent-blue)' }}
                    />
                    <span className="font-display font-semibold text-[var(--ink-primary)] truncate max-w-[160px]">
                      {selectedEdge.arg_name || 'Activation'}
                    </span>
                    {compact && (
                      <span className="font-mono-code text-[11px] text-[var(--ink-secondary)] shrink-0">
                        {compact}
                      </span>
                    )}
                    {bytes > 0 && (
                      <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)] shrink-0 hidden sm:inline">
                        {formatBytes(bytes)}
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => onOpenInspectorTab('details')}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium hover:opacity-90 shrink-0"
                    >
                      <Layers className="w-3 h-3" />
                      <span>Details</span>
                    </button>
                  </>
                );
              })()
            ) : null}
            <button
              type="button"
              onClick={() => {
                onSelectNode(null);
                onSelectEdge(null);
              }}
              className="p-0.5 rounded-full hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)] shrink-0"
              aria-label="Clear selection"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Bottom-Center Floating Canvas Controls Dock */}
        <div
          data-testid="canvas-controls-dock"
          className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 inline-flex items-center gap-1 px-1.5 py-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)]/95 shadow-sm text-[11px] text-[var(--ink-secondary)]"
        >
          <button
            type="button"
            onClick={() => {
              setSearchOpen((v) => !v);
              setTimeout(() => searchInputRef.current?.focus(), 0);
            }}
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full transition-colors ${
              searchOpen
                ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
                : 'hover:bg-[var(--bg-subtle)]'
            }`}
            title="Jump to node / op (/)"
          >
            <Search className="w-3 h-3" />
            <span className="font-mono-code text-[10px]">/</span>
          </button>

          <span className="h-3.5 w-px bg-[var(--border-hairline)]" />

          <button
            type="button"
            data-testid="edge-labels-toggle"
            onClick={() => setShowAllEdgeLabels((v) => !v)}
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full transition-colors ${
              showAllEdgeLabels
                ? 'bg-[var(--accent)] text-[var(--accent-fg)]'
                : 'hover:bg-[var(--bg-subtle)]'
            }`}
            title="Toggle shape labels on all activation arrows"
          >
            <Tag className="w-3 h-3" />
            <span>Shapes</span>
          </button>

          <span className="h-3.5 w-px bg-[var(--border-hairline)]" />

          <button
            type="button"
            onClick={onExpandAll}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full hover:bg-[var(--bg-subtle)] transition-colors"
            title="Expand one level deeper"
          >
            <Maximize2 className="w-3 h-3" />
            <span>Expand</span>
          </button>
          <button
            type="button"
            onClick={onCollapseAll}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full hover:bg-[var(--bg-subtle)] transition-colors"
            title="Collapse all blocks"
          >
            <Minimize2 className="w-3 h-3" />
            <span>Reset</span>
          </button>

          <span className="h-3.5 w-px bg-[var(--border-hairline)]" />

          <div
            className="inline-flex items-center font-mono-code"
            role="group"
            aria-label="Zoom controls"
          >
            <button
              type="button"
              onClick={stepZoomOut}
              className="p-1 rounded-full hover:bg-[var(--bg-subtle)]"
              title="Zoom out (−)"
              aria-label="Zoom out"
            >
              <Minus className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="px-1.5 py-0.5 rounded hover:bg-[var(--bg-subtle)] min-w-[40px] text-center"
              title="Fit to panel (0)"
            >
              {Math.round(effectiveScale * 100)}%
            </button>
            <button
              type="button"
              onClick={stepZoomIn}
              className="p-1 rounded-full hover:bg-[var(--bg-subtle)]"
              title="Zoom in (+)"
              aria-label="Zoom in"
            >
              <Plus className="w-3 h-3" />
            </button>
          </div>
        </div>

        {/* Scrollable + Drag-to-Pan SVG Canvas */}
        <div
          ref={scrollRef}
          tabIndex={0}
          onMouseDown={(e) => {
            const target = e.target as Element;
            const isBg = target === e.currentTarget || target.tagName === 'svg';
            if ((e.button === 0 && isBg) || e.button === 1) {
              if (e.button === 1) e.preventDefault();
              const el = scrollRef.current;
              if (!el) return;
              panRef.current = {
                active: true,
                moved: false,
                startX: e.clientX,
                startY: e.clientY,
                scrollLeft: el.scrollLeft,
                scrollTop: el.scrollTop,
              };
            }
          }}
          onClick={(e) => {
            if (panRef.current.moved) {
              panRef.current.moved = false;
              return;
            }
            if (e.target === e.currentTarget || (e.target as Element).tagName === 'svg') {
              onSelectNode(null);
              onSelectEdge(null);
            }
          }}
          className={`flex-1 overflow-auto focus:outline-none pt-12 pb-24 px-6 flex justify-center items-start xray-canvas-bg ${
            isPanning ? 'cursor-grabbing select-none' : 'cursor-grab'
          }`}
        >
          {layout ? (
            <svg
              data-testid="xray-svg"
              className="xray-svg shrink-0"
              viewBox={`0 0 ${layout.width} ${layout.height}`}
              width={layout.width * effectiveScale}
              height={layout.height * effectiveScale}
              role="img"
              aria-label={`${ir.model.display_name} architecture diagram`}
            >
              <defs>
                <marker
                  id="xray-arrow"
                  viewBox="0 0 8 8"
                  refX="7"
                  refY="4"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="var(--edge-data)" />
                </marker>
                <marker
                  id="xray-arrow-skip"
                  viewBox="0 0 8 8"
                  refX="7"
                  refY="4"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="var(--edge-skip)" />
                </marker>
                <marker
                  id="xray-arrow-lit"
                  viewBox="0 0 8 8"
                  refX="7"
                  refY="4"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="var(--lit-stroke)" />
                </marker>
                <marker
                  id="xray-arrow-sel"
                  viewBox="0 0 8 8"
                  refX="7"
                  refY="4"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="#2563eb" />
                </marker>
              </defs>

              {/* Layer 1: Expanded Container Backgrounds */}
              {layout.nodes
                .filter((item) => item.isExpandedContainer)
                .map((item) => {
                  const st = getNodeStyle(item);
                  const isSel = item.id === selectedNodeId;
                  return (
                    <g
                      key={item.id}
                      data-node-id={item.id}
                      className="xray-node"
                      transform={`translate(${item.x}, ${item.y})`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectNode(item.id);
                      }}
                      onDoubleClick={(e) => {
                        e.stopPropagation();
                        triggerToggleExpand(item.id);
                      }}
                    >
                      <rect
                        className="node-shape"
                        width={item.width}
                        height={item.height}
                        rx={8}
                        fill={st.fill}
                        stroke={st.stroke}
                        strokeWidth={st.strokeWidth}
                      />
                      <path
                        d={`M 0,8 Q 0,0 8,0 L ${item.width - 8},0 Q ${item.width},0 ${item.width},8 L ${item.width},26 L 0,26 Z`}
                        fill={isSel ? st.fill : 'var(--fam-container-header)'}
                        stroke={st.stroke}
                        strokeWidth={0.8}
                      />
                      <text x={10} y={17} fontSize={11.5} className="node-title">
                        {item.node.label}
                        {item.node.repeat_count > 1 ? ` × ${item.node.repeat_count}` : ''}
                      </text>
                      {item.node.badges.length > 0 && (
                        <text
                          x={item.width - 26}
                          y={17}
                          fontSize={9.5}
                          textAnchor="end"
                          className="node-sub"
                        >
                          {item.node.badges.slice(0, 2).join(' · ')}
                        </text>
                      )}
                      {/* 1-click Collapse Button on Container Header */}
                      <g
                        transform={`translate(${item.width - 19}, 5)`}
                        onClick={(e) => {
                          e.stopPropagation();
                          triggerToggleExpand(item.id);
                        }}
                        className="cursor-pointer"
                      >
                        <title>Collapse block (Shift+Enter)</title>
                        <rect
                          width={15}
                          height={15}
                          rx={3.5}
                          fill="var(--bg-surface)"
                          stroke={st.stroke}
                          strokeWidth={0.9}
                        />
                        <line
                          x1={4}
                          y1={7.5}
                          x2={11}
                          y2={7.5}
                          stroke={st.stroke}
                          strokeWidth={1.4}
                        />
                      </g>
                    </g>
                  );
                })}

              {/* Layer 2: Clickable & Labeled Edges */}
              <g className="xray-edges">
                {layout.edges.map((e) => {
                  const d = roundedOrthogonalPath(e.points, 6);
                  const isSelectedEdge = selectedEdge?.id === e.id;
                  const isHoveredEdge = hoveredEdgeId === e.id;
                  const isLit =
                    selectedNodeId !== null &&
                    (e.edge.source === selectedNodeId || e.edge.target === selectedNodeId);
                  const isSkip = e.edge.kind === 'skip';
                  const isParam = e.edge.kind === 'param';
                  const isState = e.edge.kind === 'state';
                  const marker = e.isTied
                    ? undefined
                    : isSelectedEdge
                    ? 'url(#xray-arrow-sel)'
                    : isLit || isHoveredEdge
                    ? 'url(#xray-arrow-lit)'
                    : isSkip
                    ? 'url(#xray-arrow-skip)'
                    : 'url(#xray-arrow)';

                  const inlineLabel = formatEdgeInlineLabel(e);
                  const anchor = inlineLabel ? edgeLabelAnchor(e.points) : null;

                  return (
                    <g
                      key={e.id}
                      data-edge-id={e.id}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredEdgeId(e.id)}
                      onMouseLeave={() =>
                        setHoveredEdgeId((prev) => (prev === e.id ? null : prev))
                      }
                      onClick={(ev) => {
                        ev.stopPropagation();
                        onSelectEdge(e.edge);
                      }}
                    >
                      <path d={d} fill="none" stroke="transparent" strokeWidth={12} />
                      <path
                        d={d}
                        className={`edge-path ${e.isTied ? 'tied' : isSkip ? 'skip' : ''} ${
                          isLit || isHoveredEdge ? 'lit' : ''
                        }`}
                        style={
                          isSelectedEdge
                            ? { stroke: '#2563eb', strokeWidth: 2.5 }
                            : isParam
                            ? { strokeDasharray: '3 2', stroke: '#94a3b8' }
                            : isState
                            ? { strokeDasharray: '5 3', stroke: '#0e7490' }
                            : undefined
                        }
                        markerEnd={marker}
                      />
                      {isSkip && e.points.length > 0 && (
                        <circle
                          cx={e.points[0].x}
                          cy={e.points[0].y}
                          r={2.5}
                          fill="var(--edge-skip)"
                        />
                      )}
                      {e.isTied && e.points.length >= 3 && (
                        <text
                          x={e.points[1].x - 6}
                          y={(e.points[1].y + e.points[2].y) / 2 + 3}
                          fontSize={10}
                          textAnchor="end"
                          className="node-sub"
                        >
                          tied
                        </text>
                      )}
                      {inlineLabel && anchor && (
                        <g transform={`translate(${anchor.x}, ${anchor.y})`} pointerEvents="none">
                          <rect
                            x={-(inlineLabel.length * 3.1 + 5)}
                            y={-7.5}
                            width={inlineLabel.length * 6.2 + 10}
                            height={14}
                            rx={3}
                            fill={isSelectedEdge ? '#eff6ff' : 'var(--bg-surface)'}
                            stroke={isSelectedEdge ? '#2563eb' : 'var(--border-hairline)'}
                            strokeWidth={0.8}
                          />
                          <text
                            x={0}
                            y={2.5}
                            fontSize={9}
                            textAnchor="middle"
                            fontFamily="IBM Plex Mono, ui-monospace, monospace"
                            fill={isSelectedEdge ? '#1d4ed8' : 'var(--ink-secondary)'}
                          >
                            {inlineLabel}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}
              </g>

              {/* Layer 2.5: Expanded Container Input/Output Ports */}
              <g className="xray-ports">
                {layout.ports.map((lp) => {
                  const isIn = lp.port.direction === 'in';
                  const labelY = isIn ? lp.y + 12 : lp.y - 6;
                  return (
                    <g key={lp.id} pointerEvents="none">
                      <circle
                        cx={lp.x}
                        cy={lp.y}
                        r={3.5}
                        fill={isIn ? 'var(--bg-surface)' : '#0f766e'}
                        stroke={isIn ? '#2563eb' : '#0f766e'}
                        strokeWidth={1.3}
                      />
                      <text
                        x={lp.x}
                        y={labelY}
                        fontSize={8.5}
                        textAnchor="middle"
                        fontFamily="IBM Plex Mono, ui-monospace, monospace"
                        fill="var(--ink-muted)"
                      >
                        {lp.port.name}
                      </text>
                    </g>
                  );
                })}
              </g>

              {/* Layer 3: Leaf & Collapsed Nodes */}
              {layout.nodes
                .filter((item) => !item.isExpandedContainer)
                .map((item) => {
                  const { node, width: w, height: h } = item;
                  const st = getNodeStyle(item);
                  const metricTag = getOverlayMetricTag(item);
                  const cx = w / 2;
                  const cy = h / 2;

                  return (
                    <g
                      key={item.id}
                      data-node-id={item.id}
                      data-expandable={node.is_expandable ? 'true' : 'false'}
                      className="xray-node"
                      transform={`translate(${item.x}, ${item.y})`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectNode(item.id);
                      }}
                      onDoubleClick={(e) => {
                        e.stopPropagation();
                        if (node.is_expandable) triggerToggleExpand(item.id);
                      }}
                    >
                      <title>
                        {`${node.label}${node.module_class ? ` (${node.module_class})` : ''}${
                          node.is_expandable ? ' — click + or press Enter to expand' : ''
                        }`}
                      </title>

                      {node.visual_shape === 'io' ? (
                        <>
                          <rect
                            className="node-shape"
                            width={w}
                            height={h}
                            rx={15}
                            fill="var(--bg-chrome)"
                            stroke={item.id === selectedNodeId ? st.stroke : 'var(--border-strong)'}
                            strokeWidth={item.id === selectedNodeId ? 2 : 1.1}
                          />
                          <text
                            x={cx}
                            y={cy + 4}
                            fontSize={12.5}
                            textAnchor="middle"
                            className="node-io"
                          >
                            {node.label}
                          </text>
                        </>
                      ) : node.visual_shape === 'param' || node.kind === 'param' ? (
                        <>
                          <rect
                            className="node-shape"
                            width={w}
                            height={h}
                            rx={5}
                            fill={st.fill}
                            stroke={st.stroke}
                            strokeWidth={1.1}
                            strokeDasharray="3 2"
                          />
                          <text
                            x={cx}
                            y={node.subtitle ? 14 : cy + 3.5}
                            fontSize={10.5}
                            textAnchor="middle"
                            fontFamily="IBM Plex Mono, ui-monospace, monospace"
                            fontWeight={600}
                            fill="var(--ink-primary)"
                          >
                            {node.label}
                          </text>
                          {node.subtitle && (
                            <text x={cx} y={27} fontSize={9} textAnchor="middle" className="node-sub">
                              {node.subtitle}
                            </text>
                          )}
                        </>
                      ) : node.visual_shape === 'circle_op' ? (
                        <>
                          <circle
                            className="node-shape"
                            cx={cx}
                            cy={cy}
                            r={Math.min(w, h) / 2 - 1}
                            fill={st.fill}
                            stroke={st.stroke}
                            strokeWidth={st.strokeWidth}
                          />
                          <text
                            x={cx}
                            y={cy + 5}
                            fontSize={15}
                            textAnchor="middle"
                            className="node-title"
                          >
                            {node.label}
                          </text>
                        </>
                      ) : (
                        <>
                          <rect
                            className="node-shape"
                            width={w}
                            height={h}
                            rx={7}
                            fill={st.fill}
                            stroke={st.stroke}
                            strokeWidth={st.strokeWidth}
                          />
                          {node.kind === 'repeat' && (
                            <rect
                              x={4}
                              y={h}
                              width={w - 8}
                              height={3}
                              rx={1.5}
                              fill={st.stroke}
                              opacity={0.4}
                            />
                          )}
                          <text
                            x={cx}
                            y={node.subtitle || node.badges.length ? 19 : cy + 4.5}
                            fontSize={12.5}
                            textAnchor="middle"
                            className="node-title"
                          >
                            {node.label}
                          </text>
                          {node.subtitle && (
                            <text
                              x={cx}
                              y={34}
                              fontSize={10}
                              textAnchor="middle"
                              className="node-sub"
                            >
                              {node.subtitle}
                            </text>
                          )}
                          {node.badges.length > 0 && (
                            <text
                              x={cx}
                              y={node.subtitle ? 49 : 34}
                              fontSize={9.5}
                              textAnchor="middle"
                              className="node-sub"
                              fill={st.stroke}
                            >
                              {node.badges.slice(0, 3).join(' · ')}
                            </text>
                          )}
                          {/* 1-click Expand Button on Collapsed Expandable Nodes */}
                          {node.is_expandable && (
                            <g
                              transform={`translate(${w - 19}, 5)`}
                              onClick={(e) => {
                                e.stopPropagation();
                                triggerToggleExpand(item.id);
                              }}
                              className="cursor-pointer"
                            >
                              <title>Expand block (Enter)</title>
                              <rect
                                width={15}
                                height={15}
                                rx={3.5}
                                fill="var(--bg-surface)"
                                fillOpacity={0.92}
                                stroke={st.stroke}
                                strokeWidth={0.9}
                              />
                              <line
                                x1={4}
                                y1={7.5}
                                x2={11}
                                y2={7.5}
                                stroke={st.stroke}
                                strokeWidth={1.3}
                              />
                              <line
                                x1={7.5}
                                y1={4}
                                x2={7.5}
                                y2={11}
                                stroke={st.stroke}
                                strokeWidth={1.3}
                              />
                            </g>
                          )}
                        </>
                      )}

                      {/* Overlay Metric Pill */}
                      {metricTag && (
                        <g transform={`translate(${w - 6}, -7)`} pointerEvents="none">
                          <rect
                            x={-metricTag.length * 6.2 - 8}
                            y={-2}
                            width={metricTag.length * 6.2 + 10}
                            height={15}
                            rx={7.5}
                            fill="#111827"
                          />
                          <text
                            x={-metricTag.length * 3.1 - 3}
                            y={9}
                            fontSize={9.2}
                            textAnchor="middle"
                            fill="#ffffff"
                            fontFamily="IBM Plex Mono, ui-monospace, monospace"
                          >
                            {metricTag}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}
            </svg>
          ) : (
            <div className="self-center text-xs text-[var(--ink-muted)] font-mono-code">
              Computing schematic layout…
            </div>
          )}
        </div>
      </div>

      {/* Dedicated Bottom Keyboard Shortcuts Bar (Always visible for novice users, zero canvas collision) */}
      <footer
        data-testid="keyboard-shortcuts-bar"
        className="h-7 px-3 border-t border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-3 text-[10.5px] text-[var(--ink-muted)] shrink-0 select-none"
      >
        <div className="flex items-center gap-3 overflow-x-auto whitespace-nowrap min-w-0">
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>WASD</Kbd>
            <span>/</span>
            <Kbd>↑↓←→</Kbd>
            <span>nav</span>
          </span>
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>↵</Kbd>
            <span>open</span>
          </span>
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>⌫</Kbd>
            <span>close</span>
          </span>
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>/</Kbd>
            <span>find</span>
          </span>
          <span className="hidden sm:inline-flex items-center gap-1 shrink-0">
            <Kbd>I</Kbd>
            <span>details</span>
          </span>
          <span className="hidden sm:inline-flex items-center gap-1 shrink-0">
            <Kbd>C</Kbd>
            <span>code</span>
          </span>
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>[</Kbd>
            <span>switch</span>
          </span>
          <span className="inline-flex items-center gap-1 shrink-0">
            <Kbd>]</Kbd>
            <span>panel</span>
          </span>
          <span className="hidden xl:inline-flex items-center gap-1 shrink-0">
            <Kbd>F</Kbd>
            <span>center</span>
          </span>
        </div>

        <button
          type="button"
          onClick={() => setShowShortcutsPopover((v) => !v)}
          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--ink-secondary)] shrink-0 transition-colors"
          title="View all keyboard shortcuts (?)"
        >
          <HelpCircle className="w-3 h-3" />
          <span className="hidden sm:inline">Shortcuts</span>
          <Kbd>?</Kbd>
        </button>
      </footer>
    </div>
  );
};
