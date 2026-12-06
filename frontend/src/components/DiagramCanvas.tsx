import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, Minimize2, Minus, Plus, RotateCcw } from 'lucide-react';
import type {
  GraphNode,
  LayoutDirection,
  ModelIR,
  OverlayMode,
  WhatIfState,
} from '../types/ir';
import { computeElkLayout, type LaidOutNode, type LayoutResult } from '../lib/elkLayout';
import {
  evalNodeCost,
  formatBytes,
  formatCount,
  formatFlops,
  getDominantDtype,
  heatColor,
} from '../lib/metricsEval';

interface DiagramCanvasProps {
  ir: ModelIR;
  expandedIds: Set<string>;
  selectedNodeId: string | null;
  focusOrigin: 'diagram' | 'code' | null;
  rawOps: boolean;
  direction: LayoutDirection;
  overlay: OverlayMode;
  whatIf: WhatIfState;
  onSelectNode: (nodeId: string | null) => void;
  onToggleExpand: (nodeId: string) => void;
  onExpandAll: () => void;
  onCollapseAll: () => void;
}

function roundedOrthogonalPath(pts: { x: number; y: number }[], radius = 7): string {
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

function familyColors(family: GraphNode['family']): { fill: string; stroke: string } {
  return {
    fill: `var(--fam-${family}-fill)`,
    stroke: `var(--fam-${family}-stroke)`,
  };
}

function renderActivationCurve(glyph: string | null | undefined, cx: number, cy: number, w = 36, h = 20) {
  const x0 = cx - w / 2;
  const y0 = cy + h / 2;
  const x1 = cx + w / 2;
  const y1 = cy - h / 2;
  const midX = cx;
  const midY = cy + 2;

  let curve = '';
  if (glyph === 'sigmoid') {
    curve = `M ${x0 + 3},${y0 - 2} C ${cx - 4},${y0 - 2} ${cx + 4},${y1 + 2} ${x1 - 3},${y1 + 2}`;
  } else if (glyph === 'relu' || glyph === 'relu2') {
    curve = `M ${x0 + 3},${midY} L ${midX},${midY} Q ${midX + w * 0.25},${midY} ${x1 - 3},${y1 + 2}`;
  } else if (glyph === 'tanh') {
    curve = `M ${x0 + 3},${y0 - 2} C ${cx - 3},${y0 - 2} ${cx + 3},${y1 + 2} ${x1 - 3},${y1 + 2}`;
  } else {
    // SiLU / GELU dip then linear rise
    curve = `M ${x0 + 3},${midY} Q ${midX - 4},${midY + 3} ${midX},${midY} L ${x1 - 3},${y1 + 2}`;
  }

  return (
    <g pointerEvents="none">
      <line x1={x0 + 2} y1={midY} x2={x1 - 2} y2={midY} stroke="#cbd5e1" strokeWidth="0.9" />
      <line x1={midX} y1={y1 + 1} x2={midX} y2={y0 - 1} stroke="#cbd5e1" strokeWidth="0.9" />
      <path d={curve} fill="none" stroke="var(--ink-primary)" strokeWidth="1.7" strokeLinecap="round" />
    </g>
  );
}

function renderSoftmaxBars(cx: number, cy: number) {
  const heights = [6, 15, 10, 4, 8];
  const barW = 4.2;
  const gap = 2.2;
  const totalW = heights.length * barW + (heights.length - 1) * gap;
  const startX = cx - totalW / 2;
  const baseY = cy + 8;
  return (
    <g pointerEvents="none">
      {heights.map((bh, idx) => (
        <rect
          key={idx}
          x={startX + idx * (barW + gap)}
          y={baseY - bh}
          width={barW}
          height={bh}
          rx={1}
          fill="#0f766e"
          opacity={0.78}
        />
      ))}
      <path
        d={`M ${startX - 2},${baseY - 2} L ${startX - 2},${baseY + 2} L ${startX + totalW + 2},${baseY + 2} L ${startX + totalW + 2},${baseY - 2}`}
        fill="none"
        stroke="#111827"
        strokeWidth="1.2"
      />
    </g>
  );
}

const ZOOM_STEPS = [0.35, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2];

export const DiagramCanvas: React.FC<DiagramCanvasProps> = ({
  ir,
  expandedIds,
  selectedNodeId,
  focusOrigin,
  rawOps,
  direction,
  overlay,
  whatIf,
  onSelectNode,
  onToggleExpand,
  onExpandAll,
  onCollapseAll,
}) => {
  const [layout, setLayout] = useState<LayoutResult | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [fitScale, setFitScale] = useState<number>(1);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const anchorRef = useRef<{ id: string; top: number; scrollLeft: number } | null>(null);

  // Run ELK layout whenever graph visibility or expansion changes
  useEffect(() => {
    let cancelled = false;
    computeElkLayout(ir, expandedIds, rawOps, direction).then((res) => {
      if (!cancelled) setLayout(res);
    });
    return () => {
      cancelled = true;
    };
  }, [ir, expandedIds, rawOps, direction]);

  // Auto-fit diagram comfortably when model changes
  useEffect(() => {
    setZoom(1);
  }, [ir.model.id]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el || !layout) return;
    const pad = 40;
    const availW = Math.max(240, el.clientWidth - pad);
    const availH = Math.max(240, el.clientHeight - pad);
    const s = Math.min(1.15, availW / layout.width, availH / layout.height);
    setFitScale(Math.max(0.45, s));
  }, [layout?.width, layout?.height]);

  // Scroll anchoring after expand/collapse (ByHand pattern!)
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

  // Smoothly scroll to node when triggered from CodePane click
  useEffect(() => {
    if (!selectedNodeId || focusOrigin !== 'code' || !layout) return;
    const el = scrollRef.current;
    if (!el) return;
    const nodeEl = el.querySelector(`[data-node-id="${CSS.escape(selectedNodeId)}"]`);
    if (!nodeEl) return;
    const nr = nodeEl.getBoundingClientRect();
    const er = el.getBoundingClientRect();
    const dx = nr.left + nr.width / 2 - (er.left + er.width / 2);
    const dy = nr.top + nr.height / 2 - (er.top + er.height / 2);
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
      el.scrollBy({ left: dx, top: dy, behavior: 'smooth' });
    }
  }, [selectedNodeId, focusOrigin, layout]);

  // Ctrl+wheel zoom
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      setZoom((z) => Math.max(0.35, Math.min(2.5, z * Math.exp(-e.deltaY * 0.008))));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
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

  // Keyboard shortcuts (Enter to open/close, Escape to clear, +/-/0 zoom)
  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && selectedNodeId) {
      const n = layout?.nodes.find((x) => x.id === selectedNodeId);
      if (n?.node.is_expandable) {
        e.preventDefault();
        triggerToggleExpand(selectedNodeId);
      }
    } else if (e.key === 'Escape') {
      onSelectNode(null);
    } else if ((e.key === '+' || e.key === '=') && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setZoom((z) => ZOOM_STEPS.find((s) => s > z + 0.02) ?? 2);
    } else if (e.key === '-' && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setZoom((z) => [...ZOOM_STEPS].reverse().find((s) => s < z - 0.02) ?? 0.35);
    } else if (e.key === '0' && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setZoom(1);
    }
  };

  // Precompute max values for heatmap overlays
  const overlayStats = useMemo(() => {
    if (!layout || overlay === 'family') return null;
    let maxParams = 1;
    let maxFlops = 1;
    let maxKv = 1;
    const costs = new Map<string, ReturnType<typeof evalNodeCost>>();
    for (const item of layout.nodes) {
      if (item.isExpandedContainer || item.node.kind === 'io') continue;
      const c = evalNodeCost(item.node, whatIf);
      costs.set(item.id, c);
      if (c.totalParams > maxParams) maxParams = c.totalParams;
      if (c.flops > maxFlops) maxFlops = c.flops;
      if (c.kvBytes > maxKv) maxKv = c.kvBytes;
    }
    return { costs, maxParams, maxFlops, maxKv };
  }, [layout, overlay, whatIf]);

  const effectiveScale = fitScale * zoom;
  const selectedItem = layout?.nodes.find((n) => n.id === selectedNodeId) ?? null;

  const getNodeStyle = (item: LaidOutNode) => {
    const isSelected = item.id === selectedNodeId;
    if (isSelected) {
      return focusOrigin === 'code'
        ? { fill: 'var(--hot-fill)', stroke: 'var(--hot-stroke)', strokeWidth: 2.2 }
        : { fill: 'var(--lit-fill)', stroke: 'var(--lit-stroke)', strokeWidth: 2.2 };
    }
    if (item.isExpandedContainer) {
      return {
        fill: 'var(--fam-container-bg)',
        stroke: familyColors(item.node.family).stroke,
        strokeWidth: 1.4,
      };
    }
    if (overlay !== 'family' && overlayStats && item.node.kind !== 'io') {
      const c = overlayStats.costs.get(item.id);
      if (overlay === 'params' && c) {
        return { ...heatColor(c.totalParams / overlayStats.maxParams, false), strokeWidth: 1.6 };
      }
      if (overlay === 'flops' && c) {
        return { ...heatColor(c.flops / overlayStats.maxFlops, false), strokeWidth: 1.6 };
      }
      if (overlay === 'kv' && c) {
        return { ...heatColor(c.kvBytes / overlayStats.maxKv, false), strokeWidth: 1.6 };
      }
      if (overlay === 'dtype') {
        const dt = getDominantDtype(item.node);
        if (dt?.includes('8') || dt?.includes('4')) {
          return { fill: '#fef3c7', stroke: '#d97706', strokeWidth: 1.6 };
        }
        if (dt?.includes('16')) {
          return { fill: '#ecfeff', stroke: '#0e7490', strokeWidth: 1.6 };
        }
        if (dt?.includes('32')) {
          return { fill: '#eff6ff', stroke: '#2563eb', strokeWidth: 1.6 };
        }
      }
    }
    return { ...familyColors(item.node.family), strokeWidth: 1.5 };
  };

  const getOverlayMetricTag = (item: LaidOutNode): string | null => {
    if (overlay === 'family' || item.isExpandedContainer || item.node.kind === 'io') return null;
    if (overlay === 'dtype') return getDominantDtype(item.node);
    const c = overlayStats?.costs.get(item.id);
    if (!c) return null;
    if (overlay === 'params' && c.totalParams > 0) return formatCount(c.totalParams);
    if (overlay === 'flops' && c.flops > 0) return formatFlops(c.flops);
    if (overlay === 'kv' && c.kvBytes > 0) return formatBytes(c.kvBytes);
    return null;
  };

  return (
    <div className="relative h-full w-full flex flex-col bg-[var(--bg-canvas)] overflow-hidden">
      {/* Floating Toolbar: Expand/Collapse All + Zoom Pill */}
      <div className="absolute top-3 right-3 z-20 flex items-center gap-1.5">
        <div className="inline-flex items-center bg-white/95 backdrop-blur border border-[var(--border-hairline)] rounded-full shadow-xs px-1 py-0.5 text-[11px] text-[var(--ink-secondary)]">
          <button
            type="button"
            onClick={onExpandAll}
            className="px-2 py-0.5 rounded-full hover:bg-[var(--bg-subtle)] inline-flex items-center gap-1"
            title="Expand one level deeper"
          >
            <Maximize2 className="w-3 h-3" />
            <span>Expand</span>
          </button>
          <button
            type="button"
            onClick={onCollapseAll}
            className="px-2 py-0.5 rounded-full hover:bg-[var(--bg-subtle)] inline-flex items-center gap-1"
            title="Collapse all blocks"
          >
            <Minimize2 className="w-3 h-3" />
            <span>Reset</span>
          </button>
        </div>

        <div
          className="inline-flex items-center bg-white/95 backdrop-blur border border-[var(--border-hairline)] rounded-full shadow-xs px-1 py-0.5 font-mono-code text-[11px] text-[var(--ink-secondary)]"
          role="group"
          aria-label="Zoom controls"
        >
          <button
            type="button"
            onClick={() =>
              setZoom((z) => [...ZOOM_STEPS].reverse().find((s) => s < z - 0.02) ?? 0.35)
            }
            className="p-1 rounded-full hover:bg-[var(--bg-subtle)]"
            title="Zoom out (−)"
          >
            <Minus className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="px-1.5 py-0.5 rounded hover:bg-[var(--bg-subtle)] min-w-[42px] text-center"
            title="Fit to panel (0)"
          >
            {Math.round(effectiveScale * 100)}%
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => ZOOM_STEPS.find((s) => s > z + 0.02) ?? 2)}
            className="p-1 rounded-full hover:bg-[var(--bg-subtle)]"
            title="Zoom in (+)"
          >
            <Plus className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Subtle Trace Warning Banner if fallback occurred */}
      {ir.model.trace_warnings.length > 0 && (
        <div className="absolute top-3 left-3 z-20 max-w-md px-2.5 py-1.5 rounded-md bg-[#fffbeb] border border-[#fcd34d] text-[11px] text-[#92400e]">
          {ir.model.trace_warnings[0]}
        </div>
      )}

      {/* Scrollable SVG Canvas */}
      <div
        ref={scrollRef}
        tabIndex={0}
        onKeyDown={handleKeyDown}
        onClick={(e) => {
          if (e.target === e.currentTarget || (e.target as Element).tagName === 'svg') {
            onSelectNode(null);
          }
        }}
        className="flex-1 overflow-auto focus:outline-none p-5 flex justify-center items-start"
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
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="var(--edge-data)" />
              </marker>
              <marker
                id="xray-arrow-skip"
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6.5"
                markerHeight="6.5"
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
                      rx={10}
                      fill={st.fill}
                      stroke={st.stroke}
                      strokeWidth={st.strokeWidth}
                    />
                    <path
                      d={`M 0,10 Q 0,0 10,0 L ${item.width - 10},0 Q ${item.width},0 ${item.width},10 L ${item.width},28 L 0,28 Z`}
                      fill={isSel ? st.fill : 'var(--fam-container-header)'}
                      stroke={st.stroke}
                      strokeWidth={0.8}
                    />
                    <text x={12} y={18} fontSize={12} className="node-title">
                      {item.node.label}
                      {item.node.repeat_count > 1 ? ` × ${item.node.repeat_count}` : ''}
                    </text>
                    {item.node.badges.length > 0 && (
                      <text
                        x={item.width - 10}
                        y={18}
                        fontSize={10}
                        textAnchor="end"
                        className="node-sub"
                      >
                        {item.node.badges.slice(0, 2).join(' · ')}
                      </text>
                    )}
                  </g>
                );
              })}

            {/* Layer 2: Edges */}
            <g className="xray-edges">
              {layout.edges.map((e) => {
                const d = roundedOrthogonalPath(e.points, 7);
                const isLit =
                  selectedNodeId !== null &&
                  (e.edge.source === selectedNodeId || e.edge.target === selectedNodeId);
                const isSkip = e.edge.kind === 'skip';
                const marker = e.isTied
                  ? undefined
                  : isLit
                  ? 'url(#xray-arrow-lit)'
                  : isSkip
                  ? 'url(#xray-arrow-skip)'
                  : 'url(#xray-arrow)';
                return (
                  <g key={e.id}>
                    <path
                      d={d}
                      className={`edge-path ${e.isTied ? 'tied' : isSkip ? 'skip' : ''} ${
                        isLit ? 'lit' : ''
                      }`}
                      markerEnd={marker}
                    />
                    {isSkip && e.points.length > 0 && (
                      <circle
                        cx={e.points[0].x}
                        cy={e.points[0].y}
                        r={2.8}
                        fill="var(--edge-skip)"
                      />
                    )}
                    {e.isTied && e.points.length >= 3 && (
                      <text
                        x={e.points[1].x - 6}
                        y={(e.points[1].y + e.points[2].y) / 2 + 3}
                        fontSize={10.5}
                        textAnchor="end"
                        className="node-sub"
                      >
                        tied
                      </text>
                    )}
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
                        node.is_expandable ? ' — double-click or press Enter to expand' : ''
                      }`}
                    </title>

                    {/* Shape Geometry */}
                    {node.visual_shape === 'io' ? (
                      <>
                        <rect width={w} height={h} fill="transparent" />
                        <text x={cx} y={cy + 4} fontSize={14} textAnchor="middle" className="node-io">
                          {node.label}
                        </text>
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
                        {node.glyph === 'rope' ? (
                          <path
                            d={`M ${cx - 9},${cy} Q ${cx - 4.5},${cy - 8} ${cx},${cy} T ${cx + 9},${cy}`}
                            fill="none"
                            stroke={st.stroke}
                            strokeWidth="1.8"
                            strokeLinecap="round"
                          />
                        ) : (
                          <text
                            x={cx}
                            y={cy + 5}
                            fontSize={16}
                            textAnchor="middle"
                            className="node-title"
                          >
                            {node.label}
                          </text>
                        )}
                      </>
                    ) : node.visual_shape === 'plot' ? (
                      <>
                        <rect
                          className="node-shape"
                          width={w}
                          height={h}
                          rx={6}
                          fill={st.fill}
                          stroke={st.stroke}
                          strokeWidth={1.1}
                          strokeDasharray="2 2"
                          opacity={0.7}
                        />
                        {renderActivationCurve(node.glyph, cx, cy - 3, 36, 18)}
                        <text x={cx} y={h - 4} fontSize={9.5} textAnchor="middle" className="node-sub">
                          {node.label}
                        </text>
                      </>
                    ) : node.visual_shape === 'bars' ? (
                      <>
                        <rect width={w} height={h} fill="transparent" />
                        {renderSoftmaxBars(cx, cy - 4)}
                        <text x={cx} y={h - 2} fontSize={10} textAnchor="middle" className="node-sub">
                          {node.label}
                        </text>
                      </>
                    ) : node.visual_shape === 'trapezoid_up' ? (
                      <>
                        <polygon
                          className="node-shape"
                          points={`${w * 0.2},1 ${w * 0.8},1 ${w - 1},${h - 1} 1,${h - 1}`}
                          fill={st.fill}
                          stroke={st.stroke}
                          strokeWidth={st.strokeWidth}
                          strokeLinejoin="round"
                        />
                        <text x={cx} y={h * 0.48} fontSize={13} textAnchor="middle" className="node-title">
                          {node.label}
                        </text>
                        {node.subtitle && (
                          <text x={cx} y={h * 0.78} fontSize={10.5} textAnchor="middle" className="node-sub">
                            {node.subtitle}
                          </text>
                        )}
                      </>
                    ) : node.visual_shape === 'trapezoid_down' ? (
                      <>
                        <polygon
                          className="node-shape"
                          points={`1,1 ${w - 1},1 ${w * 0.8},${h - 1} ${w * 0.2},${h - 1}`}
                          fill={st.fill}
                          stroke={st.stroke}
                          strokeWidth={st.strokeWidth}
                          strokeLinejoin="round"
                        />
                        <text x={cx} y={h * 0.44} fontSize={12.5} textAnchor="middle" className="node-title">
                          {node.label}
                        </text>
                        {node.subtitle && (
                          <text x={cx} y={h * 0.74} fontSize={10} textAnchor="middle" className="node-sub">
                            {node.subtitle}
                          </text>
                        )}
                      </>
                    ) : node.visual_shape === 'hexagon' ? (
                      <>
                        <polygon
                          className="node-shape"
                          points={`${cx},1 ${w - 2},${h * 0.5} ${cx},${h - 1} 2,${h * 0.5}`}
                          fill={st.fill}
                          stroke={st.stroke}
                          strokeWidth={st.strokeWidth}
                          strokeLinejoin="round"
                        />
                        <line
                          x1={14}
                          y1={cy}
                          x2={w - 14}
                          y2={cy}
                          stroke={st.stroke}
                          strokeWidth={0.8}
                          strokeDasharray="3 2"
                          opacity={0.5}
                        />
                        <text x={cx} y={cy - 10} fontSize={11.5} textAnchor="middle" className="node-title">
                          {node.label}
                        </text>
                        {renderActivationCurve(node.glyph, cx, cy + 4, 28, 14)}
                        {node.subtitle && (
                          <text x={cx} y={h - 8} fontSize={9.5} textAnchor="middle" className="node-sub">
                            {node.subtitle}
                          </text>
                        )}
                      </>
                    ) : (
                      <>
                        <rect
                          className="node-shape"
                          width={w}
                          height={h}
                          rx={9}
                          fill={st.fill}
                          stroke={st.stroke}
                          strokeWidth={st.strokeWidth}
                        />
                        {/* Subtle stacked-card effect for repeat × N blocks */}
                        {node.kind === 'repeat' && (
                          <rect
                            x={3}
                            y={h}
                            width={w - 6}
                            height={3}
                            rx={1.5}
                            fill={st.stroke}
                            opacity={0.35}
                          />
                        )}
                        <text
                          x={cx}
                          y={node.subtitle || node.badges.length ? 20 : cy + 4.5}
                          fontSize={13}
                          textAnchor="middle"
                          className="node-title"
                        >
                          {node.label}
                        </text>
                        {node.subtitle && (
                          <text
                            x={cx}
                            y={36}
                            fontSize={10.5}
                            textAnchor="middle"
                            className="node-sub"
                          >
                            {node.subtitle}
                          </text>
                        )}
                        {node.badges.length > 0 && (
                          <text
                            x={cx}
                            y={node.subtitle ? 51 : 36}
                            fontSize={9.8}
                            textAnchor="middle"
                            className="node-sub"
                            fill={st.stroke}
                          >
                            {node.badges.slice(0, 3).join(' · ')}
                          </text>
                        )}
                        {/* Subtle expand chevron cue */}
                        {node.is_expandable && (
                          <text
                            x={w - 10}
                            y={15}
                            fontSize={10}
                            textAnchor="middle"
                            fill={st.stroke}
                            opacity={0.75}
                            pointerEvents="none"
                          >
                            +
                          </text>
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
                          x={-(metricTag.length * 6.2) / 2 - 3}
                          y={9}
                          fontSize={9.5}
                          textAnchor="middle"
                          fill="#ffffff"
                          className="font-mono-code"
                        >
                          {metricTag}
                        </text>
                      </g>
                    )}

                    {/* Decode KV-cache / Recurrent State Badge */}
                    {whatIf.execMode === 'decode' &&
                      (node.family === 'attention' || node.family === 'ssm') && (
                        <g transform={`translate(6, -7)`} pointerEvents="none">
                          <rect
                            x={0}
                            y={-2}
                            width={node.family === 'ssm' ? 56 : 54}
                            height={15}
                            rx={7.5}
                            fill={node.family === 'ssm' ? '#0e7490' : '#7c3aed'}
                          />
                          <text
                            x={node.family === 'ssm' ? 28 : 27}
                            y={9}
                            fontSize={9}
                            textAnchor="middle"
                            fill="#ffffff"
                            className="font-mono-code"
                          >
                            {node.family === 'ssm' ? 'State O(1)' : `KV ${whatIf.kvLen}`}
                          </text>
                        </g>
                      )}
                  </g>
                );
              })}

            {/* Floating "Enter to open/close" Hint Pill beside selected expandable node (ByHand style!) */}
            {selectedItem && selectedItem.node.is_expandable && (
              <g
                transform={`translate(${selectedItem.x + selectedItem.width + 8}, ${
                  selectedItem.y + (selectedItem.isExpandedContainer ? 6 : selectedItem.height / 2 - 11)
                })`}
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  triggerToggleExpand(selectedItem.id);
                }}
              >
                <rect
                  width={96}
                  height={22}
                  rx={5}
                  fill="#ffffff"
                  stroke="#cbd5e1"
                  strokeWidth={1}
                />
                <text x={48} y={14.5} fontSize={10.5} textAnchor="middle" className="node-sub">
                  ↵ Enter {selectedItem.isExpandedContainer ? 'close' : 'open'}
                </text>
              </g>
            )}
          </svg>
        ) : (
          <div className="h-full w-full flex items-center justify-center text-sm text-[var(--ink-muted)] font-mono-code">
            Computing schematic layout…
          </div>
        )}
      </div>

      {/* Bottom Hint Bar */}
      <div className="px-3 py-1 border-t border-[var(--border-hairline)] bg-[var(--bg-chrome)] text-[11px] text-[var(--ink-muted)] flex items-center justify-between shrink-0">
        <span>
          Click node to sync HF code · Double-click or <kbd className="px-1 py-0.2 rounded bg-white border border-[var(--border-hairline)] font-mono-code text-[10px]">Enter</kbd> to expand/collapse · Ctrl+Scroll to zoom
        </span>
        <span className="font-mono-code">
          {ir.model.architecture} · {ir.model.trace_mode === 'meta_dynamic' ? 'meta-traced' : 'static'}
        </span>
      </div>
    </div>
  );
};
