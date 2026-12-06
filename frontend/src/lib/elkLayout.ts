import ELK, { type ElkNode, type ElkExtendedEdge } from 'elkjs/lib/elk.bundled.js';
import type { GraphEdge, GraphNode, LayoutDirection, ModelIR } from '../types/ir';

const elk = new ELK();

export interface LaidOutNode {
  id: string;
  node: GraphNode;
  x: number; // absolute SVG coordinates
  y: number;
  width: number;
  height: number;
  isExpandedContainer: boolean;
  depth: number;
}

export interface LaidOutEdge {
  id: string;
  edge: GraphEdge;
  points: { x: number; y: number }[];
  isTied: boolean;
}

export interface LayoutResult {
  width: number;
  height: number;
  nodes: LaidOutNode[];
  edges: LaidOutEdge[];
}

function measureLeafNode(node: GraphNode): { width: number; height: number } {
  if (node.visual_shape === 'io') {
    const w = Math.max(76, node.label.length * 9 + 24);
    return { width: w, height: 32 };
  }
  if (node.visual_shape === 'circle_op') {
    return { width: 36, height: 36 };
  }
  if (node.visual_shape === 'plot') {
    return { width: 68, height: 36 };
  }
  if (node.visual_shape === 'bars') {
    return { width: 84, height: 42 };
  }
  if (node.visual_shape === 'hexagon') {
    const w = Math.max(150, node.label.length * 8.5 + 48);
    return { width: w, height: 74 };
  }
  if (node.visual_shape === 'trapezoid_up' || node.visual_shape === 'trapezoid_down') {
    const baseW = Math.max(176, node.label.length * 9 + 64, (node.subtitle?.length || 0) * 7.5 + 54);
    return { width: Math.min(270, baseW), height: 54 };
  }

  const labelW = node.label.length * 8.6 + 38;
  const subW = (node.subtitle?.length || 0) * 7.2 + 32;
  const badgeW = node.badges.reduce((acc, b) => acc + b.length * 6.5 + 18, 0) + 18;
  const width = Math.min(272, Math.max(146, labelW, subW, badgeW));
  let height = 42;
  if (node.subtitle) height += 14;
  if (node.badges.length > 0) height += 18;
  return { width, height };
}

export async function computeElkLayout(
  ir: ModelIR,
  expandedIds: Set<string>,
  rawOps: boolean,
  direction: LayoutDirection
): Promise<LayoutResult> {
  const nodesById = new Map<string, GraphNode>(ir.nodes.map((n) => [n.id, n]));

  // Determine which children of a parent are visible in current mode
  const isNodeHidden = (n: GraphNode) => !rawOps && n.is_plumbing;

  const getVisibleChildren = (parentId: string | null): GraphNode[] => {
    const out: GraphNode[] = [];
    for (const n of ir.nodes) {
      if ((n.parent_id ?? null) !== parentId) continue;
      if (isNodeHidden(n)) continue;
      out.push(n);
    }
    return out;
  };

  // Check if a node actually has visible children if expanded
  const canRenderExpanded = (nodeId: string): boolean => {
    if (!expandedIds.has(nodeId)) return false;
    return getVisibleChildren(nodeId).length > 0;
  };

  // Track which nodes end up in the visible ELK tree
  const visibleNodeSet = new Set<string>();
  const expandedContainerSet = new Set<string>();
  const depthMap = new Map<string, number>();

  function buildElkNode(node: GraphNode, depth: number): ElkNode {
    visibleNodeSet.add(node.id);
    depthMap.set(node.id, depth);

    const expanded = canRenderExpanded(node.id);
    if (expanded) {
      expandedContainerSet.add(node.id);
      const kids = getVisibleChildren(node.id);
      return {
        id: node.id,
        layoutOptions: {
          'elk.padding': '[top=40,left=20,bottom=18,right=20]',
          'elk.spacing.nodeNode': '20',
          'elk.layered.spacing.nodeNodeBetweenLayers': '26',
          'elk.direction': direction,
        },
        children: kids.map((c) => buildElkNode(c, depth + 1)),
      };
    }

    const sz = measureLeafNode(node);
    return {
      id: node.id,
      width: sz.width,
      height: sz.height,
    };
  }

  const rootChildren = getVisibleChildren(null);
  const elkChildren = rootChildren.map((n) => buildElkNode(n, 0));

  // Map any node ID (even hidden plumbing or descendant of collapsed container) to its visible representative
  // First build plumbing bypass map so edges pass cleanly through hidden ops!
  const outgoingByNode = new Map<string, GraphEdge[]>();
  for (const e of ir.edges) {
    if (e.kind === 'tied_weight') continue;
    const list = outgoingByNode.get(e.source) || [];
    list.push(e);
    outgoingByNode.set(e.source, list);
  }

  const liftToVisible = (id: string): string | null => {
    let cur: GraphNode | undefined = nodesById.get(id);
    const seen = new Set<string>();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      if (visibleNodeSet.has(cur.id) && !expandedContainerSet.has(cur.id)) {
        return cur.id;
      }
      if (visibleNodeSet.has(cur.id) && expandedContainerSet.has(cur.id)) {
        return cur.id;
      }
      cur = cur.parent_id ? nodesById.get(cur.parent_id) : undefined;
    }
    return null;
  };

  // Collect visible dataflow edges (bridging across hidden plumbing nodes)
  const elkEdges: ElkExtendedEdge[] = [];
  const edgeMetaMap = new Map<string, GraphEdge>();
  const seenPairs = new Set<string>();
  const tiedEdges: { edge: GraphEdge; src: string; dst: string }[] = [];

  for (const e of ir.edges) {
    if (e.kind === 'tied_weight') {
      const s = liftToVisible(e.source);
      const t = liftToVisible(e.target);
      if (s && t && s !== t) {
        tiedEdges.push({ edge: e, src: s, dst: t });
      }
      continue;
    }

    const srcNode = nodesById.get(e.source);
    if (!srcNode) continue;
    const visSrc = liftToVisible(e.source);
    if (!visSrc) continue;
    // Skip edges originating from a top-level/exposed hidden plumbing node (those are bridged from upstream)
    if (isNodeHidden(srcNode) && visSrc === srcNode.id) continue;

    // BFS forward through any hidden plumbing nodes to reach visible consumer(s)
    const queue: string[] = [e.target];
    const visited = new Set<string>();
    let steps = 0;
    while (queue.length > 0 && steps < 40) {
      steps++;
      const curId = queue.shift()!;
      if (visited.has(curId)) continue;
      visited.add(curId);
      const curNode = nodesById.get(curId);
      if (!curNode) continue;

      if (isNodeHidden(curNode)) {
        const nextEdges = outgoingByNode.get(curId) || [];
        for (const ne of nextEdges) {
          queue.push(ne.target);
        }
        continue;
      }

      const visDst = liftToVisible(curId);
      if (!visDst || visDst === visSrc) continue;

      // Avoid edges between ancestor and descendant
      let isAnc = false;
      let p: string | null | undefined = nodesById.get(visDst)?.parent_id;
      while (p) {
        if (p === visSrc) {
          isAnc = true;
          break;
        }
        p = nodesById.get(p)?.parent_id;
      }
      p = nodesById.get(visSrc)?.parent_id;
      while (!isAnc && p) {
        if (p === visDst) {
          isAnc = true;
          break;
        }
        p = nodesById.get(p)?.parent_id;
      }
      if (isAnc) continue;

      // Prefer edges inside the same container or between sibling branches;
      // if src or dst is an expanded container, skip redundant container-border edge if inner edges exist
      const key = `${visSrc}->${visDst}`;
      if (seenPairs.has(key)) continue;
      seenPairs.add(key);

      const eid = `vis_${elkEdges.length + 1}`;
      elkEdges.push({ id: eid, sources: [visSrc], targets: [visDst] });
      edgeMetaMap.set(eid, { ...e, id: eid, source: visSrc, target: visDst });
    }
  }

  // Ensure every top-level spine stays connected even if an op was elided without bridging
  const rootGraph: ElkNode = {
    id: 'root',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': direction,
      'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
      'elk.edgeRouting': 'ORTHOGONAL',
      'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
      'elk.layered.crossingMinimization.strategy': 'LAYER_SWEEP',
      'elk.spacing.nodeNode': '26',
      'elk.layered.spacing.nodeNodeBetweenLayers': '30',
      'elk.layered.spacing.edgeNodeBetweenLayers': '16',
      'elk.spacing.edgeEdge': '12',
      'elk.padding': '[top=28,left=68,bottom=28,right=118]',
    },
    children: elkChildren,
    edges: elkEdges,
  };

  const laid = await elk.layout(rootGraph);

  // Flatten absolute coordinates
  const laidNodes: LaidOutNode[] = [];
  const laidNodeById = new Map<string, LaidOutNode>();
  const containerOffsets = new Map<string, { x: number; y: number }>();
  containerOffsets.set('root', { x: 0, y: 0 });

  function collectNodes(elkN: ElkNode, ox: number, oy: number) {
    for (const child of elkN.children || []) {
      const absX = ox + (child.x || 0);
      const absY = oy + (child.y || 0);
      containerOffsets.set(child.id, { x: absX, y: absY });
      const orig = nodesById.get(child.id);
      if (orig) {
        const item: LaidOutNode = {
          id: child.id,
          node: orig,
          x: absX,
          y: absY,
          width: child.width || 120,
          height: child.height || 44,
          isExpandedContainer: expandedContainerSet.has(child.id),
          depth: depthMap.get(child.id) || 0,
        };
        laidNodes.push(item);
        laidNodeById.set(child.id, item);
      }
      if (child.children && child.children.length > 0) {
        collectNodes(child, absX, absY);
      }
    }
  }
  collectNodes(laid, 0, 0);

  // Collect ELK routed edge polylines (converting container-local coordinates to absolute)
  const laidEdges: LaidOutEdge[] = [];
  function collectEdges(elkN: ElkNode) {
    const off = containerOffsets.get(elkN.id) || { x: 0, y: 0 };
    for (const e of elkN.edges || []) {
      const meta = edgeMetaMap.get(e.id);
      if (!meta) continue;
      const pts: { x: number; y: number }[] = [];
      const edgeContainer = (e as unknown as { container?: string }).container;
      const containerOff = edgeContainer ? containerOffsets.get(edgeContainer) || off : off;
      for (const sec of e.sections || []) {
        pts.push({ x: sec.startPoint.x + containerOff.x, y: sec.startPoint.y + containerOff.y });
        for (const bp of sec.bendPoints || []) {
          pts.push({ x: bp.x + containerOff.x, y: bp.y + containerOff.y });
        }
        pts.push({ x: sec.endPoint.x + containerOff.x, y: sec.endPoint.y + containerOff.y });
      }
      if (pts.length >= 2) {
        laidEdges.push({ id: e.id, edge: meta, points: pts, isTied: false });
      }
    }
    for (const child of elkN.children || []) {
      collectEdges(child);
    }
  }
  collectEdges(laid);

  // Route dashed tied-weight arcs cleanly along the outer left gutter (ByHand style!)
  let extraLeftPad = 0;
  tiedEdges.forEach((te, idx) => {
    const s = laidNodeById.get(te.src);
    const t = laidNodeById.get(te.dst);
    if (!s || !t) return;
    const laneX = Math.max(12, Math.min(s.x, t.x) - 34 - idx * 14);
    if (laneX < 20) extraLeftPad = Math.max(extraLeftPad, 24);
    const sy = s.y + s.height / 2;
    const ty = t.y + t.height / 2;
    laidEdges.push({
      id: te.edge.id,
      edge: { ...te.edge, source: te.src, target: te.dst },
      points: [
        { x: s.x, y: sy },
        { x: laneX, y: sy },
        { x: laneX, y: ty },
        { x: t.x, y: ty },
      ],
      isTied: true,
    });
  });

  // Sort nodes so expanded parent containers render behind their inner children
  laidNodes.sort((a, b) => a.depth - b.depth || (a.isExpandedContainer ? -1 : 1));

  return {
    width: Math.max(360, (laid.width || 400) + extraLeftPad),
    height: Math.max(320, laid.height || 500),
    nodes: laidNodes,
    edges: laidEdges,
  };
}
