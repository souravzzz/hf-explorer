import ELK, { type ElkNode, type ElkExtendedEdge, type ElkPort } from 'elkjs/lib/elk.bundled.js';
import type { GraphEdge, GraphNode, ModelIR, PortSpec } from '../types/ir';

const elk = new ELK();

export interface LaidOutPort {
  id: string; // `${nodeId}::${port.id}`
  nodeId: string;
  port: PortSpec;
  x: number; // absolute SVG center coordinates
  y: number;
}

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
  ports: LaidOutPort[];
  edges: LaidOutEdge[];
}

function measureLeafNode(node: GraphNode): { width: number; height: number } {
  if (node.visual_shape === 'io') {
    const w = Math.max(76, node.label.length * 8.8 + 26);
    return { width: w, height: 30 };
  }
  if (node.visual_shape === 'param' || node.kind === 'param') {
    const labelW = node.label.length * 7.4 + 22;
    const subW = (node.subtitle?.length || 0) * 6.4 + 20;
    return { width: Math.min(200, Math.max(82, labelW, subW)), height: node.subtitle ? 36 : 26 };
  }
  if (node.visual_shape === 'circle_op') {
    return { width: 34, height: 34 };
  }
  if (node.visual_shape === 'plot') {
    return { width: 72, height: 34 };
  }
  if (node.visual_shape === 'bars') {
    return { width: 84, height: 38 };
  }

  const labelW = node.label.length * 8.4 + 36;
  const subW = (node.subtitle?.length || 0) * 7.0 + 28;
  const badgeW = node.badges.reduce((acc, b) => acc + b.length * 6.4 + 16, 0) + 16;
  const width = Math.min(280, Math.max(142, labelW, subW, badgeW));
  let height = 40;
  if (node.subtitle) height += 14;
  if (node.badges.length > 0) height += 17;
  return { width, height };
}

export async function computeElkLayout(
  ir: ModelIR,
  expandedIds: Set<string>,
  rawOps: boolean
): Promise<LayoutResult> {
  const nodesById = new Map<string, GraphNode>(ir.nodes.map((n) => [n.id, n]));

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

  const canRenderExpanded = (nodeId: string): boolean => {
    if (!expandedIds.has(nodeId)) return false;
    return getVisibleChildren(nodeId).length > 0;
  };

  const visibleNodeSet = new Set<string>();
  const expandedContainerSet = new Set<string>();
  const depthMap = new Map<string, number>();
  const portSpecByFullId = new Map<string, { nodeId: string; port: PortSpec }>();

  function buildElkNode(node: GraphNode, depth: number): ElkNode {
    visibleNodeSet.add(node.id);
    depthMap.set(node.id, depth);

    const expanded = canRenderExpanded(node.id);
    if (expanded) {
      expandedContainerSet.add(node.id);
      const kids = getVisibleChildren(node.id);
      const elkPorts: ElkPort[] = [];
      for (const p of node.input_ports || []) {
        const fullId = `${node.id}::${p.id}`;
        portSpecByFullId.set(fullId, { nodeId: node.id, port: p });
        elkPorts.push({
          id: fullId,
          width: 8,
          height: 8,
          layoutOptions: { 'elk.port.side': 'NORTH' },
        });
      }
      for (const p of node.output_ports || []) {
        const fullId = `${node.id}::${p.id}`;
        portSpecByFullId.set(fullId, { nodeId: node.id, port: p });
        elkPorts.push({
          id: fullId,
          width: 8,
          height: 8,
          layoutOptions: { 'elk.port.side': 'SOUTH' },
        });
      }
      const hasMultiPorts = (node.input_ports?.length || 0) > 1 || (node.output_ports?.length || 0) > 1;
      return {
        id: node.id,
        ports: elkPorts.length ? elkPorts : undefined,
        layoutOptions: {
          'elk.padding': hasMultiPorts
            ? '[top=54,left=24,bottom=30,right=24]'
            : '[top=44,left=20,bottom=24,right=20]',
          'elk.spacing.nodeNode': '22',
          'elk.layered.spacing.nodeNodeBetweenLayers': '28',
          'elk.spacing.portPort': '36',
          'elk.portConstraints': 'FIXED_SIDE',
          'elk.direction': 'DOWN',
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

  // Build adjacency for plumbing bridging (separating boundary vs normal edges)
  const outgoingByNode = new Map<string, GraphEdge[]>();
  for (const e of ir.edges) {
    if (e.kind === 'tied_weight') continue;
    const list = outgoingByNode.get(e.source) || [];
    list.push(e);
    outgoingByNode.set(e.source, list);
  }

  const isAncestor = (anc: string, desc: string): boolean => {
    let p: string | null | undefined = nodesById.get(desc)?.parent_id;
    while (p) {
      if (p === anc) return true;
      p = nodesById.get(p)?.parent_id;
    }
    return false;
  };

  const liftToVisible = (id: string): string | null => {
    let cur: GraphNode | undefined = nodesById.get(id);
    const seen = new Set<string>();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      if (visibleNodeSet.has(cur.id)) {
        return cur.id;
      }
      cur = cur.parent_id ? nodesById.get(cur.parent_id) : undefined;
    }
    return null;
  };

  const elkEdges: ElkExtendedEdge[] = [];
  const edgeMetaMap = new Map<string, GraphEdge>();
  const seenEdgeKeys = new Set<string>();
  const tiedEdges: { edge: GraphEdge; src: string; dst: string }[] = [];

  const emitVisibleEdge = (
    srcEndpoint: string,
    dstEndpoint: string,
    visSrcNodeId: string,
    visDstNodeId: string,
    origEdge: GraphEdge,
    isBoundary: boolean
  ) => {
    const key = `${srcEndpoint}->${dstEndpoint}`;
    if (seenEdgeKeys.has(key)) return;
    seenEdgeKeys.add(key);
    const eid = `vis_${elkEdges.length + 1}`;
    elkEdges.push({ id: eid, sources: [srcEndpoint], targets: [dstEndpoint] });
    edgeMetaMap.set(eid, {
      ...origEdge,
      id: eid,
      source: visSrcNodeId,
      target: visDstNodeId,
      is_boundary: isBoundary,
    });
  };

  const resolveEndpoint = (nodeId: string, portId?: string | null): string => {
    if (portId && expandedContainerSet.has(nodeId)) {
      const fullId = `${nodeId}::${portId}`;
      if (portSpecByFullId.has(fullId)) return fullId;
    }
    return nodeId;
  };

  for (const e of ir.edges) {
    if (e.kind === 'tied_weight') {
      const s = liftToVisible(e.source);
      const t = liftToVisible(e.target);
      if (s && t && s !== t) {
        tiedEdges.push({ edge: e, src: s, dst: t });
      }
      continue;
    }

    // 1. Container Input Boundary Edge (`P.in_port -> child inside P`)
    if (e.is_boundary && expandedContainerSet.has(e.source) && isAncestor(e.source, e.target)) {
      const srcEp = resolveEndpoint(e.source, e.source_port);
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
          for (const ne of outgoingByNode.get(curId) || []) {
            if (!ne.is_boundary && isAncestor(e.source, ne.target)) {
              queue.push(ne.target);
            }
          }
          continue;
        }
        const visDst = liftToVisible(curId);
        if (!visDst || visDst === e.source || !isAncestor(e.source, visDst)) continue;
        // If visDst is itself an expanded child container, find matching input port if any
        const dstNode = nodesById.get(visDst);
        const dstPort =
          dstNode && expandedContainerSet.has(visDst) && e.tensor_id
            ? dstNode.input_ports.find((p) => p.tensor_id === e.tensor_id)?.id
            : undefined;
        const dstEp = resolveEndpoint(visDst, dstPort);
        emitVisibleEdge(srcEp, dstEp, e.source, visDst, e, true);
      }
      continue;
    }

    // 2. Container Output Boundary Edge (`child inside P -> P.out_port`)
    if (e.is_boundary && expandedContainerSet.has(e.target) && isAncestor(e.target, e.source)) {
      const srcNode = nodesById.get(e.source);
      if (srcNode && !isNodeHidden(srcNode)) {
        const visSrc = liftToVisible(e.source);
        if (visSrc && visSrc !== e.target && isAncestor(e.target, visSrc)) {
          const vSrcNode = nodesById.get(visSrc);
          const srcPort =
            vSrcNode && expandedContainerSet.has(visSrc) && e.tensor_id
              ? vSrcNode.output_ports.find((p) => p.tensor_id === e.tensor_id)?.id
              : undefined;
          const srcEp = resolveEndpoint(visSrc, srcPort);
          const dstEp = resolveEndpoint(e.target, e.target_port);
          emitVisibleEdge(srcEp, dstEp, visSrc, e.target, e, true);
        }
      }
      continue;
    }

    if (e.is_boundary) continue;

    // 3. Normal (non-boundary) dataflow edge
    const srcNode = nodesById.get(e.source);
    if (!srcNode) continue;
    const visSrc = liftToVisible(e.source);
    if (!visSrc) continue;
    if (isNodeHidden(srcNode) && visSrc === srcNode.id) continue;
    // Skip edges originating inside a collapsed container if we're only bridging within same parent
    if (srcNode.id !== visSrc && isNodeHidden(srcNode)) continue;

    const srcEp = resolveEndpoint(visSrc, e.source_port);

    // BFS forward through hidden plumbing ops to reach visible consumer(s) OR parent's output boundary port!
    const queue: string[] = [e.target];
    const visited = new Set<string>();
    let steps = 0;
    while (queue.length > 0 && steps < 48) {
      steps++;
      const curId = queue.shift()!;
      if (visited.has(curId)) continue;
      visited.add(curId);
      const curNode = nodesById.get(curId);
      if (!curNode) continue;

      if (isNodeHidden(curNode)) {
        for (const ne of outgoingByNode.get(curId) || []) {
          if (ne.is_boundary && expandedContainerSet.has(ne.target) && isAncestor(ne.target, visSrc)) {
            const dstEp = resolveEndpoint(ne.target, ne.target_port);
            emitVisibleEdge(srcEp, dstEp, visSrc, ne.target, { ...e, target_port: ne.target_port, arg_name: ne.arg_name || e.arg_name }, true);
          } else if (!ne.is_boundary) {
            queue.push(ne.target);
          }
        }
        continue;
      }

      const visDst = liftToVisible(curId);
      if (!visDst || visDst === visSrc) continue;
      if (isAncestor(visSrc, visDst) || isAncestor(visDst, visSrc)) continue;

      const dstEp = resolveEndpoint(visDst, curId === visDst ? e.target_port : undefined);
      emitVisibleEdge(srcEp, dstEp, visSrc, visDst, e, false);
    }
  }

  const rootGraph: ElkNode = {
    id: 'root',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': 'DOWN',
      'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
      'elk.edgeRouting': 'ORTHOGONAL',
      'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
      'elk.layered.crossingMinimization.strategy': 'LAYER_SWEEP',
      'elk.spacing.nodeNode': '26',
      'elk.layered.spacing.nodeNodeBetweenLayers': '32',
      'elk.layered.spacing.edgeNodeBetweenLayers': '18',
      'elk.spacing.edgeEdge': '14',
      'elk.padding': '[top=28,left=72,bottom=28,right=120]',
    },
    children: elkChildren,
    edges: elkEdges,
  };

  const laid = await elk.layout(rootGraph);

  const laidNodes: LaidOutNode[] = [];
  const laidPorts: LaidOutPort[] = [];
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

        for (const p of child.ports || []) {
          const pinfo = portSpecByFullId.get(p.id);
          if (pinfo) {
            laidPorts.push({
              id: p.id,
              nodeId: child.id,
              port: pinfo.port,
              x: absX + (p.x || 0) + (p.width || 8) / 2,
              y: absY + (p.y || 0) + (p.height || 8) / 2,
            });
          }
        }
      }
      if (child.children && child.children.length > 0) {
        collectNodes(child, absX, absY);
      }
    }
  }
  collectNodes(laid, 0, 0);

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

  // Route dashed tied-weight arcs cleanly along the outer left gutter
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

  laidNodes.sort((a, b) => a.depth - b.depth || (a.isExpandedContainer ? -1 : 1));

  return {
    width: Math.max(380, (laid.width || 420) + extraLeftPad),
    height: Math.max(320, laid.height || 500),
    nodes: laidNodes,
    ports: laidPorts,
    edges: laidEdges,
  };
}
