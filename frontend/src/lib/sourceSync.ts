import type { GraphNode, ModelIR } from '../types/ir';

export interface NodeCodeMapping {
  primaryFile: string | null;
  linesByFile: Record<string, Set<number>>;
  scrollLine: number | null;
}

export function mapNodeToCode(
  ir: ModelIR,
  nodeId: string | null
): NodeCodeMapping {
  const empty: NodeCodeMapping = { primaryFile: null, linesByFile: {}, scrollLine: null };
  if (!nodeId) return empty;
  const node = ir.nodes.find((n) => n.id === nodeId);
  if (!node || !node.source_refs.length) return empty;

  const linesByFile: Record<string, Set<number>> = {};
  const primarySourceId =
    Object.values(ir.sources).find((s) => s.is_primary)?.file_id ||
    Object.keys(ir.sources)[0] ||
    null;

  let chosenFile: string | null = null;
  let scrollLine: number | null = null;

  // Prefer call / op / forward lines in primary modeling_*.py for scroll target,
  // while highlighting both __init__ and forward/call lines!
  for (const ref of node.source_refs) {
    if (!ir.sources[ref.file]) continue;
    if (!linesByFile[ref.file]) linesByFile[ref.file] = new Set();

    // Avoid flooding 200-line class definitions when we also have narrower init/call/op refs
    const spanLen = ref.end_line - ref.start_line + 1;
    if (ref.role === 'definition' && spanLen > 24 && node.source_refs.some((r) => r.role !== 'definition')) {
      linesByFile[ref.file].add(ref.start_line);
    } else {
      const capEnd = Math.min(ref.end_line, ref.start_line + 30);
      for (let ln = ref.start_line; ln <= capEnd; ln++) {
        linesByFile[ref.file].add(ln);
      }
    }

    const isBetterFile =
      chosenFile === null ||
      (ref.file === primarySourceId && chosenFile !== primarySourceId);
    if (isBetterFile) {
      chosenFile = ref.file;
      scrollLine = ref.start_line;
    } else if (ref.file === chosenFile && (ref.role === 'call' || ref.role === 'op')) {
      scrollLine = ref.start_line;
    }
  }

  return { primaryFile: chosenFile, linesByFile, scrollLine };
}

export function getAncestorIds(nodesById: Map<string, GraphNode>, nodeId: string): string[] {
  const path: string[] = [];
  let cur = nodesById.get(nodeId);
  const seen = new Set<string>();
  while (cur?.parent_id && !seen.has(cur.parent_id)) {
    seen.add(cur.parent_id);
    path.push(cur.parent_id);
    cur = nodesById.get(cur.parent_id);
  }
  return path.reverse();
}

export function mapCodeLineToNode(
  ir: ModelIR,
  fileId: string,
  lineNumber: number,
  rawOps: boolean
): { nodeId: string; ancestorsToOpen: string[] } | null {
  const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));

  // 1. Direct exact line hit in line_index
  const direct = ir.line_index[fileId]?.[String(lineNumber)];
  if (direct?.node_ids?.length) {
    for (const cand of direct.node_ids) {
      const n = nodesById.get(cand);
      if (n && (rawOps || !n.is_plumbing)) {
        return { nodeId: n.id, ancestorsToOpen: getAncestorIds(nodesById, n.id) };
      }
    }
  }

  // 2. Narrowest enclosing source_ref range (e.g. clicking anywhere inside forward() or __init__())
  let bestNode: GraphNode | null = null;
  let bestSpan = Infinity;
  let bestDepth = -1;

  for (const n of ir.nodes) {
    if (!rawOps && n.is_plumbing) continue;
    for (const ref of n.source_refs) {
      if (ref.file !== fileId) continue;
      if (lineNumber >= ref.start_line && lineNumber <= ref.end_line) {
        const span = ref.end_line - ref.start_line;
        const depth = getAncestorIds(nodesById, n.id).length;
        if (span < bestSpan || (span === bestSpan && depth > bestDepth)) {
          bestSpan = span;
          bestDepth = depth;
          bestNode = n;
        }
      }
    }
  }

  if (!bestNode) return null;
  return {
    nodeId: bestNode.id,
    ancestorsToOpen: getAncestorIds(nodesById, bestNode.id),
  };
}
