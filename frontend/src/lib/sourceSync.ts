import type { GraphNode, ModelIR, SourceRef } from '../types/ir';

export interface NodeCodeMapping {
  primaryFile: string | null;
  linesByFile: Record<string, Set<number>>;
  scrollLine: number | null;
  callChain: SourceRef[];
}

export function mapNodeToCode(ir: ModelIR, nodeId: string | null): NodeCodeMapping {
  const empty: NodeCodeMapping = {
    primaryFile: null,
    linesByFile: {},
    scrollLine: null,
    callChain: [],
  };
  if (!nodeId) return empty;
  const node = ir.nodes.find((n) => n.id === nodeId);
  if (!node || !node.source_refs.length) return empty;

  const linesByFile: Record<string, Set<number>> = {};
  const validRefs = node.source_refs.filter((r) => Boolean(ir.sources[r.file]));
  if (!validRefs.length) return empty;

  for (const ref of validRefs) {
    if (!linesByFile[ref.file]) linesByFile[ref.file] = new Set();
    const spanLen = ref.end_line - ref.start_line + 1;
    if (ref.role === 'definition' && spanLen > 24 && validRefs.some((r) => r.role !== 'definition')) {
      linesByFile[ref.file].add(ref.start_line);
    } else {
      const capEnd = Math.min(ref.end_line, ref.start_line + 24);
      for (let ln = ref.start_line; ln <= capEnd; ln++) {
        linesByFile[ref.file].add(ln);
      }
    }
  }

  // Choose the most specific execution target:
  // 1. For `op` nodes: innermost `impl` (e.g. moe.py:415 for grouped_mm) -> `op` -> `call`
  // 2. For `module`/`repeat` nodes: narrow single-line `call` (callsite) or `impl` -> `call` (forward) -> `definition`
  let targetRef: SourceRef | undefined;
  if (node.kind === 'op' || node.kind === 'param') {
    targetRef =
      validRefs.find((r) => r.role === 'impl') ||
      validRefs.find((r) => r.role === 'op') ||
      validRefs.find((r) => r.role === 'call') ||
      validRefs[0];
  } else {
    // Prefer single-line callsite in primary model file, or module's own forward()/definition
    const primarySourceId =
      Object.values(ir.sources).find((s) => s.is_primary)?.file_id || null;
    targetRef =
      validRefs.find(
        (r) => r.role === 'call' && r.end_line - r.start_line <= 2 && r.file === primarySourceId
      ) ||
      validRefs.find((r) => r.role === 'call' && r.end_line - r.start_line <= 2) ||
      validRefs.find((r) => r.role === 'call') ||
      validRefs.find((r) => r.role === 'impl') ||
      validRefs[0];
  }

  // Build deduplicated call chain (outer caller -> innermost impl) for multi-file breadcrumb bar
  const chainRefs: SourceRef[] = [];
  const seenChain = new Set<string>();
  const singleLineRefs = validRefs.filter(
    (r) => r.role === 'impl' || r.role === 'op' || (r.role === 'call' && r.end_line - r.start_line <= 2)
  );
  // Reverse so caller comes first and innermost impl comes last
  for (const r of [...singleLineRefs].reverse()) {
    const k = `${r.file}:${r.start_line}`;
    if (!seenChain.has(k)) {
      seenChain.add(k);
      chainRefs.push(r);
    }
  }
  // If node also has a class/forward definition in a different line/file, include it as first step
  const defRef = validRefs.find((r) => r.role === 'call' && r.end_line - r.start_line > 2) ||
    validRefs.find((r) => r.role === 'definition');
  if (defRef && chainRefs.length < 4) {
    const k = `${defRef.file}:${defRef.start_line}`;
    if (!seenChain.has(k)) {
      chainRefs.push(defRef);
    }
  }

  return {
    primaryFile: targetRef?.file ?? null,
    linesByFile,
    scrollLine: targetRef?.start_line ?? null,
    callChain: chainRefs,
  };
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
  rawOps: boolean,
  colOffset?: number,
  currentSelectedId?: string | null
): { nodeId: string; ancestorsToOpen: string[]; allMatches: string[] } | null {
  const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));

  // 1. Direct exact line hit in line_index
  const direct = ir.line_index[fileId]?.[String(lineNumber)];
  if (direct?.node_ids?.length) {
    const visibleMatches = direct.node_ids
      .map((id) => nodesById.get(id))
      .filter((n): n is GraphNode => Boolean(n && (rawOps || !n.is_plumbing)));

    if (visibleMatches.length > 0) {
      // Sub-line column matching (Python 3.11+ co_positions) when multiple ops share one line!
      if (colOffset !== undefined && visibleMatches.length > 1) {
        let bestColNode: GraphNode | null = null;
        let bestColWidth = Infinity;
        for (const n of visibleMatches) {
          for (const ref of n.source_refs) {
            if (
              ref.file === fileId &&
              ref.start_line === lineNumber &&
              ref.col_start != null &&
              ref.col_end != null &&
              colOffset >= ref.col_start &&
              colOffset <= ref.col_end
            ) {
              const w = ref.col_end - ref.col_start;
              if (w < bestColWidth) {
                bestColWidth = w;
                bestColNode = n;
              }
            }
          }
        }
        if (bestColNode) {
          return {
            nodeId: bestColNode.id,
            ancestorsToOpen: getAncestorIds(nodesById, bestColNode.id),
            allMatches: visibleMatches.map((m) => m.id),
          };
        }
      }

      // If clicking the exact same line again, cycle to next matching node on that line!
      let chosen = visibleMatches[0];
      if (currentSelectedId && visibleMatches.length > 1) {
        const curIdx = visibleMatches.findIndex((m) => m.id === currentSelectedId);
        if (curIdx >= 0) {
          chosen = visibleMatches[(curIdx + 1) % visibleMatches.length];
        }
      }
      return {
        nodeId: chosen.id,
        ancestorsToOpen: getAncestorIds(nodesById, chosen.id),
        allMatches: visibleMatches.map((m) => m.id),
      };
    }
  }

  // 2. Narrowest enclosing source_ref range (e.g. clicking inside forward() or __init__())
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
    allMatches: [bestNode.id],
  };
}
