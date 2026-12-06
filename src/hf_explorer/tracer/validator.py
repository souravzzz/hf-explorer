"""Strict faithfulness invariant validator for Unified HF X-Ray ModelIR."""

from __future__ import annotations

import math
from collections import defaultdict, deque

import torch

from ..schema import GraphEdge, GraphNode, ModelIR, ValidationCheck, ValidationReport


def _check_no_hanging_nodes(ir: ModelIR) -> ValidationCheck:
    """Enforce that every visible Clean-View node has valid incoming & outgoing connectivity.

    Checks both top-level and inside every compound container (bridging across plumbing ops,
    matching the exact Clean View rendered in the X-Ray UI).
    """
    if ir.model.trace_mode != "meta_dynamic":
        return ValidationCheck(
            name="no_hanging_nodes",
            passed=True,
            severity="info",
            summary="Skipped in static_fallback mode",
        )

    nodes_by_id: dict[str, GraphNode] = {n.id: n for n in ir.nodes}
    out_edges: dict[str, list[GraphEdge]] = defaultdict(list)
    in_edges: dict[str, list[GraphEdge]] = defaultdict(list)
    for e in ir.edges:
        if e.kind == "tied_weight":
            continue
        out_edges[e.source].append(e)
        in_edges[e.target].append(e)

    def has_clean_incoming(n: GraphNode) -> bool:
        q: deque[str] = deque([n.id])
        visited: set[str] = {n.id}
        while q:
            cur = q.popleft()
            for e in in_edges.get(cur, []):
                if e.is_boundary and e.source == n.parent_id:
                    return True
                sn = nodes_by_id.get(e.source)
                if sn is None:
                    continue
                if sn.kind in ("io", "param") or not sn.is_plumbing:
                    return True
                if e.source not in visited:
                    visited.add(e.source)
                    q.append(e.source)
        return False

    def has_clean_outgoing(n: GraphNode) -> bool:
        q: deque[str] = deque([n.id])
        visited: set[str] = {n.id}
        while q:
            cur = q.popleft()
            for e in out_edges.get(cur, []):
                if e.is_boundary and e.target == n.parent_id:
                    return True
                dn = nodes_by_id.get(e.target)
                if dn is None:
                    continue
                if dn.kind == "io" or not dn.is_plumbing:
                    return True
                if e.target not in visited:
                    visited.add(e.target)
                    q.append(e.target)
        return False

    violations: list[str] = []
    for n in ir.nodes:
        if n.is_plumbing:
            continue
        if n.kind == "io":
            if n.id.startswith("input.") and not has_clean_outgoing(n):
                violations.append(f"{n.id} (input IO has no outgoing edge)")
            elif n.id.startswith("output.") and not has_clean_incoming(n):
                violations.append(f"{n.id} (output IO has no incoming edge)")
            continue
        if n.kind == "param":
            if not has_clean_outgoing(n):
                violations.append(f"{n.id} (param source has no outgoing edge)")
            continue

        inc = has_clean_incoming(n)
        out = has_clean_outgoing(n)
        if not inc:
            violations.append(f"{n.id} ({n.label}, parent={n.parent_id}): no incoming edge")
        if not out:
            violations.append(f"{n.id} ({n.label}, parent={n.parent_id}): no outgoing edge")

    return ValidationCheck(
        name="no_hanging_nodes",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "0 hanging nodes across all containers"
            if not violations
            else f"{len(violations)} hanging node violation(s)"
        ),
        details=violations[:25],
    )


def _check_param_accounting(ir: ModelIR, model: torch.nn.Module | None) -> ValidationCheck:
    if model is None:
        return ValidationCheck(
            name="param_accounting",
            passed=ir.model.untraced_params == 0,
            severity="warning" if ir.model.untraced_params > 0 else "info",
            summary=f"{ir.model.total_params:,} params ({ir.model.untraced_params:,} untraced)",
        )

    exact = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    diff = exact - ir.model.total_params
    passed = diff == 0 and ir.model.untraced_params == 0
    return ValidationCheck(
        name="param_accounting",
        passed=passed,
        severity="error" if diff < 0 else "warning",
        summary=(
            f"100% parameter match ({ir.model.total_params:,} == {exact:,})"
            if passed
            else f"Parameter delta: IR={ir.model.total_params:,}, model={exact:,} (diff={diff:+,})"
        ),
        details=[] if passed else [f"exact_model_params={exact}", f"ir_total_params={ir.model.total_params}"],
    )


def _check_packing_byte_accounting(ir: ModelIR) -> ValidationCheck:
    violations: list[str] = []
    packed_count = 0
    for n in ir.nodes:
        for p in n.parameters:
            if p.pack_factor < 1:
                violations.append(f"{p.name}: invalid pack_factor={p.pack_factor}")
            if p.total_bytes != p.byte_size + p.aux_bytes:
                violations.append(
                    f"{p.name}: total_bytes ({p.total_bytes}) != byte_size ({p.byte_size}) + aux_bytes ({p.aux_bytes})"
                )
            if p.num_params > 0 and p.total_bytes <= 0:
                violations.append(f"{p.name}: zero bytes for {p.num_params} params")
            if p.pack_factor > 1:
                packed_count += 1
                s_numel = int(math.prod(p.storage_shape)) if p.storage_shape else 0
                if s_numel > 0 and s_numel * p.pack_factor != p.num_params:
                    violations.append(
                        f"{p.name}: storage_numel({s_numel}) * pack_factor({p.pack_factor}) != logical_numel({p.num_params})"
                    )
    return ValidationCheck(
        name="packing_byte_accounting",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"All parameter byte & packing checks passed ({packed_count} packed tensor(s))"
            if not violations
            else f"{len(violations)} packing/byte accounting error(s)"
        ),
        details=violations[:20],
    )


def _check_symbolic_shapes(ir: ModelIR) -> ValidationCheck:
    violations: list[str] = []
    for n in ir.nodes:
        if n.is_plumbing:
            continue
        for sp in list(n.inputs) + list(n.outputs):
            if sp.shape and sp.sym_shape and len(sp.shape) != len(sp.sym_shape):
                violations.append(f"{n.id}: rank mismatch shape={sp.shape} vs sym={sp.sym_shape}")
            # Guard against the classic head_dim == num_experts mislabeling on non-MoE nodes
            if n.family in ("attention", "norm") and any(
                isinstance(s, str) and s.startswith("E(") for s in sp.sym_shape
            ):
                violations.append(f"{n.id} ({n.family}): mislabeled expert axis in sym_shape={sp.sym_shape}")
    return ValidationCheck(
        name="symbolic_shape_integrity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "All symbolic tensor shapes consistent"
            if not violations
            else f"{len(violations)} symbolic shape violation(s)"
        ),
        details=violations[:20],
    )


def _check_source_refs(ir: ModelIR) -> ValidationCheck:
    line_counts = {fid: len(sf.content.splitlines()) for fid, sf in ir.sources.items()}
    violations: list[str] = []
    for n in ir.nodes:
        if n.kind == "io" or n.is_plumbing:
            continue
        if not n.source_refs:
            violations.append(f"{n.id} ({n.label}): missing source_refs")
            continue
        for ref in n.source_refs:
            max_ln = line_counts.get(ref.file)
            if max_ln is None:
                violations.append(f"{n.id}: source file '{ref.file}' not in ir.sources")
            elif ref.start_line < 1 or ref.end_line < ref.start_line or ref.start_line > max_ln:
                violations.append(
                    f"{n.id}: invalid line range {ref.file}:{ref.start_line}-{ref.end_line} (max {max_ln})"
                )
    return ValidationCheck(
        name="source_ref_integrity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"All clean nodes linked to valid source lines across {len(ir.sources)} file(s)"
            if not violations
            else f"{len(violations)} source_ref violation(s)"
        ),
        details=violations[:20],
    )


def _check_repeat_folding(ir: ModelIR) -> ValidationCheck:
    nodes_by_id = {n.id: n for n in ir.nodes}
    violations: list[str] = []
    repeat_count = 0
    for n in ir.nodes:
        if n.kind != "repeat":
            continue
        repeat_count += 1
        if n.repeat_count < 2:
            violations.append(f"{n.id}: repeat_count={n.repeat_count} < 2")
        if not n.children:
            violations.append(f"{n.id}: repeat node has no template children")
        own_p = sum(p.num_params for p in n.parameters if p.tied_to is None)
        child_p = sum(nodes_by_id[c].metrics.total_params for c in n.children if c in nodes_by_id)
        expected = (own_p + child_p) * n.repeat_count
        if expected != n.metrics.total_params:
            violations.append(
                f"{n.id}: metrics.total_params={n.metrics.total_params} != {n.repeat_count} * {own_p + child_p}"
            )
    return ValidationCheck(
        name="repeat_folding_integrity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"{repeat_count} repeat group(s) verified"
            if not violations
            else f"{len(violations)} repeat folding violation(s)"
        ),
        details=violations[:20],
    )


def validate_ir(ir: ModelIR, model: torch.nn.Module | None = None) -> ValidationReport:
    """Run all faithfulness invariant checks on `ir` and return a structured ValidationReport."""
    checks = [
        _check_no_hanging_nodes(ir),
        _check_param_accounting(ir, model),
        _check_packing_byte_accounting(ir),
        _check_symbolic_shapes(ir),
        _check_source_refs(ir),
        _check_repeat_folding(ir),
    ]
    passed = all(c.passed or c.severity != "error" for c in checks)
    return ValidationReport(passed=passed, checks=checks)
