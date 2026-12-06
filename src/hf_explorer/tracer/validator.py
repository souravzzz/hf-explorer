"""Strict faithfulness invariant validator for Unified HF X-Ray ModelIR."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import torch

from ..safetensors_meta import (
    TORCH_TO_STORAGE_DTYPE,
    CheckpointMetadata,
    normalize_torch_dtype_str,
)
from ..schema import (
    GraphEdge,
    GraphNode,
    ModelIR,
    ParameterInfo,
    ValidationCheck,
    ValidationReport,
)
from .meta_tracer import RawTrace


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

    index = ir.node_index()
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
                sn = index.get(e.source)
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
                dn = index.get(e.target)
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
    index = ir.node_index()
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
        child_p = sum(c.metrics.total_params for c in index.children_of(n))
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


def _unfold_ir_parameters(ir: ModelIR) -> list[tuple[str, ParameterInfo, GraphNode]]:
    """Expand repeat-folded IR parameters back to every concrete model parameter name."""
    index = ir.node_index()
    unfolded: list[tuple[str, ParameterInfo, GraphNode]] = []
    visited: set[str] = set()

    def _apply_repeat_name(
        pname: str,
        active_repeats: list[tuple[str, list[int], int]],
    ) -> list[str]:
        names = [pname]
        for prefix, indices, rep_count in active_repeats:
            if not prefix or rep_count < 2 or not indices:
                continue
            period = len(indices) // rep_count
            if period < 1 or period * rep_count != len(indices):
                continue
            marker = f"{prefix}."
            next_names: list[str] = []
            for cur in names:
                if marker not in cur:
                    next_names.append(cur)
                    continue
                head, rest = cur.split(marker, 1)
                idx_str, _, tail = rest.partition(".")
                if not idx_str.isdigit():
                    next_names.append(cur)
                    continue
                tpl_idx = int(idx_str)
                offset = tpl_idx - indices[0]
                if 0 <= offset < period:
                    for k in range(rep_count):
                        new_idx = indices[k * period + offset]
                        rebuilt = f"{head}{marker}{new_idx}" + (f".{tail}" if tail else "")
                        next_names.append(rebuilt)
                else:
                    next_names.append(cur)
            names = next_names
        return names

    def walk(nid: str, active_repeats: list[tuple[str, list[int], int]]) -> None:
        if nid in visited or nid not in index:
            return
        visited.add(nid)
        n = index[nid]
        next_repeats = active_repeats
        if n.kind == "repeat" and n.repeat_count >= 2 and n.repeat_indices and n.module_path:
            prefix = n.module_path.split("[", 1)[0]
            next_repeats = [*active_repeats, (prefix, list(n.repeat_indices), n.repeat_count)]
        for p in n.parameters:
            for exp_name in _apply_repeat_name(p.name, next_repeats):
                unfolded.append((exp_name, p, n))
        for cid in n.children:
            walk(cid, next_repeats)

    for root in index.roots():
        walk(root.id, [])
    for n in ir.nodes:
        if n.id not in visited:
            walk(n.id, [])
    return unfolded


def _check_model_param_parity(ir: ModelIR, model: torch.nn.Module | None) -> ValidationCheck:
    """Verify 1-to-1 name, exact shape, and exact meta dtype parity between IR and `model.named_parameters()`."""
    if model is None:
        return ValidationCheck(
            name="model_param_parity",
            passed=True,
            severity="info",
            summary="Skipped (no live model instance)",
        )

    violations: list[str] = []
    # 1. No plumbing node may own parameters
    for n in ir.nodes:
        if n.is_plumbing and n.parameters:
            violations.append(
                f"{n.id} ({n.label}): plumbing node owns {len(n.parameters)} parameter(s): {[p.name for p in n.parameters[:3]]}"
            )

    # 2. Unfold IR parameters and compare against model.named_parameters(remove_duplicate=False)
    unfolded = _unfold_ir_parameters(ir)
    model_params = dict(model.named_parameters(remove_duplicate=False))
    seen_ir: dict[str, tuple[ParameterInfo, str]] = {}

    for full_name, pinfo, owner in unfolded:
        if full_name in seen_ir:
            violations.append(
                f"{full_name}: duplicated ownership on {seen_ir[full_name][1]} and {owner.id}"
            )
            continue
        seen_ir[full_name] = (pinfo, owner.id)
        raw_p = model_params.get(full_name)
        if raw_p is None:
            violations.append(f"{full_name}: present in IR ({owner.id}) but not in model.named_parameters()")
            continue
        expected_shape = list(raw_p.shape)
        if pinfo.shape != expected_shape:
            violations.append(f"{full_name}: shape mismatch IR={pinfo.shape} vs model={expected_shape}")
        expected_dtype = normalize_torch_dtype_str(raw_p.dtype)
        if pinfo.meta_dtype != expected_dtype:
            violations.append(f"{full_name}: meta_dtype mismatch IR={pinfo.meta_dtype} vs model={expected_dtype}")
        if pinfo.num_params != int(raw_p.numel()):
            violations.append(f"{full_name}: num_params mismatch IR={pinfo.num_params} vs model={int(raw_p.numel())}")

    covered_param_ids = {id(model_params[nm]) for nm in seen_ir if nm in model_params}
    for full_name, raw_p in model_params.items():
        if full_name not in seen_ir and id(raw_p) not in covered_param_ids:
            violations.append(f"{full_name}: missing from IR parameters")

    return ValidationCheck(
        name="model_param_parity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"100% shape & dtype parity across {len(model_params)} model parameter(s)"
            if not violations
            else f"{len(violations)} model parameter parity violation(s)"
        ),
        details=violations[:25],
    )


def _check_checkpoint_weight_parity(
    ir: ModelIR,
    model: torch.nn.Module | None,
    ckpt_meta: CheckpointMetadata | None,
) -> ValidationCheck:
    """Verify exact shape, dtype, byte, and coverage parity between IR weights and HF safetensors headers."""
    if ckpt_meta is None or not ckpt_meta.summary.available or not ckpt_meta.tensors:
        return ValidationCheck(
            name="checkpoint_weight_parity",
            passed=True,
            severity="info",
            summary="Skipped (no safetensors checkpoint headers loaded)",
        )

    violations: list[str] = []
    covered_ckpt_keys: set[str] = set()
    verified_count = 0

    # Map each Parameter object id -> all its parameter names (handles uninvoked tied aliases like T5 `shared.weight`)
    tied_names_by_name: dict[str, list[str]] = {}
    if model is not None:
        names_by_pid: dict[int, list[str]] = defaultdict(list)
        for pname, raw_p in model.named_parameters(remove_duplicate=False):
            names_by_pid[id(raw_p)].append(pname)
        for pnames in names_by_pid.values():
            if len(pnames) > 1:
                for pn in pnames:
                    tied_names_by_name[pn] = pnames

    unfolded = _unfold_ir_parameters(ir)
    for full_name, pinfo, _ in unfolded:
        tmeta, tag = ckpt_meta.lookup_packed_primary(full_name)
        conv_list: list[tuple[Any, str]] = []
        if tmeta is None:
            conv_list = ckpt_meta.lookup_converted_primaries(full_name)
            if len(conv_list) == 1:
                tmeta, tag = conv_list[0]
                conv_list = []
        if tmeta is None and not conv_list and full_name in tied_names_by_name:
            for alias in tied_names_by_name[full_name]:
                if alias == full_name:
                    continue
                tmeta, tag = ckpt_meta.lookup_packed_primary(alias)
                if tmeta is not None:
                    break
                conv_list = ckpt_meta.lookup_converted_primaries(alias)
                if len(conv_list) == 1:
                    tmeta, tag = conv_list[0]
                    conv_list = []
                    break
                if conv_list:
                    break

        # Tied aliases (e.g. lm_head.weight tied to embed_tokens.weight) are legitimately omitted in safetensors
        if tmeta is None and not conv_list:
            if pinfo.tied_to is not None:
                continue
            if ckpt_meta.is_shard_probed(full_name) or not ckpt_meta.weight_map:
                violations.append(f"{full_name}: parameter missing from safetensors checkpoint metadata")
            continue

        if pinfo.dtype_source != "checkpoint":
            violations.append(
                f"{full_name}: resolved via '{pinfo.dtype_source}' despite safetensors header being present"
            )

        if tmeta is not None:
            verified_count += 1
            covered_ckpt_keys.add(tmeta.name)
            if pinfo.storage_dtype != tmeta.dtype:
                violations.append(
                    f"{full_name}: storage_dtype mismatch IR={pinfo.storage_dtype} vs safetensors={tmeta.dtype}"
                )
            if pinfo.checkpoint_dtype and pinfo.checkpoint_dtype != tmeta.dtype:
                violations.append(
                    f"{full_name}: checkpoint_dtype mismatch IR={pinfo.checkpoint_dtype} vs safetensors={tmeta.dtype}"
                )
            s_numel = int(math.prod(tmeta.shape)) if tmeta.shape else 0
            if pinfo.pack_factor == 1:
                if s_numel != pinfo.num_params:
                    violations.append(
                        f"{full_name}: element count mismatch IR={pinfo.num_params} ({pinfo.shape}) vs safetensors={s_numel} ({tmeta.shape})"
                    )
                elif pinfo.storage_shape != tmeta.shape:
                    violations.append(
                        f"{full_name}: storage_shape mismatch IR={pinfo.storage_shape} vs safetensors={tmeta.shape}"
                    )
                elif tag == "direct" and tmeta.name == full_name and pinfo.shape != tmeta.shape:
                    violations.append(
                        f"{full_name}: logical shape mismatch IR={pinfo.shape} vs safetensors={tmeta.shape}"
                    )
            else:
                if s_numel * pinfo.pack_factor != pinfo.num_params:
                    violations.append(
                        f"{full_name}: packed numel mismatch safetensors({s_numel})*{pinfo.pack_factor} != IR({pinfo.num_params})"
                    )
                if pinfo.storage_shape != tmeta.shape:
                    violations.append(
                        f"{full_name}: packed storage_shape mismatch IR={pinfo.storage_shape} vs safetensors={tmeta.shape}"
                    )
            if tmeta.byte_size > 0 and pinfo.byte_size != tmeta.byte_size:
                violations.append(
                    f"{full_name}: byte_size mismatch IR={pinfo.byte_size} vs safetensors={tmeta.byte_size}"
                )
            for aux in ckpt_meta.lookup_aux_tensors(full_name, primary_name=tmeta.name):
                covered_ckpt_keys.add(aux.name)
        else:
            # Multi-tensor converted/fused parameter (e.g. unfused HF MoE experts -> gate_up_proj)
            verified_count += 1
            sources = [t for t, _ in conv_list]
            src_dtypes = sorted({s.dtype for s in sources})
            if len(src_dtypes) > 1:
                violations.append(
                    f"{full_name}: inconsistent safetensors dtypes across fused sources: {src_dtypes}"
                )
            elif src_dtypes and pinfo.storage_dtype != src_dtypes[0]:
                violations.append(
                    f"{full_name}: storage_dtype mismatch IR={pinfo.storage_dtype} vs safetensors={src_dtypes[0]}"
                )
            src_numel = sum(int(math.prod(s.shape)) if s.shape else 0 for s in sources)
            if src_numel * pinfo.pack_factor != pinfo.num_params:
                violations.append(
                    f"{full_name}: fused element count mismatch safetensors({src_numel})*{pinfo.pack_factor} != IR({pinfo.num_params})"
                )
            src_bytes = sum(s.byte_size for s in sources)
            if src_bytes > 0 and pinfo.byte_size != src_bytes:
                violations.append(
                    f"{full_name}: fused byte_size mismatch IR={pinfo.byte_size} vs safetensors={src_bytes}"
                )
            for s in sources:
                covered_ckpt_keys.add(s.name)
                for aux in ckpt_meta.lookup_aux_tensors(s.name, primary_name=s.name):
                    covered_ckpt_keys.add(aux.name)

    # Also verify persistent buffers on `model` (e.g. DeepSeek-V3/Ergo `e_score_correction_bias`)
    if model is not None:
        for mod_name, mod in model.named_modules():
            non_p = getattr(mod, "_non_persistent_buffers_set", set())
            for bname, buf in mod.named_buffers(recurse=False):
                if buf is None or bname in non_p:
                    continue
                full_b = f"{mod_name}.{bname}" if mod_name else bname
                tmeta = ckpt_meta.lookup(full_b)
                if tmeta is None:
                    conv_b = ckpt_meta.lookup_converted_primaries(full_b)
                    if len(conv_b) == 1:
                        tmeta = conv_b[0][0]
                if tmeta is None:
                    continue
                covered_ckpt_keys.add(tmeta.name)
                if list(buf.shape) != tmeta.shape:
                    violations.append(
                        f"{full_b} (persistent buffer): shape mismatch model={list(buf.shape)} vs safetensors={tmeta.shape}"
                    )
                expected_st = TORCH_TO_STORAGE_DTYPE.get(normalize_torch_dtype_str(buf.dtype))
                if expected_st and expected_st != tmeta.dtype:
                    violations.append(
                        f"{full_b} (persistent buffer): dtype mismatch model={expected_st} vs safetensors={tmeta.dtype}"
                    )

    # Check for orphan checkpoint tensors in probed shards
    for ckpt_key in ckpt_meta.tensors:
        if ckpt_key not in covered_ckpt_keys:
            violations.append(f"{ckpt_key}: orphan safetensors tensor not mapped to any IR parameter, aux tensor, or buffer")

    return ValidationCheck(
        name="checkpoint_weight_parity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"100% safetensors shape & dtype parity across {verified_count} parameter(s) ({len(covered_ckpt_keys)} checkpoint tensors)"
            if not violations
            else f"{len(violations)} safetensors checkpoint parity violation(s)"
        ),
        details=violations[:25],
    )


def _check_meta_activation_parity(
    ir: ModelIR,
    ref_trace: RawTrace | None,
) -> ValidationCheck:
    """Verify 100% shape & dtype parity for every activation tensor against a reference meta run at (B, S)."""
    if ir.model.trace_mode != "meta_dynamic" or ref_trace is None:
        return ValidationCheck(
            name="meta_activation_parity",
            passed=True,
            severity="info",
            summary="Skipped (no reference meta trace)",
        )

    violations: list[str] = []
    index = ir.node_index()
    ref_mods = {m.event_id: m for m in ref_trace.modules}
    checked_tensors = 0

    # 1. Root inputs & outputs
    ref_in_by_name = {(sp.name or "input").split(".")[0]: sp for sp in ref_trace.root_inputs}
    ref_out_by_name = {(sp.name or "output"): sp for sp in ref_trace.root_outputs}
    for n in ir.nodes:
        if n.kind != "io":
            continue
        if n.id.startswith("input.") and n.outputs:
            ref_sp = ref_in_by_name.get(n.label)
            if ref_sp is not None:
                checked_tensors += 1
                ir_sp = n.outputs[0]
                if ir_sp.shape != ref_sp.shape or ir_sp.dtype != ref_sp.dtype:
                    violations.append(
                        f"{n.id}: root input mismatch IR=({ir_sp.shape}, {ir_sp.dtype}) vs meta=({ref_sp.shape}, {ref_sp.dtype})"
                    )
        elif n.id.startswith("output.") and n.inputs:
            ref_sp = ref_out_by_name.get(n.label)
            if ref_sp is None and ref_trace.root_outputs:
                ref_sp = ref_trace.root_outputs[0]
            if ref_sp is not None:
                checked_tensors += 1
                ir_sp = n.inputs[0]
                if ir_sp.shape != ref_sp.shape or ir_sp.dtype != ref_sp.dtype:
                    violations.append(
                        f"{n.id}: root output mismatch IR=({ir_sp.shape}, {ir_sp.dtype}) vs meta=({ref_sp.shape}, {ref_sp.dtype})"
                    )

    # 2. Every module node & repeat node
    for n in ir.nodes:
        if n.kind == "module" and n.id in ref_mods:
            rm = ref_mods[n.id]
            ir_outs = [(sp.shape, sp.dtype) for sp in n.outputs]
            rf_outs = [(sp.shape, sp.dtype) for sp in rm.outputs]
            checked_tensors += len(rf_outs)
            if ir_outs != rf_outs:
                violations.append(f"{n.id}: module output mismatch IR={ir_outs} vs meta={rf_outs}")
            # Containers may have external_needed_inputs appended after original forward args
            ir_ins = [(sp.shape, sp.dtype) for sp in n.inputs[: len(rm.inputs)]]
            rf_ins = [(sp.shape, sp.dtype) for sp in rm.inputs]
            checked_tensors += len(rf_ins)
            if ir_ins != rf_ins:
                violations.append(f"{n.id}: module input mismatch IR={ir_ins} vs meta={rf_ins}")
        elif n.kind == "repeat" and n.repeat_indices and n.module_path:
            prefix = n.module_path.split("[", 1)[0]
            first_rm = ref_mods.get(f"{prefix}.{n.repeat_indices[0]}")
            last_rm = ref_mods.get(f"{prefix}.{n.repeat_indices[-1]}")
            if first_rm is not None:
                ir_ins = [(sp.shape, sp.dtype) for sp in n.inputs[: len(first_rm.inputs)]]
                rf_ins = [(sp.shape, sp.dtype) for sp in first_rm.inputs]
                checked_tensors += len(rf_ins)
                if ir_ins != rf_ins:
                    violations.append(f"{n.id}: repeat input mismatch IR={ir_ins} vs meta={rf_ins}")
            if last_rm is not None:
                ir_outs = [(sp.shape, sp.dtype) for sp in n.outputs]
                rf_outs = [(sp.shape, sp.dtype) for sp in last_rm.outputs]
                checked_tensors += len(rf_outs)
                if ir_outs != rf_outs:
                    violations.append(f"{n.id}: repeat output mismatch IR={ir_outs} vs meta={rf_outs}")

    # 3. Every visible non-plumbing op node (aligned across ALL ops in creation order per parent)
    ref_ops_buckets: dict[tuple[str | None, str], list] = defaultdict(list)
    for rop in ref_trace.ops:
        ref_ops_buckets[(rop.parent_event_id, rop.op_name)].append(rop)

    def _canonical_ref_parent(parent_id: str | None) -> str | None:
        if not parent_id:
            return None
        pn = index.get(parent_id)
        if pn is not None and pn.kind == "repeat" and pn.repeat_indices and pn.module_path:
            prefix = pn.module_path.split("[", 1)[0]
            return f"{prefix}.{pn.repeat_indices[0]}"
        return parent_id

    def _op_order_key(node: GraphNode) -> int:
        if node.id.startswith("op_"):
            try:
                return int(node.id.split("_", 1)[1])
            except ValueError:
                pass
        return 0

    ir_ops_sorted = sorted([n for n in ir.nodes if n.kind == "op"], key=_op_order_key)
    bucket_cursor: dict[tuple[str | None, str], int] = defaultdict(int)
    for n in ir_ops_sorted:
        ref_parent = _canonical_ref_parent(n.parent_id)
        key = (ref_parent, n.op_name or "")
        idx = bucket_cursor[key]
        bucket_cursor[key] = idx + 1
        bucket = ref_ops_buckets.get(key)
        if n.is_plumbing or not bucket or idx >= len(bucket):
            continue
        rop = bucket[idx]
        ir_ins = [(sp.shape, sp.dtype) for sp in n.inputs]
        rf_ins = [(sp.shape, sp.dtype) for sp in rop.inputs]
        checked_tensors += len(rf_ins)
        if ir_ins != rf_ins:
            violations.append(
                f"{n.id} ({n.op_name} in {n.parent_id}): op input mismatch IR={ir_ins} vs meta={rf_ins}"
            )
        ir_outs = [(sp.shape, sp.dtype) for sp in n.outputs]
        rf_outs = [(sp.shape, sp.dtype) for sp in rop.outputs]
        checked_tensors += len(rf_outs)
        if ir_outs != rf_outs:
            violations.append(
                f"{n.id} ({n.op_name} in {n.parent_id}): op output mismatch IR={ir_outs} vs meta={rf_outs}"
            )

    # 4. Edge-to-TensorSpec shape & dtype consistency
    spec_by_node_tid: dict[tuple[str, str], tuple[list[int], str]] = {}
    for n in ir.nodes:
        for sp in list(n.inputs) + list(n.outputs):
            spec_by_node_tid[(n.id, sp.tensor_id)] = (sp.shape, sp.dtype)
    for e in ir.edges:
        if e.kind == "tied_weight" or not e.tensor_id or not e.shape:
            continue
        for endpoint in (e.source, e.target):
            ref = spec_by_node_tid.get((endpoint, e.tensor_id))
            if ref is not None:
                if e.shape != ref[0] or (e.dtype and e.dtype != ref[1]):
                    violations.append(
                        f"edge {e.id} ({e.source}->{e.target}): ({e.shape}, {e.dtype}) != node spec ({ref[0]}, {ref[1]})"
                    )
                break

    return ValidationCheck(
        name="meta_activation_parity",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            f"100% shape & dtype parity across {checked_tensors} activation tensor(s) at (B={ir.model.batch_size}, S={ir.model.seq_len})"
            if not violations
            else f"{len(violations)} activation parity violation(s) at (B={ir.model.batch_size}, S={ir.model.seq_len})"
        ),
        details=violations[:25],
    )


def _check_no_param_leaked_as_activation(
    ir: ModelIR,
    raw_trace: RawTrace | None,
) -> ValidationCheck:
    """Ensure no parameter tensor (or view/cast of one) ever appears in any visible node's `inputs`."""
    param_tids = raw_trace.param_origin_tensor_ids if raw_trace is not None else {}
    violations: list[str] = []
    for n in ir.nodes:
        if n.is_plumbing or n.kind == "param":
            continue
        for sp in n.inputs:
            if sp.role == "weight":
                violations.append(f"{n.id} ({n.label}): input '{sp.name}' has role='weight'")
            elif sp.tensor_id in param_tids:
                violations.append(
                    f"{n.id} ({n.label}): parameter {param_tids[sp.tensor_id]} leaked into inputs as {sp.tensor_id} ({sp.shape} {sp.dtype})"
                )
    return ValidationCheck(
        name="no_param_leaked_as_activation",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "0 leaked parameter tensors in node activation inputs"
            if not violations
            else f"{len(violations)} leaked weight-as-activation violation(s)"
        ),
        details=violations[:25],
    )


_ALWAYS_WEIGHTED_OPS = {
    "grouped_mm",
    "_grouped_mm",
    "linear",
    "conv1d",
    "conv2d",
    "embedding",
    "_scaled_mm",
}


def _check_weighted_ops_have_params(
    ir: ModelIR,
    raw_trace: RawTrace | None,
) -> ValidationCheck:
    """Every visible weighted compute op must own its parameters and report non-zero weight bytes."""
    raw_ops = {op.event_id: op for op in raw_trace.ops} if raw_trace is not None else {}
    index = ir.node_index()
    violations: list[str] = []

    for n in ir.nodes:
        if n.kind != "op" or n.is_plumbing:
            continue
        op_low = (n.op_name or "").lower()
        raw_op = raw_ops.get(n.id)
        consumed_pnames = {pin.name for pin in raw_op.param_inputs} if raw_op is not None else set()

        must_own = op_low in _ALWAYS_WEIGHTED_OPS
        if not must_own and consumed_pnames:
            # Allow multi-consumer container params (e.g. ErgoResidualGate sigmoid + softplus) to remain on parent
            parent = index.parent_of(n)
            parent_pnames = {p.name for p in parent.parameters} if parent is not None else set()
            if not consumed_pnames.issubset(parent_pnames):
                must_own = True

        if not must_own:
            continue

        if not n.parameters:
            violations.append(f"{n.id} ({n.label}, op={n.op_name}): weighted op has 0 attached parameters")
            continue
        all_tied = all(p.tied_to is not None for p in n.parameters)
        if not all_tied and n.metrics.weight_bytes <= 0:
            violations.append(f"{n.id} ({n.label}): owned weight_bytes=0 despite {len(n.parameters)} parameter(s)")
        if n.metrics.active_weight_bytes <= 0:
            violations.append(f"{n.id} ({n.label}): active_weight_bytes=0")

    return ValidationCheck(
        name="weighted_op_has_params",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "All visible weighted compute ops own authentic parameters & weight bytes"
            if not violations
            else f"{len(violations)} weighted op attribution violation(s)"
        ),
        details=violations[:25],
    )


def _check_no_container_param_shadowing(
    ir: ModelIR,
    raw_trace: RawTrace | None,
) -> ValidationCheck:
    """Containers must not shadow parameters consumed unambiguously by a single visible child compute op."""
    if raw_trace is None:
        return ValidationCheck(
            name="no_container_param_shadowing",
            passed=True,
            severity="info",
            summary="Skipped (no raw trace)",
        )
    raw_ops = {op.event_id: op for op in raw_trace.ops}
    index = ir.node_index()
    violations: list[str] = []

    for n in ir.nodes:
        if not n.children or not n.parameters:
            continue
        consumers_by_pname: dict[str, list[str]] = defaultdict(list)
        for cn in index.children_of(n):
            if cn.kind != "op" or cn.is_plumbing:
                continue
            rop = raw_ops.get(cn.id)
            if rop is None:
                continue
            for pname in {pin.name for pin in rop.param_inputs}:
                consumers_by_pname[pname].append(cn.id)
        for p in n.parameters:
            consumers = consumers_by_pname.get(p.name, [])
            if len(consumers) == 1:
                violations.append(
                    f"{n.id} ({n.label}): shadows parameter '{p.name}' consumed solely by child op {consumers[0]}"
                )

    return ValidationCheck(
        name="no_container_param_shadowing",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "0 container-shadowed parameters"
            if not violations
            else f"{len(violations)} container parameter shadowing violation(s)"
        ),
        details=violations[:25],
    )


def _check_named_multi_input_ops(ir: ModelIR) -> ValidationCheck:
    """Every visible non-plumbing node with >=2 inputs must have a non-empty name on every input."""
    violations: list[str] = []
    for n in ir.nodes:
        if n.is_plumbing or n.kind in ("io", "param"):
            continue
        if len(n.inputs) < 2:
            continue
        unnamed = [i for i, sp in enumerate(n.inputs) if not (sp.name and sp.name.strip())]
        if unnamed:
            violations.append(
                f"{n.id} ({n.label}, kind={n.kind}): unnamed input(s) at index {unnamed}"
            )
    return ValidationCheck(
        name="named_multi_input_ops",
        passed=len(violations) == 0,
        severity="error",
        summary=(
            "All multi-input visible nodes carry named input arguments"
            if not violations
            else f"{len(violations)} multi-input node(s) with unnamed inputs"
        ),
        details=violations[:25],
    )


def validate_ir(
    ir: ModelIR,
    model: torch.nn.Module | None = None,
    ckpt_meta: CheckpointMetadata | None = None,
    ref_trace: RawTrace | None = None,
    raw_trace: RawTrace | None = None,
) -> ValidationReport:
    """Run all faithfulness & parity invariant checks on `ir` and return a structured ValidationReport."""
    checks = [
        _check_no_hanging_nodes(ir),
        _check_param_accounting(ir, model),
        _check_model_param_parity(ir, model),
        _check_checkpoint_weight_parity(ir, model, ckpt_meta),
        _check_meta_activation_parity(ir, ref_trace),
        _check_packing_byte_accounting(ir),
        _check_no_param_leaked_as_activation(ir, raw_trace),
        _check_weighted_ops_have_params(ir, raw_trace),
        _check_no_container_param_shadowing(ir, raw_trace),
        _check_named_multi_input_ops(ir),
        _check_symbolic_shapes(ir),
        _check_source_refs(ir),
        _check_repeat_folding(ir),
    ]
    passed = all(c.passed or c.severity != "error" for c in checks)
    return ValidationReport(passed=passed, checks=checks)
