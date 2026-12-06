"""Declarative post-comm runtime fusion pass & boundary HBM traffic derivation.

Law 4 (docs/architecture-principles.md):
- Runs AFTER collective materialization so `allreduce_fused_rmsnorm` matches natively.
- Guarantees 100% owned weight-byte conservation across every fusion rewrite.
- Boundary activation HBM traffic is derived from the live post-fusion ops' inputs/outputs,
  never by subtracting eliminated intermediates from eager counts.
"""

from __future__ import annotations

from typing import Literal, cast

from ..schema import GemmSpec
from .engine_policy import EnginePolicy, FusionRuleSpec
from .ir import (
    AxisTerm,
    ExecOp,
    ExecutionProgram,
    FusionRecord,
    OpRole,
    StageBlock,
    TensorDesc,
)


def _matches_role_token(op: ExecOp, token: str) -> bool:
    if token == "norm":
        return op.kind == "norm"
    if token == "comm":
        return op.kind == "comm" and op.comm is not None and op.comm.comm_op == "all_reduce"
    return op.role == token


def _apply_horizontal_gemm_fusion(
    stage: StageBlock,
    rule: FusionRuleSpec,
    fusions: list[FusionRecord],
) -> StageBlock:
    """Merge sibling horizontal GEMMs sharing the same input width (e.g. Q+K+V, Gate+Up)."""
    want = list(rule.roles)
    if len(want) < 2:
        return stage

    matched_indices: list[int] = []
    seen_roles: set[str] = set()
    for idx, op in enumerate(stage.ops):
        if op.kind == "gemm" and op.gemm is not None and op.role in want and op.role not in seen_roles:
            matched_indices.append(idx)
            seen_roles.add(op.role)

    if len(seen_roles) != len(want):
        return stage

    matched_ops = [stage.ops[i] for i in matched_indices]
    # All siblings must share K and batch_scale_den and copy_count
    k_vals = {op.gemm.k for op in matched_ops if op.gemm is not None}
    b_dens = {op.batch_scale_den for op in matched_ops}
    if len(k_vals) != 1 or len(b_dens) != 1:
        return stage

    k_dim = next(iter(k_vals))
    total_n = sum(op.gemm.n for op in matched_ops if op.gemm is not None)
    all_weights = tuple(w for op in matched_ops for w in op.weights)
    all_origins = tuple(dict.fromkeys(oid for op in matched_ops for oid in op.origin_node_ids))
    absorbed_ids = tuple(op.exec_op_id for op in matched_ops)
    first = matched_ops[0]
    out_dtype = first.outputs[0].dtype if first.outputs else first.compute_dtype

    fused_id = f"{stage.stage_id}.fused.{rule.name}"
    fused_op = ExecOp(
        exec_op_id=fused_id,
        display_label=rule.target_label or rule.name,
        origin_node_ids=all_origins,
        kind="gemm",
        role=cast(OpRole, rule.target_role or first.role),
        # Shared single input read (saves (N-1) redundant activation HBM reads!)
        inputs=first.inputs[:1],
        outputs=(
            TensorDesc(
                tensor_id=f"{fused_id}_out",
                axes=(
                    AxisTerm(symbol="T"),
                    AxisTerm(symbol="const", static_size=max(1, total_n)),
                ),
                dtype=out_dtype,
            ),
        ),
        weights=all_weights,
        gemm=GemmSpec(
            name=rule.name,
            op="linear",
            m_expr="B*S",
            k=k_dim,
            n=total_n,
            groups=1,
            active_groups=1,
            dtype=first.compute_dtype,
        ),
        compute_dtype=first.compute_dtype,
        flops_per_token=sum(op.flops_per_token for op in matched_ops),
        batch_scale_den=first.batch_scale_den,
        copy_count=first.copy_count,
        fused_from=absorbed_ids,
        fusion_rule=rule.name,
    )

    first_idx = matched_indices[0]
    remove_set = set(matched_indices)
    new_ops: list[ExecOp] = []
    for idx, op in enumerate(stage.ops):
        if idx == first_idx:
            new_ops.append(fused_op)
        elif idx not in remove_set:
            new_ops.append(op)

    fusions.append(
        FusionRecord(
            fused_op_id=fused_id,
            rule_name=rule.name,
            absorbed_op_ids=absorbed_ids,
            stage_id=stage.stage_id,
            note=rule.note,
        )
    )
    return stage.model_copy(update={"ops": new_ops})


def _apply_sequence_fusion(
    stage: StageBlock,
    rule: FusionRuleSpec,
    fusions: list[FusionRecord],
) -> StageBlock:
    """Collapse contiguous op sequences matching `rule.roles`, eliminating intermediate HBM traffic."""
    pat = rule.roles
    n = len(pat)
    if n < 2:
        return stage

    ops = list(stage.ops)
    out_ops: list[ExecOp] = []
    i = 0
    match_idx = 0
    while i < len(ops):
        if i + n <= len(ops) and all(_matches_role_token(ops[i + j], pat[j]) for j in range(n)):
            seg = ops[i : i + n]
            match_idx += 1
            fused_id = f"{stage.stage_id}.fused.{rule.name}_{match_idx}"
            absorbed_ids = tuple(op.exec_op_id for op in seg)
            all_origins = tuple(dict.fromkeys(oid for op in seg for oid in op.origin_node_ids))
            all_weights = tuple(w for op in seg for w in op.weights)

            # Determine dominant op for GEMM/comm attributes
            gemm_op = next((op for op in seg if op.gemm is not None), None)
            comm_op = next((op for op in seg if op.comm is not None), None)
            first = seg[0]
            last = seg[-1]

            # Boundary inputs = first op's inputs (or first non-comm op's inputs); boundary outputs = last op's outputs
            boundary_in = first.inputs if first.inputs else next((o.inputs for o in seg if o.inputs), ())
            boundary_out = last.outputs if last.outputs else next((o.outputs for o in reversed(seg) if o.outputs), ())

            # If this fuses AllReduce + Add + RMSNorm, preserve comm payload while absorbing norm/add HBM trips
            if comm_op is not None:
                fused_op = ExecOp(
                    exec_op_id=fused_id,
                    display_label="AllReduce + Add + RMSNorm",
                    origin_node_ids=all_origins,
                    kind="comm",
                    role="comm",
                    inputs=boundary_in,
                    outputs=boundary_out,
                    weights=all_weights,
                    comm=comm_op.comm,
                    compute_dtype=last.compute_dtype,
                    flops_per_token=sum(o.flops_per_token for o in seg),
                    batch_scale_den=last.batch_scale_den,
                    copy_count=last.copy_count,
                    fused_from=absorbed_ids,
                    fusion_rule=rule.name,
                )
            elif gemm_op is not None:
                fused_op = ExecOp(
                    exec_op_id=fused_id,
                    display_label=f"{gemm_op.display_label} + {last.display_label}",
                    origin_node_ids=all_origins,
                    kind=gemm_op.kind,
                    role=gemm_op.role,
                    inputs=gemm_op.inputs,
                    outputs=boundary_out,
                    weights=all_weights,
                    gemm=gemm_op.gemm,
                    compute_dtype=gemm_op.compute_dtype,
                    flops_per_token=sum(o.flops_per_token for o in seg),
                    batch_scale_den=gemm_op.batch_scale_den,
                    moe_token_scale=gemm_op.moe_token_scale,
                    copy_count=gemm_op.copy_count,
                    fused_from=absorbed_ids,
                    fusion_rule=rule.name,
                )
            else:
                fused_op = ExecOp(
                    exec_op_id=fused_id,
                    display_label=" + ".join(o.display_label for o in seg),
                    origin_node_ids=all_origins,
                    kind=last.kind,
                    role=last.role,
                    inputs=boundary_in,
                    outputs=boundary_out,
                    weights=all_weights,
                    compute_dtype=last.compute_dtype,
                    flops_per_token=sum(o.flops_per_token for o in seg),
                    batch_scale_den=last.batch_scale_den,
                    copy_count=last.copy_count,
                    fused_from=absorbed_ids,
                    fusion_rule=rule.name,
                )

            out_ops.append(fused_op)
            fusions.append(
                FusionRecord(
                    fused_op_id=fused_id,
                    rule_name=rule.name,
                    absorbed_op_ids=absorbed_ids,
                    stage_id=stage.stage_id,
                    note=rule.note,
                )
            )
            i += n
        else:
            out_ops.append(ops[i])
            i += 1

    # Cross-layer wrap-around seam for repeated decoder layers:
    # tail [comm, residual_add] or [residual_add] fuses into next layer's head [norm]
    if (
        stage.repeat_count >= 2
        and len(out_ops) >= n
        and pat[-1] == "norm"
        and _matches_role_token(out_ops[0], pat[-1])
        and all(_matches_role_token(out_ops[-(n - 1) + j], pat[j]) for j in range(n - 1))
    ):
        tail_seg = out_ops[-(n - 1) :]
        head_norm = out_ops[0]
        seg = [*tail_seg, head_norm]
        match_idx += 1
        fused_id = f"{stage.stage_id}.fused.{rule.name}_seam"
        absorbed_ids = tuple(op.exec_op_id for op in seg)
        all_origins = tuple(dict.fromkeys(oid for op in seg for oid in op.origin_node_ids))
        all_weights = tuple(w for op in seg for w in op.weights)
        comm_op = next((op for op in seg if op.comm is not None), None)
        boundary_in = tail_seg[0].inputs if tail_seg[0].inputs else head_norm.inputs
        boundary_out = head_norm.outputs
        if comm_op is not None:
            seam_op = ExecOp(
                exec_op_id=fused_id,
                display_label="AllReduce + Add + RMSNorm (Seam)",
                origin_node_ids=all_origins,
                kind="comm",
                role="comm",
                inputs=boundary_in,
                outputs=boundary_out,
                weights=all_weights,
                comm=comm_op.comm,
                compute_dtype=head_norm.compute_dtype,
                flops_per_token=sum(o.flops_per_token for o in seg),
                batch_scale_den=head_norm.batch_scale_den,
                copy_count=head_norm.copy_count,
                fused_from=absorbed_ids,
                fusion_rule=rule.name,
            )
        else:
            seam_op = ExecOp(
                exec_op_id=fused_id,
                display_label="Add + RMSNorm (Seam)",
                origin_node_ids=all_origins,
                kind="norm",
                role=head_norm.role,
                inputs=boundary_in,
                outputs=boundary_out,
                weights=all_weights,
                compute_dtype=head_norm.compute_dtype,
                flops_per_token=sum(o.flops_per_token for o in seg),
                batch_scale_den=head_norm.batch_scale_den,
                copy_count=head_norm.copy_count,
                fused_from=absorbed_ids,
                fusion_rule=rule.name,
            )
        out_ops = [seam_op, *out_ops[1 : -(n - 1)]]
        fusions.append(
            FusionRecord(
                fused_op_id=fused_id,
                rule_name=rule.name,
                absorbed_op_ids=absorbed_ids,
                stage_id=stage.stage_id,
                note=f"{rule.note} (cross-layer residual seam)",
            )
        )

    return stage.model_copy(update={"ops": out_ops})


def _apply_flash_attention(
    stage: StageBlock,
    rule: FusionRuleSpec,
    fusions: list[FusionRecord],
) -> StageBlock:
    """Rewrite eager attention core to tiled FlashAttention (eliminating O(S^2) score HBM)."""
    new_ops: list[ExecOp] = []
    changed = False
    for op in stage.ops:
        if op.kind == "attention" and op.cache is not None and op.cache.eager_materializes_scores:
            changed = True
            new_cache = op.cache.model_copy(update={"eager_materializes_scores": False})
            new_op = op.model_copy(
                update={
                    "display_label": f"Flash{op.cache.attn_kind.upper()}",
                    "cache": new_cache,
                    "fused_from": (op.exec_op_id,),
                    "fusion_rule": rule.name,
                }
            )
            new_ops.append(new_op)
            fusions.append(
                FusionRecord(
                    fused_op_id=new_op.exec_op_id,
                    rule_name=rule.name,
                    absorbed_op_ids=(op.exec_op_id,),
                    stage_id=stage.stage_id,
                    note=rule.note,
                )
            )
        else:
            new_ops.append(op)
    return stage.model_copy(update={"ops": new_ops}) if changed else stage


def _apply_mla_decode_absorption(
    stage: StageBlock,
    rule: FusionRuleSpec,
    fusions: list[FusionRecord],
) -> StageBlock:
    """Absorb MLA `kv_b_proj` into Q/O projections during decode (vLLM FlashMLA absorbed mode).

    Preserves `kv_b_proj` owned weights for 100% resident weight-byte conservation while
    marking MLA attention as absorbed (reads compressed latent directly, eliminates
    separate KV decompression activation traffic).
    """
    attn_idx = next(
        (
            i
            for i, op in enumerate(stage.ops)
            if op.kind == "attention"
            and op.cache is not None
            and op.cache.attn_kind in ("mla", "sparse")
            and op.cache.mla_kv_lora_rank > 0
            and not op.cache.mla_absorbed
        ),
        None,
    )
    kv_b_idx = next((i for i, op in enumerate(stage.ops) if op.role == "attn_kv_b"), None)
    if attn_idx is None or kv_b_idx is None:
        return stage

    attn_op = stage.ops[attn_idx]
    kv_b_op = stage.ops[kv_b_idx]
    assert attn_op.cache is not None
    c = attn_op.cache

    # Absorbed MLA decode: Q_nope projects into kv_lora_rank (d_c), attends directly against
    # cached latent [Rkv + Rqk], then projects V back using kv_b_proj's V half.
    # Flops per pair in absorbed form: 2 * H * (Rkv + Rqk + Rkv) ≈ 2 * H * (2*Rkv + Rqk)
    absorbed_qcoeff = float(2 * max(1, c.mla_num_heads) * (2 * c.mla_kv_lora_rank + c.mla_qk_rope_head_dim))
    new_cache = c.model_copy(
        update={
            "mla_absorbed": True,
            "flops_per_pair": absorbed_qcoeff if absorbed_qcoeff > 0 else c.flops_per_pair,
        }
    )
    # Keep kv_b_proj weights attached to absorbed attention op so resident HBM & weight reads stay conserved
    absorbed_op = attn_op.model_copy(
        update={
            "display_label": "FlashMLA (Absorbed Decode)",
            "origin_node_ids": tuple(dict.fromkeys((*attn_op.origin_node_ids, *kv_b_op.origin_node_ids))),
            "weights": (*attn_op.weights, *kv_b_op.weights),
            "cache": new_cache,
            "fused_from": (kv_b_op.exec_op_id, attn_op.exec_op_id),
            "fusion_rule": rule.name,
        }
    )

    new_ops: list[ExecOp] = []
    for i, op in enumerate(stage.ops):
        if i == kv_b_idx:
            continue
        if i == attn_idx:
            new_ops.append(absorbed_op)
        else:
            new_ops.append(op)

    fusions.append(
        FusionRecord(
            fused_op_id=absorbed_op.exec_op_id,
            rule_name=rule.name,
            absorbed_op_ids=(kv_b_op.exec_op_id, attn_op.exec_op_id),
            stage_id=stage.stage_id,
            note=rule.note,
        )
    )
    return stage.model_copy(update={"ops": new_ops})


def apply_fusion(
    program: ExecutionProgram,
    policy: EnginePolicy,
    *,
    phase: Literal["prefill", "decode"] = "decode",
) -> tuple[ExecutionProgram, list[FusionRecord]]:
    """Apply an EnginePolicy's declarative fusion rules to an ExecutionProgram."""
    if not policy.fusion.rules:
        return program, []

    fusions: list[FusionRecord] = []
    new_stages: list[StageBlock] = []
    for stage in program.stages:
        cur = stage
        for rule in policy.fusion.rules:
            if phase not in rule.phases:
                continue
            if rule.kind == "horizontal_gemm":
                cur = _apply_horizontal_gemm_fusion(cur, rule, fusions)
            elif rule.kind == "sequence":
                cur = _apply_sequence_fusion(cur, rule, fusions)
            elif rule.kind == "attn_tile":
                cur = _apply_flash_attention(cur, rule, fusions)
            elif rule.kind == "mla_absorb":
                cur = _apply_mla_decode_absorption(cur, rule, fusions)
        new_stages.append(cur)

    return program.model_copy(update={"stages": new_stages}), fusions
