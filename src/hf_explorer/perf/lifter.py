"""Deterministic ModelIR v2.0 -> ExecutionProgram (Layer-1) lifter.

Law 1 & 2 (docs/architecture-principles.md):
- Reads immutable ModelIR via `ir.node_index()`; never mutates it.
- Never imports `torch` or `transformers`.
- Guarantees 100% owned weight-byte conservation against `ir.model.total_weight_bytes`.
"""

from __future__ import annotations

from typing import Any, Literal

from ..schema import GemmSpec, GraphIndex, GraphNode, ModelIR, ParameterInfo
from .ir import (
    AttnKind,
    AxisTerm,
    CacheContract,
    ExecOp,
    ExecutionProgram,
    OpKind,
    OpRole,
    StageBlock,
    TensorDesc,
    WeightRef,
)


def _cfg_get(cfg: dict[str, Any], *keys: str) -> Any:
    """Safely lookup config keys across top-level and `text_config`."""
    sources: list[dict[str, Any]] = []
    if isinstance(cfg.get("text_config"), dict):
        sources.append(cfg["text_config"])
    sources.append(cfg)
    for src in sources:
        for k in keys:
            val = src.get(k)
            if val is not None:
                return val
    return None


def _extract_named_dims(ir: ModelIR) -> dict[str, int]:
    dims: dict[str, int] = {}
    for ax in ir.model.named_axes:
        if ax.symbol not in ("B", "S", "KV") and ax.value > 0:
            dims[ax.symbol] = int(ax.value)
    cfg = ir.model.config or {}
    extra_keys = {
        "n_group": ("n_group",),
        "topk_group": ("topk_group",),
        "Rkv": ("kv_lora_rank",),
        "Rqk": ("qk_rope_head_dim",),
        "Dnope": ("qk_nope_head_dim",),
        "Dv": ("v_head_dim",),
        "H_idx": ("index_n_heads", "indexer_num_heads", "dsa_num_heads"),
        "max_context": ("max_position_embeddings", "max_seq_len"),
        "sparse_topk": ("index_topk", "dsa_topk", "topk_keys"),
    }
    for sym, keys in extra_keys.items():
        if sym in dims:
            continue
        val = _cfg_get(cfg, *keys)
        if isinstance(val, int) and val > 0:
            dims[sym] = val
    if "Hkv" not in dims and "H" in dims:
        dims["Hkv"] = dims["H"]
    if "Dh" not in dims and "D" in dims and "H" in dims and dims["H"] > 0:
        dims["Dh"] = dims["D"] // dims["H"]
    return dims


def _classify_linear_role(
    node: GraphNode,
    parent_role_ctx: str,
    is_moe_experts: bool = False,
    is_shared_experts: bool = False,
) -> OpRole:
    path = (node.module_path or "").lower()
    label = (node.label or "").lower()
    last = path.rsplit(".", 1)[-1] if path else label

    if "indexer" in path:
        return "attn_indexer"
    if "lm_head" in path or node.family == "output":
        return "lm_head"

    if is_moe_experts or node.op_name == "grouped_mm":
        if "down" in last or "down" in label or "w2" in last:
            return "moe_down"
        if "gate_up" in last or "gate_up" in label or "w13" in last:
            return "moe_gate_up"
        if "gate" in last or "w1" in last:
            return "moe_gate"
        if "up" in last or "w3" in last:
            return "moe_up"
        return "moe_gate_up"

    if is_shared_experts or "shared_expert" in path:
        if "down" in last or "w2" in last:
            return "moe_shared_down"
        if "gate_up" in last:
            return "moe_shared_gate_up"
        if "gate" in last:
            return "moe_shared_gate"
        if "up" in last:
            return "moe_shared_up"
        return "moe_shared_gate_up"

    if parent_role_ctx == "attention" or "attn" in path:
        if "qkv" in last:
            return "attn_qkv"
        if "q_a_proj" in last:
            return "attn_q_a"
        if "q_b_proj" in last:
            return "attn_q_b"
        if "kv_a_proj" in last or last == "kv_proj":
            return "attn_kv_a"
        if "kv_b_proj" in last:
            return "attn_kv_b"
        if last in ("q_proj", "query", "wq") or label == "q":
            return "attn_q"
        if last in ("k_proj", "key", "wk") or label == "k":
            return "attn_k"
        if last in ("v_proj", "value", "wv") or label == "v":
            return "attn_v"
        if last in ("o_proj", "out_proj", "wo", "o_a_proj", "o_b_proj", "dense") or label == "out":
            return "attn_out"

    if parent_role_ctx == "ssm" or "mamba" in path or "ssm" in path or "linear_attn" in path:
        if "in_proj" in last or "qkv" in last:
            return "ssm_in_proj"
        if "out_proj" in last or "o_proj" in last:
            return "ssm_out_proj"

    if parent_role_ctx == "moe" and ("gate" in last or "router" in last):
        return "moe_router"

    if parent_role_ctx in ("ffn", "moe") or "mlp" in path or "ffn" in path:
        if "gate_up" in last or "w13" in last:
            return "ffn_gate_up"
        if "gate" in last or "w1" in last or "fc1" in last:
            return "ffn_gate"
        if "up" in last or "w3" in last:
            return "ffn_up"
        if "down" in last or "w2" in last or "fc2" in last:
            return "ffn_down"

    return "other"


def _classify_norm_role(node: GraphNode, in_layer: bool, seen_attn: bool) -> OpRole:
    path = (node.module_path or "").lower()
    if not in_layer:
        return "final_norm"
    if "input_layernorm" in path or "attn" in path or "q_a_layernorm" in path or "kv_a_layernorm" in path:
        return "attn_norm"
    if "post_attention" in path or "ffn" in path or "mlp" in path:
        return "ffn_norm"
    return "ffn_norm" if seen_attn else "attn_norm"


def _infer_attn_kind(node: GraphNode, dims: dict[str, int], ir: ModelIR) -> AttnKind:
    cfg = ir.model.config or {}
    if node.metrics.state_bytes_per_seq > 0 and node.metrics.kv_elems_per_token == 0:
        return "ssm"
    if dims.get("Rkv", 0) > 0 or _cfg_get(cfg, "kv_lora_rank"):
        if dims.get("sparse_topk", 0) > 0 or "dsa" in ir.model.display_name.lower():
            return "sparse"
        return "mla"
    if node.metrics.kv_window_size is not None and node.metrics.kv_window_size > 0:
        return "swa"
    if dims.get("sparse_topk", 0) > 0:
        return "sparse"
    h = dims.get("H", 0)
    hkv = dims.get("Hkv", h)
    if h > 0 and hkv > 0 and hkv < h:
        return "gqa"
    if node.metrics.flops_quadratic_coeff > 0 or node.metrics.kv_elems_per_token > 0:
        return "mha"
    return "none"


def _collect_subtree_params(node: GraphNode, idx: GraphIndex) -> list[ParameterInfo]:
    params: list[ParameterInfo] = list(node.parameters)
    for cid in node.children:
        child = idx.get(cid)
        if child is not None:
            params.extend(_collect_subtree_params(child, idx))
    return params


def _make_weight_refs(
    params: list[ParameterInfo],
    role: OpRole,
    expert_count: int = 1,
    active_experts: int = 1,
) -> tuple[WeightRef, ...]:
    refs: list[WeightRef] = []
    for p in params:
        shard_axes: tuple[str, ...] = ()
        if expert_count > 1:
            shard_axes = ("E", "Fe", "D") if role != "moe_down" else ("E", "D", "Fe")
        elif role in ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_q_b", "attn_kv_b"):
            shard_axes = ("H", "D")
        elif role in ("ffn_gate", "ffn_up", "ffn_gate_up", "moe_shared_gate", "moe_shared_up", "moe_shared_gate_up"):
            shard_axes = ("F", "D")
        elif role in ("attn_out", "ffn_down", "moe_shared_down"):
            shard_axes = ("D", "F")
        elif role in ("embed", "lm_head"):
            shard_axes = ("V", "D")
        refs.append(
            WeightRef(
                param_name=p.name,
                logical_shape=tuple(p.shape),
                logical_dtype=p.logical_dtype,
                total_bytes=p.total_bytes,
                aux_bytes=p.aux_bytes,
                is_tied=bool(p.tied_to),
                expert_count=expert_count,
                active_experts=active_experts,
                shard_axes=shard_axes,
            )
        )
    return tuple(refs)


def _tensor_desc_tokens_dim(tensor_id: str, width: int, dtype: str, width_sym: str = "const") -> TensorDesc:
    w_sym: Any = width_sym if width_sym in ("V", "D", "H", "Hkv", "Dh", "Rkv", "Rqk", "F", "Fe", "E", "K", "H_idx") else "const"
    return TensorDesc(
        tensor_id=tensor_id,
        axes=(
            AxisTerm(symbol="T"),
            AxisTerm(symbol=w_sym, static_size=max(1, int(width))),
        ),
        dtype=dtype,
    )


def _dominant_compute_dtype(weights: tuple[WeightRef, ...], fallback: str) -> str:
    """Choose the primary Tensor Core / Matrix Core compute dtype for an op."""
    if not weights:
        return fallback
    # Pick the largest weight's logical dtype
    largest = max(weights, key=lambda w: w.total_bytes)
    return largest.logical_dtype or fallback


def _extract_gemm_for_node(node: GraphNode) -> GemmSpec | None:
    if node.metrics.gemm_shapes:
        return node.metrics.gemm_shapes[0]
    # Infer GEMM from 2D linear parameter if ModelIR didn't record a GemmSpec
    for p in node.parameters:
        if len(p.shape) == 2 and p.shape[0] > 0 and p.shape[1] > 0:
            return GemmSpec(
                name=p.name,
                op="linear",
                m_expr="B*S",
                k=int(p.shape[1]),
                n=int(p.shape[0]),
                groups=1,
                active_groups=1,
                dtype=p.logical_dtype,
            )
    return None


def _estimate_node_width(node: GraphNode, default_d: int) -> int:
    for ts in node.outputs or node.inputs:
        if ts.shape and ts.shape[-1] > 0:
            return int(ts.shape[-1])
    for p in node.parameters:
        if p.shape and p.shape[-1] > 0:
            return int(p.shape[-1])
    return max(1, default_d)


class _LifterState:
    def __init__(self, ir: ModelIR, dims: dict[str, int]) -> None:
        self.ir = ir
        self.idx = ir.node_index()
        self.dims = dims
        self.act_dtype = ir.model.activation_dtype or "bfloat16"
        self.d_model = dims.get("D", 4096)
        self.op_counter = 0
        self.tensor_counter = 0
        self.warnings: list[str] = []

    def next_op_id(self, prefix: str) -> str:
        self.op_counter += 1
        return f"{prefix}_{self.op_counter}"

    def next_tid(self, prefix: str = "t") -> str:
        self.tensor_counter += 1
        return f"{prefix}_{self.tensor_counter}"

    def lift_stage_nodes(
        self,
        nodes: list[GraphNode],
        stage_prefix: str,
        in_layer: bool,
        claimed_params: set[str],
    ) -> list[ExecOp]:
        ops: list[ExecOp] = []
        last_tid = self.next_tid(f"{stage_prefix}_in")
        seen_attn = False

        def claim(params: list[ParameterInfo]) -> list[ParameterInfo]:
            out: list[ParameterInfo] = []
            for p in params:
                if p.name not in claimed_params:
                    claimed_params.add(p.name)
                    out.append(p)
            return out

        def emit_linear_node(
            node: GraphNode,
            parent_ctx: str,
            is_moe_experts: bool = False,
            is_shared_experts: bool = False,
            moe_e: int = 1,
            moe_k: int = 1,
            copy_mult: int = 1,
        ) -> None:
            nonlocal last_tid
            params = claim(_collect_subtree_params(node, self.idx))
            gemm = _extract_gemm_for_node(node)
            role = _classify_linear_role(
                node,
                parent_role_ctx=parent_ctx,
                is_moe_experts=is_moe_experts,
                is_shared_experts=is_shared_experts,
            )
            eff_e = moe_e if (is_moe_experts or (gemm and gemm.groups > 1)) else 1
            eff_k = moe_k if eff_e > 1 else 1
            if gemm and gemm.groups > 1:
                eff_e = gemm.groups
                eff_k = max(1, gemm.active_groups)

            weights = _make_weight_refs(params, role, expert_count=eff_e, active_experts=eff_k)
            k_dim = gemm.k if gemm else self.d_model
            n_dim = gemm.n if gemm else _estimate_node_width(node, self.d_model)
            kind: OpKind = "grouped_mm" if eff_e > 1 else "gemm"
            in_t = _tensor_desc_tokens_dim(last_tid, k_dim, self.act_dtype)
            out_tid = self.next_tid(role)
            out_t = _tensor_desc_tokens_dim(out_tid, n_dim, self.act_dtype)
            last_tid = out_tid

            compute_dt = _dominant_compute_dtype(weights, self.act_dtype)
            ops.append(
                ExecOp(
                    exec_op_id=self.next_op_id(f"{stage_prefix}.{role}"),
                    display_label=node.label or role,
                    origin_node_ids=(node.id,),
                    kind=kind,
                    role=role,
                    inputs=(in_t,),
                    outputs=(out_t,),
                    weights=weights,
                    gemm=gemm,
                    compute_dtype=compute_dt,
                    flops_per_token=float(node.metrics.flops_per_token),
                    copy_count=max(1, copy_mult * node.repeat_count),
                    sampled_last_token_in_prefill=(role == "lm_head"),
                )
            )

        def emit_attention_container(node: GraphNode, copy_mult: int = 1) -> None:
            nonlocal last_tid, seen_attn
            seen_attn = True
            # Collect weighted children in order, inserting canonical attn_core right before o_proj
            child_nodes = [self.idx[cid] for cid in node.children if cid in self.idx]
            attn_kind = _infer_attn_kind(node, self.dims, self.ir)
            kv_elems = int(node.metrics.kv_elems_per_token)
            qcoeff = float(node.metrics.flops_quadratic_coeff)
            kv_win = node.metrics.kv_window_size
            state_b = int(node.metrics.state_bytes_per_seq)
            sparse_topk = self.dims.get("sparse_topk") if attn_kind == "sparse" else None

            pre_out_ops: list[GraphNode] = []
            post_out_ops: list[GraphNode] = []
            saw_out = False

            def collect_attn_children(cur: GraphNode) -> None:
                nonlocal saw_out
                if cur.is_plumbing:
                    return
                if cur.kind == "module" and cur.family == "norm":
                    (post_out_ops if saw_out else pre_out_ops).append(cur)
                    return
                if cur.kind == "module" and cur.family == "linear":
                    role_guess = _classify_linear_role(cur, "attention")
                    if role_guess == "attn_out":
                        saw_out = True
                        post_out_ops.append(cur)
                    else:
                        (post_out_ops if saw_out else pre_out_ops).append(cur)
                    return
                if cur.kind == "module" and cur.children:
                    # e.g., indexer or compressor submodule inside attention
                    for cid in cur.children:
                        ch = self.idx.get(cid)
                        if ch is not None:
                            collect_attn_children(ch)
                    return
                # Raw op inside attention: ignore unweighted eager matmul/softmax (covered by attn_core),
                # but keep weighted ops (e.g. F.linear with params)
                if (
                    cur.parameters
                    and any(p.name not in claimed_params for p in cur.parameters)
                    and (cur.metrics.gemm_shapes or cur.op_name in ("linear", "conv1d"))
                ):
                    (post_out_ops if saw_out else pre_out_ops).append(cur)

            for ch in child_nodes:
                collect_attn_children(ch)

            def _emit_sub(sub: GraphNode) -> None:
                if sub.family == "norm":
                    params = claim(_collect_subtree_params(sub, self.idx))
                    w = _estimate_node_width(sub, self.d_model)
                    out_tid = self.next_tid("attn_norm")
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.attn_norm"),
                            display_label=sub.label or "RMSNorm",
                            origin_node_ids=(sub.id,),
                            kind="norm",
                            role="attn_norm",
                            inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype),),
                            outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype),),
                            weights=_make_weight_refs(params, "attn_norm"),
                            compute_dtype=self.act_dtype,
                            flops_per_token=float(5 * w),
                            copy_count=copy_mult,
                        )
                    )
                else:
                    emit_linear_node(sub, parent_ctx="attention", copy_mult=copy_mult)

            for sub in pre_out_ops:
                _emit_sub(sub)

            # Claim any remaining unallocated params inside attention (e.g. attention sinks, buffers)
            stray_attn_params = claim(_collect_subtree_params(node, self.idx))
            # Exclude params belonging to post_out_ops!
            post_param_names = {
                p.name for sub in post_out_ops for p in _collect_subtree_params(sub, self.idx)
            }
            if post_param_names:
                for pn in post_param_names:
                    claimed_params.discard(pn)
                stray_attn_params = [p for p in stray_attn_params if p.name not in post_param_names]

            # Emit canonical attn_core op
            if qcoeff > 0 or kv_elems > 0 or state_b > 0:
                h_dim = self.dims.get("H", 32)
                dh_dim = self.dims.get("Dh", max(1, self.d_model // max(1, h_dim)))
                q_width = h_dim * dh_dim
                core_out_tid = self.next_tid("attn_core")
                cache = CacheContract(
                    attn_kind=attn_kind,
                    kv_elems_per_token=kv_elems,
                    kv_dtype=self.act_dtype,
                    kv_head_axis_shardable=(attn_kind != "mla" and attn_kind != "sparse"),
                    kv_window_size=kv_win,
                    sparse_topk_keys=sparse_topk,
                    state_bytes_per_seq=state_b,
                    is_causal=bool(node.metrics.is_causal_attention),
                    flops_per_pair=qcoeff,
                    mla_kv_lora_rank=self.dims.get("Rkv", 0),
                    mla_qk_rope_head_dim=self.dims.get("Rqk", 0),
                    mla_qk_nope_head_dim=self.dims.get("Dnope", 0),
                    mla_v_head_dim=self.dims.get("Dv", dh_dim),
                    mla_num_heads=h_dim,
                )
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.attn_core"),
                        display_label=f"{attn_kind.upper()} Attention Core",
                        origin_node_ids=(node.id,),
                        kind="attention",
                        role="attn_core",
                        inputs=(_tensor_desc_tokens_dim(last_tid, q_width, self.act_dtype),),
                        outputs=(_tensor_desc_tokens_dim(core_out_tid, q_width, self.act_dtype),),
                        weights=_make_weight_refs(stray_attn_params, "attn_core"),
                        cache=cache,
                        compute_dtype=self.act_dtype,
                        copy_count=copy_mult,
                    )
                )
                last_tid = core_out_tid

            for sub in post_out_ops:
                _emit_sub(sub)

        def emit_ssm_container(node: GraphNode, copy_mult: int = 1) -> None:
            nonlocal last_tid, seen_attn
            seen_attn = True
            state_b = int(node.metrics.state_bytes_per_seq)
            in_proj_nodes: list[GraphNode] = []
            out_proj_nodes: list[GraphNode] = []
            conv_nodes: list[GraphNode] = []
            norm_nodes: list[GraphNode] = []
            other_linear_nodes: list[GraphNode] = []

            def walk_ssm(cur: GraphNode) -> None:
                if cur.is_plumbing:
                    return
                if cur.kind == "module" and cur.family == "norm":
                    norm_nodes.append(cur)
                    return
                if (
                    (cur.op_name == "conv1d" or "conv" in (cur.module_path or "").lower())
                    and (cur.parameters or cur.op_name == "conv1d")
                ):
                    conv_nodes.append(cur)
                    return
                if (cur.kind == "module" and cur.family == "linear") or (
                    cur.metrics.gemm_shapes and cur.parameters
                ):
                    role = _classify_linear_role(cur, "ssm")
                    if role == "ssm_in_proj":
                        in_proj_nodes.append(cur)
                    elif role == "ssm_out_proj":
                        out_proj_nodes.append(cur)
                    else:
                        other_linear_nodes.append(cur)
                    return
                for cid in cur.children:
                    ch = self.idx.get(cid)
                    if ch is not None:
                        walk_ssm(ch)

            for cid in node.children:
                ch = self.idx.get(cid)
                if ch is not None:
                    walk_ssm(ch)

            for sub in in_proj_nodes + other_linear_nodes:
                emit_linear_node(sub, parent_ctx="ssm", copy_mult=copy_mult)

            for sub in conv_nodes:
                params = claim(_collect_subtree_params(sub, self.idx))
                w = _estimate_node_width(sub, self.d_model)
                out_tid = self.next_tid("ssm_conv")
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.ssm_conv"),
                        display_label=sub.label or "Conv1D",
                        origin_node_ids=(sub.id,),
                        kind="elementwise",
                        role="ssm_conv",
                        inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype),),
                        outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype),),
                        weights=_make_weight_refs(params, "ssm_conv"),
                        compute_dtype=self.act_dtype,
                        flops_per_token=float(sub.metrics.flops_per_token or 8 * w),
                        copy_count=copy_mult,
                    )
                )
                last_tid = out_tid

            # Reserve out_proj and norm params before claiming remaining SSM core params
            reserved = {
                p.name
                for sub in (out_proj_nodes + norm_nodes)
                for p in _collect_subtree_params(sub, self.idx)
            }
            core_params = [
                p for p in _collect_subtree_params(node, self.idx)
                if p.name not in claimed_params and p.name not in reserved
            ]
            for p in core_params:
                claimed_params.add(p.name)

            # Analytical SSM recurrence FLOPs: ~4 * state_elems per token
            state_elems = max(1, state_b // 2) if state_b > 0 else self.d_model * 16
            core_out_tid = self.next_tid("ssm_core")
            ops.append(
                ExecOp(
                    exec_op_id=self.next_op_id(f"{stage_prefix}.ssm_core"),
                    display_label="SSM / Linear-Attn Scan",
                    origin_node_ids=(node.id,),
                    kind="ssm_scan",
                    role="ssm_core",
                    inputs=(_tensor_desc_tokens_dim(last_tid, self.d_model, self.act_dtype),),
                    outputs=(_tensor_desc_tokens_dim(core_out_tid, self.d_model, self.act_dtype),),
                    weights=_make_weight_refs(core_params, "ssm_core"),
                    cache=CacheContract(
                        attn_kind="ssm",
                        state_bytes_per_seq=state_b,
                        kv_head_axis_shardable=True,
                    ),
                    compute_dtype=self.act_dtype,
                    flops_per_token=float(4 * state_elems),
                    copy_count=copy_mult,
                )
            )
            last_tid = core_out_tid

            for sub in norm_nodes:
                params = claim(_collect_subtree_params(sub, self.idx))
                w = _estimate_node_width(sub, self.d_model)
                out_tid = self.next_tid("ssm_norm")
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.ssm_norm"),
                        display_label=sub.label or "RMSNorm",
                        origin_node_ids=(sub.id,),
                        kind="norm",
                        role="attn_norm",
                        inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype),),
                        outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype),),
                        weights=_make_weight_refs(params, "attn_norm"),
                        compute_dtype=self.act_dtype,
                        flops_per_token=float(5 * w),
                        copy_count=copy_mult,
                    )
                )
                last_tid = out_tid

            for sub in out_proj_nodes:
                emit_linear_node(sub, parent_ctx="ssm", copy_mult=copy_mult)

        def emit_ffn_or_moe_container(node: GraphNode, copy_mult: int = 1) -> None:
            nonlocal last_tid
            is_moe = node.family == "moe" or node.metrics.moe_num_experts > 1
            moe_e = node.metrics.moe_num_experts or self.dims.get("E", 1)
            moe_k = node.metrics.moe_top_k or self.dims.get("K", 1)

            def walk_ffn(cur: GraphNode, in_experts: bool, in_shared: bool, mult: int) -> None:
                nonlocal last_tid
                if cur.is_plumbing:
                    return
                path = (cur.module_path or "").lower()
                now_experts = in_experts or path.endswith(".experts") or ".experts." in path or cur.op_name == "grouped_mm"
                now_shared = in_shared or "shared_expert" in path
                cur_mult = mult * max(1, cur.repeat_count)

                # Router / gate module inside MoE
                if is_moe and not now_experts and not now_shared and (
                    path.endswith((".gate", ".router")) or cur.label.lower() == "router"
                ):
                    params = claim(_collect_subtree_params(cur, self.idx))
                    gemm = _extract_gemm_for_node(cur)
                    n_out = gemm.n if gemm else max(1, moe_e)
                    out_tid = self.next_tid("moe_router")
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.moe_router"),
                            display_label=cur.label or "MoE Router",
                            origin_node_ids=(cur.id,),
                            kind="router",
                            role="moe_router",
                            inputs=(_tensor_desc_tokens_dim(last_tid, self.d_model, self.act_dtype),),
                            outputs=(_tensor_desc_tokens_dim(out_tid, n_out, "float32"),),
                            weights=_make_weight_refs(params, "moe_router"),
                            gemm=gemm,
                            compute_dtype=self.act_dtype,
                            flops_per_token=float(cur.metrics.flops_per_token or 2 * self.d_model * n_out),
                            copy_count=cur_mult,
                        )
                    )
                    # Emit explicit moe_permute boundary right after router
                    perm_tid = self.next_tid("moe_perm")
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.moe_permute"),
                            display_label="MoE Permute / Dispatch",
                            origin_node_ids=(cur.id,),
                            kind="elementwise",
                            role="moe_permute",
                            inputs=(_tensor_desc_tokens_dim(last_tid, self.d_model, self.act_dtype),),
                            outputs=(
                                TensorDesc(
                                    tensor_id=perm_tid,
                                    axes=(
                                        AxisTerm(symbol="T", scale_num=max(1, moe_k), scale_den=1),
                                        AxisTerm(symbol="D", static_size=self.d_model),
                                    ),
                                    dtype=self.act_dtype,
                                ),
                            ),
                            compute_dtype=self.act_dtype,
                            flops_per_token=0.0,
                            copy_count=cur_mult,
                        )
                    )
                    last_tid = perm_tid
                    return

                if cur.kind == "module" and cur.family == "linear":
                    emit_linear_node(
                        cur,
                        parent_ctx="moe" if is_moe else "ffn",
                        is_moe_experts=now_experts,
                        is_shared_experts=now_shared,
                        moe_e=moe_e,
                        moe_k=moe_k,
                        copy_mult=mult,
                    )
                    return

                if cur.op_name == "grouped_mm" or (cur.kind == "op" and cur.metrics.gemm_shapes and cur.parameters):
                    emit_linear_node(
                        cur,
                        parent_ctx="moe" if is_moe else "ffn",
                        is_moe_experts=now_experts or cur.op_name == "grouped_mm",
                        is_shared_experts=now_shared,
                        moe_e=moe_e,
                        moe_k=moe_k,
                        copy_mult=mult,
                    )
                    return

                if cur.family == "activation":
                    w = self.dims.get("Fe", self.dims.get("F", self.d_model)) if now_experts else self.dims.get("F", self.d_model)
                    role: OpRole = "moe_act" if now_experts else "ffn_act"
                    scale_k = max(1, moe_k) if now_experts else 1
                    out_tid = self.next_tid(role)
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.{role}"),
                            display_label=cur.label or "Activation",
                            origin_node_ids=(cur.id,),
                            kind="elementwise",
                            role=role,
                            inputs=(
                                TensorDesc(
                                    tensor_id=last_tid,
                                    axes=(
                                        AxisTerm(symbol="T", scale_num=scale_k),
                                        AxisTerm(symbol="Fe" if now_experts else "F", static_size=max(1, w)),
                                    ),
                                    dtype=self.act_dtype,
                                ),
                            ),
                            outputs=(
                                TensorDesc(
                                    tensor_id=out_tid,
                                    axes=(
                                        AxisTerm(symbol="T", scale_num=scale_k),
                                        AxisTerm(symbol="Fe" if now_experts else "F", static_size=max(1, w)),
                                    ),
                                    dtype=self.act_dtype,
                                ),
                            ),
                            compute_dtype=self.act_dtype,
                            flops_per_token=float(4 * w * scale_k),
                            copy_count=cur_mult,
                        )
                    )
                    last_tid = out_tid
                    return

                if cur.kind == "op" and cur.op_name == "mul" and not now_experts and not cur.parameters:
                    w = self.dims.get("F", self.d_model)
                    out_tid = self.next_tid("ffn_gate_mul")
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.ffn_gate_mul"),
                            display_label="Gate Mul",
                            origin_node_ids=(cur.id,),
                            kind="elementwise",
                            role="ffn_gate_mul",
                            inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype),),
                            outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype),),
                            compute_dtype=self.act_dtype,
                            flops_per_token=float(w),
                            copy_count=cur_mult,
                        )
                    )
                    last_tid = out_tid
                    return

                for cid in cur.children:
                    ch = self.idx.get(cid)
                    if ch is not None:
                        walk_ffn(ch, now_experts, now_shared, cur_mult)

                # Close MoE experts block with explicit moe_combine boundary
                if is_moe and path.endswith(".experts"):
                    comb_tid = self.next_tid("moe_comb")
                    ops.append(
                        ExecOp(
                            exec_op_id=self.next_op_id(f"{stage_prefix}.moe_combine"),
                            display_label="MoE Combine",
                            origin_node_ids=(cur.id,),
                            kind="elementwise",
                            role="moe_combine",
                            inputs=(
                                TensorDesc(
                                    tensor_id=last_tid,
                                    axes=(
                                        AxisTerm(symbol="T", scale_num=max(1, moe_k), scale_den=1),
                                        AxisTerm(symbol="D", static_size=self.d_model),
                                    ),
                                    dtype=self.act_dtype,
                                ),
                            ),
                            outputs=(_tensor_desc_tokens_dim(comb_tid, self.d_model, self.act_dtype, "D"),),
                            compute_dtype=self.act_dtype,
                            flops_per_token=float(max(1, moe_k) * self.d_model),
                            copy_count=cur_mult,
                        )
                    )
                    last_tid = comb_tid

            walk_ffn(node, False, False, copy_mult)

        def walk_generic(node: GraphNode, copy_mult: int = 1) -> None:
            nonlocal last_tid
            if node.is_plumbing or node.kind == "io":
                return

            if node.kind == "module" and node.family == "norm":
                params = claim(_collect_subtree_params(node, self.idx))
                role = _classify_norm_role(node, in_layer=in_layer, seen_attn=seen_attn)
                w = _estimate_node_width(node, self.d_model)
                out_tid = self.next_tid(role)
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.{role}"),
                        display_label=node.label or "RMSNorm",
                        origin_node_ids=(node.id,),
                        kind="norm",
                        role=role,
                        inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype, "D"),),
                        outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype, "D"),),
                        weights=_make_weight_refs(params, role),
                        compute_dtype=self.act_dtype,
                        flops_per_token=float(5 * w),
                        copy_count=copy_mult,
                    )
                )
                last_tid = out_tid
                return

            if node.kind == "module" and node.family == "embedding":
                params = claim(_collect_subtree_params(node, self.idx))
                if not params:
                    # e.g. rotary_emb sin/cos cache - lightweight elementwise
                    return
                out_tid = self.next_tid("embed")
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.embed"),
                        display_label=node.label or "Token Embedding",
                        origin_node_ids=(node.id,),
                        kind="embedding",
                        role="embed",
                        inputs=(),
                        outputs=(_tensor_desc_tokens_dim(out_tid, self.d_model, self.act_dtype, "D"),),
                        weights=_make_weight_refs(params, "embed"),
                        compute_dtype=self.act_dtype,
                        flops_per_token=0.0,
                        copy_count=copy_mult,
                        is_lookup=True,
                    )
                )
                last_tid = out_tid
                return

            if node.kind == "module" and node.family == "attention":
                emit_attention_container(node, copy_mult=copy_mult)
                return

            if node.kind == "module" and (
                node.family == "ssm" or (node.metrics.state_bytes_per_seq > 0 and node.metrics.kv_elems_per_token == 0)
            ):
                emit_ssm_container(node, copy_mult=copy_mult)
                return

            if node.kind == "module" and node.family in ("ffn", "moe"):
                emit_ffn_or_moe_container(node, copy_mult=copy_mult)
                return

            if node.kind == "module" and node.family in ("linear", "output"):
                emit_linear_node(node, parent_ctx="root", copy_mult=copy_mult)
                return

            if node.kind == "op" and node.op_name == "add" and node.family == "residual" and not node.parameters:
                out_tid = self.next_tid("res_add")
                ops.append(
                    ExecOp(
                        exec_op_id=self.next_op_id(f"{stage_prefix}.residual_add"),
                        display_label="Residual Add",
                        origin_node_ids=(node.id,),
                        kind="elementwise",
                        role="residual_add",
                        inputs=(
                            _tensor_desc_tokens_dim(last_tid, self.d_model, self.act_dtype, "D"),
                            _tensor_desc_tokens_dim(self.next_tid("res_skip"), self.d_model, self.act_dtype, "D"),
                        ),
                        outputs=(_tensor_desc_tokens_dim(out_tid, self.d_model, self.act_dtype, "D"),),
                        compute_dtype=self.act_dtype,
                        flops_per_token=float(self.d_model),
                        copy_count=copy_mult,
                    )
                )
                last_tid = out_tid
                return

            if node.children:
                child_mult = copy_mult * (node.repeat_count if node.kind == "repeat" else 1)
                for cid in node.children:
                    ch = self.idx.get(cid)
                    if ch is not None:
                        walk_generic(ch, copy_mult=child_mult)
                return

            # Leaf op with weights (e.g. HyperConnection linear/scale or misc weighted op)
            if node.parameters:
                if node.metrics.gemm_shapes:
                    emit_linear_node(node, parent_ctx="other", copy_mult=copy_mult)
                else:
                    params = claim(list(node.parameters))
                    if params:
                        w = _estimate_node_width(node, self.d_model)
                        out_tid = self.next_tid("other")
                        ops.append(
                            ExecOp(
                                exec_op_id=self.next_op_id(f"{stage_prefix}.other"),
                                display_label=node.label or node.op_name or "Op",
                                origin_node_ids=(node.id,),
                                kind="elementwise",
                                role="other",
                                inputs=(_tensor_desc_tokens_dim(last_tid, w, self.act_dtype),),
                                outputs=(_tensor_desc_tokens_dim(out_tid, w, self.act_dtype),),
                                weights=_make_weight_refs(params, "other"),
                                compute_dtype=self.act_dtype,
                                flops_per_token=float(node.metrics.flops_per_token or w),
                                copy_count=copy_mult,
                            )
                        )
                        last_tid = out_tid

        for n in nodes:
            walk_generic(n, copy_mult=1)

        # Conservation safety net: capture any remaining unclaimed parameters in this subtree
        stray_params: list[ParameterInfo] = []
        stray_origin: list[str] = []
        for n in nodes:
            for p in _collect_subtree_params(n, self.idx):
                if p.name not in claimed_params:
                    claimed_params.add(p.name)
                    stray_params.append(p)
                    if n.id not in stray_origin:
                        stray_origin.append(n.id)
        if stray_params:
            ops.append(
                ExecOp(
                    exec_op_id=self.next_op_id(f"{stage_prefix}.aux_params"),
                    display_label="Auxiliary Parameters",
                    origin_node_ids=tuple(stray_origin),
                    kind="elementwise",
                    role="other",
                    weights=_make_weight_refs(stray_params, "other"),
                    compute_dtype=self.act_dtype,
                    flops_per_token=0.0,
                )
            )
            self.warnings.append(
                f"Captured {len(stray_params)} auxiliary parameter(s) in {stage_prefix} for weight conservation."
            )

        # Canonicalize intra-layer execution order so residual adds sit between
        # attention/SSM -> ffn_norm and after FFN/MoE (ModelIR lists module children
        # before bare op children), and gate_mul sits right after ffn_act before down_proj.
        if in_layer and ops:
            res_adds = [o for o in ops if o.role == "residual_add"]
            non_res = [o for o in ops if o.role != "residual_add"]
            # Reorder ffn_gate_mul directly after ffn_act if present
            reordered: list[ExecOp] = []
            pending_mul: list[ExecOp] = [o for o in non_res if o.role == "ffn_gate_mul"]
            for o in non_res:
                if o.role == "ffn_gate_mul":
                    continue
                reordered.append(o)
                if o.role == "ffn_act" and pending_mul:
                    reordered.append(pending_mul.pop(0))
            reordered.extend(pending_mul)

            # Place first residual_add immediately before ffn_norm (after attention/ssm),
            # and remaining residual_add(s) at the tail of the layer (after FFN/MoE).
            final_ops: list[ExecOp] = []
            placed_first_res = False
            for o in reordered:
                if o.role == "ffn_norm" and res_adds and not placed_first_res:
                    final_ops.append(res_adds.pop(0))
                    placed_first_res = True
                final_ops.append(o)
            final_ops.extend(res_adds)
            ops = final_ops

        return ops


def lift_model_ir(ir: ModelIR) -> ExecutionProgram:
    """Lower an immutable ModelIR v2.0 into a Layer-1 ExecutionProgram."""
    dims = _extract_named_dims(ir)
    state = _LifterState(ir, dims)
    idx = ir.node_index()

    stages: list[StageBlock] = []
    claimed_params: set[str] = set()

    roots = idx.roots()
    # Unwrap single top-level wrapper module if ModelIR roots wrap the backbone
    effective_roots: list[GraphNode] = []
    for r in roots:
        if r.kind == "io":
            continue
        if r.kind == "module" and r.family == "structure" and not r.parameters and r.children:
            for cid in r.children:
                ch = idx.get(cid)
                if ch is not None and ch.kind != "io":
                    effective_roots.append(ch)
        else:
            effective_roots.append(r)

    stage_seq = 0

    def _emit_stage(
        node: GraphNode,
        kind: Literal["embed", "decoder_layer", "encoder_layer", "head", "mtp_head"],
        repeat_count: int,
        layer_indices: tuple[int, ...],
        child_nodes: list[GraphNode],
    ) -> None:
        nonlocal stage_seq
        stage_seq += 1
        sid = f"stage_{stage_seq}_{kind}"
        ops = state.lift_stage_nodes(
            child_nodes,
            stage_prefix=sid,
            in_layer=(kind in ("decoder_layer", "encoder_layer")),
            claimed_params=claimed_params,
        )
        if not ops:
            return
        live_in = (ops[0].inputs[0].tensor_id,) if ops[0].inputs else ()
        live_out = (ops[-1].outputs[0].tensor_id,) if ops[-1].outputs else ()
        stages.append(
            StageBlock(
                stage_id=sid,
                label=node.label or sid,
                kind=kind,
                repeat_count=max(1, repeat_count),
                layer_indices=layer_indices,
                origin_node_id=node.id,
                ops=ops,
                live_inputs=live_in,
                live_outputs=live_out,
            )
        )

    for root in effective_roots:
        if root.is_plumbing:
            continue
        if root.kind == "repeat":
            children = [idx[cid] for cid in root.children if cid in idx]
            kind: Literal["decoder_layer", "encoder_layer"] = (
                "encoder_layer" if ir.model.task_archetype in ("encoder", "vision") else "decoder_layer"
            )
            _emit_stage(
                root,
                kind=kind,
                repeat_count=root.repeat_count,
                layer_indices=tuple(root.repeat_indices),
                child_nodes=children,
            )
        elif root.family == "embedding":
            _emit_stage(root, kind="embed", repeat_count=1, layer_indices=(), child_nodes=[root])
        elif root.family in ("output", "norm"):
            _emit_stage(root, kind="head", repeat_count=1, layer_indices=(), child_nodes=[root])
        elif root.kind == "module" and ("layer" in (root.module_path or "").lower() or "block" in (root.label or "").lower()):
            kind: Literal["decoder_layer", "encoder_layer"] = (
                "encoder_layer" if ir.model.task_archetype in ("encoder", "vision") else "decoder_layer"
            )
            _emit_stage(root, kind=kind, repeat_count=1, layer_indices=(0,), child_nodes=[root])
        else:
            # Handle generic container (e.g. backbone wrapper containing embed + repeats + norm)
            has_repeat_child = any(
                (idx.get(cid) is not None and idx[cid].kind == "repeat") for cid in root.children
            )
            if has_repeat_child:
                for cid in root.children:
                    ch = idx.get(cid)
                    if ch is None or ch.is_plumbing or ch.kind == "io":
                        continue
                    if ch.kind == "repeat":
                        sub_children = [idx[scid] for scid in ch.children if scid in idx]
                        kind: Literal["decoder_layer", "encoder_layer"] = (
                "encoder_layer" if ir.model.task_archetype in ("encoder", "vision") else "decoder_layer"
            )
                        _emit_stage(
                            ch,
                            kind=kind,
                            repeat_count=ch.repeat_count,
                            layer_indices=tuple(ch.repeat_indices),
                            child_nodes=sub_children,
                        )
                    elif ch.family == "embedding":
                        _emit_stage(ch, kind="embed", repeat_count=1, layer_indices=(), child_nodes=[ch])
                    else:
                        _emit_stage(ch, kind="head", repeat_count=1, layer_indices=(), child_nodes=[ch])
            else:
                _emit_stage(root, kind="head", repeat_count=1, layer_indices=(), child_nodes=[root])

    return ExecutionProgram(
        model_id=ir.model.id,
        display_name=ir.model.display_name,
        architecture=ir.model.architecture,
        model_type=ir.model.model_type,
        task_archetype=ir.model.task_archetype,
        named_dims=dims,
        activation_dtype=ir.model.activation_dtype or "bfloat16",
        total_params=ir.model.total_params,
        active_params=ir.model.active_params,
        total_weight_bytes=ir.model.total_weight_bytes,
        stages=stages,
        ir_schema_version=ir.schema_version,
        warnings=state.warnings,
    )
