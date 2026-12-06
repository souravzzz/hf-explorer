"""Semantic lifter: transforms RawTrace into a faithful, validated hierarchical ModelIR.

Performs:
1. Dual-probe symbolic shape inference (collision-free `B`, `S`, `B*S`, `B*S*K`, constants).
2. Authentic per-parameter quantization/packing resolution (MXFP4/NVFP4 U8, GPTQ/Kimi I32, FP8).
3. Explicit parameter source nodes (`kind="param"`) for custom param-transform ops.
4. Explicit container Input/Output boundary ports (`input_ports`/`output_ports`, `is_boundary` edges).
5. Verified periodic & run-length repeat folding (`× N`) with hyperparameter equivalence checks.
6. HW-independent bottom-up metric aggregation (exact FLOPs, weight/activation/KV/SSM bytes).
7. Multi-file line_index construction preserving call-stack attribution (`impl` + `call`).
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any

import torch

from ..resolver import extract_config_dtype
from ..safetensors_meta import CheckpointMetadata, normalize_torch_dtype_str
from ..schema import (
    DtypeSource,
    EdgeKind,
    GraphEdge,
    GraphNode,
    LineAnnotation,
    ModelIR,
    ModelMeta,
    NodeMetrics,
    PortSpec,
    SemanticFamily,
    SourceKind,
    TaskArchetype,
    TensorRole,
    TensorSpec,
    TraceMode,
    VisualShape,
)
from .meta_tracer import RawTrace, TracedModuleEvent, TracedOpEvent
from .metrics import (
    apply_op_parameters_metrics,
    collect_direct_parameters,
    conv1d_linear_dims,
    estimate_leaf_metrics,
    estimate_op_metrics,
    eval_concrete_shape,
    extract_named_axes,
    format_shape_comment,
    solve_symbolic_shape_dual,
)
from .source_mapper import SourceMapper

# Low-level tensor ops considered "plumbing" (bridged over in Clean View, shown in Raw Ops mode)
_PLUMBING_OPS = {
    "contiguous",
    "to",
    "type",
    "type_as",
    "float",
    "half",
    "bfloat16",
    "long",
    "int",
    "bool",
    "detach",
    "clone",
    "view",
    "reshape",
    "unsqueeze",
    "squeeze",
    "expand",
    "expand_as",
    "transpose",
    "permute",
    "movedim",
    "swapaxes",
    "flatten",
    "unflatten",
    "getitem",
    "__getitem__",
    "__setitem__",
    "setitem",
    "arange",
    "zeros",
    "zeros_like",
    "new_zeros",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "empty",
    "empty_like",
    "tensor",
    "as_tensor",
    "tril",
    "triu",
    "masked_fill",
    "masked_fill_",
    "where",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "logical_or",
    "logical_and",
    "logical_not",
    "bitwise_not",
    "__invert__",
    "__or__",
    "__and__",
    "finfo",
    "repeat",
    "repeat_interleave",
    "broadcast_to",
    "index_copy",
    "index_copy_",
    "index_add",
    "index_add_",
    "scatter",
    "scatter_",
    "scatter_add",
    "scatter_add_",
    "gather",
    "index_select",
    "slice",
    "narrow",
    "select",
    "unbind",
    "split",
    "tensor_split",
    "chunk",
    "cat",
    "stack",
    "pad",
    "clamp",
    "any",
    "all",
    "cumsum",
    "one_hot",
    "greater",
    "copy",
    "copy_",
    "fill",
    "fill_",
    "sort",
    "argsort",
    "histc",
    "bincount",
    "unique",
    "nonzero",
    "flip",
    "roll",
    "diag",
    "diagonal",
    "dropout",
    "feature_dropout",
}

_MEANINGFUL_OP_MAP: dict[str, tuple[str, SemanticFamily, VisualShape, str | None]] = {
    "matmul": ("MatMul", "linear", "box", None),
    "bmm": ("BMM", "linear", "box", None),
    "mm": ("MM", "linear", "box", None),
    "grouped_mm": ("GroupedMM", "moe", "box", None),
    "_grouped_mm": ("GroupedMM", "moe", "box", None),
    "einsum": ("Einsum", "linear", "box", None),
    "linear": ("Linear", "linear", "box", None),
    "addmm": ("AddMM", "linear", "box", None),
    "embedding": ("Embedding", "embedding", "box", None),
    "conv1d": ("Conv1D", "ssm", "box", None),
    "conv2d": ("Conv2D", "linear", "box", None),
    "softmax": ("Softmax", "output", "bars", "softmax"),
    "log_softmax": ("LogSoftmax", "output", "bars", "softmax"),
    "silu": ("SiLU", "activation", "plot", "silu"),
    "gelu": ("GELU", "activation", "plot", "gelu"),
    "relu": ("ReLU", "activation", "plot", "relu"),
    "sigmoid": ("Sigmoid", "activation", "plot", "sigmoid"),
    "tanh": ("Tanh", "activation", "plot", "tanh"),
    "softplus": ("Softplus", "activation", "plot", "silu"),
    "rms_norm": ("RMSNorm", "norm", "box", None),
    "layer_norm": ("LayerNorm", "norm", "box", None),
    "scaled_dot_product_attention": ("SDPA", "attention", "box", "mha"),
    "linalg_solve_triangular": ("TriSolve", "ssm", "box", None),
    "add": ("+", "residual", "circle_op", "add"),
    "__add__": ("+", "residual", "circle_op", "add"),
    "__radd__": ("+", "residual", "circle_op", "add"),
    "iadd": ("+", "residual", "circle_op", "add"),
    "mul": ("×", "residual", "circle_op", "mul"),
    "__mul__": ("×", "residual", "circle_op", "mul"),
    "__rmul__": ("×", "residual", "circle_op", "mul"),
    "sub": ("−", "residual", "circle_op", "sub"),
    "__sub__": ("−", "residual", "circle_op", "sub"),
    "div": ("÷", "residual", "circle_op", "div"),
    "truediv": ("÷", "residual", "circle_op", "div"),
    "__truediv__": ("÷", "residual", "circle_op", "div"),
    "neg": ("−x", "op", "circle_op", None),
    "__neg__": ("−x", "op", "circle_op", None),
    "topk": ("TopK", "moe", "box", None),
    "cos": ("Cos", "embedding", "box", "rope"),
    "sin": ("Sin", "embedding", "box", "rope"),
    "pow": ("Pow", "activation", "box", None),
    "__pow__": ("Pow", "activation", "box", None),
    "rsqrt": ("RSqrt", "norm", "box", None),
    "sqrt": ("Sqrt", "op", "box", None),
    "exp": ("Exp", "op", "box", None),
    "mean": ("Mean", "norm", "box", None),
    "sum": ("Sum", "op", "box", None),
}


def _fmt_k(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{round(n / 1000)}K"
    return str(n)


def _strip_family_prefix(cls_name: str) -> str:
    stripped = re.sub(
        r"^(Llama\d*|GPT2|Bert|Roberta|ModernBert|T5|Qwen\d*MoeText|Qwen\d*Moe|Qwen\d*VL|Qwen\d*|Ergo|Gemma\d*Text|Gemma\d*|DeepseekV\d+|Deepseek|Mistral|Mixtral|Phi\d*|Olmo\d*|Granite)",
        "",
        cls_name,
    )
    return stripped or cls_name


def _clean_module_label(path: str, cls_name: str) -> str:
    leaf = path.split(".")[-1]
    low = leaf.lower()
    if low == "encoder":
        return "Encoder"
    if low == "decoder":
        return "Decoder"
    if low in ("embed_tokens", "wte", "word_embeddings", "shared"):
        return "Token Embedding"
    if low in ("wpe", "position_embeddings"):
        return "Position Embedding"
    if low in ("lm_head",):
        return "LM Head"
    if low in ("self_attn", "attn", "attention", "selfattention"):
        return "SelfAttention"
    if low in ("cross_attn", "encdecattention"):
        return "CrossAttention"
    if low in ("linear_attn",):
        return "DeltaNet"
    if low in ("rotary_emb",):
        return "RoPE"
    if low in ("hyper_connection_mixer", "mixer"):
        return "Mixer"
    if low in ("q_proj",):
        return "Q"
    if low in ("k_proj",):
        return "K"
    if low in ("v_proj",):
        return "V"
    if low in ("o_proj", "out_proj", "c_proj"):
        return "Out"
    if low in ("gate_proj",):
        return "Gate"
    if low in ("up_proj",):
        return "Up"
    if low in ("down_proj",):
        return "Down"
    if low in ("mlp", "ffn", "dense_relu_dense"):
        return "FeedForward"
    if low in ("norm", "ln_f", "final_layer_norm", "input_layernorm", "post_attention_layernorm"):
        return "RMSNorm" if "rms" in cls_name.lower() else "LayerNorm"
    stripped = _strip_family_prefix(cls_name)
    if low.isdigit():
        return stripped
    if stripped and len(stripped) <= 24:
        return stripped
    return leaf


def _short_port_name(raw_name: str | None, fallback: str) -> str:
    if not raw_name:
        return fallback
    s = raw_name.strip()
    if s.isdigit():
        return fallback
    # Strip leading container indexing noise like "0", "[0]"
    s = s.replace("hidden_states", "hidden").replace("position_embeddings", "pos_emb")
    s = s.replace("attention_mask", "attn_mask").replace("top_k_index", "topk_idx")
    s = s.replace("topk_indices", "topk_idx").replace("top_k_weights", "topk_w")
    s = s.replace("topk_weights", "topk_w").replace("encoder_hidden_states", "enc_hidden")
    if len(s) > 20:
        s = s[:19] + "…"
    return s


def _classify_module(
    ev: TracedModuleEvent,
    config: Any,
) -> tuple[str, str | None, list[str], SemanticFamily, VisualShape, str | None, bool, bool]:
    """Return (label, subtitle, badges, family, visual_shape, glyph, is_moe_experts, is_cross_attn)."""
    mod = ev.module
    raw_cls_low = ev.module_class.lower()
    cls_low = _strip_family_prefix(ev.module_class).lower()
    path_low = ev.module_path.lower()
    leaf_low = path_low.split(".")[-1]
    label = _clean_module_label(ev.module_path, ev.module_class)
    subtitle: str | None = None
    badges: list[str] = []
    family: SemanticFamily = "structure"
    shape: VisualShape = "box"
    glyph: str | None = None
    text_cfg = getattr(config, "text_config", None) or config

    # 1. Embeddings
    if isinstance(mod, torch.nn.Embedding) or ("embedding" in cls_low and "rotary" not in cls_low):
        family = "embedding"
        if isinstance(mod, torch.nn.Embedding):
            subtitle = f"V {_fmt_k(mod.num_embeddings)} × D {mod.embedding_dim}"
        elif "ngram" in cls_low or "ple" in cls_low:
            label = "Engram"
            badges.append("N-Gram PLE")
        return label, subtitle, badges, family, "box", glyph, False, False

    # 2. Rotary / Positional Encoding
    if "rotary" in cls_low or "positional" in cls_low:
        return label, subtitle, ["RoPE"], "embedding", "box", "rope", False, False

    # 3. Output LM Head
    if leaf_low == "lm_head" or ("lmhead" in cls_low and isinstance(mod, torch.nn.Linear)):
        family = "output"
        if isinstance(mod, torch.nn.Linear):
            subtitle = f"{_fmt_k(mod.in_features)} → {_fmt_k(mod.out_features)}"
        return "LM Head", subtitle, badges, family, "box", None, False, False

    # 4. Linear / Conv1D
    if isinstance(mod, torch.nn.Linear):
        family = "linear"
        subtitle = f"{_fmt_k(int(mod.in_features))} → {_fmt_k(int(mod.out_features))}"
        return label, subtitle, badges, family, "box", None, False, False
    if (conv1d_dims := conv1d_linear_dims(mod)) is not None:
        family = "linear"
        in_f, out_f = conv1d_dims
        subtitle = f"{_fmt_k(in_f)} → {_fmt_k(out_f)}"
        return label, subtitle, badges, family, "box", None, False, False

    # 5. Norms
    if isinstance(mod, (torch.nn.LayerNorm, torch.nn.RMSNorm)) or "norm" in cls_low:
        family = "norm"
        norm_shape = getattr(mod, "normalized_shape", None)
        weight = getattr(mod, "weight", None)
        if norm_shape:
            dim = norm_shape[-1] if isinstance(norm_shape, (tuple, list)) else norm_shape
            subtitle = f"D {dim}"
        elif isinstance(weight, torch.Tensor) and weight.ndim >= 1:
            subtitle = f"D {weight.shape[-1]}"
        return label, subtitle, badges, family, "box", None, False, False

    # 6. Activations
    if isinstance(mod, (torch.nn.SiLU, torch.nn.GELU, torch.nn.ReLU, torch.nn.Sigmoid, torch.nn.Tanh)) or "activation" in cls_low:
        family = "activation"
        for act_key in ("silu", "gelu", "relu2", "relu", "sigmoid", "tanh"):
            if act_key in raw_cls_low:
                glyph = act_key
                label = act_key.upper() if act_key in ("silu", "gelu") else act_key.capitalize()
                break
        return label, subtitle, badges, family, "box", glyph, False, False

    # 7. Decoder / Encoder Layer containers
    if "decoderlayer" in cls_low or "encoderlayer" in cls_low or cls_low in ("block", "layer", "t5block"):
        layer_type = getattr(mod, "layer_type", None)
        if layer_type == "linear_attention":
            label = "DeltaLayer"
            badges.append("DeltaNet")
        elif layer_type == "full_attention":
            label = "GlobalLayer" if "ergo" in raw_cls_low else "AttentionLayer"
            badges.append("Full Attn")
        elif layer_type == "sliding_attention":
            label = "LocalLayer"
            badges.append("Sliding Attn")
        if hasattr(mod, "mlp") and "moe" not in _strip_family_prefix(type(mod.mlp).__name__).lower() and "ergo" in raw_cls_low:
            label = "DenseLayer"
            badges.append("Dense MLP")
        if hasattr(mod, "ple_layer") or hasattr(mod, "engram"):
            badges.append("+ Engram")
        return label, subtitle, badges, "structure", "box", None, False, False

    # 8. SSM / Linear Attention / DeltaNet (must precede generic `mixer` check for Mamba2Mixer!)
    if any(k in cls_low for k in ("deltanet", "mamba", "ssm", "recurrent", "linearattn")):
        family = "ssm"
        badges.append("DeltaNet" if "delta" in cls_low else "SSM")
        return label, subtitle, badges, family, "box", "ssm", False, False

    # 9. Hyper-connection / Mixer / Residual Gate
    if "mixer" in cls_low or "hyper" in cls_low:
        return label, subtitle, ["Streams"], "structure", "box", None, False, False
    if "residual" in cls_low or "gatedresidual" in cls_low:
        return label, subtitle, ["Gate"], "residual", "box", None, False, False

    # 10. Attention & Indexer
    if "indexer" in cls_low:
        return "QSA Indexer", "Sparse Top-K", ["QSA"], "attention", "box", None, False, False

    if "attention" in cls_low or leaf_low in ("self_attn", "attn", "cross_attn"):
        family = "attention"
        from .metrics import _safe_cfg_attr

        heads = _safe_cfg_attr(text_cfg, "num_attention_heads", mod) or _safe_cfg_attr(text_cfg, "n_head", mod) or _safe_cfg_attr(text_cfg, "num_heads", mod)
        kv_heads = _safe_cfg_attr(text_cfg, "num_key_value_heads", mod)
        head_dim = _safe_cfg_attr(text_cfg, "head_dim", mod) or _safe_cfg_attr(text_cfg, "d_kv", mod)
        if head_dim is None and heads:
            h = _safe_cfg_attr(text_cfg, "hidden_size", mod) or _safe_cfg_attr(text_cfg, "n_embd", mod) or _safe_cfg_attr(text_cfg, "d_model", mod)
            if h:
                head_dim = int(h) // int(heads)

        is_cross = bool(getattr(mod, "is_cross_attention", False)) or "cross" in path_low or "encdec" in cls_low
        if is_cross:
            label = "CrossAttention"
            glyph = "cross"
            badges.append("Cross")
        elif _safe_cfg_attr(text_cfg, "kv_lora_rank", mod):
            glyph = "mla"
            badges.append(f"MLA r={_safe_cfg_attr(text_cfg, 'kv_lora_rank', mod)}")
            if heads:
                badges.append(f"{heads}H")
            d_qk = int(_safe_cfg_attr(text_cfg, "qk_nope_head_dim", mod) or 0) + int(_safe_cfg_attr(text_cfg, "qk_rope_head_dim", mod) or 0)
            d_v = _safe_cfg_attr(text_cfg, "v_head_dim", mod)
            if d_qk and d_v:
                subtitle = f"qk {d_qk} · v {d_v}"
        elif heads and kv_heads and int(kv_heads) < int(heads):
            glyph = "gqa"
            badges.append(f"GQA {heads}Q:{kv_heads}KV")
        elif heads:
            glyph = "mha"
            badges.append(f"MHA {heads}H")

        if subtitle is None and head_dim:
            subtitle = f"Dh {head_dim}"

        sw = getattr(mod, "sliding_window", None)
        if sw is None and getattr(mod, "layer_type", None) == "sliding_attention":
            sw = _safe_cfg_attr(text_cfg, "sliding_window", mod)
        if sw:
            badges.append(f"Win {sw}")
        if getattr(mod, "layer_type", None) == "full_attention" and "ergo" in raw_cls_low:
            badges.append("Global NoPE")
        if hasattr(mod, "q_norm") or hasattr(mod, "k_norm"):
            badges.append("QK-Norm")
        return label, subtitle, badges, family, "box", glyph, False, is_cross

    # 11. MoE / Experts / Router
    cfg_n_exp = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )
    if cls_low.endswith("experts") or leaf_low == "experts":
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        subtitle = f"{n_exp} experts" if n_exp else None
        return "Experts", subtitle, [], "moe", "box", "moe", True, False

    if "router" in cls_low or leaf_low == "gate":
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        top_k = getattr(mod, "top_k", None) or getattr(text_cfg, "num_experts_per_tok", None)
        subtitle = f"top-{top_k} / {n_exp}" if (n_exp and top_k) else None
        return "Router", subtitle, [], "moe", "box", None, False, False

    if "moe" in cls_low or "sparsemoe" in cls_low:
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        top_k = getattr(mod, "top_k", None) or getattr(text_cfg, "num_experts_per_tok", None)
        if n_exp and top_k:
            badges.append(f"{n_exp}E · Top-{top_k}")
        if hasattr(mod, "shared_expert") or hasattr(mod, "shared_experts"):
            badges.append("+ Shared")
        return "MoE", subtitle, badges, "moe", "box", "moe", False, False

    # 12. MLP / FeedForward / Shared Expert
    if any(k in cls_low for k in ("mlp", "feedforward", "ffn", "densereludense", "densegatedact", "sharedexpert")):
        family = "ffn"
        act = str(getattr(text_cfg, "hidden_act", "") or getattr(text_cfg, "activation_function", "") or "").lower()
        if "silu" in act or "swiglu" in act or hasattr(mod, "gate_proj"):
            glyph = "silu"
            if hasattr(mod, "gate_proj"):
                badges.append("SwiGLU")
        elif "gelu" in act:
            glyph = "gelu"
        elif "relu2" in act or "ergo" in raw_cls_low:
            glyph = "relu2"
            badges.append("ReLU²")
        else:
            glyph = "relu"
        inter = getattr(text_cfg, "intermediate_size", None) or getattr(text_cfg, "d_ff", None)
        if "shared" in cls_low:
            label = "Shared Expert"
            inter = getattr(text_cfg, "shared_expert_intermediate_size", None) or inter
        if inter:
            subtitle = f"F {_fmt_k(int(inter))}"
        return label, subtitle, badges, family, "box", glyph, False, False

    return label, subtitle, badges, family, shape, glyph, False, False


def _detect_tied_weights(
    model: torch.nn.Module,
    executed_mod_paths: set[str] | None = None,
) -> tuple[dict[int, str], list[tuple[str, str]]]:
    by_id: dict[int, list[str]] = defaultdict(list)
    for name, p in model.named_parameters(remove_duplicate=False):
        by_id[id(p)].append(name)

    canonical: dict[int, str] = {}
    tied_mod_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pid, names in by_id.items():
        def _rank(n: str) -> tuple[int, int, int, str]:
            mod_p = ".".join(n.split(".")[:-1])
            is_exec = 0 if (not executed_mod_paths or mod_p in executed_mod_paths) else 1
            is_emb = 0 if any(k in n for k in ("embed", "wte", "shared")) else 1
            return (is_exec, is_emb, len(n), n)

        names_sorted = sorted(names, key=_rank)
        canonical[pid] = names_sorted[0]
        if len(names_sorted) > 1:
            src_mod = ".".join(names_sorted[0].split(".")[:-1])
            for other in names_sorted[1:]:
                dst_mod = ".".join(other.split(".")[:-1])
                if src_mod and dst_mod and src_mod != dst_mod:
                    pair = (src_mod, dst_mod)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        tied_mod_pairs.append(pair)
    return canonical, tied_mod_pairs


def _structural_signature(
    node_id: str,
    nodes_by_id: dict[str, GraphNode],
) -> tuple[Any, ...]:
    """Compute a strict structural + hyperparameter + dtype fingerprint for verified repeat folding."""
    n = nodes_by_id[node_id]
    child_sigs = tuple(
        _structural_signature(cid, nodes_by_id)
        for cid in n.children
        if cid in nodes_by_id and nodes_by_id[cid].kind == "module"
    )
    op_param_sigs = tuple(
        (
            nodes_by_id[cid].op_name,
            tuple(
                (tuple(p.shape), p.logical_dtype, p.storage_dtype, p.pack_factor, p.total_bytes, bool(p.tied_to))
                for p in nodes_by_id[cid].parameters
            ),
        )
        for cid in n.children
        if cid in nodes_by_id
        and nodes_by_id[cid].kind == "op"
        and not nodes_by_id[cid].is_plumbing
        and nodes_by_id[cid].parameters
    )
    param_sigs = tuple(
        (tuple(p.shape), p.logical_dtype, p.storage_dtype, p.pack_factor, p.total_bytes, bool(p.tied_to))
        for p in n.parameters
    )
    return (
        n.module_class,
        n.label,
        tuple(n.badges),
        n.metrics.kv_window_size,
        n.metrics.kv_elems_per_token,
        n.metrics.state_bytes_per_seq,
        param_sigs,
        op_param_sigs,
        child_sigs,
    )


def _fold_periodic_sequence(
    child_ids: list[str],
    nodes_by_id: dict[str, GraphNode],
) -> list[tuple[int, list[str]]]:
    sigs = [_structural_signature(cid, nodes_by_id) for cid in child_ids]
    n = len(child_ids)

    def best_run_at(pos: int) -> tuple[int, int]:
        best_p, best_cnt, best_cov = 0, 1, 1
        for p in range(1, min(13, (n - pos) // 2 + 1)):
            pattern = sigs[pos : pos + p]
            cnt = 1
            while pos + (cnt + 1) * p <= n and sigs[pos + cnt * p : pos + (cnt + 1) * p] == pattern:
                cnt += 1
            if cnt >= 2:
                cov = cnt * p
                if cov > best_cov or (cov == best_cov and p < best_p):
                    best_p, best_cnt, best_cov = p, cnt, cov
        return best_p, best_cnt

    result: list[tuple[int, list[str]]] = []
    i = 0
    while i < n:
        best_period, best_count = best_run_at(i)
        if best_count >= 2 and best_period > 1 and (i + best_count * best_period) < n:
            shifted = False
            for shift in range(1, best_period):
                if i + shift >= n:
                    break
                sp, sc = best_run_at(i + shift)
                if sp == best_period and sc * sp >= best_count * best_period and (i + shift + sc * sp) == n:
                    for k in range(shift):
                        result.append((1, [child_ids[i + k]]))
                    i += shift
                    shifted = True
                    break
            if shifted:
                continue

        if best_count >= 2 and best_period >= 1:
            result.append((best_count, child_ids[i : i + best_period]))
            i += best_count * best_period
        else:
            result.append((1, [child_ids[i]]))
            i += 1
    return result


def _collect_subtree_ids(root_id: str, nodes_by_id: dict[str, GraphNode]) -> set[str]:
    out = {root_id}
    stack = [root_id]
    while stack:
        cur = stack.pop()
        n = nodes_by_id.get(cur)
        if not n:
            continue
        for cid in n.children:
            if cid not in out:
                out.add(cid)
                stack.append(cid)
    return out


def _summarize_weight_dtypes(nodes_by_id: dict[str, GraphNode], root_children: list[str]) -> tuple[str, DtypeSource]:
    bytes_by_dtype: dict[str, int] = defaultdict(int)
    source_rank = {"checkpoint": 3, "quant_config": 2, "config_dtype": 1, "meta_default": 0}
    best_source: DtypeSource = "meta_default"

    def walk(nid: str, mult: int) -> None:
        nonlocal best_source
        n = nodes_by_id.get(nid)
        if not n:
            return
        cur_mult = mult * max(1, n.repeat_count)
        for p in n.parameters:
            if p.tied_to is not None:
                continue
            bytes_by_dtype[p.logical_dtype] += p.total_bytes * cur_mult
            if source_rank.get(p.dtype_source, 0) > source_rank.get(best_source, 0):
                best_source = p.dtype_source
        for cid in n.children:
            walk(cid, cur_mult)

    for rc in root_children:
        walk(rc, 1)

    total_b = sum(bytes_by_dtype.values())
    if total_b <= 0:
        return "unknown", best_source
    ranked = sorted(bytes_by_dtype.items(), key=lambda kv: -kv[1])
    if len(ranked) == 1 or (ranked[0][1] / total_b) >= 0.995:
        return ranked[0][0], best_source
    parts = []
    for dt, b in ranked[:3]:
        pct = b * 100.0 / total_b
        if pct >= 0.5:
            parts.append(f"{dt} {pct:.0f}%")
        else:
            parts.append(f"{dt} <1%")
    return f"Mixed ({', '.join(parts)})", best_source


def _indexed_module_prefix(node: GraphNode | None) -> str | None:
    """Return the parent module-path prefix if `node` is an indexed module (e.g. `layers.0` -> `layers`)."""
    if node is None or node.kind != "module" or not node.module_path:
        return None
    parts = node.module_path.split(".")
    if not parts[-1].isdigit():
        return None
    return ".".join(parts[:-1])


def lift_trace_to_ir(
    trace: RawTrace,
    model: torch.nn.Module,
    config: Any,
    model_id: str,
    display_name: str,
    source_kind: SourceKind,
    task_archetype: TaskArchetype,
    trace_mode: TraceMode,
    source_mapper: SourceMapper,
    ckpt_meta: CheckpointMetadata,
    batch_size: int = 1,
    seq_len: int = 16,
    decoder_seq_len: int | None = None,
    trace_batch: int | None = None,
    trace_seq: int | None = None,
    trace_decoder_seq: int | None = None,
    probe2_shapes: dict[str, list[int]] | None = None,
    probe2_batch: int | None = None,
    probe2_seq: int | None = None,
    probe2_decoder_seq: int | None = None,
) -> ModelIR:
    executed_mod_paths = {ev.module_path for ev in trace.modules}
    tied_canonical, tied_mod_pairs = _detect_tied_weights(model, executed_mod_paths=executed_mod_paths)
    tied_aliases: dict[int, list[str]] = defaultdict(list)
    for _pname, _p in model.named_parameters(remove_duplicate=False):
        tied_aliases[id(_p)].append(_pname)
    model_params_by_name: dict[str, torch.nn.Parameter] = dict(model.named_parameters(remove_duplicate=False))
    attached_param_names: set[str] = set()
    nodes_by_id: dict[str, GraphNode] = {}
    root_children: list[str] = []

    b1 = trace_batch if trace_batch is not None else batch_size
    s1 = trace_seq if trace_seq is not None else seq_len
    sdec1 = trace_decoder_seq if trace_decoder_seq is not None else decoder_seq_len
    b2 = probe2_batch if probe2_batch is not None else b1
    s2 = probe2_seq if probe2_seq is not None else s1
    sdec2 = probe2_decoder_seq if probe2_decoder_seq is not None else sdec1

    _, config_dtype = extract_config_dtype(config)
    quant_cfg = ckpt_meta.summary.quantization
    if quant_cfg is None:
        raw_q = getattr(config, "quantization_config", None)
        if hasattr(raw_q, "to_dict"):
            quant_cfg = raw_q.to_dict()
        elif isinstance(raw_q, dict):
            quant_cfg = raw_q

    # Detect authentic activation dtype from traced floating-point activations
    act_dtype = config_dtype or "float32"
    for ev in trace.modules:
        if ev.outputs:
            dt = normalize_torch_dtype_str(ev.outputs[0].dtype)
            if dt in ("bfloat16", "float16", "float32"):
                act_dtype = dt
                break

    _token_id_arg_names = {"input_ids", "decoder_input_ids", "token_type_ids"}
    _control_arg_names = {
        "offs",
        "attention_mask",
        "decoder_attention_mask",
        "causal_mask",
        "attn_mask",
        "position_ids",
        "cache_position",
        "top_k_index",
        "topk_indices",
        "router_indices",
        "selected_experts",
        "expert_ids",
        "index",
        "indices",
    }

    def classify_role(arg_name: str | None, dtype: str) -> TensorRole:
        nm = (arg_name or "").strip().lower()
        if nm in _token_id_arg_names:
            return "activation"
        if nm in _control_arg_names or nm.endswith(("_mask", "_index", "_indices", "_ids", "_offs")):
            return "control"
        if dtype in ("int64", "int32", "int16", "uint8", "bool"):
            return "control"
        return "activation"

    def enrich_spec(
        sp: TensorSpec,
        context_family: str | None = None,
        arg_name: str | None = None,
    ) -> TensorSpec:
        sh2 = probe2_shapes.get(sp.tensor_id) if probe2_shapes else None
        sym = solve_symbolic_shape_dual(
            shape1=sp.shape,
            shape2=sh2,
            b1=b1,
            s1=s1,
            b2=b2,
            s2=s2,
            config=config,
            sdec1=sdec1,
            sdec2=sdec2,
            context_family=context_family,
        )
        concrete = eval_concrete_shape(sym, sp.shape, batch_size, seq_len, decoder_seq_len=decoder_seq_len)
        resolved_name = arg_name if arg_name is not None else sp.name
        return TensorSpec(
            tensor_id=sp.tensor_id,
            name=resolved_name,
            role=classify_role(resolved_name, sp.dtype),
            shape=concrete,
            sym_shape=sym,
            dtype=sp.dtype,
        )

    # 1. Create Input I/O nodes
    for sp in trace.root_inputs:
        in_name = (sp.name or "input").split(".")[0]
        nid = f"input.{in_name}"
        if nid in nodes_by_id:
            continue
        esp = enrich_spec(sp)
        nodes_by_id[nid] = GraphNode(
            id=nid,
            kind="io",
            label=in_name,
            subtitle=format_shape_comment(esp.shape, esp.sym_shape),
            family="structure",
            visual_shape="io",
            parent_id=None,
            outputs=[esp],
        )
        root_children.append(nid)

    # 2. Build module nodes
    mod_events_by_id: dict[str, TracedModuleEvent] = {}
    mod_meta_by_id: dict[str, tuple[SemanticFamily, bool, bool]] = {}  # node_id -> (family, is_moe_exp, is_cross)
    mod_arg_names_by_id: dict[str, dict[str, str]] = {}  # node_id -> {tensor_id: arg_name}
    for ev in trace.modules:
        mod_events_by_id[ev.event_id] = ev
        label, subtitle, badges, family, vshape, glyph, is_moe_exp, is_cross = _classify_module(ev, config)
        mod_meta_by_id[ev.event_id] = (family, is_moe_exp, is_cross)
        in_specs = [
            enrich_spec(
                s,
                context_family=family,
                arg_name=(ev.input_arg_names[idx] if idx < len(ev.input_arg_names) else None),
            )
            for idx, s in enumerate(ev.inputs)
        ]
        out_specs = [enrich_spec(s, context_family=family) for s in ev.outputs]
        params = collect_direct_parameters(
            ev.module,
            ev.module_path,
            tied_canonical,
            ckpt_meta,
            config_dtype=config_dtype,
            quant_cfg=quant_cfg,
            tied_aliases=tied_aliases,
        )
        for p in params:
            attached_param_names.add(p.name)
        is_noop_module = (
            isinstance(ev.module, (torch.nn.Dropout, torch.nn.Identity))
            and not ev.module.training
            and not params
        )
        metrics = estimate_leaf_metrics(
            ev.module,
            params,
            config,
            family,
            is_moe_experts=is_moe_exp,
            task_archetype=task_archetype,
            outputs=out_specs,
            trace_batch=batch_size,
            trace_seq=seq_len,
            act_dtype=act_dtype,
            is_cross_attention=is_cross,
            module_path=ev.module_path,
        )

        arg_map: dict[str, str] = {}
        for sp, aname in zip(ev.inputs, ev.input_arg_names):
            if aname and sp.tensor_id not in arg_map:
                arg_map[sp.tensor_id] = aname
        mod_arg_names_by_id[ev.event_id] = arg_map

        node = GraphNode(
            id=ev.event_id,
            kind="module",
            label=label,
            subtitle=subtitle,
            badges=badges,
            family=family,
            visual_shape=vshape,
            glyph=glyph,
            parent_id=ev.parent_event_id,
            is_plumbing=is_noop_module,
            module_path=ev.module_path,
            module_class=ev.module_class,
            inputs=in_specs,
            outputs=out_specs,
            parameters=params,
            metrics=metrics,
            source_refs=list(ev.source_refs),
        )
        nodes_by_id[ev.event_id] = node
        if ev.parent_event_id and ev.parent_event_id in nodes_by_id:
            nodes_by_id[ev.parent_event_id].children.append(ev.event_id)
        else:
            root_children.append(ev.event_id)

    # 3. Build primitive op nodes (and param source chips for param-only ops!)
    leaf_atomic_classes = (
        torch.nn.Linear,
        torch.nn.Embedding,
        torch.nn.LayerNorm,
        torch.nn.RMSNorm,
        torch.nn.Dropout,
        torch.nn.Conv1d,
        torch.nn.Conv2d,
    )
    op_redirect: dict[str, str] = {}
    op_events_by_id: dict[str, TracedOpEvent] = {}
    param_node_edges: list[tuple[str, str, TensorSpec]] = []  # (param_nid, op_nid, param_spec)

    for op in trace.ops:
        parent_ev = mod_events_by_id.get(op.parent_event_id) if op.parent_event_id else None
        if parent_ev is not None and isinstance(parent_ev.module, leaf_atomic_classes):
            op_redirect[op.event_id] = parent_ev.event_id
            continue

        op_events_by_id[op.event_id] = op
        op_low = op.op_name.lower()
        parent_node = nodes_by_id.get(op.parent_event_id) if op.parent_event_id else None
        parent_fam = parent_node.family if parent_node is not None else None
        parent_is_moe = mod_meta_by_id.get(op.parent_event_id, ("structure", False, False))[1] if op.parent_event_id else False
        parent_leaf = (parent_node.module_path or parent_node.label).split(".")[-1] if parent_node is not None else None
        out_specs = [enrich_spec(s, context_family=parent_fam) for s in op.outputs]
        in_specs = [
            enrich_spec(
                s,
                context_family=parent_fam,
                arg_name=(op.input_arg_names[idx] if idx < len(op.input_arg_names) else None),
            )
            for idx, s in enumerate(op.inputs)
        ]
        op_arg_map: dict[str, str] = {}
        for sp, aname in zip(op.inputs, op.input_arg_names):
            if aname and sp.tensor_id not in op_arg_map:
                op_arg_map[sp.tensor_id] = aname
        if op_arg_map:
            mod_arg_names_by_id[op.event_id] = op_arg_map

        is_mask_util = bool(op.source_refs and any("masking_utils" in r.file for r in op.source_refs))
        is_integer_index_op = bool(
            out_specs and all(s.dtype in ("int64", "int32", "int16", "uint8", "bool") for s in out_specs)
        )
        is_no_input_const = (not in_specs) and (not op.param_inputs) and (not op.buffer_inputs)
        is_plumbing = (
            is_mask_util
            or is_integer_index_op
            or is_no_input_const
            or op_low in _PLUMBING_OPS
            or (op_low.startswith("__") and op_low not in _MEANINGFUL_OP_MAP)
        )
        if not is_plumbing and op_low in _MEANINGFUL_OP_MAP:
            label, family, vshape, glyph = _MEANINGFUL_OP_MAP[op_low]
        else:
            label = op.op_name
            family = "op"
            vshape = "box"
            glyph = None
            is_plumbing = True if (is_mask_util or is_integer_index_op or is_no_input_const or op_low in _PLUMBING_OPS) else is_plumbing

        op_metrics = estimate_op_metrics(op.op_name, op.all_in_shapes, out_specs, b1, s1)
        # Attach parameters from uninvoked submodules used directly by functional compute ops
        # (e.g. Qwen4 DeltaNet calling `F.conv1d(x, self.conv1d.weight.squeeze(1).unsqueeze(1))`).
        # Plumbing ops (squeeze, unsqueeze, transpose, etc.) NEVER own parameters!
        op_direct_params = []
        if op.param_inputs and not is_plumbing:
            from ..safetensors_meta import resolve_param_storage
            from ..schema import ParameterInfo
            seen_pin_names: set[str] = set()
            for pin in op.param_inputs:
                if pin.name in attached_param_names or pin.name in seen_pin_names:
                    continue
                seen_pin_names.add(pin.name)
                raw_p = model_params_by_name.get(pin.name)
                if raw_p is None:
                    continue
                attached_param_names.add(pin.name)
                canon = tied_canonical.get(id(raw_p))
                tied_to = canon if (canon and canon != pin.name) else None
                resolved = resolve_param_storage(
                    param_name=pin.name,
                    logical_shape=list(raw_p.shape),
                    meta_dtype=normalize_torch_dtype_str(raw_p.dtype),
                    ckpt_meta=ckpt_meta,
                    config_dtype=config_dtype,
                    quant_cfg=quant_cfg,
                )
                pinfo = ParameterInfo(
                    name=pin.name,
                    shape=list(raw_p.shape),
                    num_params=int(raw_p.numel()),
                    meta_dtype=normalize_torch_dtype_str(raw_p.dtype),
                    logical_dtype=resolved.logical_dtype,
                    storage_dtype=resolved.storage_dtype,
                    storage_shape=resolved.storage_shape,
                    pack_factor=resolved.pack_factor,
                    bits_per_elem=resolved.bits_per_elem,
                    effective_bits_per_elem=resolved.effective_bits_per_elem,
                    group_size=resolved.group_size,
                    quant_method=resolved.quant_method,
                    dtype_source=resolved.dtype_source,
                    checkpoint_dtype=resolved.checkpoint_dtype,
                    shard=resolved.shard,
                    byte_size=resolved.byte_size,
                    aux_bytes=resolved.aux_bytes,
                    total_bytes=resolved.total_bytes,
                    aux_tensors=resolved.aux_tensors,
                    tied_to=tied_to,
                    quant_meta=resolved.quant_meta,
                )
                op_direct_params.append(pinfo)
            if op_direct_params:
                op_metrics = apply_op_parameters_metrics(
                    op_metrics,
                    op.op_name,
                    op_direct_params,
                    config,
                    is_moe_experts=parent_is_moe,
                    parent_leaf=parent_leaf,
                )

        subtitle = None
        if op_metrics.gemm_shapes:
            g = op_metrics.gemm_shapes[0]
            subtitle = f"K={g.k} → N={g.n}"
        elif out_specs and vshape == "box":
            subtitle = "×".join(str(x) for x in out_specs[0].shape[-2:]) if len(out_specs[0].shape) >= 2 else None

        refs = list(op.source_refs)
        node = GraphNode(
            id=op.event_id,
            kind="op",
            label=label,
            subtitle=subtitle,
            family=family,
            visual_shape=vshape,
            glyph=glyph,
            parent_id=op.parent_event_id,
            is_plumbing=is_plumbing,
            op_name=op.op_name,
            op_attrs=op.op_attrs,
            inputs=in_specs,
            outputs=out_specs,
            parameters=op_direct_params,
            metrics=op_metrics,
            source_refs=refs,
        )
        nodes_by_id[op.event_id] = node
        if op.parent_event_id and op.parent_event_id in nodes_by_id:
            nodes_by_id[op.parent_event_id].children.append(op.event_id)
        else:
            root_children.append(op.event_id)

        # If a non-plumbing op has no activation inputs but consumes learned parameters/buffers
        # (e.g., `1 + self.weight` in Gemma3/Qwen4 RMSNorm or `exp(self.A_log)` in DeltaNet),
        # emit an explicit compact `kind="param"` source chip so `in_degree >= 1`!
        source_pins = op.param_inputs or op.buffer_inputs
        if not is_plumbing and not in_specs and source_pins:
            p_in = source_pins[0]
            short_p = p_in.name.split(".")[-1]
            p_nid = f"param.{op.parent_event_id or 'root'}.{short_p}"
            if p_nid not in nodes_by_id:
                p_refs = list(refs)
                if not p_refs and op.parent_event_id and op.parent_event_id in nodes_by_id:
                    p_refs = list(nodes_by_id[op.parent_event_id].source_refs[:1])
                p_sym_shape: list[str | int] = list(p_in.shape)
                p_spec = TensorSpec(
                    tensor_id=f"param_t_{p_nid}",
                    name=short_p,
                    role="weight",
                    shape=list(p_in.shape),
                    sym_shape=p_sym_shape,
                    dtype=p_in.dtype,
                )
                p_node = GraphNode(
                    id=p_nid,
                    kind="param",
                    label=short_p,
                    subtitle=f"[{'×'.join(str(x) for x in p_in.shape)}] {p_in.dtype}",
                    family="param",
                    visual_shape="param",
                    parent_id=op.parent_event_id,
                    outputs=[p_spec],
                    source_refs=p_refs,
                )
                nodes_by_id[p_nid] = p_node
                if op.parent_event_id and op.parent_event_id in nodes_by_id:
                    # Insert param source before the consuming op
                    ch = nodes_by_id[op.parent_event_id].children
                    idx = ch.index(op.event_id) if op.event_id in ch else len(ch)
                    ch.insert(idx, p_nid)
                else:
                    root_children.insert(max(0, len(root_children) - 1), p_nid)
            else:
                p_spec = nodes_by_id[p_nid].outputs[0]
            param_node_edges.append((p_nid, op.event_id, p_spec))

    # 3b. Leaf-first parameter delegation: move container parameters down to the deepest
    # unambiguous visible compute op that consumes them (e.g. Experts -> GroupedMM,
    # Router -> Linear, RMSNorm -> rms_norm/mul, DeltaNet/Mamba -> add/exp). Containers aggregate.
    def _delegate_container_params() -> None:
        for mod_id, mod_ev in mod_events_by_id.items():
            mod_node = nodes_by_id.get(mod_id)
            if mod_node is None or not mod_node.parameters or not mod_node.children:
                continue
            consumers_by_pname: dict[str, list[str]] = defaultdict(list)
            for cid in mod_node.children:
                cn = nodes_by_id.get(cid)
                if cn is None or cn.kind != "op" or cn.is_plumbing:
                    continue
                op_ev = op_events_by_id.get(cid)
                if op_ev is None or not op_ev.param_inputs:
                    continue
                for pname in {pin.name for pin in op_ev.param_inputs}:
                    consumers_by_pname[pname].append(cid)

            remaining_params = []
            delegated_ops: set[str] = set()
            for pinfo in mod_node.parameters:
                consumers = consumers_by_pname.get(pinfo.name, [])
                if len(consumers) == 1:
                    target_op = nodes_by_id[consumers[0]]
                    target_op.parameters.append(pinfo)
                    delegated_ops.add(consumers[0])
                else:
                    remaining_params.append(pinfo)

            if not delegated_ops:
                continue

            mod_node.parameters = remaining_params
            mod_fam, mod_is_moe, mod_is_cross = mod_meta_by_id[mod_id]
            mod_leaf = (mod_node.module_path or mod_node.label).split(".")[-1]
            for op_id in delegated_ops:
                op_node = nodes_by_id[op_id]
                op_node.metrics = apply_op_parameters_metrics(
                    op_node.metrics,
                    op_node.op_name or "",
                    op_node.parameters,
                    config,
                    is_moe_experts=mod_is_moe,
                    parent_leaf=mod_leaf,
                )
                if (op_node.op_name or "").lower() in ("grouped_mm", "_grouped_mm") and op_node.parameters:
                    p_leaf = max(op_node.parameters, key=lambda x: x.num_params).name.split(".")[-1]
                    op_node.label = f"GroupedMM ({p_leaf})"
                    if op_node.metrics.gemm_shapes:
                        g = op_node.metrics.gemm_shapes[0]
                        op_node.subtitle = f"K={g.k} → N={g.n}"

            mod_node.metrics = estimate_leaf_metrics(
                mod_ev.module,
                mod_node.parameters,
                config,
                mod_fam,
                is_moe_experts=mod_is_moe,
                task_archetype=task_archetype,
                outputs=mod_node.outputs,
                trace_batch=batch_size,
                trace_seq=seq_len,
                act_dtype=act_dtype,
                is_cross_attention=mod_is_cross,
                module_path=mod_ev.module_path,
            )

    _delegate_container_params()

    # 4. Create Output I/O node(s)
    primary_out_names = ("logits", "last_hidden_state", "pooler_output", "prediction_logits")
    chosen_outs = [s for s in trace.root_outputs if (s.name or "") in primary_out_names]
    if not chosen_outs and trace.root_outputs:
        chosen_outs = [trace.root_outputs[0]]

    output_node_ids: list[str] = []
    for sp in chosen_outs:
        out_name = sp.name or "output"
        nid = f"output.{out_name}"
        if nid in nodes_by_id:
            continue
        esp = enrich_spec(sp)
        nodes_by_id[nid] = GraphNode(
            id=nid,
            kind="io",
            label=out_name,
            subtitle=format_shape_comment(esp.shape, esp.sym_shape),
            family="structure",
            visual_shape="io",
            parent_id=None,
            inputs=[esp],
        )
        root_children.append(nid)
        output_node_ids.append(nid)

    # 5. Unwrap trivial top-level backbone wrapper (e.g. `model`, `transformer`, `bert`)
    backbone_names = {"model", "transformer", "bert", "roberta", "gpt_neox"}
    for bname in backbone_names:
        if bname in nodes_by_id and nodes_by_id[bname].parent_id is None and len(nodes_by_id[bname].children) >= 2:
            bnode = nodes_by_id[bname]
            idx = root_children.index(bname)
            promoted = list(bnode.children)
            for cid in promoted:
                if cid in nodes_by_id:
                    nodes_by_id[cid].parent_id = None
            root_children = root_children[:idx] + promoted + root_children[idx + 1 :]
            op_redirect[bname] = promoted[-1]
            del nodes_by_id[bname]
            break

    # 6. Verified Periodic & Run-Length Repeat Folding
    def apply_repeat_folding(parent_id: str | None, children_list: list[str]) -> list[str]:
        for cid in list(children_list):
            if cid in nodes_by_id and nodes_by_id[cid].children:
                nodes_by_id[cid].children = apply_repeat_folding(cid, nodes_by_id[cid].children)

        new_children: list[str] = []
        i = 0
        m = len(children_list)
        repeat_counter = 0
        while i < m:
            cid = children_list[i]
            prefix = _indexed_module_prefix(nodes_by_id.get(cid))
            if prefix is None:
                new_children.append(cid)
                i += 1
                continue

            j = i + 1
            while j < m and _indexed_module_prefix(nodes_by_id.get(children_list[j])) == prefix:
                j += 1

            run = children_list[i:j]
            if len(run) < 2:
                new_children.extend(run)
                i = j
                continue

            folded = _fold_periodic_sequence(run, nodes_by_id)
            run_offset = 0
            for rep_count, template_ids in folded:
                if rep_count == 1:
                    new_children.extend(template_ids)
                    run_offset += len(template_ids)
                else:
                    repeat_counter += 1
                    period = len(template_ids)
                    covered_ids = run[run_offset : run_offset + rep_count * period]
                    dropped_ids = covered_ids[period:]
                    first_node = nodes_by_id[template_ids[0]]
                    rep_id = f"{prefix or 'stack'}.repeat_{repeat_counter}"

                    indices = []
                    for cid_cov in covered_ids:
                        tail = (nodes_by_id[cid_cov].module_path or "").split(".")[-1]
                        if tail.isdigit():
                            indices.append(int(tail))

                    last_node = nodes_by_id[covered_ids[-1]]
                    # Map last covered layer's outputs onto repeat box AND keep template's internal output tids
                    rep_outputs = list(last_node.outputs)
                    if period == 1:
                        rep_label = first_node.label
                        rep_children = list(first_node.children)
                        for gc in rep_children:
                            if gc in nodes_by_id:
                                nodes_by_id[gc].parent_id = rep_id
                        rep_badges = list(first_node.badges)
                        rep_class = first_node.module_class
                        rep_refs = list(first_node.source_refs)
                        rep_params = list(first_node.parameters)
                        rep_inputs = list(first_node.inputs)
                        # Keep template output tensor_ids on rep_node too so boundary ports map cleanly!
                        template_out_specs = list(first_node.outputs)
                        if template_ids[0] in mod_arg_names_by_id:
                            mod_arg_names_by_id[rep_id] = dict(mod_arg_names_by_id[template_ids[0]])
                        for d_id in covered_ids:
                            for sub_id in _collect_subtree_ids(d_id, nodes_by_id):
                                if d_id != template_ids[0]:
                                    op_redirect[sub_id] = rep_id
                                    nodes_by_id.pop(sub_id, None)
                        op_redirect[template_ids[0]] = rep_id
                        nodes_by_id.pop(template_ids[0], None)
                        # Preserve first_node's own metrics (e.g. direct params) before aggregation
                        rep_own_metrics = first_node.metrics
                        rep_internal_out_tids = [s.tensor_id for s in template_out_specs]
                    else:
                        rep_label = "Group"
                        rep_children = list(template_ids)
                        for tid in template_ids:
                            nodes_by_id[tid].parent_id = rep_id
                        rep_badges = [f"{period} layers/group"]
                        rep_class = first_node.module_class
                        rep_refs = list(first_node.source_refs)
                        rep_params = []
                        rep_inputs = list(first_node.inputs)
                        if template_ids[0] in mod_arg_names_by_id:
                            mod_arg_names_by_id[rep_id] = dict(mod_arg_names_by_id[template_ids[0]])
                        rep_internal_out_tids = [s.tensor_id for s in nodes_by_id[template_ids[-1]].outputs]
                        for d_id in dropped_ids:
                            for sub_id in _collect_subtree_ids(d_id, nodes_by_id):
                                op_redirect[sub_id] = rep_id
                                nodes_by_id.pop(sub_id, None)
                        rep_own_metrics = NodeMetrics()

                    idx_range = f"L{indices[0]}–L{indices[-1]}" if len(indices) >= 2 else ""
                    rep_node = GraphNode(
                        id=rep_id,
                        kind="repeat",
                        label=rep_label,
                        subtitle=f"× {rep_count}" + (f" ({idx_range})" if idx_range else ""),
                        badges=rep_badges,
                        family="structure",
                        visual_shape="box",
                        parent_id=parent_id,
                        children=rep_children,
                        repeat_count=rep_count,
                        repeat_indices=indices,
                        is_expandable=bool(rep_children),
                        module_path=f"{prefix}[{indices[0]}..{indices[-1]}]" if indices else prefix,
                        module_class=rep_class,
                        op_attrs={"_template_out_tids": rep_internal_out_tids},
                        inputs=rep_inputs,
                        outputs=rep_outputs,
                        parameters=rep_params,
                        metrics=rep_own_metrics,
                        source_refs=rep_refs,
                    )
                    nodes_by_id[rep_id] = rep_node
                    new_children.append(rep_id)
                    run_offset += rep_count * period
            i = j
        return new_children

    root_children = apply_repeat_folding(None, root_children)

    # 7. Resolve producer -> consumer dataflow edges + explicit container boundary ports!
    def resolve_node_id(nid: str) -> str | None:
        seen: set[str] = set()
        cur = nid
        while cur in op_redirect and cur not in seen:
            seen.add(cur)
            cur = op_redirect[cur]
        return cur if cur in nodes_by_id else None

    def is_ancestor(anc: str, desc: str) -> bool:
        cur = nodes_by_id.get(desc)
        while cur is not None and cur.parent_id is not None:
            if cur.parent_id == anc:
                return True
            cur = nodes_by_id.get(cur.parent_id)
        return False

    def depth_of(x: str) -> int:
        d = 0
        cur = nodes_by_id.get(x)
        while cur and cur.parent_id:
            d += 1
            cur = nodes_by_id.get(cur.parent_id)
        return d

    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, str, str | None, str | None, bool]] = set()
    edge_seq = 0

    def add_edge(
        src: str,
        dst: str,
        tensor_id: str | None,
        kind: EdgeKind = "data",
        label: str | None = None,
        spec: TensorSpec | None = None,
        source_port: str | None = None,
        target_port: str | None = None,
        is_boundary: bool = False,
        arg_name: str | None = None,
    ) -> GraphEdge | None:
        nonlocal edge_seq
        if src == dst or src not in nodes_by_id or dst not in nodes_by_id:
            return None
        if not is_boundary and (is_ancestor(src, dst) or is_ancestor(dst, src)):
            return None
        key = (src, dst, kind, source_port, target_port, is_boundary)
        if key in seen_edges:
            return None
        seen_edges.add(key)
        edge_seq += 1
        e = GraphEdge(
            id=f"e_{edge_seq}",
            source=src,
            target=dst,
            source_port=source_port,
            target_port=target_port,
            is_boundary=is_boundary,
            tensor_id=tensor_id,
            arg_name=arg_name,
            kind=kind,
            label=label,
            shape=list(spec.shape) if spec else [],
            sym_shape=list(spec.sym_shape) if spec else [],
            dtype=spec.dtype if spec else None,
        )
        edges.append(e)
        return e

    # Add explicit param -> op edges first
    for p_nid, op_nid, p_spec in param_node_edges:
        if p_nid in nodes_by_id and op_nid in nodes_by_id:
            add_edge(p_nid, op_nid, p_spec.tensor_id, kind="param", label=p_spec.name, spec=p_spec, arg_name=p_spec.name)

    # Map tensor_id -> ALL candidate producer node_ids
    tensor_to_producers: dict[str, list[str]] = defaultdict(list)
    for nid, n in nodes_by_id.items():
        for sp in n.outputs:
            if nid not in tensor_to_producers[sp.tensor_id]:
                tensor_to_producers[sp.tensor_id].append(nid)
    for tid, prod_id in trace.tensor_producers.items():
        r = resolve_node_id(prod_id)
        if r and r not in tensor_to_producers[tid]:
            tensor_to_producers[tid].append(r)

    def pick_best_producer(tid: str, dst_id: str, prefer_same_parent_only: bool = False) -> str | None:
        cands = [
            c
            for c in tensor_to_producers.get(tid, [])
            if c != dst_id and c in nodes_by_id and not is_ancestor(c, dst_id) and not is_ancestor(dst_id, c)
        ]
        if not cands:
            return None
        dst_parent = nodes_by_id[dst_id].parent_id
        same_parent = [c for c in cands if nodes_by_id[c].parent_id == dst_parent]
        if same_parent:
            same_parent.sort(
                key=lambda c: (
                    0 if nodes_by_id[c].kind in ("module", "repeat", "io") else 1,
                    nodes_by_id[c].is_plumbing,
                )
            )
            return same_parent[0]
        if prefer_same_parent_only:
            return None
        cands.sort(key=lambda c: (depth_of(c), 0 if nodes_by_id[c].kind in ("module", "repeat", "io") else 1))
        return cands[0]

    # Step 7a: Wire direct sibling & top-level dataflow edges (keeping container internals scoped!)
    # If a child `dst` inside container `P` consumes a tensor produced OUTSIDE `P`,
    # we will route it through `P`'s input port (`upstream -> P.in_port` and `P.in_port -> dst`)!
    external_needed_inputs: dict[str, list[tuple[TensorSpec, str | None]]] = defaultdict(list)  # container_id -> [(spec, arg_name)]

    for nid, n in nodes_by_id.items():
        arg_map = mod_arg_names_by_id.get(nid, {})
        for sp in n.inputs:
            src_same = pick_best_producer(sp.tensor_id, nid, prefer_same_parent_only=True)
            if src_same is not None:
                ekind: EdgeKind = "skip" if (n.family == "residual" and n.glyph == "add" and len(n.inputs) >= 2) else "data"
                aname = arg_map.get(sp.tensor_id) or sp.name
                add_edge(src_same, nid, sp.tensor_id, kind=ekind, spec=sp, arg_name=aname)
                continue

            # Producer is outside `n.parent_id`!
            if n.parent_id is not None and n.parent_id in nodes_by_id:
                # Record that parent container needs this tensor entering via an input port
                external_needed_inputs[n.parent_id].append((sp, arg_map.get(sp.tensor_id) or sp.name))
            else:
                src_any = pick_best_producer(sp.tensor_id, nid, prefer_same_parent_only=False)
                if src_any is not None:
                    ekind_any: EdgeKind = "skip" if (n.family == "residual" and n.glyph == "add" and len(n.inputs) >= 2) else "data"
                    aname = arg_map.get(sp.tensor_id) or sp.name
                    add_edge(src_any, nid, sp.tensor_id, kind=ekind_any, spec=sp, arg_name=aname)

    # Propagate external_needed_inputs upward so nested containers also expose ports cleanly!
    # Process deepest containers first.
    container_ids = sorted(
        [nid for nid, n in nodes_by_id.items() if n.children],
        key=lambda x: -depth_of(x),
    )
    for cid in container_ids:
        cnode = nodes_by_id[cid]
        seen_in_tids = {sp.tensor_id for sp in cnode.inputs}
        # Also ensure every externally needed input of a child is in cnode.inputs (or produced by a sibling of cnode)
        for sp, aname in external_needed_inputs.get(cid, []):
            if sp.tensor_id not in seen_in_tids:
                # Check if produced inside cid (if so, no port needed)
                inner_prod = [
                    p for p in tensor_to_producers.get(sp.tensor_id, [])
                    if p in nodes_by_id and is_ancestor(cid, p)
                ]
                if inner_prod:
                    continue
                seen_in_tids.add(sp.tensor_id)
                cnode.inputs.append(sp)
                if aname and sp.tensor_id not in mod_arg_names_by_id.setdefault(cid, {}):
                    mod_arg_names_by_id[cid][sp.tensor_id] = aname
                # Wire upstream -> cnode (or propagate up if upstream is outside cnode.parent_id)
                src_same = pick_best_producer(sp.tensor_id, cid, prefer_same_parent_only=True)
                if src_same is not None:
                    add_edge(src_same, cid, sp.tensor_id, kind="data", spec=sp, arg_name=aname)
                elif cnode.parent_id is not None and cnode.parent_id in nodes_by_id:
                    external_needed_inputs[cnode.parent_id].append((sp, aname))
                else:
                    src_any = pick_best_producer(sp.tensor_id, cid, prefer_same_parent_only=False)
                    if src_any is not None:
                        add_edge(src_any, cid, sp.tensor_id, kind="data", spec=sp, arg_name=aname)

    # Step 7b: Build explicit Input & Output Ports and intra-container boundary edges for every container!
    # Helper: given a container `cid` and tensor_id `tid`, find direct children of `cid` that produce `tid`
    def find_inner_producer_children(cid: str, tid: str) -> list[str]:
        child_set = set(nodes_by_id[cid].children)
        prods = [p for p in tensor_to_producers.get(tid, []) if p in child_set]
        if prods:
            # Prefer non-plumbing or module/repeat over raw plumbing
            prods.sort(
                key=lambda p: (
                    nodes_by_id[p].is_plumbing,
                    0 if nodes_by_id[p].kind in ("module", "repeat") else 1,
                )
            )
            return [prods[0]]
        # If producer is deeper inside a child, lift to direct child of `cid`
        for p in tensor_to_producers.get(tid, []):
            cur = p
            while cur in nodes_by_id and nodes_by_id[cur].parent_id != cid:
                cur = nodes_by_id[cur].parent_id or ""
            if cur in child_set:
                return [cur]
        return []

    for cid in container_ids:
        cnode = nodes_by_id[cid]
        child_ids = [ch for ch in cnode.children if ch in nodes_by_id]
        if not child_ids:
            continue

        # --- INPUT PORTS ---
        in_port_by_tid: dict[str, PortSpec] = {}
        arg_map = mod_arg_names_by_id.get(cid, {})
        for idx, sp in enumerate(cnode.inputs):
            if sp.tensor_id in in_port_by_tid:
                continue
            # Check which direct children consume this tensor_id
            consumers = [
                ch for ch in child_ids
                if any(isp.tensor_id == sp.tensor_id for isp in nodes_by_id[ch].inputs)
            ]
            if not consumers:
                continue
            raw_nm = arg_map.get(sp.tensor_id) or sp.name
            pname = _short_port_name(raw_nm, f"in_{len(in_port_by_tid)}")
            pid = f"in:{len(in_port_by_tid)}"
            port = PortSpec(
                id=pid,
                name=pname,
                direction="in",
                tensor_id=sp.tensor_id,
                shape=list(sp.shape),
                sym_shape=list(sp.sym_shape),
                dtype=sp.dtype,
            )
            cnode.input_ports.append(port)
            in_port_by_tid[sp.tensor_id] = port
            for ch in consumers:
                add_edge(
                    cid,
                    ch,
                    sp.tensor_id,
                    kind="data",
                    spec=sp,
                    source_port=pid,
                    is_boundary=True,
                    arg_name=pname,
                )

        # Attach target_port onto external incoming edges targeting `cid`
        for e in edges:
            if not e.is_boundary and e.target == cid and e.tensor_id in in_port_by_tid:
                p = in_port_by_tid[e.tensor_id]
                e.target_port = p.id
                if not e.arg_name:
                    e.arg_name = p.name

        # --- OUTPUT PORTS ---
        # For repeat nodes, internal children produced `_template_out_tids` (from layer 0) while
        # external downstream consumers consume `cnode.outputs` (from last folded layer).
        template_out_tids: list[str] = list(cnode.op_attrs.pop("_template_out_tids", []))
        out_port_by_ext_tid: dict[str, PortSpec] = {}

        for idx, sp in enumerate(cnode.outputs):
            inner_tid = template_out_tids[idx] if idx < len(template_out_tids) else sp.tensor_id
            prods = find_inner_producer_children(cid, inner_tid)
            if not prods and inner_tid != sp.tensor_id:
                prods = find_inner_producer_children(cid, sp.tensor_id)
            if not prods:
                continue
            if sp.tensor_id in out_port_by_ext_tid:
                continue
            pname = _short_port_name(sp.name, f"out_{len(out_port_by_ext_tid)}" if len(cnode.outputs) > 1 else "out")
            pid = f"out:{len(out_port_by_ext_tid)}"
            port = PortSpec(
                id=pid,
                name=pname,
                direction="out",
                tensor_id=sp.tensor_id,
                shape=list(sp.shape),
                sym_shape=list(sp.sym_shape),
                dtype=sp.dtype,
            )
            cnode.output_ports.append(port)
            out_port_by_ext_tid[sp.tensor_id] = port
            for pr in prods:
                add_edge(
                    pr,
                    cid,
                    inner_tid,
                    kind="data",
                    spec=sp,
                    target_port=pid,
                    is_boundary=True,
                    arg_name=pname,
                )

        # Attach source_port onto external outgoing edges leaving `cid`
        for e in edges:
            if not e.is_boundary and e.source == cid and e.tensor_id in out_port_by_ext_tid:
                p = out_port_by_ext_tid[e.tensor_id]
                e.source_port = p.id
                if not e.arg_name:
                    e.arg_name = p.name

    # Step 7c: Handle unconsumed dead-end ops (e.g. SSM recurrent state update when use_cache=False,
    # or auxiliary unused intermediates) so Clean View has ZERO hanging nodes!
    # Build raw adjacency (including boundary edges)
    def _prune_or_wire_dead_ends() -> None:
        # Repeat until fixed point
        for _ in range(8):
            out_edges_by_src: dict[str, list[GraphEdge]] = defaultdict(list)
            for e in edges:
                if e.kind == "tied_weight":
                    continue
                out_edges_by_src[e.source].append(e)

            changed = False
            for nid, n in nodes_by_id.items():
                if n.kind in ("io", "param") or n.is_plumbing:
                    continue
                if n.children:
                    continue  # containers handled via output_ports / external edges
                # Check if `n` can reach any non-plumbing sibling, container output boundary, or root output
                q: deque[str] = deque([nid])
                visited: set[str] = {nid}
                reaches_live = False
                while q:
                    cur = q.popleft()
                    for e in out_edges_by_src.get(cur, []):
                        dst = e.target
                        if e.is_boundary and dst == n.parent_id:
                            reaches_live = True
                            break
                        dn = nodes_by_id.get(dst)
                        if dn is None:
                            continue
                        if dn.kind == "io" or not dn.is_plumbing:
                            reaches_live = True
                            break
                        if dst not in visited:
                            visited.add(dst)
                            q.append(dst)
                    if reaches_live:
                        break

                if not reaches_live:
                    parent = nodes_by_id.get(n.parent_id) if n.parent_id else None
                    # If this is an SSM/DeltaNet recurrent state update (e.g., last_recurrent_state),
                    # wire it explicitly to a `state_out` port on the SSM container!
                    if parent is not None and parent.family == "ssm" and n.kind == "op" and n.outputs:
                        state_pid = "out:state"
                        if not any(p.id == state_pid for p in parent.output_ports):
                            sp = n.outputs[0]
                            parent.output_ports.append(
                                PortSpec(
                                    id=state_pid,
                                    name="state_out",
                                    direction="out",
                                    tensor_id=sp.tensor_id,
                                    shape=list(sp.shape),
                                    sym_shape=list(sp.sym_shape),
                                    dtype=sp.dtype,
                                )
                            )
                        add_edge(
                            nid,
                            parent.id,
                            n.outputs[0].tensor_id,
                            kind="state",
                            spec=n.outputs[0],
                            target_port=state_pid,
                            is_boundary=True,
                            arg_name="state_out",
                        )
                        changed = True
                    elif n.kind == "op":
                        # Unused auxiliary op under current trace mode (e.g., unused mask / unused branch):
                        # mark plumbing so Clean View stays 100% live and connected.
                        n.is_plumbing = True
                        changed = True
            if not changed:
                break

    _prune_or_wire_dead_ends()

    # Also mark any clean op whose inputs ONLY come from dead/unconnected plumbing as plumbing
    for _ in range(4):
        in_edges_by_dst: dict[str, list[GraphEdge]] = defaultdict(list)
        for e in edges:
            if e.kind == "tied_weight":
                continue
            in_edges_by_dst[e.target].append(e)
        changed = False
        for nid, n in nodes_by_id.items():
            if n.kind != "op" or n.is_plumbing:
                continue
            # Check backwards reachability to any live source (io, param, non-plumbing node, or container input boundary)
            q: deque[str] = deque([nid])
            visited: set[str] = {nid}
            has_live_src = False
            while q:
                cur = q.popleft()
                for e in in_edges_by_dst.get(cur, []):
                    src = e.source
                    if e.is_boundary and src == n.parent_id:
                        has_live_src = True
                        break
                    sn = nodes_by_id.get(src)
                    if sn is None:
                        continue
                    if sn.kind in ("io", "param") or not sn.is_plumbing:
                        has_live_src = True
                        break
                    if src not in visited:
                        visited.add(src)
                        q.append(src)
                if has_live_src:
                    break
            if not has_live_src:
                n.is_plumbing = True
                changed = True
        if not changed:
            break

    # Step 7d: For any clean module (e.g. T5 relative_attention_bias Embedding) whose only input came from
    # constant index ops (arange/bucket -> plumbing with no live data ancestor), attach an explicit
    # `pos_idx` param/index source chip so `in_degree >= 1`!
    in_edges_final: dict[str, list[GraphEdge]] = defaultdict(list)
    for e in edges:
        if e.kind != "tied_weight":
            in_edges_final[e.target].append(e)

    for nid, n in list(nodes_by_id.items()):
        if n.kind != "module" or n.is_plumbing or n.children:
            continue
        q_in: deque[str] = deque([nid])
        vis_in: set[str] = {nid}
        has_live = False
        while q_in:
            cur = q_in.popleft()
            for e in in_edges_final.get(cur, []):
                if e.is_boundary and e.source == n.parent_id:
                    has_live = True
                    break
                sn = nodes_by_id.get(e.source)
                if sn is None:
                    continue
                if sn.kind in ("io", "param") or not sn.is_plumbing:
                    has_live = True
                    break
                if e.source not in vis_in:
                    vis_in.add(e.source)
                    q_in.append(e.source)
            if has_live:
                break
        if not has_live:
            p_nid = f"param.{nid}.pos_idx"
            in_sp = n.inputs[0] if n.inputs else TensorSpec(tensor_id=f"idx_{nid}", name="pos_idx", shape=[], sym_shape=[], dtype="int64")
            p_spec = TensorSpec(
                tensor_id=f"param_t_{p_nid}",
                name="pos_idx",
                shape=list(in_sp.shape),
                sym_shape=list(in_sp.sym_shape),
                dtype=in_sp.dtype,
            )
            p_node = GraphNode(
                id=p_nid,
                kind="param",
                label="pos_idx",
                subtitle=format_shape_comment(p_spec.shape, p_spec.sym_shape) or in_sp.dtype,
                family="param",
                visual_shape="param",
                parent_id=n.parent_id,
                outputs=[p_spec],
                source_refs=list(n.source_refs[:1]),
            )
            nodes_by_id[p_nid] = p_node
            if n.parent_id and n.parent_id in nodes_by_id:
                ch = nodes_by_id[n.parent_id].children
                idx = ch.index(nid) if nid in ch else len(ch)
                ch.insert(idx, p_nid)
            else:
                root_children.insert(0, p_nid)
            add_edge(p_nid, nid, p_spec.tensor_id, kind="param", label="pos_idx", spec=p_spec, arg_name="pos_idx")

    # Fallback sequential edges if static_fallback mode produced no tensor edges
    if trace_mode == "static_fallback" and not edges:
        def wire_sequential(cids: list[str]) -> None:
            prev = None
            for cid in cids:
                if cid in nodes_by_id and nodes_by_id[cid].children:
                    wire_sequential(nodes_by_id[cid].children)
                if prev is not None:
                    add_edge(prev, cid, None, kind="data")
                prev = cid
        wire_sequential(root_children)

    # Add tied-weight dashed edges
    for src_mod, dst_mod in tied_mod_pairs:
        r_src = resolve_node_id(src_mod)
        r_dst = resolve_node_id(dst_mod)
        if r_src and r_dst and r_src != r_dst:
            add_edge(r_src, r_dst, None, kind="tied_weight", label="tied")

    # Re-run container param delegation after dead-end pruning (e.g. Mamba2/Nemotron-H `A_log`
    # when one branch of `exp(A_log)` is pruned as unused under `use_cache=False`).
    _delegate_container_params()

    # 8. Bottom-up HW-independent metric aggregation (zero double-counting!)
    def aggregate_metrics(nid: str) -> NodeMetrics:
        n = nodes_by_id[nid]
        n.is_expandable = any(cid in nodes_by_id and not nodes_by_id[cid].is_plumbing for cid in n.children)
        if not n.children:
            return n.metrics

        own = n.metrics
        tot_p = own.total_params
        act_p = own.active_params
        flops_tok = own.flops_per_token
        flops_quad = own.flops_quadratic_coeff
        is_causal = own.is_causal_attention
        kv_elems = own.kv_elems_per_token
        kv_b = own.kv_bytes_per_token
        kv_win = own.kv_window_size
        state_b = own.state_bytes_per_seq
        w_bytes = own.weight_bytes
        act_w_bytes = own.active_weight_bytes
        moe_tot_b = own.moe_total_expert_bytes
        moe_n = own.moe_num_experts
        moe_k = own.moe_top_k
        gemms = list(own.gemm_shapes)

        # If this module already owns its own compute FLOPs (e.g. Experts 3D params),
        # don't double-add primitive child `op` FLOPs (like grouped_mm) on top of it!
        own_handles_ops = own.flops_per_token > 0 or own.flops_quadratic_coeff > 0

        for cid in n.children:
            if cid not in nodes_by_id:
                continue
            cn = nodes_by_id[cid]
            cm = aggregate_metrics(cid)
            if cn.kind == "param":
                continue
            tot_p += cm.total_params
            act_p += cm.active_params
            w_bytes += cm.weight_bytes
            act_w_bytes += cm.active_weight_bytes
            kv_elems += cm.kv_elems_per_token
            kv_b += cm.kv_bytes_per_token
            state_b += cm.state_bytes_per_seq
            moe_tot_b += cm.moe_total_expert_bytes
            if cm.moe_num_experts > 0 and moe_n == 0:
                moe_n = cm.moe_num_experts
                moe_k = cm.moe_top_k
            if cm.kv_window_size is not None and kv_win is None:
                kv_win = cm.kv_window_size
            if cm.flops_quadratic_coeff > 0:
                flops_quad += cm.flops_quadratic_coeff
                is_causal = cm.is_causal_attention
            if cn.kind in ("module", "repeat") or not own_handles_ops:
                flops_tok += cm.flops_per_token
            if (
                cn.kind in ("module", "repeat")
                or (cn.kind == "op" and not cn.is_plumbing and not own_handles_ops)
            ) and len(gemms) < 16:
                for g in cm.gemm_shapes[: max(0, 16 - len(gemms))]:
                    # Prefix with child container leaf name if child itself is a compound container
                    # (e.g. `shared_expert.gate_proj` vs `self_attn.q_proj`) for disambiguation!
                    if cn.children and g.name:
                        c_leaf = (cn.module_path or cn.label).split(".")[-1]
                        prefixed = g.name if g.name.startswith(f"{c_leaf}.") else f"{c_leaf}.{g.name}"
                        gemms.append(g.model_copy(update={"name": prefixed}))
                    else:
                        gemms.append(g)

        mult = max(1, n.repeat_count)
        n.metrics = NodeMetrics(
            total_params=tot_p * mult,
            active_params=act_p * mult,
            flops_per_token=flops_tok * mult,
            flops_quadratic_coeff=flops_quad * mult,
            is_causal_attention=is_causal,
            activation_elems_per_token=own.activation_elems_per_token,
            activation_bytes_per_token=own.activation_bytes_per_token,
            kv_elems_per_token=kv_elems * mult,
            kv_bytes_per_token=kv_b * mult,
            kv_window_size=kv_win,
            state_bytes_per_seq=state_b * mult,
            weight_bytes=w_bytes * mult,
            active_weight_bytes=act_w_bytes * mult,
            moe_total_expert_bytes=moe_tot_b * mult,
            moe_num_experts=moe_n,
            moe_top_k=moe_k,
            gemm_shapes=gemms,
        )
        return n.metrics

    total_model_params = 0
    active_model_params = 0
    total_weight_bytes = 0
    active_weight_bytes = 0
    for cid in root_children:
        if cid in nodes_by_id:
            m = aggregate_metrics(cid)
            total_model_params += m.total_params
            active_model_params += m.active_params
            total_weight_bytes += m.weight_bytes
            active_weight_bytes += m.active_weight_bytes

    # Transparent ground-truth parameter audit (NEVER silently hide untraced params!)
    exact_total_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    untraced_params = max(0, exact_total_params - total_model_params)
    if untraced_params > 0:
        trace.warnings.append(
            f"Parameter audit: {untraced_params:,} model parameters were not executed during forward trace."
        )

    weight_dtype_summary, dtype_source = _summarize_weight_dtypes(nodes_by_id, root_children)

    # 9. Build multi-file line_index (preserving impl + call refs!)
    line_index: dict[str, dict[str, LineAnnotation]] = defaultdict(dict)
    ordered_nodes = sorted(nodes_by_id.values(), key=lambda x: (-depth_of(x.id), x.kind == "op"))
    for n in ordered_nodes:
        out_comment = (
            format_shape_comment(n.outputs[0].shape, n.outputs[0].sym_shape)
            if n.outputs
            else None
        )
        for ref in n.source_refs:
            fmap = line_index[ref.file]
            if ref.role in ("impl", "op", "call") and ref.end_line - ref.start_line <= 3:
                for ln in range(ref.start_line, ref.end_line + 1):
                    key = str(ln)
                    ann = fmap.get(key)
                    if ann is None:
                        ann = LineAnnotation(node_ids=[], shape_annotation=None, op_label=None)
                        fmap[key] = ann
                    if n.id not in ann.node_ids:
                        ann.node_ids.append(n.id)
                    if ann.shape_annotation is None and out_comment and not n.is_plumbing:
                        ann.shape_annotation = out_comment
                        ann.op_label = n.label
            elif ref.role in ("definition", "init"):
                key = str(ref.start_line)
                ann = fmap.get(key)
                if ann is None:
                    ann = LineAnnotation(node_ids=[], shape_annotation=None, op_label=n.label)
                    fmap[key] = ann
                if n.id not in ann.node_ids:
                    ann.node_ids.append(n.id)

    # Serialize nodes in deterministic DFS order
    ordered_node_list: list[GraphNode] = []
    visited_out: set[str] = set()

    def emit_dfs(nid: str) -> None:
        if nid in visited_out or nid not in nodes_by_id:
            return
        visited_out.add(nid)
        n = nodes_by_id[nid]
        ordered_node_list.append(n)
        for cid in n.children:
            emit_dfs(cid)

    for cid in root_children:
        emit_dfs(cid)
    for nid, n in nodes_by_id.items():
        if nid not in visited_out:
            ordered_node_list.append(n)

    cfg_dict: dict[str, Any] = {}
    if hasattr(config, "to_dict"):
        try:
            raw_cfg = config.to_dict()
            cfg_dict = {
                k: v
                for k, v in raw_cfg.items()
                if isinstance(v, (str, int, float, bool, list, dict, type(None)))
            }
        except Exception:
            pass

    meta = ModelMeta(
        id=model_id,
        display_name=display_name,
        source_kind=source_kind,
        architecture=type(model).__name__,
        model_type=str(getattr(config, "model_type", "unknown")),
        task_archetype=task_archetype,
        trace_mode=trace_mode,
        trace_warnings=list(trace.warnings),
        batch_size=batch_size,
        seq_len=seq_len,
        activation_dtype=act_dtype,
        weight_dtype_summary=weight_dtype_summary,
        dtype_source=dtype_source,
        config=cfg_dict,
        total_params=total_model_params,
        active_params=active_model_params or total_model_params,
        total_weight_bytes=total_weight_bytes,
        active_weight_bytes=active_weight_bytes,
        untraced_params=untraced_params,
        checkpoint=ckpt_meta.summary,
        named_axes=extract_named_axes(config, batch_size, seq_len),
    )

    return ModelIR(
        schema_version="2.0",
        model=meta,
        sources=dict(source_mapper.sources),
        nodes=ordered_node_list,
        edges=edges,
        line_index={k: dict(v) for k, v in line_index.items()},
    )
