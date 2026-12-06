"""Semantic lifter: transforms RawTrace into a clean, hierarchical ByHand-inspired ModelIR.

Performs:
1. Tied-weight detection across parameters (shared `id(param)`).
2. Semantic classification (`family`, `visual_shape`, `glyph`, `badges`, `subtitle`).
3. Plumbing op tagging (`is_plumbing=True`) so Clean View hides low-level shape/mask noise.
4. Periodic & run-length repeat folding (`× N`) on ModuleLists (including hybrid 3:1 patterns
   like Qwen4's `[Delta×3, Attn] × 9` and Ergo's `[Local×3, Global] × 15`).
5. Bottom-up metric aggregation (total/active params, FLOPs, KV-cache bytes) and
   per-line code index construction for bi-directional CodeMirror <-> SVG sync.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import torch

from ..safetensors_meta import CheckpointMetadata
from ..schema import (
    GraphEdge,
    GraphNode,
    LineAnnotation,
    ModelIR,
    ModelMeta,
    NodeMetrics,
    SemanticFamily,
    TensorSpec,
    VisualShape,
)
from .meta_tracer import RawTrace, TracedModuleEvent, TracedOpEvent
from .metrics import (
    collect_direct_parameters,
    estimate_leaf_metrics,
    extract_named_axes,
    format_shape_comment,
    infer_symbolic_shape,
)
from .source_mapper import SourceMapper


# Low-level tensor ops considered "plumbing" (hidden in Clean View, shown in Raw Ops mode)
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
    "index_add",
    "scatter",
    "gather",
    "slice",
    "narrow",
    "select",
    "unbind",
    "split",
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
    "fill",
}

_MEANINGFUL_OP_MAP: dict[str, tuple[str, SemanticFamily, VisualShape, str | None]] = {
    "matmul": ("MatMul", "linear", "box", None),
    "bmm": ("MatMul", "linear", "box", None),
    "mm": ("MatMul", "linear", "box", None),
    "einsum": ("Einsum", "linear", "box", None),
    "linear": ("Linear", "linear", "box", None),
    "addmm": ("Linear", "linear", "box", None),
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
    "topk": ("TopK", "moe", "box", None),
    "cos": ("Cos", "embedding", "plot", "rope"),
    "sin": ("Sin", "embedding", "plot", "rope"),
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
    """Strip model family prefix so e.g. Qwen3MoeDecoderLayer doesn't trigger 'moe' classification."""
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


def _classify_module(
    ev: TracedModuleEvent,
    config: Any,
) -> tuple[str, str | None, list[str], SemanticFamily, VisualShape, str | None, bool]:
    """Return (label, subtitle, badges, family, visual_shape, glyph, is_moe_experts)."""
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
    is_moe_experts = False
    text_cfg = getattr(config, "text_config", None) or config

    # 1. Embeddings
    if isinstance(mod, torch.nn.Embedding) or ("embedding" in cls_low and "rotary" not in cls_low):
        family = "embedding"
        if isinstance(mod, torch.nn.Embedding):
            subtitle = f"vocab {_fmt_k(mod.num_embeddings)} × d {mod.embedding_dim}"
        elif "ngram" in cls_low or "ple" in cls_low:
            label = "Engram"
            badges.append("N-Gram PLE")
        return label, subtitle, badges, family, "box", glyph, False

    # 2. Rotary / Positional Encoding
    if "rotary" in cls_low or "positional" in cls_low:
        return label, subtitle, ["RoPE"], "embedding", "circle_op", "rope", False

    # 3. Output LM Head
    if leaf_low == "lm_head" or ("lmhead" in cls_low and isinstance(mod, torch.nn.Linear)):
        family = "output"
        if isinstance(mod, torch.nn.Linear):
            subtitle = f"{_fmt_k(mod.in_features)} → {_fmt_k(mod.out_features)}"
            shape = "trapezoid_up" if mod.out_features > mod.in_features else "box"
        return "LM Head", subtitle, badges, family, shape, None, False

    # 4. Linear / Conv1D (GPT-2 Conv1D)
    if isinstance(mod, torch.nn.Linear) or cls_low == "conv1d":
        family = "linear"
        in_f = getattr(mod, "in_features", None) or getattr(mod, "nx", None)
        out_f = getattr(mod, "out_features", None) or getattr(mod, "nf", None)
        if in_f is not None and out_f is not None:
            subtitle = f"{_fmt_k(int(in_f))} → {_fmt_k(int(out_f))}"
            if int(out_f) > int(in_f) * 1.1:
                shape = "trapezoid_up"
            elif int(out_f) < int(in_f) * 0.9:
                shape = "trapezoid_down"
        return label, subtitle, badges, family, shape, None, False

    # 5. Norms
    if isinstance(mod, (torch.nn.LayerNorm, torch.nn.RMSNorm)) or "norm" in cls_low:
        family = "norm"
        norm_shape = getattr(mod, "normalized_shape", None)
        if norm_shape:
            dim = norm_shape[-1] if isinstance(norm_shape, (tuple, list)) else norm_shape
            subtitle = f"d {dim}"
        elif hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim >= 1:
            subtitle = f"d {mod.weight.shape[-1]}"
        return label, subtitle, badges, family, "box", None, False

    # 6. Activations
    if isinstance(mod, (torch.nn.SiLU, torch.nn.GELU, torch.nn.ReLU, torch.nn.Sigmoid, torch.nn.Tanh)) or "activation" in cls_low:
        family = "activation"
        shape = "plot"
        for act_key in ("silu", "gelu", "relu2", "relu", "sigmoid", "tanh"):
            if act_key in raw_cls_low:
                glyph = act_key
                label = act_key.upper() if act_key in ("silu", "gelu") else act_key.capitalize()
                break
        return label, subtitle, badges, family, shape, glyph, False

    # 7. Decoder / Encoder Layer containers (check BEFORE moe/attention so DecoderLayer stays structure!)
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
        if hasattr(mod, "mlp") and "moe" not in _strip_family_prefix(type(getattr(mod, "mlp")).__name__).lower() and "ergo" in raw_cls_low:
            label = "DenseLayer"
            badges.append("Dense MLP")
        if hasattr(mod, "ple_layer") or hasattr(mod, "engram"):
            badges.append("+ Engram")
        return label, subtitle, badges, "structure", "box", None, False

    # 8. Hyper-connection / Mixer / Residual Gate
    if "mixer" in cls_low or "hyper" in cls_low:
        return label, subtitle, ["Streams"], "structure", "box", None, False
    if "residual" in cls_low or "gatedresidual" in cls_low:
        return label, subtitle, ["Gate"], "residual", "box", None, False

    # 9. SSM / Linear Attention / DeltaNet
    if any(k in cls_low for k in ("deltanet", "mamba", "ssm", "recurrent", "linearattn")):
        family = "ssm"
        badges.append("DeltaNet" if "delta" in cls_low else "SSM")
        return label, subtitle, badges, family, "box", "ssm", False

    # 10. Attention & Indexer
    if "indexer" in cls_low:
        return "QSA Indexer", "Sparse Top-K", ["QSA"], "attention", "box", None, False

    if "attention" in cls_low or leaf_low in ("self_attn", "attn", "cross_attn"):
        family = "attention"
        heads = getattr(text_cfg, "num_attention_heads", None) or getattr(text_cfg, "n_head", None) or getattr(text_cfg, "num_heads", None)
        kv_heads = getattr(text_cfg, "num_key_value_heads", None)
        head_dim = getattr(text_cfg, "head_dim", None) or getattr(text_cfg, "d_kv", None)
        if head_dim is None and heads:
            h = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None) or getattr(text_cfg, "d_model", None)
            if h:
                head_dim = int(h) // int(heads)

        is_cross = bool(getattr(mod, "is_cross_attention", False)) or "cross" in path_low or "encdec" in cls_low
        if is_cross:
            label = "CrossAttention"
            glyph = "cross"
            badges.append("Cross")
        elif getattr(text_cfg, "kv_lora_rank", None):
            glyph = "mla"
            badges.append(f"MLA r={getattr(text_cfg, 'kv_lora_rank')}")
            if heads:
                badges.append(f"{heads}H")
        elif heads and kv_heads and int(kv_heads) < int(heads):
            glyph = "gqa"
            badges.append(f"GQA {heads}Q:{kv_heads}KV")
        elif heads:
            glyph = "mha"
            badges.append(f"MHA {heads}H")

        if head_dim:
            subtitle = f"head_dim {head_dim}"

        sw = getattr(mod, "sliding_window", None)
        if sw is None and getattr(mod, "layer_type", None) == "sliding_attention":
            sw = getattr(text_cfg, "sliding_window", None)
        if sw:
            badges.append(f"Window {sw}")
        if getattr(mod, "layer_type", None) == "full_attention" and "ergo" in raw_cls_low:
            badges.append("Global NoPE")
        if hasattr(mod, "q_norm") or hasattr(mod, "k_norm"):
            badges.append("QK-Norm")
        return label, subtitle, badges, family, "box", glyph, False

    # 11. MoE / Experts / Router (check `experts` leaf/suffix FIRST!)
    cfg_n_exp = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )
    if cls_low.endswith("experts") or leaf_low == "experts":
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        subtitle = f"{n_exp} experts" if n_exp else None
        return "Experts", subtitle, [], "moe", "box", "moe", True

    if "router" in cls_low or leaf_low == "gate":
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        top_k = getattr(mod, "top_k", None) or getattr(text_cfg, "num_experts_per_tok", None)
        subtitle = f"top-{top_k} / {n_exp}" if (n_exp and top_k) else None
        return "Router", subtitle, [], "moe", "box", None, False

    if "moe" in cls_low or "sparsemoe" in cls_low:
        n_exp = getattr(mod, "num_experts", None) or cfg_n_exp
        top_k = getattr(mod, "top_k", None) or getattr(text_cfg, "num_experts_per_tok", None)
        if n_exp and top_k:
            badges.append(f"{n_exp}E · Top-{top_k}")
        if hasattr(mod, "shared_expert") or hasattr(mod, "shared_experts"):
            badges.append("+ Shared")
        return "MoE", subtitle, badges, "moe", "box", "moe", False

    # 12. MLP / FeedForward / Shared Expert
    if any(k in cls_low for k in ("mlp", "feedforward", "ffn", "densereludense", "densegatedact", "sharedexpert")):
        family = "ffn"
        shape = "hexagon"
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
            subtitle = f"d {_fmt_k(int(inter))}"
        return label, subtitle, badges, family, shape, glyph, False

    return label, subtitle, badges, family, shape, glyph, False


def _detect_tied_weights(model: torch.nn.Module) -> tuple[dict[int, str], list[tuple[str, str]]]:
    """Return (param_id -> canonical_name, [(source_module_path, target_module_path)])."""
    by_id: dict[int, list[str]] = defaultdict(list)
    for name, p in model.named_parameters(remove_duplicate=False):
        by_id[id(p)].append(name)

    canonical: dict[int, str] = {}
    tied_mod_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pid, names in by_id.items():
        # Prefer embedding weight as canonical
        names_sorted = sorted(
            names,
            key=lambda n: (0 if any(k in n for k in ("embed", "wte", "shared")) else 1, len(n), n),
        )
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
    """Compute a structural fingerprint for repeat-folding identical layers."""
    n = nodes_by_id[node_id]
    child_sigs = tuple(
        _structural_signature(cid, nodes_by_id)
        for cid in n.children
        if cid in nodes_by_id and nodes_by_id[cid].kind == "module"
    )
    param_shapes = tuple((p.shape, p.meta_dtype) for p in n.parameters)
    return (
        n.module_class,
        n.label,
        tuple(n.badges),
        param_shapes,
        child_sigs,
    )


def _fold_periodic_sequence(
    child_ids: list[str],
    nodes_by_id: dict[str, GraphNode],
) -> list[tuple[int, list[str]]]:
    """Fold a list of sibling layer IDs into runs of `(repeat_count, template_group_ids)`.

    Detects both simple consecutive repeats (period=1: `DecoderLayer × 32`) AND periodic
    hybrid groups (period=2..6: e.g. `[Delta, Delta, Delta, Attn] × 9` or `[Local×3, Global] × 15`).
    Prefers group-aligned starts (leaving zero ungrouped remainder at the tail) when equal coverage exists.
    """
    sigs = [_structural_signature(cid, nodes_by_id) for cid in child_ids]
    n = len(child_ids)

    def best_run_at(pos: int) -> tuple[int, int]:
        best_p, best_cnt, best_cov = 0, 1, 1
        for p in range(1, min(7, (n - pos) // 2 + 1)):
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
            # Check if starting 1..(p-1) later covers just as many items AND reaches the exact end cleanly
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


def _is_modulelist_sequence(children: list[str], nodes_by_id: dict[str, GraphNode]) -> bool:
    """Return True if a contiguous run of children are indexed layer modules (e.g. layers.0, layers.1...)."""
    if len(children) < 3:
        return False
    digit_children = [
        cid for cid in children
        if cid in nodes_by_id
        and nodes_by_id[cid].kind == "module"
        and (nodes_by_id[cid].module_path or "").split(".")[-1].isdigit()
    ]
    return len(digit_children) >= 3


def _scale_subtree_metrics(node_id: str, factor: int, nodes_by_id: dict[str, GraphNode]) -> None:
    """Keep inner template nodes representing 1× while the outer repeat node stores `factor ×`."""
    # Note: We scale ONLY the repeat container's aggregate metrics during bottom-up aggregation,
    # keeping inner template nodes at single-layer values so inspecting a layer shows 1-layer cost!
    pass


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


def lift_trace_to_ir(
    trace: RawTrace,
    model: torch.nn.Module,
    config: Any,
    model_id: str,
    display_name: str,
    source_kind: str,
    task_archetype: str,
    trace_mode: str,
    source_mapper: SourceMapper,
    ckpt_meta: CheckpointMetadata,
    batch_size: int = 1,
    seq_len: int = 16,
    decoder_seq_len: int | None = None,
) -> ModelIR:
    tied_canonical, tied_mod_pairs = _detect_tied_weights(model)
    nodes_by_id: dict[str, GraphNode] = {}
    root_children: list[str] = []

    # Helper to attach symbolic shapes onto TensorSpecs
    def enrich_spec(sp: TensorSpec) -> TensorSpec:
        sym = infer_symbolic_shape(sp.shape, batch_size, seq_len, config, decoder_seq_len=decoder_seq_len)
        return TensorSpec(
            tensor_id=sp.tensor_id,
            name=sp.name,
            shape=list(sp.shape),
            sym_shape=sym,
            dtype=sp.dtype,
        )

    # 1. Create Input I/O nodes
    input_node_ids: list[str] = []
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
        input_node_ids.append(nid)

    # 2. Build module nodes
    mod_events_by_id: dict[str, TracedModuleEvent] = {}
    for ev in trace.modules:
        mod_events_by_id[ev.event_id] = ev
        label, subtitle, badges, family, vshape, glyph, is_moe_exp = _classify_module(ev, config)
        params = collect_direct_parameters(ev.module, ev.module_path, tied_canonical, ckpt_meta)
        metrics = estimate_leaf_metrics(ev.module, params, config, family, is_moe_experts=is_moe_exp)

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
            module_path=ev.module_path,
            module_class=ev.module_class,
            inputs=[enrich_spec(s) for s in ev.inputs],
            outputs=[enrich_spec(s) for s in ev.outputs],
            parameters=params,
            metrics=metrics,
            source_refs=list(ev.source_refs),
        )
        nodes_by_id[ev.event_id] = node
        if ev.parent_event_id and ev.parent_event_id in nodes_by_id:
            nodes_by_id[ev.parent_event_id].children.append(ev.event_id)
        else:
            root_children.append(ev.event_id)

    # 3. Build primitive op nodes (attach under active parent module; mark plumbing ops)
    # Skip ops inside leaf nn.Linear / nn.Embedding / nn.LayerNorm / nn.RMSNorm / nn.Dropout
    # so leaf modules stay clean atoms rather than showing internal F.linear / F.embedding boilerplate
    leaf_atomic_classes = (
        torch.nn.Linear,
        torch.nn.Embedding,
        torch.nn.LayerNorm,
        torch.nn.RMSNorm,
        torch.nn.Dropout,
        torch.nn.Conv1d,
        torch.nn.Conv2d,
    )
    op_redirect: dict[str, str] = {}  # skipped op_id -> enclosing atomic module_id

    for op in trace.ops:
        parent_ev = mod_events_by_id.get(op.parent_event_id) if op.parent_event_id else None
        if parent_ev is not None and isinstance(parent_ev.module, leaf_atomic_classes):
            op_redirect[op.event_id] = parent_ev.event_id
            continue

        op_low = op.op_name.lower()
        out_specs = [enrich_spec(s) for s in op.outputs]
        in_specs = [enrich_spec(s) for s in op.inputs]
        is_mask_util = bool(op.source_ref and "masking_utils" in op.source_ref.file)
        is_integer_index_op = bool(
            out_specs and all(s.dtype in ("int64", "int32", "int16", "uint8", "bool") for s in out_specs)
        )
        is_plumbing = (
            is_mask_util
            or is_integer_index_op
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
            is_plumbing = True if (is_mask_util or is_integer_index_op or op_low in _PLUMBING_OPS) else is_plumbing
        subtitle = None
        if out_specs and vshape == "box":
            subtitle = "×".join(str(x) for x in out_specs[0].shape[-2:]) if len(out_specs[0].shape) >= 2 else None

        refs = [op.source_ref] if op.source_ref else []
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
            source_refs=refs,
        )
        nodes_by_id[op.event_id] = node
        if op.parent_event_id and op.parent_event_id in nodes_by_id:
            nodes_by_id[op.parent_event_id].children.append(op.event_id)
        else:
            root_children.append(op.event_id)

    # 4. Create Output I/O node(s)
    output_node_ids: list[str] = []
    primary_out_names = ("logits", "last_hidden_state", "pooler_output", "prediction_logits")
    chosen_outs = [s for s in trace.root_outputs if (s.name or "") in primary_out_names]
    if not chosen_outs and trace.root_outputs:
        chosen_outs = [trace.root_outputs[0]]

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

    # 5. Unwrap trivial single-backbone wrapper (e.g., `model` / `transformer` / `bert`) ONLY if helpful?
    # Actually keeping `model` expanded or unwrapping `model` into top-level makes the initial view
    # look just like ByHand (`ids -> Token Embedding -> Layer × N -> Norm -> LM Head -> logits`)!
    # Let's unwrap a top-level backbone wrapper (e.g. `model`, `transformer`, `bert`) when it's a direct
    # child of root alongside `lm_head` so the user immediately sees Token Embedding -> Layers -> LM Head!
    backbone_names = {"model", "transformer", "bert", "roberta", "gpt_neox"}
    for bname in list(backbone_names):
        if bname in nodes_by_id and nodes_by_id[bname].parent_id is None and len(nodes_by_id[bname].children) >= 2:
            bnode = nodes_by_id[bname]
            idx = root_children.index(bname)
            promoted = list(bnode.children)
            for cid in promoted:
                if cid in nodes_by_id:
                    nodes_by_id[cid].parent_id = None
            root_children = root_children[:idx] + promoted + root_children[idx + 1 :]
            # Redirect edges referencing bname -> its first/last meaningful child? Keep bnode removed cleanly
            op_redirect[bname] = promoted[-1]
            del nodes_by_id[bname]
            break

    # 6. Periodic & Run-Length Repeat Folding on any parent containing indexed layer runs!
    def apply_repeat_folding(parent_id: str | None, children_list: list[str]) -> list[str]:
        # First recurse into children
        for cid in list(children_list):
            if cid in nodes_by_id and nodes_by_id[cid].children:
                nodes_by_id[cid].children = apply_repeat_folding(cid, nodes_by_id[cid].children)

        # Find contiguous spans of digit-indexed module children (e.g. layers.0 .. layers.31)
        new_children: list[str] = []
        i = 0
        m = len(children_list)
        repeat_counter = 0
        while i < m:
            cid = children_list[i]
            n = nodes_by_id.get(cid)
            is_indexed = bool(
                n and n.kind == "module" and (n.module_path or "").split(".")[-1].isdigit()
            )
            if not is_indexed:
                new_children.append(cid)
                i += 1
                continue

            # Collect full contiguous indexed run with same module prefix
            prefix = ".".join((n.module_path or "").split(".")[:-1])
            j = i + 1
            while j < m:
                nj = nodes_by_id.get(children_list[j])
                if (
                    nj
                    and nj.kind == "module"
                    and (nj.module_path or "").split(".")[-1].isdigit()
                    and ".".join((nj.module_path or "").split(".")[:-1]) == prefix
                ):
                    j += 1
                else:
                    break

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

                    # Compute layer index range for label/metadata
                    indices = []
                    for cid_cov in covered_ids:
                        tail = (nodes_by_id[cid_cov].module_path or "").split(".")[-1]
                        if tail.isdigit():
                            indices.append(int(tail))

                    if period == 1:
                        rep_label = first_node.label
                        rep_children = list(first_node.children)
                        # Re-parent template's children directly under repeat box (like Encoder × 6)
                        for gc in rep_children:
                            if gc in nodes_by_id:
                                nodes_by_id[gc].parent_id = rep_id
                        rep_badges = list(first_node.badges)
                        rep_class = first_node.module_class
                        rep_refs = list(first_node.source_refs)
                        rep_params = list(first_node.parameters)
                        rep_inputs = list(first_node.inputs)
                        rep_outputs = list(nodes_by_id[covered_ids[-1]].outputs)
                        # Redirect first_node and dropped nodes to rep_id
                        for d_id in covered_ids:
                            for sub_id in _collect_subtree_ids(d_id, nodes_by_id):
                                if d_id != template_ids[0]:
                                    op_redirect[sub_id] = rep_id
                                    nodes_by_id.pop(sub_id, None)
                        op_redirect[template_ids[0]] = rep_id
                        nodes_by_id.pop(template_ids[0], None)
                    else:
                        # Multi-layer periodic group (e.g. [Delta, Delta, Delta, Attn] × 9 -> Group × 9)
                        rep_label = "Group"
                        rep_children = list(template_ids)
                        for tid in template_ids:
                            nodes_by_id[tid].parent_id = rep_id
                        rep_badges = [f"{period} layers/group"]
                        rep_class = first_node.module_class
                        rep_refs = list(first_node.source_refs)
                        rep_params = []
                        rep_inputs = list(first_node.inputs)
                        rep_outputs = list(nodes_by_id[covered_ids[-1]].outputs)
                        for d_id in dropped_ids:
                            for sub_id in _collect_subtree_ids(d_id, nodes_by_id):
                                op_redirect[sub_id] = rep_id
                                nodes_by_id.pop(sub_id, None)

                    idx_range = f"layers {indices[0]}–{indices[-1]}" if len(indices) >= 2 else ""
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
                        inputs=rep_inputs,
                        outputs=rep_outputs,
                        parameters=rep_params,
                        source_refs=rep_refs,
                    )
                    nodes_by_id[rep_id] = rep_node
                    new_children.append(rep_id)
                    run_offset += rep_count * period
            i = j
        return new_children

    root_children = apply_repeat_folding(None, root_children)

    # 7. Resolve producer -> consumer dataflow edges (respecting redirects from folded/atomic nodes)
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

    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()
    edge_seq = 0

    def add_edge(src: str, dst: str, tensor_id: str | None, kind: str = "data", label: str | None = None, spec: TensorSpec | None = None):
        nonlocal edge_seq
        if src == dst or src not in nodes_by_id or dst not in nodes_by_id:
            return
        if is_ancestor(src, dst) or is_ancestor(dst, src):
            return
        key = (src, dst, kind)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edge_seq += 1
        edges.append(
            GraphEdge(
                id=f"e_{edge_seq}",
                source=src,
                target=dst,
                tensor_id=tensor_id,
                kind=kind,  # type: ignore[arg-type]
                label=label,
                shape=list(spec.shape) if spec else [],
                sym_shape=list(spec.sym_shape) if spec else [],
                dtype=spec.dtype if spec else None,
            )
        )

    # Map tensor_id -> ALL candidate producer node_ids (both direct op & enclosing modules that output it)
    tensor_to_producers: dict[str, list[str]] = defaultdict(list)
    for nid, n in nodes_by_id.items():
        for sp in n.outputs:
            if nid not in tensor_to_producers[sp.tensor_id]:
                tensor_to_producers[sp.tensor_id].append(nid)
    for tid, prod_id in trace.tensor_producers.items():
        r = resolve_node_id(prod_id)
        if r and r not in tensor_to_producers[tid]:
            tensor_to_producers[tid].append(r)

    def pick_best_producer(tid: str, dst_id: str) -> str | None:
        cands = [
            c for c in tensor_to_producers.get(tid, [])
            if c != dst_id and c in nodes_by_id and not is_ancestor(c, dst_id) and not is_ancestor(dst_id, c)
        ]
        if not cands:
            return None
        dst_parent = nodes_by_id[dst_id].parent_id
        # 1. Strongly prefer a direct sibling (same parent_id!) that is a module/repeat/io
        same_parent = [c for c in cands if nodes_by_id[c].parent_id == dst_parent]
        if same_parent:
            same_parent.sort(key=lambda c: (0 if nodes_by_id[c].kind in ("module", "repeat", "io") else 1, nodes_by_id[c].is_plumbing))
            return same_parent[0]
        # 2. Otherwise pick the shallowest (highest-level module/repeat) producer rather than a buried inner op
        def depth_of(x: str) -> int:
            d = 0
            cur = nodes_by_id.get(x)
            while cur and cur.parent_id:
                d += 1
                cur = nodes_by_id.get(cur.parent_id)
            return d
        cands.sort(key=lambda c: (depth_of(c), 0 if nodes_by_id[c].kind in ("module", "repeat", "io") else 1))
        return cands[0]

    for nid, n in nodes_by_id.items():
        for sp in n.inputs:
            src = pick_best_producer(sp.tensor_id, nid)
            if src and src != nid:
                # Detect residual skip edge: feeding into an `add` residual op
                ekind = "skip" if (n.family == "residual" and n.glyph == "add" and len(n.inputs) >= 2) else "data"
                add_edge(src, nid, sp.tensor_id, kind=ekind, spec=sp)

    # Fallback sequential edges if static_fallback mode produced no tensor edges
    if trace_mode == "static_fallback" and not edges:
        def wire_sequential(cids: list[str]):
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

    # 8. Bottom-up metric aggregation & expandability flags
    def aggregate_metrics(nid: str) -> NodeMetrics:
        n = nodes_by_id[nid]
        n.is_expandable = any(cid in nodes_by_id for cid in n.children)
        if not n.children:
            return n.metrics

        own = n.metrics
        tot_p = own.total_params
        act_p = own.active_params
        flops_tok = own.flops_per_token
        flops_quad = own.flops_quadratic_coeff
        kv_b = own.kv_bytes_per_token
        w_bytes = own.weight_bytes

        for cid in n.children:
            if cid not in nodes_by_id:
                continue
            cm = aggregate_metrics(cid)
            tot_p += cm.total_params
            act_p += cm.active_params
            flops_tok += cm.flops_per_token
            flops_quad += cm.flops_quadratic_coeff
            kv_b += cm.kv_bytes_per_token
            w_bytes += cm.weight_bytes

        mult = max(1, n.repeat_count)
        n.metrics = NodeMetrics(
            total_params=tot_p * mult,
            active_params=act_p * mult,
            flops_per_token=flops_tok * mult,
            flops_quadratic_coeff=flops_quad * mult,
            kv_bytes_per_token=kv_b * mult,
            weight_bytes=w_bytes * mult,
        )
        return n.metrics

    total_model_params = 0
    active_model_params = 0
    for cid in root_children:
        if cid in nodes_by_id:
            m = aggregate_metrics(cid)
            total_model_params += m.total_params
            active_model_params += m.active_params

    # Cross-check total params directly from model (exact ground truth excluding tied duplicates)
    exact_total_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    if exact_total_params > total_model_params:
        total_model_params = exact_total_params
        if active_model_params == 0:
            active_model_params = exact_total_params

    # 9. Build line_index for bi-directional CodeMirror <-> Diagram sync + inline shape ghosts
    line_index: dict[str, dict[str, LineAnnotation]] = defaultdict(dict)

    # Order nodes from deepest (most specific op/leaf) to shallowest so deepest node wins annotation
    def node_depth(nid: str) -> int:
        d = 0
        cur = nodes_by_id.get(nid)
        while cur and cur.parent_id:
            d += 1
            cur = nodes_by_id.get(cur.parent_id)
        return d

    ordered_nodes = sorted(nodes_by_id.values(), key=lambda x: (-node_depth(x.id), x.kind == "op"))
    for n in ordered_nodes:
        out_comment = (
            format_shape_comment(n.outputs[0].shape, n.outputs[0].sym_shape)
            if n.outputs
            else None
        )
        for ref in n.source_refs:
            fmap = line_index[ref.file]
            # For op / call single-line refs, index that exact line + shape ghost
            if ref.role in ("op", "call") and ref.end_line - ref.start_line <= 3:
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
                # Index the class/method header line so clicking class/def maps to the module
                key = str(ref.start_line)
                ann = fmap.get(key)
                if ann is None:
                    ann = LineAnnotation(node_ids=[], shape_annotation=None, op_label=n.label)
                    fmap[key] = ann
                if n.id not in ann.node_ids:
                    ann.node_ids.append(n.id)

    # Serialize nodes in deterministic order (root_children DFS order)
    ordered_node_list: list[GraphNode] = []
    visited_out: set[str] = set()

    def emit_dfs(nid: str):
        if nid in visited_out or nid not in nodes_by_id:
            return
        visited_out.add(nid)
        n = nodes_by_id[nid]
        ordered_node_list.append(n)
        for cid in n.children:
            emit_dfs(cid)

    for cid in root_children:
        emit_dfs(cid)
    # Include any remaining unvisited nodes just in case
    for nid, n in nodes_by_id.items():
        if nid not in visited_out:
            ordered_node_list.append(n)

    # Safe JSON-serializable config dict
    cfg_dict: dict[str, Any] = {}
    if hasattr(config, "to_dict"):
        try:
            raw_cfg = config.to_dict()
            cfg_dict = {
                k: v for k, v in raw_cfg.items()
                if isinstance(v, (str, int, float, bool, list, dict, type(None)))
            }
        except Exception:
            pass

    meta = ModelMeta(
        id=model_id,
        display_name=display_name,
        source_kind=source_kind,  # type: ignore[arg-type]
        architecture=type(model).__name__,
        model_type=str(getattr(config, "model_type", "unknown")),
        task_archetype=task_archetype,  # type: ignore[arg-type]
        trace_mode=trace_mode,  # type: ignore[arg-type]
        trace_warnings=list(trace.warnings),
        batch_size=batch_size,
        seq_len=seq_len,
        config=cfg_dict,
        total_params=total_model_params,
        active_params=active_model_params or total_model_params,
        checkpoint=ckpt_meta.summary,
        named_axes=extract_named_axes(config, batch_size, seq_len),
    )

    return ModelIR(
        schema_version="1.0",
        model=meta,
        sources=dict(source_mapper.sources),
        nodes=ordered_node_list,
        edges=edges,
        line_index={k: dict(v) for k, v in line_index.items()},
    )
