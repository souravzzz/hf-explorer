"""Parameter, packed-storage, op-derived FLOPs, KV/state, and dual-probe symbolic axis computation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ..safetensors_meta import (
    CheckpointMetadata,
    normalize_torch_dtype_str,
    resolve_param_storage,
    storage_dtype_bytes,
)
from ..schema import GemmSpec, NamedAxis, NodeMetrics, ParameterInfo, TensorSpec


def _dtype_bytes(dtype_str: str) -> float:
    return storage_dtype_bytes(dtype_str)


@dataclass(frozen=True)
class MoERoutingSpec:
    """Validated Mixture-of-Experts routing cardinality (`num_experts > 0`, `top_k > 0`)."""

    num_experts: int
    top_k: int

    @property
    def active_fraction(self) -> float:
        return float(self.top_k) / float(self.num_experts)


def _positive_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int) and val > 0:
        return val
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def extract_moe_routing(config: Any) -> MoERoutingSpec | None:
    """Extract validated `(num_experts, top_k)` routing spec from a HF config, if MoE."""
    text_cfg = getattr(config, "text_config", None) or config
    raw_experts = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )
    raw_top_k = (
        getattr(text_cfg, "num_experts_per_tok", None)
        or getattr(text_cfg, "top_k_experts", None)
        or getattr(text_cfg, "experts_per_token", None)
    )
    n_experts = _positive_int(raw_experts)
    top_k = _positive_int(raw_top_k)
    if n_experts is None or top_k is None:
        return None
    return MoERoutingSpec(num_experts=n_experts, top_k=top_k)


def _safe_cfg_attr(cfg: Any, attr: str, mod: torch.nn.Module | None = None) -> Any:
    """Safely read a config/module attribute, supporting heterogeneous `per_layer_config` (e.g. Gemma 4)."""
    if mod is not None:
        val = getattr(mod, attr, None)
        if val is not None:
            return val
        layer_idx = getattr(mod, "layer_idx", None)
        per_layer = getattr(cfg, "per_layer_config", None)
        if isinstance(layer_idx, int) and isinstance(per_layer, (list, tuple)) and 0 <= layer_idx < len(per_layer):
            try:
                lv = getattr(per_layer[layer_idx], attr, None)
                if lv is not None:
                    return lv
            except Exception:
                pass
    try:
        return getattr(cfg, attr, None)
    except Exception:
        # Heterogeneous configs (e.g. Gemma4TextConfig) raise AmbiguousGlobalPerLayerAttributeError
        # when reading per-layer attributes globally; fall back to layer 0 if available.
        per_layer = getattr(cfg, "per_layer_config", None)
        if isinstance(per_layer, (list, tuple)) and per_layer:
            try:
                return getattr(per_layer[0], attr, None)
            except Exception:
                return None
        return None


def extract_named_axes(config: Any, batch_size: int, seq_len: int) -> list[NamedAxis]:
    axes: list[NamedAxis] = [
        NamedAxis(symbol="B", label="batch", value=batch_size, editable=True),
        NamedAxis(symbol="S", label="sequence", value=seq_len, editable=True),
        NamedAxis(symbol="KV", label="kv_cache", value=0, editable=True),
    ]
    text_cfg = getattr(config, "text_config", None) or config
    vocab = _safe_cfg_attr(text_cfg, "vocab_size")
    hidden = _safe_cfg_attr(text_cfg, "hidden_size") or _safe_cfg_attr(text_cfg, "n_embd") or _safe_cfg_attr(text_cfg, "d_model")
    heads = _safe_cfg_attr(text_cfg, "num_attention_heads") or _safe_cfg_attr(text_cfg, "n_head") or _safe_cfg_attr(text_cfg, "num_heads")
    kv_heads = _safe_cfg_attr(text_cfg, "num_key_value_heads")
    head_dim = _safe_cfg_attr(text_cfg, "head_dim") or _safe_cfg_attr(text_cfg, "d_kv")
    if head_dim is None and hidden and heads:
        head_dim = int(hidden) // int(heads)
    inter = _safe_cfg_attr(text_cfg, "intermediate_size") or _safe_cfg_attr(text_cfg, "d_ff")
    moe_inter = _safe_cfg_attr(text_cfg, "moe_intermediate_size")
    n_experts = (
        _safe_cfg_attr(text_cfg, "num_experts")
        or _safe_cfg_attr(text_cfg, "num_local_experts")
        or _safe_cfg_attr(text_cfg, "n_routed_experts")
    )
    top_k = (
        _safe_cfg_attr(text_cfg, "num_experts_per_tok")
        or _safe_cfg_attr(text_cfg, "top_k_experts")
        or _safe_cfg_attr(text_cfg, "experts_per_token")
    )
    kv_lora = _safe_cfg_attr(text_cfg, "kv_lora_rank")

    for sym, label, val in [
        ("V", "vocab", vocab),
        ("D", "hidden", hidden),
        ("H", "heads", heads),
        ("Hkv", "kv_heads", kv_heads if kv_heads and kv_heads != heads else None),
        ("Dh", "head_dim", head_dim),
        ("Rkv", "kv_lora_rank", kv_lora),
        ("F", "ffn_dim", inter),
        ("Fe", "expert_dim", moe_inter),
        ("E", "experts", n_experts),
        ("K", "top_k", top_k),
    ]:
        if val is not None and isinstance(val, int) and val > 0:
            axes.append(NamedAxis(symbol=sym, label=label, value=val, editable=False))
    return axes


def solve_symbolic_shape_dual(
    shape1: list[int],
    shape2: list[int] | None,
    b1: int,
    s1: int,
    b2: int,
    s2: int,
    config: Any,
    sdec1: int | None = None,
    sdec2: int | None = None,
    context_family: str | None = None,
) -> list[str | int]:
    """Derive exact symbolic dimensions by comparing two distinct prime-sized traces `(B1,S1)` vs `(B2,S2)`.

    Eliminates value-collision bugs (e.g. `H=16 == seq_len=16` or `Dh=256 == E=256`).
    """
    if not shape1:
        return []

    text_cfg = getattr(config, "text_config", None) or config
    vocab = _safe_cfg_attr(text_cfg, "vocab_size")
    hidden = _safe_cfg_attr(text_cfg, "hidden_size") or _safe_cfg_attr(text_cfg, "n_embd") or _safe_cfg_attr(text_cfg, "d_model")
    heads = _safe_cfg_attr(text_cfg, "num_attention_heads") or _safe_cfg_attr(text_cfg, "n_head") or _safe_cfg_attr(text_cfg, "num_heads")
    kv_heads = _safe_cfg_attr(text_cfg, "num_key_value_heads")
    head_dim = _safe_cfg_attr(text_cfg, "head_dim") or _safe_cfg_attr(text_cfg, "d_kv")
    if head_dim is None and hidden and heads:
        head_dim = int(hidden) // int(heads)
    n_experts = (
        _safe_cfg_attr(text_cfg, "num_experts")
        or _safe_cfg_attr(text_cfg, "num_local_experts")
        or _safe_cfg_attr(text_cfg, "n_routed_experts")
    )
    moe_inter = _safe_cfg_attr(text_cfg, "moe_intermediate_size")

    def label_constant(dim: int, idx: int, rank: int) -> str | int:
        if vocab and dim == vocab:
            return f"V({dim})"
        if hidden and dim == hidden and idx == rank - 1:
            return f"D({dim})"
        # Only label E(experts) in MoE context or when dim doesn't collide with head_dim/hidden
        if (
            n_experts
            and dim == n_experts
            and (
                (context_family == "moe" and (idx == 0 or idx == rank - 1))
                or (idx == rank - 1 and dim != head_dim and dim != hidden)
            )
        ):
            return f"E({dim})"
        if (
            context_family == "moe"
            and moe_inter
            and idx == rank - 1
            and dim not in (hidden, head_dim, n_experts)
        ):
            if dim == moe_inter:
                return f"Fe({dim})"
            if dim == 2 * int(moe_inter):
                return f"2*Fe({dim})"
        if head_dim and dim == head_dim and rank >= 4 and idx == rank - 1:
            return f"Dh({dim})"
        if heads and dim == heads and rank >= 4 and idx in (1, 2):
            return f"H({dim})"
        if kv_heads and kv_heads != heads and dim == kv_heads and rank >= 4 and idx in (1, 2):
            return f"Hkv({dim})"
        return dim

    pair_shape = shape2 if (shape2 is not None and len(shape2) == len(shape1)) else None
    rank = len(shape1)
    out: list[str | int] = []

    for idx, d1 in enumerate(shape1):
        if pair_shape is not None:
            d2 = pair_shape[idx]
            if d1 == d2:
                out.append(label_constant(d1, idx, rank))
                continue
            # Dynamic dimension! Solve exact relation to (B, S, S_dec)
            if d1 == b1 and d2 == b2:
                out.append("B")
            elif d1 == s1 and d2 == s2:
                out.append("S")
            elif sdec1 and sdec2 and d1 == sdec1 and d2 == sdec2:
                out.append("S_dec")
            elif d1 == b1 * s1 and d2 == b2 * s2:
                out.append("B*S")
            elif sdec1 and sdec2 and d1 == b1 * sdec1 and d2 == b2 * sdec2:
                out.append("B*S_dec")
            elif (
                b1 * s1 > 0
                and d1 % (b1 * s1) == 0
                and d2 % (b2 * s2) == 0
                and (d1 // (b1 * s1)) == (d2 // (b2 * s2))
            ):
                k = d1 // (b1 * s1)
                out.append(f"B*S*{k}")
            elif b1 > 0 and d1 % b1 == 0 and d2 % b2 == 0 and (d1 // b1) == (d2 // b2):
                k = d1 // b1
                out.append(f"B*{k}")
            elif s1 > 0 and d1 % s1 == 0 and d2 % s2 == 0 and (d1 // s1) == (d2 // s2):
                k = d1 // s1
                out.append(f"S*{k}")
            elif (d2 - d1) == (s2 - s1):
                offset = d1 - s1
                out.append(f"S+{offset}" if offset > 0 else f"S{offset}")
            else:
                # Check common chunk/compression strides (e.g. QSA compress_ratio=4, DeepSeek-V4 S+ceil(S/4)+k, DeltaNet chunk=64)
                matched_chunk = False
                for chunk in (2, 4, 8, 16, 32, 64, 128, 256):
                    p1, p2 = math.ceil(s1 / chunk) * chunk, math.ceil(s2 / chunk) * chunk
                    if d1 == p1 and d2 == p2:
                        out.append(f"pad(S,{chunk})")
                        matched_chunk = True
                        break
                    if (d1 - p1) == (d2 - p2) and 0 < (d1 - p1) <= 32:
                        out.append(f"pad(S,{chunk})+{d1 - p1}")
                        matched_chunk = True
                        break
                    c1, c2 = math.ceil(s1 / chunk), math.ceil(s2 / chunk)
                    if d1 == c1 and d2 == c2:
                        out.append(f"ceil(S/{chunk})")
                        matched_chunk = True
                        break
                    if (d1 - c1) == (d2 - c2) and 0 < (d1 - c1) <= 16:
                        out.append(f"ceil(S/{chunk})+{d1 - c1}")
                        matched_chunk = True
                        break
                    sc1, sc2 = s1 + c1, s2 + c2
                    if d1 == sc1 and d2 == sc2:
                        out.append(f"S+ceil(S/{chunk})")
                        matched_chunk = True
                        break
                    if (d1 - sc1) == (d2 - sc2) and 0 < (d1 - sc1) <= 16:
                        out.append(f"S+ceil(S/{chunk})+{d1 - sc1}")
                        matched_chunk = True
                        break
                    sf1, sf2 = s1 + (s1 // chunk), s2 + (s2 // chunk)
                    if d1 == sf1 and d2 == sf2:
                        out.append(f"S+floor(S/{chunk})")
                        matched_chunk = True
                        break
                if not matched_chunk:
                    out.append(d1)
        else:
            # Single-probe fallback (safe against common collisions)
            if idx == 0 and d1 == b1 and rank >= 2 and b1 != head_dim:
                out.append("B")
            elif d1 == s1 and idx in (1, 2, 3) and s1 not in (hidden, head_dim, heads, kv_heads):
                out.append("S")
            elif sdec1 and d1 == sdec1 and idx in (1, 2, 3) and sdec1 not in (s1, hidden, head_dim, heads):
                out.append("S_dec")
            elif d1 == b1 * s1 and rank == 2 and idx == 0 and b1 * s1 not in (hidden, head_dim):
                out.append("B*S")
            else:
                out.append(label_constant(d1, idx, rank))
    return out


def eval_concrete_shape(
    sym_shape: list[str | int],
    fallback_shape: list[int],
    batch_size: int,
    seq_len: int,
    decoder_seq_len: int | None = None,
) -> list[int]:
    """Evaluate symbolic shape at requested `(batch_size, seq_len)`."""
    if not sym_shape:
        return list(fallback_shape)
    s_dec = decoder_seq_len if decoder_seq_len is not None else max(1, seq_len // 2)
    out: list[int] = []
    for i, s in enumerate(sym_shape):
        fb = fallback_shape[i] if i < len(fallback_shape) else 1
        if isinstance(s, int):
            out.append(s)
        elif s == "B":
            out.append(batch_size)
        elif s == "S":
            out.append(seq_len)
        elif s == "S_dec":
            out.append(s_dec)
        elif s == "B*S":
            out.append(batch_size * seq_len)
        elif s == "B*S_dec":
            out.append(batch_size * s_dec)
        elif s.startswith("B*S*"):
            try:
                out.append(batch_size * seq_len * int(s[4:]))
            except ValueError:
                out.append(fb)
        elif s.startswith("B*"):
            try:
                out.append(batch_size * int(s[2:]))
            except ValueError:
                out.append(fb)
        elif s.startswith("S*"):
            try:
                out.append(seq_len * int(s[2:]))
            except ValueError:
                out.append(fb)
        elif s.startswith("S+ceil(S/"):
            try:
                inner, _, tail = s[9:].partition(")")
                c = int(inner)
                off = int(tail[1:]) if tail.startswith("+") else 0
                out.append(seq_len + math.ceil(seq_len / c) + off)
            except ValueError:
                out.append(fb)
        elif s.startswith("S+floor(S/") and s.endswith(")"):
            try:
                c = int(s[10:-1])
                out.append(seq_len + (seq_len // c))
            except ValueError:
                out.append(fb)
        elif s.startswith("S+"):
            try:
                out.append(seq_len + int(s[2:]))
            except ValueError:
                out.append(fb)
        elif s.startswith("S-"):
            try:
                out.append(max(0, seq_len - int(s[2:])))
            except ValueError:
                out.append(fb)
        elif s.startswith("pad(S,"):
            try:
                inner, _, tail = s[6:].partition(")")
                c = int(inner)
                off = int(tail[1:]) if tail.startswith("+") else 0
                out.append(math.ceil(seq_len / c) * c + off)
            except ValueError:
                out.append(fb)
        elif s.startswith("ceil(S/"):
            try:
                inner, _, tail = s[7:].partition(")")
                c = int(inner)
                off = int(tail[1:]) if tail.startswith("+") else 0
                out.append(math.ceil(seq_len / c) + off)
            except ValueError:
                out.append(fb)
        elif "(" in s and s.endswith(")"):
            try:
                out.append(int(s.split("(")[1][:-1]))
            except ValueError:
                out.append(fb)
        else:
            out.append(fb)
    return out


def infer_symbolic_shape(
    shape: list[int],
    batch_size: int,
    seq_len: int,
    config: Any,
    decoder_seq_len: int | None = None,
) -> list[str | int]:
    return solve_symbolic_shape_dual(
        shape1=shape,
        shape2=None,
        b1=batch_size,
        s1=seq_len,
        b2=batch_size,
        s2=seq_len,
        config=config,
        sdec1=decoder_seq_len,
        sdec2=decoder_seq_len,
    )


def format_shape_comment(shape: list[int], sym_shape: list[str | int]) -> str:
    if not shape:
        return ""
    sym_names = [s.split("(")[0] if isinstance(s, str) else str(s) for s in sym_shape]
    concrete = ", ".join(str(x) for x in shape)
    if any(isinstance(s, str) for s in sym_shape):
        return f"({', '.join(sym_names)}) = ({concrete})"
    return f"({concrete})"


def collect_direct_parameters(
    mod: torch.nn.Module,
    module_path: str,
    tied_canonical: dict[int, str],
    ckpt_meta: CheckpointMetadata,
    config_dtype: str | None = None,
    quant_cfg: dict[str, Any] | None = None,
    tied_aliases: dict[int, list[str]] | None = None,
) -> list[ParameterInfo]:
    params: list[ParameterInfo] = []
    for pname, p in mod.named_parameters(recurse=False):
        full_name = f"{module_path}.{pname}" if module_path else pname
        meta_dtype = normalize_torch_dtype_str(p.dtype)
        logical_shape = list(p.shape)
        n_params = int(p.numel())
        canon = tied_canonical.get(id(p))
        tied_to = canon if (canon and canon != full_name) else None

        # For tied weights (including uninvoked aliases like T5 `shared.weight`), resolve storage
        # against whichever tied name exists in the checkpoint headers.
        lookup_name = full_name
        if ckpt_meta.lookup_packed_primary(full_name)[0] is None and not ckpt_meta.lookup_converted_primaries(full_name):
            candidates: list[str] = []
            if tied_to:
                candidates.append(tied_to)
            if tied_aliases and id(p) in tied_aliases:
                candidates.extend(tied_aliases[id(p)])
            for alt in candidates:
                if alt != full_name and (
                    ckpt_meta.lookup_packed_primary(alt)[0] is not None
                    or ckpt_meta.lookup_converted_primaries(alt)
                ):
                    lookup_name = alt
                    break
        resolved = resolve_param_storage(
            param_name=lookup_name,
            logical_shape=logical_shape,
            meta_dtype=meta_dtype,
            ckpt_meta=ckpt_meta,
            config_dtype=config_dtype,
            quant_cfg=quant_cfg,
        )
        params.append(
            ParameterInfo(
                name=full_name,
                shape=logical_shape,
                num_params=n_params,
                meta_dtype=meta_dtype,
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
        )
    return params


def _activation_per_token(
    outputs: list[TensorSpec],
    trace_batch: int,
    trace_seq: int,
) -> tuple[int, int]:
    """Compute output activation elements and bytes per token from traced output specs."""
    denom = max(1, trace_batch * trace_seq)
    elems = 0
    nbytes = 0
    for sp in outputs:
        if not sp.shape:
            continue
        numel = int(math.prod(sp.shape))
        # Normalize per token when tensor scales with B*S
        if any(isinstance(s, str) and ("S" in s or "B" in s) for s in sp.sym_shape):
            per_tok = max(1, round(numel / denom))
        else:
            per_tok = 0
        elems += per_tok
        nbytes += round(per_tok * _dtype_bytes(sp.dtype))
    return elems, nbytes


def conv1d_linear_dims(mod: torch.nn.Module) -> tuple[int, int] | None:
    """Return `(in_features, out_features)` for HF GPT-2 style `Conv1D` linear layers."""
    if type(mod).__name__.lower() != "conv1d":
        return None
    nx = getattr(mod, "nx", None)
    nf = getattr(mod, "nf", None)
    if isinstance(nx, int) and isinstance(nf, int):
        return nx, nf
    return None


def estimate_leaf_metrics(
    mod: torch.nn.Module | None,
    params: list[ParameterInfo],
    config: Any,
    family: str,
    is_moe_experts: bool = False,
    task_archetype: str = "causal_lm",
    outputs: list[TensorSpec] | None = None,
    trace_batch: int = 1,
    trace_seq: int = 16,
    act_dtype: str = "bfloat16",
    is_cross_attention: bool = False,
    module_path: str | None = None,
) -> NodeMetrics:
    """Compute HW-independent parameter, byte, op-derived FLOPs, KV/state, and GEMM metrics."""
    # Owned storage (deduplicated for tied weights)
    total_params = sum(p.num_params for p in params if p.tied_to is None)
    weight_bytes = sum(p.total_bytes for p in params if p.tied_to is None)

    # Executed compute & weight reads (includes tied weights like tied lm_head!)
    exec_params = sum(p.num_params for p in params)
    exec_bytes = sum(p.total_bytes for p in params)

    text_cfg = getattr(config, "text_config", None) or config
    moe = extract_moe_routing(config)
    act_bytes_per_elem = _dtype_bytes(act_dtype)

    active_params = total_params
    active_weight_bytes = exec_bytes
    flops_per_token = 0.0
    moe_total_expert_bytes = 0
    moe_num_experts = 0
    moe_top_k = 0
    gemm_shapes: list[GemmSpec] = []

    leaf_name = module_path.split(".")[-1] if module_path else None

    if mod is not None and isinstance(mod, torch.nn.Embedding):
        # Embedding lookup: 0 FLOPs, reads 1 row (embedding_dim) per token
        flops_per_token = 0.0
        emb_dim = int(mod.embedding_dim)
        p_w = next((p for p in params if p.name.endswith(".weight")), None)
        elem_b = (p_w.effective_bits_per_elem / 8.0) if p_w else act_bytes_per_elem
        active_weight_bytes = round(emb_dim * elem_b)
    elif mod is not None and isinstance(mod, torch.nn.Linear):
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        flops_per_token = float(2 * in_f * out_f)
        p_w = next((p for p in params if p.name.endswith(".weight")), None)
        gemm_shapes.append(
            GemmSpec(
                name=leaf_name,
                op="linear",
                m_expr="B*S",
                k=in_f,
                n=out_f,
                dtype=p_w.logical_dtype if p_w else act_dtype,
            )
        )
    elif mod is not None and (conv1d_dims := conv1d_linear_dims(mod)) is not None:
        # GPT-2 Conv1D (dense linear projection)
        in_f, out_f = conv1d_dims
        flops_per_token = float(2 * in_f * out_f)
        p_w = next((p for p in params if p.name.endswith(".weight")), None)
        gemm_shapes.append(
            GemmSpec(
                name=leaf_name,
                op="conv1d_linear",
                m_expr="B*S",
                k=in_f,
                n=out_f,
                dtype=p_w.logical_dtype if p_w else act_dtype,
            )
        )
    elif mod is not None and isinstance(mod, torch.nn.Conv1d):
        in_c = int(mod.in_channels)
        out_c = int(mod.out_channels)
        k_sz = int(mod.kernel_size[0]) if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        groups = max(1, int(mod.groups))
        flops_per_token = float(2 * (in_c // groups) * out_c * k_sz)
    elif is_moe_experts and moe is not None:
        frac = moe.active_fraction
        active_params = round(total_params * frac)
        active_weight_bytes = round(exec_bytes * frac)
        moe_total_expert_bytes = exec_bytes
        moe_num_experts = moe.num_experts
        moe_top_k = moe.top_k
        # Exact FLOPs & GEMM shapes from 3D expert weight tensors (e.g. [E, 2*Fe, D] and [E, D, Fe])
        gemm_flops = 0.0
        for p in params:
            if len(p.shape) == 3 and p.shape[0] == moe.num_experts:
                out_dim, in_dim = p.shape[1], p.shape[2]
                gemm_flops += float(2 * moe.top_k * out_dim * in_dim)
                pname = p.name.split(".")[-1]
                gemm_shapes.append(
                    GemmSpec(
                        name=f"{leaf_name}.{pname}" if leaf_name else pname,
                        op="grouped_mm",
                        m_expr=f"B*S*{moe.top_k}",
                        k=in_dim,
                        n=out_dim,
                        groups=moe.num_experts,
                        active_groups=moe.top_k,
                        dtype=p.logical_dtype,
                    )
                )
        flops_per_token = gemm_flops if gemm_flops > 0 else float(2 * exec_params * frac)
    elif family in ("linear", "output", "moe", "ffn", "attention", "ssm") and exec_params > 0:
        # Custom parameterized compute module (e.g. router linear without nn.Linear wrapper)
        for p in params:
            if len(p.shape) == 2:
                flops_per_token += float(2 * p.shape[0] * p.shape[1])
                gemm_shapes.append(
                    GemmSpec(
                        name=leaf_name or p.name.split(".")[-1],
                        op="matmul",
                        m_expr="B*S",
                        k=p.shape[1],
                        n=p.shape[0],
                        dtype=p.logical_dtype,
                    )
                )

    # Attention quadratic FLOPs & KV-cache footprint (attached on attention container modules)
    flops_quad = 0.0
    kv_elems = 0
    kv_bytes = 0
    kv_window: int | None = None
    is_causal = not (task_archetype == "encoder" or is_cross_attention)

    if family == "attention" and mod is not None and not isinstance(mod, torch.nn.Linear):
        heads = (
            _safe_cfg_attr(text_cfg, "num_attention_heads", mod)
            or _safe_cfg_attr(text_cfg, "n_head", mod)
            or _safe_cfg_attr(text_cfg, "num_heads", mod)
        )
        kv_heads = _safe_cfg_attr(text_cfg, "num_key_value_heads", mod) or heads
        hidden = (
            _safe_cfg_attr(text_cfg, "hidden_size", mod)
            or _safe_cfg_attr(text_cfg, "n_embd", mod)
            or _safe_cfg_attr(text_cfg, "d_model", mod)
        )
        head_dim = _safe_cfg_attr(text_cfg, "head_dim", mod) or _safe_cfg_attr(text_cfg, "d_kv", mod)
        if head_dim is None and hidden and heads:
            head_dim = int(hidden) // int(heads)

        kv_lora_rank = _safe_cfg_attr(text_cfg, "kv_lora_rank", mod)
        qk_nope_dim = _safe_cfg_attr(text_cfg, "qk_nope_head_dim", mod)
        qk_rope_dim = _safe_cfg_attr(text_cfg, "qk_rope_head_dim", mod)
        v_head_dim = _safe_cfg_attr(text_cfg, "v_head_dim", mod)

        if kv_lora_rank and heads:
            # Multi-Head Latent Attention (DeepSeek-V2 / V3 / R1 / GLM-5.3):
            # Q@K^T uses (qk_nope + qk_rope), P@V uses v_head_dim
            d_qk = int(qk_nope_dim or 0) + int(qk_rope_dim or 0) or int(head_dim or 128)
            d_v = int(v_head_dim or head_dim or 128)
            flops_quad = float(2 * int(heads) * (d_qk + d_v))
            # Compressed MLA KV cache stores [kv_lora_rank + qk_rope_head_dim] per token per layer!
            kv_elems = int(kv_lora_rank) + int(qk_rope_dim or 0)
            kv_bytes = round(kv_elems * act_bytes_per_elem)
        elif heads and head_dim:
            flops_quad = float(4 * int(heads) * int(head_dim))
            if kv_heads and not is_cross_attention:
                kv_elems = int(2 * int(kv_heads) * int(head_dim))
                kv_bytes = round(kv_elems * act_bytes_per_elem)

        sw = getattr(mod, "sliding_window", None)
        if sw is None and getattr(mod, "layer_type", None) == "sliding_attention":
            sw = _safe_cfg_attr(text_cfg, "sliding_window", mod)
        if sw is not None and int(sw) > 0:
            kv_window = int(sw)

    # Recurrent state bytes for SSM / Mamba-2 / Gated DeltaNet layers (O(1) per sequence, independent of S/KV)
    state_bytes = 0
    if family == "ssm" and mod is not None:
        num_v_heads = getattr(mod, "num_v_heads", None) or _safe_cfg_attr(text_cfg, "linear_num_value_heads", mod)
        head_k_dim = getattr(mod, "head_k_dim", None) or _safe_cfg_attr(text_cfg, "linear_key_head_dim", mod)
        head_v_dim = getattr(mod, "head_v_dim", None) or _safe_cfg_attr(text_cfg, "linear_value_head_dim", mod)
        conv_dim = getattr(mod, "conv_dim", None)
        conv_k = (
            getattr(mod, "conv_kernel_size", None)
            or getattr(mod, "d_conv", None)
            or _safe_cfg_attr(text_cfg, "linear_conv_kernel_dim", mod)
            or _safe_cfg_attr(text_cfg, "conv_kernel", mod)
            or 4
        )
        if num_v_heads and head_k_dim and head_v_dim:
            # Gated DeltaNet recurrent state S_t: [num_v_heads, head_k_dim, head_v_dim]
            state_elems = int(num_v_heads) * int(head_k_dim) * int(head_v_dim)
            if conv_dim:
                state_elems += int(conv_dim) * max(1, int(conv_k) - 1)
            state_bytes = round(state_elems * act_bytes_per_elem)
        else:
            # Mamba-2 / Nemotron-H SSD recurrent state: [num_heads, head_dim, ssm_state_size] + conv buffer
            m_heads = getattr(mod, "num_heads", None) or _safe_cfg_attr(text_cfg, "mamba_num_heads", mod) or _safe_cfg_attr(text_cfg, "num_heads", mod)
            m_hdim = getattr(mod, "head_dim", None) or _safe_cfg_attr(text_cfg, "mamba_head_dim", mod) or _safe_cfg_attr(text_cfg, "head_dim", mod)
            m_state = (
                getattr(mod, "ssm_state_size", None)
                or getattr(mod, "state_size", None)
                or _safe_cfg_attr(text_cfg, "ssm_state_size", mod)
                or _safe_cfg_attr(text_cfg, "state_size", mod)
            )
            if m_heads and m_hdim and m_state:
                state_elems = int(m_heads) * int(m_hdim) * int(m_state)
                m_conv_dim = getattr(mod, "conv_dim", None) or (int(m_heads) * int(m_hdim))
                state_elems += int(m_conv_dim) * max(1, int(conv_k) - 1)
                state_bytes = round(state_elems * act_bytes_per_elem)

    act_elems, act_bytes = _activation_per_token(outputs or [], trace_batch, trace_seq)

    return NodeMetrics(
        total_params=total_params,
        active_params=active_params,
        flops_per_token=flops_per_token,
        flops_quadratic_coeff=flops_quad,
        is_causal_attention=is_causal,
        activation_elems_per_token=act_elems,
        activation_bytes_per_token=act_bytes,
        kv_elems_per_token=kv_elems,
        kv_bytes_per_token=kv_bytes,
        kv_window_size=kv_window,
        state_bytes_per_seq=state_bytes,
        weight_bytes=weight_bytes,
        active_weight_bytes=active_weight_bytes,
        moe_total_expert_bytes=moe_total_expert_bytes,
        moe_num_experts=moe_num_experts,
        moe_top_k=moe_top_k,
        gemm_shapes=gemm_shapes,
    )


def estimate_op_metrics(
    op_name: str,
    all_in_shapes: list[tuple[list[int], str]],
    outputs: list[TensorSpec],
    trace_batch: int,
    trace_seq: int,
) -> NodeMetrics:
    """Compute op-level GEMM specs, activation bytes, and per-op FLOPs for primitive tensor ops."""
    act_elems, act_bytes = _activation_per_token(outputs, trace_batch, trace_seq)
    op_low = op_name.lower()
    gemm_shapes: list[GemmSpec] = []
    flops_per_token = 0.0
    denom = max(1, trace_batch * trace_seq)

    if op_low in ("grouped_mm", "_grouped_mm") and len(all_in_shapes) >= 2:
        a_sh, a_dt = all_in_shapes[0]
        b_sh, b_dt = all_in_shapes[1]
        if len(a_sh) == 2 and len(b_sh) == 3:
            m_total, k_dim = a_sh[0], a_sh[1]
            groups = b_sh[0]
            # grouped_mm weight is [G, K, N]
            n_dim = b_sh[2] if b_sh[1] == k_dim else b_sh[1]
            k_eff = m_total // denom if (m_total % denom == 0 and m_total >= denom) else 1
            m_expr = f"B*S*{k_eff}" if k_eff > 1 else "B*S"
            flops_per_token = float(2 * (m_total / denom) * k_dim * n_dim)
            gemm_shapes.append(
                GemmSpec(
                    op="grouped_mm",
                    m_expr=m_expr,
                    k=k_dim,
                    n=n_dim,
                    groups=groups,
                    active_groups=k_eff,
                    dtype=b_dt or a_dt,
                )
            )
    elif op_low in ("matmul", "bmm", "mm") and len(all_in_shapes) >= 2:
        a_sh, a_dt = all_in_shapes[0]
        b_sh, _ = all_in_shapes[1]
        if len(a_sh) >= 2 and len(b_sh) >= 2 and a_sh[-1] == b_sh[-2]:
            m_dim, k_dim, n_dim = a_sh[-2], a_sh[-1], b_sh[-1]
            batch_prod = int(math.prod(a_sh[:-2])) if len(a_sh) > 2 else 1
            total_flops = 2.0 * batch_prod * m_dim * k_dim * n_dim
            flops_per_token = total_flops / denom
            gemm_shapes.append(
                GemmSpec(
                    op=op_low,
                    m_expr=str(m_dim),
                    k=k_dim,
                    n=n_dim,
                    groups=batch_prod,
                    active_groups=batch_prod,
                    dtype=a_dt,
                )
            )
    elif op_low == "linear" and len(all_in_shapes) >= 2:
        a_sh, _ = all_in_shapes[0]
        w_sh, w_dt = all_in_shapes[1]
        if len(a_sh) >= 2 and len(w_sh) == 2:
            m_total = int(math.prod(a_sh[:-1]))
            out_f, in_f = w_sh[0], w_sh[1]
            flops_per_token = float(2 * (m_total / denom) * in_f * out_f)
            gemm_shapes.append(
                GemmSpec(
                    op="linear",
                    m_expr="B*S",
                    k=in_f,
                    n=out_f,
                    dtype=w_dt,
                )
            )

    return NodeMetrics(
        flops_per_token=flops_per_token,
        activation_elems_per_token=act_elems,
        activation_bytes_per_token=act_bytes,
        gemm_shapes=gemm_shapes,
    )


def apply_op_parameters_metrics(
    metrics: NodeMetrics,
    op_name: str,
    params: list[ParameterInfo],
    config: Any,
    is_moe_experts: bool = False,
    parent_leaf: str | None = None,
) -> NodeMetrics:
    """Populate parameter/weight/MoE/GEMM metrics on a primitive compute op from its owned ParameterInfos."""
    if not params:
        return metrics

    moe = extract_moe_routing(config)
    op_low = (op_name or "").lower()

    total_params = 0
    active_params = 0
    weight_bytes = 0
    active_weight_bytes = 0
    moe_total_expert_bytes = 0
    moe_num_experts = 0
    moe_top_k = 0
    flops_per_token = metrics.flops_per_token

    for p in params:
        if (
            moe is not None
            and len(p.shape) == 3
            and p.shape[0] == moe.num_experts
            and (is_moe_experts or op_low in ("grouped_mm", "_grouped_mm"))
        ):
            frac = moe.active_fraction
            if p.tied_to is None:
                total_params += p.num_params
                active_params += round(p.num_params * frac)
                weight_bytes += p.total_bytes
            active_weight_bytes += round(p.total_bytes * frac)
            moe_total_expert_bytes += p.total_bytes
            moe_num_experts = moe.num_experts
            moe_top_k = moe.top_k
        else:
            if p.tied_to is None:
                total_params += p.num_params
                active_params += p.num_params
                weight_bytes += p.total_bytes
            active_weight_bytes += p.total_bytes
            if op_low == "conv1d" and flops_per_token == 0 and len(p.shape) == 3:
                flops_per_token += float(2 * p.shape[0] * p.shape[1] * p.shape[2])

    # Update GEMM specs with authentic parameter name & logical quantized dtype
    primary_p = max(params, key=lambda x: x.num_params)
    p_leaf = primary_p.name.split(".")[-1]
    gemm_name = parent_leaf if (p_leaf == "weight" and parent_leaf) else p_leaf
    updated_gemms = [
        g.model_copy(update={"name": g.name or gemm_name, "dtype": primary_p.logical_dtype})
        for g in metrics.gemm_shapes
    ]

    return metrics.model_copy(
        update={
            "total_params": total_params,
            "active_params": active_params,
            "flops_per_token": flops_per_token,
            "weight_bytes": weight_bytes,
            "active_weight_bytes": active_weight_bytes,
            "moe_total_expert_bytes": moe_total_expert_bytes,
            "moe_num_experts": moe_num_experts,
            "moe_top_k": moe_top_k,
            "gemm_shapes": updated_gemms,
        }
    )
