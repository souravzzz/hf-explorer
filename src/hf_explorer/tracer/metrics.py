"""Parameter, FLOPs, KV-cache, and symbolic axis computation for HF X-Ray nodes."""

from __future__ import annotations

from typing import Any

import torch

from ..safetensors_meta import DTYPE_BYTES, CheckpointMetadata
from ..schema import NamedAxis, NodeMetrics, ParameterInfo


def _dtype_bytes(dtype_str: str) -> float:
    up = dtype_str.upper().replace("TORCH.", "")
    if up in DTYPE_BYTES:
        return DTYPE_BYTES[up]
    if "FLOAT32" in up or "INT32" in up:
        return 4.0
    if "FLOAT16" in up or "BFLOAT16" in up or "INT16" in up:
        return 2.0
    if "FLOAT64" in up or "INT64" in up:
        return 8.0
    if "8" in up:
        return 1.0
    return 2.0


def extract_named_axes(config: Any, batch_size: int, seq_len: int) -> list[NamedAxis]:
    axes: list[NamedAxis] = [
        NamedAxis(symbol="B", label="batch", value=batch_size, editable=True),
        NamedAxis(symbol="S", label="sequence", value=seq_len, editable=True),
        NamedAxis(symbol="KV", label="kv_cache", value=0, editable=True),
    ]
    text_cfg = getattr(config, "text_config", None) or config
    vocab = getattr(text_cfg, "vocab_size", None)
    hidden = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None) or getattr(text_cfg, "d_model", None)
    heads = getattr(text_cfg, "num_attention_heads", None) or getattr(text_cfg, "n_head", None) or getattr(text_cfg, "num_heads", None)
    kv_heads = getattr(text_cfg, "num_key_value_heads", None)
    head_dim = getattr(text_cfg, "head_dim", None) or getattr(text_cfg, "d_kv", None)
    if head_dim is None and hidden and heads:
        head_dim = int(hidden) // int(heads)
    inter = getattr(text_cfg, "intermediate_size", None) or getattr(text_cfg, "d_ff", None)
    moe_inter = getattr(text_cfg, "moe_intermediate_size", None)
    n_experts = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )
    top_k = getattr(text_cfg, "num_experts_per_tok", None)

    for sym, label, val in [
        ("V", "vocab", vocab),
        ("D", "hidden", hidden),
        ("H", "heads", heads),
        ("Hkv", "kv_heads", kv_heads if kv_heads and kv_heads != heads else None),
        ("Dh", "head_dim", head_dim),
        ("F", "ffn_dim", inter),
        ("Fe", "expert_dim", moe_inter),
        ("E", "experts", n_experts),
        ("K", "top_k", top_k),
    ]:
        if val is not None and isinstance(val, int) and val > 0:
            axes.append(NamedAxis(symbol=sym, label=label, value=val, editable=False))
    return axes


def infer_symbolic_shape(
    shape: list[int],
    batch_size: int,
    seq_len: int,
    config: Any,
    decoder_seq_len: int | None = None,
) -> list[str | int]:
    """Map concrete traced tensor dimensions to readable symbolic axes (B, S, V, D, etc.)."""
    if not shape:
        return []
    text_cfg = getattr(config, "text_config", None) or config
    vocab = getattr(text_cfg, "vocab_size", None)
    hidden = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None) or getattr(text_cfg, "d_model", None)
    heads = getattr(text_cfg, "num_attention_heads", None) or getattr(text_cfg, "n_head", None) or getattr(text_cfg, "num_heads", None)
    kv_heads = getattr(text_cfg, "num_key_value_heads", None)
    head_dim = getattr(text_cfg, "head_dim", None) or getattr(text_cfg, "d_kv", None)
    if head_dim is None and hidden and heads:
        head_dim = int(hidden) // int(heads)
    n_experts = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )

    out: list[str | int] = []
    for idx, dim in enumerate(shape):
        if idx == 0 and dim == batch_size and len(shape) >= 2:
            out.append("B")
        elif dim == seq_len and idx in (1, 2, 3) and seq_len != hidden and seq_len != head_dim:
            out.append("S")
        elif decoder_seq_len and dim == decoder_seq_len and idx in (1, 2, 3) and decoder_seq_len != seq_len:
            out.append("S_dec")
        elif vocab and dim == vocab:
            out.append(f"V({dim})")
        elif hidden and dim == hidden and idx == len(shape) - 1:
            out.append(f"D({dim})")
        elif n_experts and dim == n_experts and idx == len(shape) - 1:
            out.append(f"E({dim})")
        elif head_dim and dim == head_dim and len(shape) >= 4 and idx == len(shape) - 1:
            out.append(f"Dh({dim})")
        elif heads and dim == heads and len(shape) >= 4 and idx in (1, 2):
            out.append(f"H({dim})")
        elif kv_heads and dim == kv_heads and len(shape) >= 4 and idx in (1, 2):
            out.append(f"Hkv({dim})")
        else:
            out.append(dim)
    return out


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
) -> list[ParameterInfo]:
    params: list[ParameterInfo] = []
    for pname, p in mod.named_parameters(recurse=False):
        full_name = f"{module_path}.{pname}" if module_path else pname
        meta_dtype = str(p.dtype).replace("torch.", "")
        n_params = int(p.numel())
        canon = tied_canonical.get(id(p))
        tied_to = canon if (canon and canon != full_name) else None

        tmeta = ckpt_meta.lookup(full_name)
        shard = tmeta.shard if tmeta else ckpt_meta.lookup_shard(full_name)
        ckpt_dtype = tmeta.dtype if tmeta else None
        byte_size = (
            tmeta.byte_size
            if (tmeta and tmeta.byte_size)
            else int(n_params * _dtype_bytes(ckpt_dtype or meta_dtype))
        )
        params.append(
            ParameterInfo(
                name=full_name,
                shape=list(p.shape),
                num_params=n_params,
                meta_dtype=meta_dtype,
                checkpoint_dtype=ckpt_dtype,
                shard=shard,
                byte_size=byte_size,
                tied_to=tied_to,
            )
        )
    return params


def estimate_leaf_metrics(
    mod: torch.nn.Module | None,
    params: list[ParameterInfo],
    config: Any,
    family: str,
    is_moe_experts: bool = False,
) -> NodeMetrics:
    """Compute parameter counts, FLOPs/token, quadratic attention coeff, and KV bytes/token."""
    total_params = sum(p.num_params for p in params if p.tied_to is None)
    weight_bytes = sum(p.byte_size or 0 for p in params if p.tied_to is None)

    text_cfg = getattr(config, "text_config", None) or config
    n_experts = (
        getattr(text_cfg, "num_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
    )
    top_k = getattr(text_cfg, "num_experts_per_tok", None)

    active_params = total_params
    if is_moe_experts and n_experts and top_k and n_experts > 0:
        active_params = int(round(total_params * (float(top_k) / float(n_experts))))

    # Linear / Matmul / MoE expert FLOPs per token: ~2 * active_params (excluding embedding lookup & norms)
    flops_per_token = 0.0
    if family in ("linear", "output", "moe", "ffn", "attention", "ssm"):
        if mod is None or not isinstance(mod, torch.nn.Embedding):
            flops_per_token = float(2 * active_params)

    # Attention quadratic FLOPs & KV-cache footprint (attached on attention container modules)
    flops_quad = 0.0
    kv_bytes = 0
    if family == "attention" and mod is not None and not isinstance(mod, torch.nn.Linear):
        heads = getattr(text_cfg, "num_attention_heads", None) or getattr(text_cfg, "n_head", None) or getattr(text_cfg, "num_heads", None)
        kv_heads = getattr(text_cfg, "num_key_value_heads", None) or heads
        hidden = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None) or getattr(text_cfg, "d_model", None)
        head_dim = getattr(text_cfg, "head_dim", None) or getattr(text_cfg, "d_kv", None)
        if head_dim is None and hidden and heads:
            head_dim = int(hidden) // int(heads)
        if heads and head_dim:
            # Q@K^T (2*H*Dh*S^2) + attn@V (2*H*Dh*S^2) = 4 * H * Dh per token pair
            flops_quad = float(4 * int(heads) * int(head_dim))
        if kv_heads and head_dim:
            # K and V in bf16/fp16 (2 bytes each -> 2 * 2 * kv_heads * head_dim per token per layer)
            kv_bytes = int(2 * 2 * int(kv_heads) * int(head_dim))

    return NodeMetrics(
        total_params=total_params,
        active_params=active_params,
        flops_per_token=flops_per_token,
        flops_quadratic_coeff=flops_quad,
        kv_bytes_per_token=kv_bytes,
        weight_bytes=weight_bytes,
    )
