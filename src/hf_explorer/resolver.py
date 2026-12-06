"""Model resolver supporting built-in offline presets, local directories, and HF Hub repos.

Zero weights are ever downloaded: only `config.json`, optional custom `modeling_*.py`
(`trust_remote_code=True` when required by `auto_map`), and lightweight safetensors
JSON header metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, Protocol, TypedDict, runtime_checkable

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
)

from .safetensors_meta import (
    CheckpointMetadata,
    load_hub_checkpoint_metadata,
    load_local_checkpoint_metadata,
)
from .schema import PresetSummary, SourceKind, TaskArchetype


class PresetSpec(TypedDict):
    display_name: str
    family: str
    archetype: TaskArchetype
    description: str
    approx_params: str
    highlights: list[str]
    hub_repo: NotRequired[str | None]
    config_class: str
    model_class: str
    config_kwargs: dict[str, Any]
    quantization_config: NotRequired[dict[str, Any]]


@runtime_checkable
class _HasDtypePlan(Protocol):
    def _get_dtype_plan(self, dtype: torch.dtype) -> dict[str, torch.dtype]: ...


@runtime_checkable
class _HasToDict(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


def _extract_quantization_config(config: Any) -> dict[str, Any] | None:
    """Extract normalized checkpoint quantization metadata dict from a loaded HF config."""
    raw = getattr(config, "quantization_config", None)
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, _HasToDict):
        d = raw.to_dict()
        if isinstance(d, dict):
            return dict(d)
    return None


@dataclass
class ResolvedModel:
    model_id: str
    display_name: str
    source_kind: SourceKind
    config: Any
    model: torch.nn.Module
    architecture: str
    task_archetype: TaskArchetype
    checkpoint_meta: CheckpointMetadata


# Curated offline-capable presets spanning all 7 acceptance archetypes + classic/frontier models.
# Realistic real-world config dimensions — instantiated on `meta` device with zero RAM!
PRESETS: dict[str, PresetSpec] = {
    "llama-3-8b": {
        "display_name": "Llama 3 8B",
        "family": "llama",
        "archetype": "causal_lm",
        "description": "Dense GQA decoder with RoPE, RMSNorm, and SwiGLU FFN (32 layers).",
        "approx_params": "8.0B",
        "highlights": ["GQA (32Q : 8KV)", "RoPE", "SwiGLU", "RMSNorm"],
        "hub_repo": "meta-llama/Meta-Llama-3-8B",
        "config_class": "LlamaConfig",
        "model_class": "LlamaForCausalLM",
        "config_kwargs": {
            "vocab_size": 128256,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "gemma3-12b": {
        "display_name": "Gemma 3 12B (5:1 Sliding/Global)",
        "family": "gemma3_text",
        "archetype": "causal_lm",
        "description": "48-layer hybrid 5:1 sliding-window (1024) + global attention with QK-Norm, pre+post RMSNorm, GeGLU, and tied embeddings.",
        "approx_params": "12B",
        "highlights": ["5:1 Sliding/Global", "QK-Norm", "GeGLU", "Tied Weights"],
        "hub_repo": "google/gemma-3-12b-it",
        "config_class": "Gemma3TextConfig",
        "model_class": "Gemma3ForCausalLM",
        "config_kwargs": {
            "vocab_size": 262208,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "sliding_window": 1024,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
    },
    "deepseek-v3": {
        "display_name": "DeepSeek-V3 671B (MLA + 256-Expert MoE)",
        "family": "deepseek_v3",
        "archetype": "causal_lm",
        "description": "61-layer architecture with Multi-Head Latent Attention (MLA), 3 dense starter layers, 58 sparse MoE layers (256 experts top-8 + shared), and blockwise FP8 weights.",
        "approx_params": "671B (37B active)",
        "highlights": ["MLA Latent Attn", "3 Dense + 58 MoE", "256E Top-8", "FP8 128×128"],
        "hub_repo": "deepseek-ai/DeepSeek-V3",
        "config_class": "DeepseekV3Config",
        "model_class": "DeepseekV3ForCausalLM",
        "config_kwargs": {
            "vocab_size": 129280,
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 61,
            "first_k_dense_replace": 3,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    },
    "modernbert-base": {
        "display_name": "ModernBERT Base (Encoder)",
        "family": "modernbert",
        "archetype": "encoder",
        "description": "Modern bidirectional encoder with alternating local/global RoPE attention, GeGLU FFN, and unpadded LayerNorm.",
        "approx_params": "149M",
        "highlights": ["Bidirectional RoPE", "Local/Global 3:1", "GeGLU", "Tied MLM Head"],
        "hub_repo": "answerdotai/ModernBERT-base",
        "config_class": "ModernBertConfig",
        "model_class": "ModernBertForMaskedLM",
        "config_kwargs": {
            "vocab_size": 50368,
            "hidden_size": 768,
            "intermediate_size": 1152,
            "num_hidden_layers": 22,
            "num_attention_heads": 12,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
    },
    "t5-base": {
        "display_name": "T5 Base (Encoder-Decoder)",
        "family": "t5",
        "archetype": "encoder_decoder",
        "description": "Classic sequence-to-sequence Transformer with separate Encoder/Decoder stacks, Cross-Attention, and relative position bias.",
        "approx_params": "220M",
        "highlights": ["Encoder-Decoder", "Cross-Attention", "Relative Bias", "Tied Emb"],
        "hub_repo": "google-t5/t5-base",
        "config_class": "T5Config",
        "model_class": "T5ForConditionalGeneration",
        "config_kwargs": {
            "vocab_size": 32128,
            "d_model": 768,
            "d_kv": 64,
            "d_ff": 3072,
            "num_layers": 12,
            "num_decoder_layers": 12,
            "num_heads": 12,
            "tie_word_embeddings": True,
            "dtype": "float32",
        },
    },
    "qwen3-30b-a3b": {
        "display_name": "Qwen3 30B-A3B (MoE)",
        "family": "qwen3_moe",
        "archetype": "causal_lm",
        "description": "Sparse Mixture-of-Experts decoder with 128 experts (top-8 active), QK-Norm GQA, and 48 layers.",
        "approx_params": "30B (3B active)",
        "highlights": ["128 Experts Top-8", "QK-Norm GQA", "48 Layers", "RoPE"],
        "hub_repo": "Qwen/Qwen3-30B-A3B",
        "config_class": "Qwen3MoeConfig",
        "model_class": "Qwen3MoeForCausalLM",
        "config_kwargs": {
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "decoder_sparse_step": 1,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "ergo": {
        "display_name": "Amazon Ergo (Hybrid Local/Global MoE)",
        "family": "ergo",
        "archetype": "causal_lm",
        "description": "64-layer hybrid local (RoPE sliding 512) + global (NoPE) attention with dense Layer 0, 256-expert ReLU² MoE, and trigonometric ResidualGate.",
        "approx_params": "1.1T (MoE)",
        "highlights": ["3:1 Local/Global", "Dense L0 + MoE", "256 Experts ReLU²", "ResidualGate"],
        "hub_repo": "Amazon-FMR/Ergo",
        "config_class": "ErgoConfig",
        "model_class": "ErgoForCausalLM",
        "config_kwargs": {
            "vocab_size": 262144,
            "hidden_size": 8192,
            "intermediate_size": 32768,
            "moe_intermediate_size": 4096,
            "shared_expert_intermediate_size": 8192,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "sliding_window": 512,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "qwen4-35b-a3b": {
        "display_name": "Qwen4 35B-A3B (DeltaNet + QSA + Engram + MoE)",
        "family": "qwen4_moe",
        "archetype": "causal_lm",
        "description": "40-layer hybrid 3:1 Gated DeltaNet + QSA Sparse Attention, 4-stream hyper-connections, Engram hashed n-gram embedding, and 256-expert MoE.",
        "approx_params": "35B (3B active)",
        "highlights": ["Gated DeltaNet 3:1", "QSA Indexer", "Engram PLE", "256 Experts + Shared"],
        "hub_repo": "Qwen/Qwen4-35B-A3B",
        "config_class": "Qwen4MoeTextConfig",
        "model_class": "Qwen4MoeForCausalLM",
        "config_kwargs": {
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
}


def list_presets() -> list[PresetSummary]:
    out: list[PresetSummary] = []
    for pid, spec in PRESETS.items():
        # Verify config/model class actually exists in installed transformers
        if not hasattr(transformers, spec["config_class"]) or not hasattr(transformers, spec["model_class"]):
            continue
        out.append(
            PresetSummary(
                id=pid,
                display_name=spec["display_name"],
                family=spec["family"],
                archetype=spec["archetype"],
                description=spec["description"],
                approx_params=spec["approx_params"],
                highlights=spec["highlights"],
                hub_repo=spec.get("hub_repo"),
            )
        )
    return out


def _detect_archetype(config: Any, model: torch.nn.Module) -> TaskArchetype:
    cls_name = type(model).__name__.lower()
    if getattr(config, "is_encoder_decoder", False) or "seq2seq" in cls_name or "conditionalgeneration" in cls_name:
        if hasattr(config, "vision_config") or "vl" in cls_name:
            return "vlm"
        return "encoder_decoder"
    if hasattr(config, "vision_config") and hasattr(config, "text_config"):
        return "vlm"
    if "causallm" in cls_name or "lmhead" in cls_name or "gpt" in cls_name:
        return "causal_lm"
    if "maskedlm" in cls_name or getattr(config, "model_type", "") in ("bert", "roberta", "modernbert", "deberta", "deberta-v2", "albert", "electra"):
        return "encoder"
    if "vision" in cls_name or "vit" in cls_name or "siglip" in cls_name or "clip" in cls_name:
        return "vision"
    return "causal_lm"


def extract_config_dtype(config: Any) -> tuple[torch.dtype | None, str | None]:
    """Return (torch_dtype, canonical_str) declared in config.dtype / config.torch_dtype."""
    text_cfg = getattr(config, "text_config", None)
    raw = (
        getattr(config, "dtype", None)
        or getattr(config, "torch_dtype", None)
        or (getattr(text_cfg, "dtype", None) if text_cfg is not None else None)
        or (getattr(text_cfg, "torch_dtype", None) if text_cfg is not None else None)
    )
    if raw is None:
        return None, None
    if isinstance(raw, torch.dtype):
        return raw, str(raw).replace("torch.", "")
    s = str(raw).replace("torch.", "").strip().lower()
    mapping = {
        "bfloat16": (torch.bfloat16, "bfloat16"),
        "bf16": (torch.bfloat16, "bfloat16"),
        "float16": (torch.float16, "float16"),
        "fp16": (torch.float16, "float16"),
        "float32": (torch.float32, "float32"),
        "fp32": (torch.float32, "float32"),
    }
    return mapping.get(s, (None, None))


_STORAGE_TO_TORCH_FLOAT_DTYPE: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}


def _build_dtype_plan(model: torch.nn.Module, target_dtype: torch.dtype | None) -> dict[str, torch.dtype]:
    """Return transformers-authentic per-module/param dtype overrides (e.g. `_keep_in_fp32_modules_strict`)."""
    if target_dtype is None:
        return {}
    if isinstance(model, _HasDtypePlan):
        try:
            plan = model._get_dtype_plan(target_dtype)
            if isinstance(plan, dict):
                return dict(plan)
        except Exception:
            pass
    plan: dict[str, torch.dtype] = {}
    keep_fp32 = getattr(model, "_keep_in_fp32_modules", None) or []
    keep_strict = getattr(model, "_keep_in_fp32_modules_strict", None) or []
    if target_dtype == torch.float16:
        for pat in keep_fp32:
            plan[str(pat)] = torch.float32
    if target_dtype in (torch.float16, torch.bfloat16):
        for pat in keep_strict:
            plan[str(pat)] = torch.float32
    return plan


def _match_dtype_plan(full_name: str, dtype_plan: dict[str, torch.dtype], matcher: Any = None) -> torch.dtype | None:
    if not dtype_plan:
        return None
    if matcher is not None:
        alt, by_group = matcher
        m = alt.search(full_name)
        if m is not None and m.lastgroup in by_group:
            return dtype_plan.get(by_group[m.lastgroup])
        return None
    parts = full_name.split(".")
    for pat, dt in dtype_plan.items():
        if pat == full_name or pat in parts or full_name.endswith(f".{pat}") or pat in full_name:
            return dt
    return None


def _apply_config_dtype(
    model: torch.nn.Module,
    config: Any,
    ckpt_meta: CheckpointMetadata | None = None,
) -> None:
    """Apply authentic per-tensor dtypes on meta device matching `transformers.from_pretrained`.

    Preserves `_keep_in_fp32_modules` / `_keep_in_fp32_modules_strict`, never casts non-persistent
    buffers (e.g. RoPE `inv_freq`), and applies exact checkpoint floating dtypes when safetensors
    headers are available.
    """
    if ckpt_meta is not None and ckpt_meta.tensors:
        ckpt_meta.bind_model_conversions(model)

    tdtype, _ = extract_config_dtype(config)
    dtype_plan = _build_dtype_plan(model, tdtype)

    matcher: Any = None
    if dtype_plan:
        try:
            from transformers.core_model_loading import build_glob_alternation

            alt, by_group, _ = build_glob_alternation(list(dtype_plan.keys()))
            matcher = (alt, by_group)
        except Exception:
            matcher = None

    def _ckpt_float_dtype(full_name: str) -> torch.dtype | None:
        if ckpt_meta is None or not ckpt_meta.tensors:
            return None
        tmeta, tag = ckpt_meta.lookup_packed_primary(full_name)
        if tmeta is not None and tag == "direct":
            return _STORAGE_TO_TORCH_FLOAT_DTYPE.get(tmeta.dtype)
        conv = ckpt_meta.lookup_converted_primaries(full_name)
        if conv and all(tag == "direct" for _, tag in conv):
            dtypes = {t.dtype for t, _ in conv}
            if len(dtypes) == 1:
                return _STORAGE_TO_TORCH_FLOAT_DTYPE.get(next(iter(dtypes)))
        return None

    casted_ids: set[int] = set()
    for mod_name, mod in model.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for pname, p in mod.named_parameters(recurse=False):
            if id(p) in casted_ids or not p.is_floating_point():
                continue
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            chosen = _ckpt_float_dtype(full_name)
            if chosen is None:
                chosen = _match_dtype_plan(full_name, dtype_plan, matcher)
            if chosen is None:
                chosen = tdtype
            if chosen is not None and chosen != p.dtype:
                try:
                    p.data = p.data.to(dtype=chosen)
                except Exception:
                    pass
            casted_ids.add(id(p))

        for bname, b in mod.named_buffers(recurse=False):
            if b is None or id(b) in casted_ids or not b.is_floating_point():
                continue
            if bname in non_persistent:
                continue
            full_name = f"{mod_name}.{bname}" if mod_name else bname
            chosen = _ckpt_float_dtype(full_name)
            if chosen is None:
                chosen = _match_dtype_plan(full_name, dtype_plan, matcher)
            if chosen is None:
                chosen = tdtype
            if chosen is not None and chosen != b.dtype:
                try:
                    b.data = b.data.to(dtype=chosen)
                except Exception:
                    pass
            casted_ids.add(id(b))


def _instantiate_meta_model_from_config(config: Any, preferred_arch: str | None = None) -> torch.nn.Module:
    """Instantiate model strictly on `meta` device with eager attention for full op visibility."""
    # Force eager attention so Q@K^T, scaling, mask, softmax, @V are traced explicitly!
    try:
        config._attn_implementation = "eager"
    except Exception:
        pass
    if hasattr(config, "text_config") and config.text_config is not None:
        try:
            config.text_config._attn_implementation = "eager"
        except Exception:
            pass

    # If the config explicitly lists an architecture class available in transformers, try it first
    arch_candidates: list[str] = []
    if preferred_arch:
        arch_candidates.append(preferred_arch)
    archs = getattr(config, "architectures", None) or []
    arch_candidates.extend(archs)

    with torch.device("meta"):
        for arch in arch_candidates:
            cls = getattr(transformers, arch, None)
            if cls is not None and isinstance(cls, type) and issubclass(cls, torch.nn.Module):
                try:
                    return cls(config)
                except Exception:
                    pass

        # Fallback through AutoModel classes (supports trust_remote_code auto_map!)
        auto_classes = [
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoModelForMaskedLM,
            AutoModel,
        ]
        last_err: Exception | None = None
        for auto_cls in auto_classes:
            try:
                return auto_cls.from_config(config, trust_remote_code=True, attn_implementation="eager")
            except TypeError:
                try:
                    return auto_cls.from_config(config, trust_remote_code=True)
                except Exception as e:
                    last_err = e
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Could not instantiate model from config ({type(config).__name__}): {last_err}")


def resolve_model(
    target: str,
    revision: str = "main",
    fetch_safetensors_meta: bool = True,
) -> ResolvedModel:
    """Resolve a preset id, local directory path, or Hugging Face Hub repo_id into a meta-device model."""
    target = target.strip()

    # 1. Built-in offline preset
    if target in PRESETS:
        spec = PRESETS[target]
        cfg_cls = getattr(transformers, spec["config_class"])
        model_cls = getattr(transformers, spec["model_class"])
        # Filter kwargs to keys accepted or settable by config_cls
        cfg = cfg_cls(**spec["config_kwargs"])
        try:
            cfg._attn_implementation = "eager"
        except Exception:
            pass
        with torch.device("meta"):
            model = model_cls(cfg)
        _apply_config_dtype(model, cfg)
        model.eval()
        quant_cfg = spec.get("quantization_config") or _extract_quantization_config(cfg)
        ckpt_meta = CheckpointMetadata()
        if quant_cfg is not None:
            ckpt_meta.summary.quantization = dict(quant_cfg)
        return ResolvedModel(
            model_id=target,
            display_name=spec["display_name"],
            source_kind="preset",
            config=cfg,
            model=model,
            architecture=type(model).__name__,
            task_archetype=spec["archetype"],
            checkpoint_meta=ckpt_meta,
        )

    # 2. Local directory or config.json path
    local_path = Path(target).expanduser()
    if local_path.exists():
        local_dir = local_path.parent if local_path.is_file() else local_path
        cfg = AutoConfig.from_pretrained(str(local_dir), trust_remote_code=True)
        model = _instantiate_meta_model_from_config(cfg)
        quant_cfg = _extract_quantization_config(cfg)
        ckpt_meta = (
            load_local_checkpoint_metadata(local_dir, quantization=quant_cfg)
            if fetch_safetensors_meta
            else CheckpointMetadata()
        )
        _apply_config_dtype(model, cfg, ckpt_meta=ckpt_meta)
        model.eval()
        return ResolvedModel(
            model_id=str(local_dir),
            display_name=local_dir.name,
            source_kind="local",
            config=cfg,
            model=model,
            architecture=type(model).__name__,
            task_archetype=_detect_archetype(cfg, model),
            checkpoint_meta=ckpt_meta,
        )

    # 3. Hugging Face Hub repo_id (config.json + auto trust_remote_code + safetensors headers only!)
    cfg = AutoConfig.from_pretrained(target, revision=revision, trust_remote_code=True)
    model = _instantiate_meta_model_from_config(cfg)
    quant_cfg = _extract_quantization_config(cfg)
    ckpt_meta = (
        load_hub_checkpoint_metadata(target, revision=revision, quantization=quant_cfg)
        if fetch_safetensors_meta
        else CheckpointMetadata()
    )
    _apply_config_dtype(model, cfg, ckpt_meta=ckpt_meta)
    model.eval()
    return ResolvedModel(
        model_id=target,
        display_name=target.split("/")[-1],
        source_kind="hub",
        config=cfg,
        model=model,
        architecture=type(model).__name__,
        task_archetype=_detect_archetype(cfg, model),
        checkpoint_meta=ckpt_meta,
    )
