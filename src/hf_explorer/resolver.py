"""Model resolver supporting built-in offline presets, local directories, and HF Hub repos.

Zero weights are ever downloaded: only `config.json`, optional custom `modeling_*.py`
(`trust_remote_code=True` when required by `auto_map`), and lightweight safetensors
JSON header metadata.
"""

from __future__ import annotations

import re
import threading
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

from .progress import ProgressCallback, check_cancelled, emit_progress
from .safetensors_meta import (
    CheckpointMetadata,
    load_hub_checkpoint_metadata,
    load_local_checkpoint_metadata,
)
from .schema import PresetCategory, PresetSummary, SourceKind, TaskArchetype


class PresetSpec(TypedDict):
    display_name: str
    family: str
    archetype: TaskArchetype
    category: PresetCategory
    description: str
    approx_params: str
    total_params_label: str
    active_params_label: NotRequired[str | None]
    precision: str
    attention_kind: str
    routing_summary: str
    highlights: list[str]
    tags: list[str]
    hub_repo: NotRequired[str | None]
    config_class: str
    model_class: str
    config_kwargs: dict[str, Any]
    quantization_config: NotRequired[dict[str, Any]]


_HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/([^/?#\s]+/[^/?#\s]+?)(?:/(?:tree|blob|resolve|raw)/([^/?#\s]+))?(?:/.*)?$"
)


def normalize_model_target(target: str, revision: str = "main") -> tuple[str, str]:
    """Normalize pasted HF Hub URLs or `org/repo@rev` shorthand into `(target, revision)`."""
    raw = target.strip()
    rev = (revision or "main").strip() or "main"

    m = _HF_URL_RE.match(raw)
    if m:
        repo_id = m.group(1).removesuffix(".git")
        url_rev = m.group(2)
        if url_rev and rev == "main":
            rev = url_rev
        return repo_id, rev

    # Support `org/repo@revision` shorthand (ignore local paths starting with /, ~, .)
    if "@" in raw and not raw.startswith(("/", "~", ".")):
        base, at_rev = raw.rsplit("@", 1)
        if "/" in base and at_rev:
            return base.strip(), at_rev.strip()

    return raw, rev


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


# Curated offline-capable presets systematically spanning dense baselines, frontier MoE,
# hybrid SSM/linear-attention, sub-byte FP8/FP4 quantization, and encoder/vision archetypes.
# Authentic real-world config dimensions — instantiated on `meta` device with zero RAM!
PRESETS: dict[str, PresetSpec] = {
    # ------------------------------------------------------------------
    # 1. Dense Baselines
    # ------------------------------------------------------------------
    "llama-3-8b": {
        "display_name": "Llama 3 8B",
        "family": "llama",
        "archetype": "causal_lm",
        "category": "dense",
        "description": "Single-GPU dense GQA decoder baseline with RoPE, RMSNorm, and SwiGLU FFN (32 layers).",
        "approx_params": "8.0B",
        "total_params_label": "8.0B",
        "precision": "BF16",
        "attention_kind": "GQA 32:8",
        "routing_summary": "Dense SwiGLU",
        "highlights": ["GQA (32Q : 8KV)", "RoPE", "SwiGLU", "RMSNorm"],
        "tags": ["dense", "gqa", "bf16", "rope"],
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
    "llama-3.3-70b": {
        "display_name": "Llama 3.3 70B",
        "family": "llama",
        "archetype": "causal_lm",
        "category": "dense",
        "description": "Multi-GPU TP=4/8 dense GQA reference (80 layers, D=8192, F=28672) for weight-BW and all-reduce roofline modeling.",
        "approx_params": "70.6B",
        "total_params_label": "70.6B",
        "precision": "BF16",
        "attention_kind": "GQA 64:8",
        "routing_summary": "Dense SwiGLU",
        "highlights": ["GQA (64Q : 8KV)", "80 Layers", "D=8192", "TP Reference"],
        "tags": ["dense", "gqa", "bf16", "rope"],
        "hub_repo": "meta-llama/Llama-3.3-70B-Instruct",
        "config_class": "LlamaConfig",
        "model_class": "LlamaForCausalLM",
        "config_kwargs": {
            "vocab_size": 128256,
            "hidden_size": 8192,
            "intermediate_size": 28672,
            "num_hidden_layers": 80,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "gemma3-12b": {
        "display_name": "Gemma 3 12B",
        "family": "gemma3_text",
        "archetype": "causal_lm",
        "category": "dense",
        "description": "48-layer hybrid 5:1 sliding-window (1024) + global attention with Dh=256, QK-Norm, pre+post RMSNorm, GeGLU, and tied embeddings.",
        "approx_params": "12.2B",
        "total_params_label": "12.2B",
        "precision": "BF16",
        "attention_kind": "5:1 SWA 1K · Dh 256",
        "routing_summary": "Dense GeGLU",
        "highlights": ["5:1 Sliding/Global", "Dh=256", "QK-Norm", "Tied Weights"],
        "tags": ["dense", "swa", "gqa", "bf16", "tied-emb"],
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
    # ------------------------------------------------------------------
    # 2. Frontier Sparse MoE
    # ------------------------------------------------------------------
    "deepseek-v3": {
        "display_name": "DeepSeek-V3 671B",
        "family": "deepseek_v3",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "61-layer architecture with Multi-Head Latent Attention (MLA), 3 dense starter layers, 58 sparse MoE layers (256E top-8 + shared), and blockwise FP8.",
        "approx_params": "671B (37B active)",
        "total_params_label": "671B",
        "active_params_label": "37B",
        "precision": "FP8",
        "attention_kind": "MLA r=512",
        "routing_summary": "256E top-8 + 1sh",
        "highlights": ["MLA Latent Attn", "3 Dense + 58 MoE", "256E Top-8", "FP8 128×128"],
        "tags": ["moe", "mla", "fp8"],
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
    "deepseek-v3.2": {
        "display_name": "DeepSeek-V3.2 (DSA)",
        "family": "deepseek_v32",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "61-layer MLA + DeepSeek Sparse Attention (DSA lightning indexer top-2048) with 256E top-8 MoE and UE8M0 blockwise FP8.",
        "approx_params": "671B (37B active)",
        "total_params_label": "671B",
        "active_params_label": "37B",
        "precision": "FP8",
        "attention_kind": "MLA + DSA Sparse",
        "routing_summary": "256E top-8 + 1sh",
        "highlights": ["DSA Indexer 64H", "MLA r=512", "256E Top-8", "FP8 UE8M0"],
        "tags": ["moe", "mla", "sparse-attn", "fp8"],
        "hub_repo": "deepseek-ai/DeepSeek-V3.2",
        "config_class": "DeepseekV32Config",
        "model_class": "DeepseekV32ForCausalLM",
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
            "index_n_heads": 64,
            "index_head_dim": 128,
            "index_topk": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    },
    "deepseek-v4-flash": {
        "display_name": "DeepSeek-V4 Flash",
        "family": "deepseek_v4",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "43-layer Compressed Sparse Attention (SWA 128 + 4×/128× KV compression), 4-stream Hyper-Connections, 256E top-6 MoE, FP8 + FP4 experts.",
        "approx_params": "284B (14B active)",
        "total_params_label": "284B",
        "active_params_label": "14B",
        "precision": "FP8+FP4",
        "attention_kind": "CSA Sparse + SWA 128",
        "routing_summary": "256E top-6 + 1sh",
        "highlights": ["4-Stream HC", "SWA 128 + CSA", "256E Top-6", "FP4 Experts"],
        "tags": ["moe", "sparse-attn", "swa", "fp8", "fp4", "hc"],
        "hub_repo": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "config_class": "DeepseekV4Config",
        "model_class": "DeepseekV4ForCausalLM",
        "config_kwargs": {
            "vocab_size": 129280,
            "hidden_size": 4096,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 43,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "q_lora_rank": 1024,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "qk_rope_head_dim": 64,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "sliding_window": 128,
            "index_topk": 512,
            "index_n_heads": 64,
            "index_head_dim": 128,
            "hc_mult": 4,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
            "expert_dtype": "fp4",
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    },
    "deepseek-v4-pro": {
        "display_name": "DeepSeek-V4 Pro",
        "family": "deepseek_v4",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "61-layer 1T-class frontier MoE (384E top-6 + shared) with Compressed Sparse Attention (MQA Dh=512 + SWA 128), 4-stream HC, and FP8+FP4 experts.",
        "approx_params": "1.57T (50B active)",
        "total_params_label": "1.57T",
        "active_params_label": "50B",
        "precision": "FP8+FP4",
        "attention_kind": "CSA Sparse + SWA 128",
        "routing_summary": "384E top-6 + 1sh",
        "highlights": ["384E Top-6", "4-Stream HC", "MQA Dh=512", "FP4 Experts"],
        "tags": ["moe", "sparse-attn", "swa", "fp8", "fp4", "hc"],
        "hub_repo": "deepseek-ai/DeepSeek-V4-Pro-0813",
        "config_class": "DeepseekV4Config",
        "model_class": "DeepseekV4ForCausalLM",
        "config_kwargs": {
            "vocab_size": 129280,
            "hidden_size": 7168,
            "moe_intermediate_size": 3072,
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "q_lora_rank": 1536,
            "o_lora_rank": 1024,
            "o_groups": 16,
            "qk_rope_head_dim": 64,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "sliding_window": 128,
            "index_topk": 1024,
            "index_n_heads": 64,
            "index_head_dim": 128,
            "hc_mult": 4,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
            "expert_dtype": "fp4",
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    },
    "glm-5.3": {
        "display_name": "GLM-5.3",
        "family": "glm_moe_dsa",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "78-layer MLA + shared-indexer DSA Sparse Attention (1M context), 3 dense + 75 MoE layers (256E top-8 + shared), and blockwise FP8.",
        "approx_params": "744B (40B active)",
        "total_params_label": "744B",
        "active_params_label": "40B",
        "precision": "FP8",
        "attention_kind": "MLA + Shared DSA",
        "routing_summary": "256E top-8 + 1sh",
        "highlights": ["78 Layers", "MLA + DSA 32H", "256E Top-8", "FP8 128×128"],
        "tags": ["moe", "mla", "sparse-attn", "fp8"],
        "hub_repo": "zai-org/GLM-5.3",
        "config_class": "GlmMoeDsaConfig",
        "model_class": "GlmMoeDsaForCausalLM",
        "config_kwargs": {
            "vocab_size": 154880,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "kv_lora_rank": 512,
            "q_lora_rank": 2048,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_topk": 2048,
            "index_n_heads": 32,
            "index_head_dim": 128,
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
    "minimax-m3.1-flash": {
        "display_name": "MiniMax-M3.1-Flash",
        "family": "minimax_m3_vl",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "60-layer block-sparse GQA (64Q:4KV, partial RoPE 64) with 128E top-4 + shared MoE and mixed MXFP8 attention / NVFP4 expert quantization.",
        "approx_params": "447B (26B active)",
        "total_params_label": "447B",
        "active_params_label": "26B",
        "precision": "MXFP8+NVFP4",
        "attention_kind": "Block-Sparse GQA 64:4",
        "routing_summary": "128E top-4 + 1sh",
        "highlights": ["Block-Sparse Attn", "128E Top-4", "MXFP8 + NVFP4", "1M Context"],
        "tags": ["moe", "sparse-attn", "gqa", "fp8", "fp4"],
        "hub_repo": "MiniMaxAI/MiniMax-M3.1-Flash",
        "config_class": "MiniMaxM3VLTextConfig",
        "model_class": "MiniMaxM3VLForCausalLM",
        "config_kwargs": {
            "vocab_size": 200064,
            "hidden_size": 6144,
            "intermediate_size": 3072,
            "dense_intermediate_size": 12288,
            "shared_intermediate_size": 3072,
            "num_hidden_layers": 60,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    },
    "muse-spark-open": {
        "display_name": "Muse Spark Open",
        "family": "muse_spark",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "62-layer 816B-A42B frontier text backbone with hybrid SWA-2048/Global GQA (128Q:16KV, Dh=64), 256E top-8 MoE, ResidualGate, and NVFP4.",
        "approx_params": "816B (42B active)",
        "total_params_label": "816B",
        "active_params_label": "42B",
        "precision": "NVFP4",
        "attention_kind": "SWA 2K + Global · Dh 64",
        "routing_summary": "256E top-8",
        "highlights": ["256E Top-8", "SWA 2048/Global", "NVFP4", "ResidualGate"],
        "tags": ["moe", "swa", "gqa", "fp4"],
        "hub_repo": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        "config_class": "MuseSparkTextConfig",
        "model_class": "MuseSparkTextModel",
        "config_kwargs": {
            "vocab_size": 202048,
            "hidden_size": 8192,
            "intermediate_size": 16384,
            "moe_intermediate_size": 4096,
            "moe_hidden_size": 4096,
            "num_hidden_layers": 62,
            "num_attention_heads": 128,
            "num_key_value_heads": 16,
            "head_dim": 64,
            "sliding_window": 2048,
            "num_local_experts": 256,
            "num_experts_per_tok": 8,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "nvfp4",
            "group_size": 16,
            "modules_to_not_convert": ["embed_tokens", "lm_head", "router", "gate"],
        },
    },
    "gpt-oss-120b": {
        "display_name": "GPT-OSS 120B (SWA)",
        "family": "gpt_oss",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "36-layer native MXFP4 MoE (128E top-4) with 1:1 alternating Sliding Window (128) + Full GQA (64Q:8KV, Dh=64) and learned Attention Sinks.",
        "approx_params": "117B (5.1B active)",
        "total_params_label": "117B",
        "active_params_label": "5.1B",
        "precision": "MXFP4",
        "attention_kind": "1:1 SWA 128 + Sinks",
        "routing_summary": "128E top-4",
        "highlights": ["Native MXFP4", "1:1 SWA 128/Full", "Attn Sinks", "128E Top-4"],
        "tags": ["moe", "swa", "gqa", "fp4"],
        "hub_repo": "openai/gpt-oss-120b",
        "config_class": "GptOssConfig",
        "model_class": "GptOssForCausalLM",
        "config_kwargs": {
            "vocab_size": 201088,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_hidden_layers": 36,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "sliding_window": 128,
            "attention_bias": True,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "mxfp4",
            "group_size": 32,
            "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"],
        },
    },
    "llama-4-maverick": {
        "display_name": "Llama 4 Maverick",
        "family": "llama4_text",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "48-layer alternating Dense/MoE decoder (128E top-1 + shared expert, Fe=8192) with iRoPE interleaved chunked local + NoPE global GQA.",
        "approx_params": "400B (17B active)",
        "total_params_label": "400B",
        "active_params_label": "17B",
        "precision": "BF16",
        "attention_kind": "iRoPE Chunked GQA",
        "routing_summary": "128E top-1 + 1sh (alt)",
        "highlights": ["Alt Dense/MoE", "128E Top-1 + Shared", "iRoPE Chunked", "Fe=8192"],
        "tags": ["moe", "swa", "gqa", "bf16"],
        "hub_repo": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        "config_class": "Llama4TextConfig",
        "model_class": "Llama4ForCausalLM",
        "config_kwargs": {
            "vocab_size": 202048,
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "intermediate_size_mlp": 16384,
            "num_hidden_layers": 48,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_local_experts": 128,
            "num_experts_per_tok": 1,
            "interleave_moe_layer_step": 2,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "gemma-4-26b-a4b": {
        "display_name": "Gemma 4 26B-A4B",
        "family": "gemma4_text",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "30-layer heterogeneous-head hybrid (5:1 SWA Dh=256 / Global Dh=512 with K=V sharing) + 128E top-8 MoE alongside dense FFN and tied embeddings.",
        "approx_params": "26B (4B active)",
        "total_params_label": "26B",
        "active_params_label": "4B",
        "precision": "BF16",
        "attention_kind": "5:1 SWA Dh256 / Global Dh512",
        "routing_summary": "128E top-8 + Dense",
        "highlights": ["Dh 256/512 Hybrid", "K=V Global", "128E Top-8", "Tied Weights"],
        "tags": ["moe", "swa", "gqa", "bf16", "tied-emb"],
        "hub_repo": "google/gemma-4-26B-A4B-it",
        "config_class": "Gemma4TextConfig",
        "model_class": "Gemma4ForCausalLM",
        "config_kwargs": {
            "vocab_size": 262144,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "num_experts": 128,
            "top_k_experts": 8,
            "enable_moe_block": True,
            "sliding_window": 1024,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
    },
    "qwen3-30b-a3b": {
        "display_name": "Qwen3 30B-A3B",
        "family": "qwen3_moe",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "Clean all-MoE decoder baseline with 128 experts (top-8 active, no shared expert), QK-Norm GQA (32Q:4KV), and 48 layers.",
        "approx_params": "30B (3.3B active)",
        "total_params_label": "30B",
        "active_params_label": "3.3B",
        "precision": "BF16",
        "attention_kind": "QK-Norm GQA 32:4",
        "routing_summary": "128E top-8",
        "highlights": ["128 Experts Top-8", "QK-Norm GQA", "48 Layers", "RoPE"],
        "tags": ["moe", "gqa", "bf16", "rope"],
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
        "display_name": "Amazon Ergo",
        "family": "ergo",
        "archetype": "causal_lm",
        "category": "moe",
        "description": "64-layer hybrid local (RoPE sliding 512) + global (NoPE) attention with dense Layer 0, 256-expert ReLU² MoE, and trigonometric ResidualGate.",
        "approx_params": "1.1T (38B active)",
        "total_params_label": "1.1T",
        "active_params_label": "38B",
        "precision": "BF16+FP32",
        "attention_kind": "3:1 SWA 512 / NoPE",
        "routing_summary": "256E top-8 ReLU²",
        "highlights": ["3:1 Local/Global", "Dense L0 + MoE", "256 Experts ReLU²", "ResidualGate"],
        "tags": ["moe", "swa", "gqa", "bf16"],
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
    # ------------------------------------------------------------------
    # 3. Hybrid SSM & Linear-Attention
    # ------------------------------------------------------------------
    "qwen4-35b-a3b": {
        "display_name": "Qwen4 35B-A3B",
        "family": "qwen4_moe",
        "archetype": "causal_lm",
        "category": "hybrid_ssm",
        "description": "40-layer hybrid 3:1 Gated DeltaNet + QSA Sparse Attention, 4-stream hyper-connections, Engram hashed n-gram embedding, and 256E MoE.",
        "approx_params": "35B (3B active)",
        "total_params_label": "35B",
        "active_params_label": "3B",
        "precision": "BF16",
        "attention_kind": "3:1 DeltaNet + QSA",
        "routing_summary": "256E top-8 + 1sh",
        "highlights": ["Gated DeltaNet 3:1", "QSA Indexer", "Engram PLE", "4-Stream HC"],
        "tags": ["hybrid", "ssm", "linear-attn", "sparse-attn", "moe", "bf16", "hc"],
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
    "nemotron-h-56b": {
        "display_name": "Nemotron-H 56B",
        "family": "nemotron_h",
        "archetype": "causal_lm",
        "category": "hybrid_ssm",
        "description": "118-layer NVIDIA production hybrid interleaving Mamba-2 SSD blocks, ReLU² FFN blocks, and only 10 GQA Attention layers for minimal KV footprint.",
        "approx_params": "56B",
        "total_params_label": "56B",
        "precision": "BF16",
        "attention_kind": "Mamba-2 + 10× GQA",
        "routing_summary": "Dense ReLU²",
        "highlights": ["118 Layers", "Mamba-2 SSD", "Only 10 Attn Layers", "ReLU² FFN"],
        "tags": ["hybrid", "ssm", "dense", "gqa", "bf16"],
        "hub_repo": "nvidia/Nemotron-H-56B-Base-8K",
        "config_class": "NemotronHConfig",
        "model_class": "NemotronHForCausalLM",
        "config_kwargs": {
            "vocab_size": 131072,
            "hidden_size": 8192,
            "intermediate_size": 32768,
            "num_hidden_layers": 118,
            "hybrid_override_pattern": "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-",
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "mamba_num_heads": 256,
            "mamba_head_dim": 64,
            "ssm_state_size": 256,
            "n_groups": 8,
            "conv_kernel": 4,
            "chunk_size": 128,
            "mlp_hidden_act": "relu2",
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    },
    "mamba2-2.7b": {
        "display_name": "Mamba-2 2.7B",
        "family": "mamba2",
        "archetype": "causal_lm",
        "category": "hybrid_ssm",
        "description": "64-layer pure Structured State Space Duality (SSD) baseline with zero KV cache and O(1) fixed recurrent state per sequence.",
        "approx_params": "2.7B",
        "total_params_label": "2.7B",
        "precision": "BF16",
        "attention_kind": "Pure Mamba-2 SSD (0 KV)",
        "routing_summary": "Pure SSM",
        "highlights": ["Zero KV Cache", "Fixed SSM State", "64 Layers", "SSD Kernel"],
        "tags": ["ssm", "linear-attn", "dense", "bf16"],
        "hub_repo": "state-spaces/mamba2-2.7b",
        "config_class": "Mamba2Config",
        "model_class": "Mamba2ForCausalLM",
        "config_kwargs": {
            "vocab_size": 50288,
            "hidden_size": 2560,
            "num_hidden_layers": 64,
            "num_heads": 80,
            "head_dim": 64,
            "state_size": 128,
            "conv_kernel": 4,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
    },
    # ------------------------------------------------------------------
    # 4. Encoders, Seq2Seq & Vision
    # ------------------------------------------------------------------
    "modernbert-base": {
        "display_name": "ModernBERT Base",
        "family": "modernbert",
        "archetype": "encoder",
        "category": "encoder_vision",
        "description": "Modern bidirectional encoder for embedding & reranker serving with 3:1 alternating local/global RoPE attention and GeGLU FFN.",
        "approx_params": "149M",
        "total_params_label": "149M",
        "precision": "BF16",
        "attention_kind": "3:1 Bidir RoPE",
        "routing_summary": "Dense GeGLU",
        "highlights": ["Bidirectional RoPE", "Local/Global 3:1", "GeGLU", "Tied MLM Head"],
        "tags": ["encoder", "swa", "bf16", "tied-emb"],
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
    "siglip-so400m": {
        "display_name": "SigLIP SO400M",
        "family": "siglip",
        "archetype": "vision",
        "category": "encoder_vision",
        "description": "27-layer ViT vision encoder (384×384, patch 14 → 729 tokens, MHA 16H) representative of VLM multimodal prefill vision towers.",
        "approx_params": "428M",
        "total_params_label": "428M",
        "precision": "BF16",
        "attention_kind": "ViT MHA 16H · p14",
        "routing_summary": "Dense GELU",
        "highlights": ["Vision Tower", "384px / p14", "27 Layers", "Non-Causal MHA"],
        "tags": ["vision", "encoder", "bf16"],
        "hub_repo": "google/siglip-so400m-patch14-384",
        "config_class": "SiglipVisionConfig",
        "model_class": "SiglipVisionModel",
        "config_kwargs": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "image_size": 384,
            "patch_size": 14,
            "dtype": "bfloat16",
        },
    },
    "t5-base": {
        "display_name": "T5 Base",
        "family": "t5",
        "archetype": "encoder_decoder",
        "category": "encoder_vision",
        "description": "Classic sequence-to-sequence Transformer with separate Encoder/Decoder stacks, Cross-Attention, and relative position bias.",
        "approx_params": "220M",
        "total_params_label": "220M",
        "precision": "FP32",
        "attention_kind": "Enc-Dec + Cross-Attn",
        "routing_summary": "Dense ReLU",
        "highlights": ["Encoder-Decoder", "Cross-Attention", "Relative Bias", "Tied Emb"],
        "tags": ["seq2seq", "encoder", "tied-emb"],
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
}


def list_presets(cached_ids: set[str] | None = None) -> list[PresetSummary]:
    out: list[PresetSummary] = []
    cached = cached_ids or set()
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
                category=spec["category"],
                description=spec["description"],
                approx_params=spec["approx_params"],
                total_params_label=spec["total_params_label"],
                active_params_label=spec.get("active_params_label"),
                precision=spec["precision"],
                attention_kind=spec["attention_kind"],
                routing_summary=spec["routing_summary"],
                highlights=spec["highlights"],
                tags=spec["tags"],
                hub_repo=spec.get("hub_repo"),
                cached=pid in cached,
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
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ResolvedModel:
    """Resolve a preset id, local directory path, or Hugging Face Hub repo_id into a meta-device model."""
    check_cancelled(cancel_event)
    target, revision = normalize_model_target(target, revision)

    # 1. Built-in offline preset
    if target in PRESETS:
        spec = PRESETS[target]
        emit_progress(
            on_progress,
            "resolve",
            f"Building zero-memory skeleton for {spec['display_name']}",
            detail=f"{spec['config_class']} → {spec['model_class']}",
        )
        cfg_cls = getattr(transformers, spec["config_class"])
        model_cls = getattr(transformers, spec["model_class"])
        # Filter kwargs to keys accepted or settable by config_cls
        cfg = cfg_cls(**spec["config_kwargs"])
        try:
            cfg._attn_implementation = "eager"
        except Exception:
            pass
        check_cancelled(cancel_event)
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
        emit_progress(
            on_progress,
            "resolve",
            f"Reading local config.json from {local_dir.name}",
            detail=str(local_dir),
        )
        cfg = AutoConfig.from_pretrained(str(local_dir), trust_remote_code=True)
        check_cancelled(cancel_event)
        emit_progress(
            on_progress,
            "resolve",
            f"Building zero-memory skeleton for {local_dir.name}",
            detail=type(cfg).__name__,
        )
        model = _instantiate_meta_model_from_config(cfg)
        quant_cfg = _extract_quantization_config(cfg)
        ckpt_meta = (
            load_local_checkpoint_metadata(
                local_dir,
                quantization=quant_cfg,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            if fetch_safetensors_meta
            else CheckpointMetadata()
        )
        check_cancelled(cancel_event)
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
    emit_progress(
        on_progress,
        "resolve",
        "Downloading config.json from Hugging Face Hub",
        detail=f"rev: {revision}",
    )
    cfg = AutoConfig.from_pretrained(target, revision=revision, trust_remote_code=True)
    check_cancelled(cancel_event)
    archs = getattr(cfg, "architectures", None) or []
    arch_hint = f"{type(cfg).__name__} → {archs[0]}" if archs else type(cfg).__name__
    emit_progress(
        on_progress,
        "resolve",
        f"Building zero-memory skeleton for {target.split('/')[-1]}",
        detail=arch_hint,
    )
    model = _instantiate_meta_model_from_config(cfg)
    quant_cfg = _extract_quantization_config(cfg)
    ckpt_meta = (
        load_hub_checkpoint_metadata(
            target,
            revision=revision,
            quantization=quant_cfg,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        if fetch_safetensors_meta
        else CheckpointMetadata()
    )
    check_cancelled(cancel_event)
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
