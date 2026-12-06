"""Zero-download safetensors header & index metadata reader with HF quantization/packing support.

Reads ONLY the compact JSON header (bytes 0..8+header_len) from local or remote
Hugging Face Hub `.safetensors` files using HTTP Range requests, plus
`model.safetensors.index.json` when sharded. Never downloads tensor weight bytes.

Handles packed sub-byte HF checkpoint conventions:
- MXFP4 (`*_blocks` U8 2× packed + `*_scales` U8 E8M0 per 32)
- NVFP4 / FP4 (`weight_packed`/`weight` U8 2× packed + `weight_scale` F8_E4M3 per 16 + `weight_scale_2`)
- INT4/INT8 GPTQ / AWQ / compressed-tensors / Kimi (`qweight`/`weight_packed` I32 8× or U8 2× packed + `scales`/`weight_scale` + `qzeros`/`weight_zero_point` + `g_idx`)
- Fine-grained / blockwise FP8 (`F8_E4M3`/`F8_E5M2` + `weight_scale_inv` / `weight_scale`)
- BitsAndBytes NF4/FP4 (`U8` 2× packed + `weight.absmax` / `weight.quant_map`)
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

from .progress import (
    ProgressCallback,
    TraceCancelledError,
    check_cancelled,
    emit_progress,
)
from .schema import CheckpointSummary, DtypeSource, QuantAuxRole, QuantAuxTensor

CACHE_DIR = Path.home() / ".cache" / "hf-explorer" / "safetensors-meta"


def safetensors_cache_filename(repo_id: str, revision: str = "main") -> str:
    """Return the local cache filename for a HF Hub repo's safetensors header metadata."""
    safe_repo = repo_id.replace("/", "__")
    safe_rev = revision.replace("/", "__")
    return f"{safe_repo}__{safe_rev}.json"

DTYPE_BYTES: dict[str, float] = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
    "F4": 0.5,
    "FP4": 0.5,
    "MXFP4": 0.5,
    "NVFP4": 0.5,
    "NF4": 0.5,
    "INT4": 0.5,
    "I4": 0.5,
    "U4": 0.5,
}

TORCH_TO_STORAGE_DTYPE: dict[str, str] = {
    "float64": "F64",
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "BOOL",
}

STORAGE_TO_LOGICAL_DTYPE: dict[str, str] = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "F8_E4M3": "fp8_e4m3",
    "F8_E5M2": "fp8_e5m2",
    "I64": "int64",
    "I32": "int32",
    "U32": "uint32",
    "I16": "int16",
    "U16": "uint16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}


def storage_dtype_bytes(dtype_str: str) -> float:
    up = dtype_str.upper().replace("TORCH.", "")
    if up in DTYPE_BYTES:
        return DTYPE_BYTES[up]
    if "FLOAT64" in up or "INT64" in up:
        return 8.0
    if "FLOAT32" in up or "INT32" in up:
        return 4.0
    if "FLOAT16" in up or "BFLOAT16" in up or "INT16" in up:
        return 2.0
    if "E4M3" in up or "E5M2" in up or "FP8" in up or "INT8" in up or "UINT8" in up:
        return 1.0
    if "4" in up:
        return 0.5
    return 2.0


def normalize_torch_dtype_str(dt: Any) -> str:
    s = str(dt).replace("torch.", "").strip().lower()
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    if s in ("fp16", "float16", "half"):
        return "float16"
    if s in ("fp32", "float32", "float"):
        return "float32"
    if s in ("fp64", "float64", "double"):
        return "float64"
    if s in ("fp8", "fp8_e4m3", "f8_e4m3", "float8_e4m3fn"):
        return "fp8_e4m3"
    if s in ("fp8_e5m2", "f8_e5m2", "float8_e5m2"):
        return "fp8_e5m2"
    return s


@dataclass
class TensorMeta:
    name: str
    dtype: str
    shape: list[int]
    byte_size: int
    shard: str


@dataclass(frozen=True)
class QuantRule:
    quant_method: str
    logical_dtype: str
    storage_dtype: str
    bits: float
    pack_factor: int
    group_size: int | None
    scale_bits: float
    zero_bits: float
    group_name: str | None = None
    weight_block_size: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "quant_method": self.quant_method,
            "logical_dtype": self.logical_dtype,
            "storage_dtype": self.storage_dtype,
            "bits": self.bits,
            "pack_factor": self.pack_factor,
            "group_size": self.group_size,
            "scale_bits": self.scale_bits,
            "zero_bits": self.zero_bits,
        }
        if self.group_name is not None:
            out["group_name"] = self.group_name
        if self.weight_block_size is not None:
            out["weight_block_size"] = list(self.weight_block_size)
        return out


@dataclass
class ResolvedParamStorage:
    logical_dtype: str
    storage_dtype: str
    storage_shape: list[int]
    pack_factor: int
    bits_per_elem: float
    effective_bits_per_elem: float
    group_size: int | None
    quant_method: str | None
    dtype_source: DtypeSource
    checkpoint_dtype: str | None
    shard: str | None
    byte_size: int
    aux_bytes: int
    total_bytes: int
    aux_tensors: list[QuantAuxTensor] = field(default_factory=list)
    quant_meta: dict[str, Any] | None = None


def _candidate_prefixes(param_name: str) -> list[str]:
    cands = [param_name]
    for alt in (
        f"model.{param_name}",
        param_name.removeprefix("model."),
        f"language_model.{param_name}",
        param_name.removeprefix("language_model."),
        f"model.language_model.{param_name}",
    ):
        if alt and alt not in cands:
            cands.append(alt)
    return cands


@dataclass
class CheckpointMetadata:
    summary: CheckpointSummary = field(default_factory=CheckpointSummary)
    tensors: dict[str, TensorMeta] = field(default_factory=dict)
    weight_map: dict[str, str] = field(default_factory=dict)  # param_name -> shard
    probed_shards: set[str] = field(default_factory=set)
    converted_primaries: dict[str, list[tuple[TensorMeta, str]]] = field(default_factory=dict)
    converted_source_to_target: dict[str, str] = field(default_factory=dict)

    def bind_model_conversions(self, model: Any) -> None:
        """Map raw safetensors keys onto `model.state_dict()` keys via transformers' conversion mappings.

        Supports WeightRenaming (e.g. Ergo `tok_embeddings.weight` -> `model.embed_tokens.weight`),
        PrefixChange, and fused/stacked WeightConverters (e.g. unfused `mlp.experts.*.gate_proj.weight`
        + `up_proj.weight` -> `mlp.experts.gate_up_proj`).
        """
        if not self.tensors or model is None:
            return
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            from transformers.core_model_loading import (
                WeightConverter,
                WeightRenaming,
                rename_source_key,
            )
        except Exception:
            return

        try:
            mapping = get_model_conversion_mapping(model)
            renamings = [x for x in mapping if isinstance(x, WeightRenaming)]
            converters = [x for x in mapping if isinstance(x, WeightConverter)]
            meta_sd = model.state_dict()
            base_prefix = getattr(model, "base_model_prefix", None)
        except Exception:
            return

        self.converted_primaries.clear()
        self.converted_source_to_target.clear()

        def _unpack_name(raw_key: str) -> tuple[str, str]:
            for suffix, tag in (
                (".weight_packed", "weight_packed"),
                (".qweight", "qweight"),
                (".weight_blocks", "blocks"),
            ):
                if raw_key.endswith(suffix):
                    return raw_key[: -len(suffix)] + ".weight", tag
            for suffix, tag in (("_blocks", "blocks"), ("_packed", "packed")):
                if raw_key.endswith(suffix):
                    return raw_key[: -len(suffix)], tag
            return raw_key, "direct"

        for orig_key, tmeta in self.tensors.items():
            unpacked_key, tag = _unpack_name(orig_key)
            # First try direct match on orig_key (unpacked)
            renamed = ""
            try:
                renamed, _ = rename_source_key(unpacked_key, renamings, converters, base_prefix, meta_sd)
            except Exception:
                renamed = ""
            if renamed and renamed in meta_sd:
                # Skip if exact direct key already matches without conversion AND no other tensor merges into it
                self.converted_primaries.setdefault(renamed, []).append((tmeta, tag))
                self.converted_source_to_target[orig_key] = renamed

    def lookup(self, param_name: str) -> TensorMeta | None:
        for cand in _candidate_prefixes(param_name):
            if cand in self.tensors:
                return self.tensors[cand]
        return None

    def lookup_converted_primaries(self, param_name: str) -> list[tuple[TensorMeta, str]]:
        for cand in _candidate_prefixes(param_name):
            if cand in self.converted_primaries:
                return self.converted_primaries[cand]
        return []

    def is_shard_probed(self, param_name: str) -> bool:
        if not self.probed_shards:
            return bool(self.tensors)
        shard = self.lookup_shard(param_name)
        if shard is not None:
            return shard in self.probed_shards
        conv = self.lookup_converted_primaries(param_name)
        if conv:
            return all(t.shard in self.probed_shards for t, _ in conv)
        return False

    def lookup_packed_primary(self, param_name: str) -> tuple[TensorMeta | None, str]:
        """Look up a parameter's primary storage tensor, handling HF packed names."""
        direct = self.lookup(param_name)
        if direct is not None:
            return direct, "direct"

        # Try packed suffixes:
        #   *.weight -> *.weight_packed, *.qweight, *.weight_blocks
        #   *.gate_up_proj -> *.gate_up_proj_blocks, *.gate_up_proj_packed
        for cand in _candidate_prefixes(param_name):
            packed_variants: list[tuple[str, str]] = []
            if cand.endswith(".weight"):
                stem = cand[: -len(".weight")]
                packed_variants.extend([
                    (f"{stem}.weight_packed", "weight_packed"),
                    (f"{stem}.qweight", "qweight"),
                    (f"{stem}.weight_blocks", "blocks"),
                ])
            else:
                packed_variants.extend([
                    (f"{cand}_blocks", "blocks"),
                    (f"{cand}_packed", "packed"),
                    (f"{cand}.qweight", "qweight"),
                ])
            for vname, tag in packed_variants:
                if vname in self.tensors:
                    return self.tensors[vname], tag
        return None, "none"

    def lookup_aux_tensors(self, param_name: str, primary_name: str | None = None) -> list[QuantAuxTensor]:
        """Collect scale, scale_inv, zero_point, g_idx, and absmax tensors belonging to `param_name`."""
        found: list[QuantAuxTensor] = []
        seen: set[str] = set()
        bases: list[str] = []
        if primary_name:
            bases.append(primary_name)
        bases.extend(_candidate_prefixes(param_name))

        for base in bases:
            stem = base.removesuffix(".weight")
            if stem.endswith("_blocks"):
                stem = stem.removesuffix("_blocks")
            elif stem.endswith("_packed"):
                stem = stem.removesuffix("_packed")
            elif stem.endswith(".weight_packed"):
                stem = stem.removesuffix(".weight_packed")
            elif stem.endswith(".qweight"):
                stem = stem.removesuffix(".qweight")

            aux_candidates: list[tuple[str, QuantAuxRole]] = [
                (f"{stem}_scales", "scale"),
                (f"{stem}.scales", "scale"),
                (f"{stem}.weight_scale", "scale"),
                (f"{stem}_scale", "scale"),
                (f"{stem}.weight_scale_inv", "scale_inv"),
                (f"{stem}_scale_inv", "scale_inv"),
                (f"{stem}.weight_scale_2", "global_scale"),
                (f"{stem}.input_scale", "global_scale"),
                (f"{stem}.qzeros", "zero_point"),
                (f"{stem}.weight_zero_point", "zero_point"),
                (f"{stem}_zero_point", "zero_point"),
                (f"{stem}.g_idx", "g_idx"),
                (f"{stem}.weight.absmax", "scale"),
                (f"{stem}.weight.quant_map", "other"),
                (f"{stem}.weight.nested_absmax", "scale"),
                (f"{stem}.weight.nested_quant_map", "other"),
            ]
            for aname, role in aux_candidates:
                if aname in seen:
                    continue
                tmeta = self.tensors.get(aname)
                if tmeta is not None:
                    seen.add(aname)
                    found.append(
                        QuantAuxTensor(
                            name=tmeta.name,
                            role=role,
                            shape=list(tmeta.shape),
                            dtype=tmeta.dtype,
                            byte_size=tmeta.byte_size,
                            shard=tmeta.shard,
                        )
                    )
        return found

    def lookup_shard(self, param_name: str) -> str | None:
        for cand in _candidate_prefixes(param_name):
            if cand in self.weight_map:
                return self.weight_map[cand]
            if cand.endswith(".weight"):
                stem = cand[: -len(".weight")]
                for suffix in (".weight_packed", ".qweight", ".weight_blocks"):
                    if f"{stem}{suffix}" in self.weight_map:
                        return self.weight_map[f"{stem}{suffix}"]
            else:
                for suffix in ("_blocks", "_packed"):
                    if f"{cand}{suffix}" in self.weight_map:
                        return self.weight_map[f"{cand}{suffix}"]
        return None


def _matches_module_pattern(param_name: str, pattern: str) -> bool:
    """Match a parameter or module path against HF ignore / target patterns (glob, regex, substring)."""
    mod_path = param_name.rsplit(".", 1)[0] if "." in param_name else param_name
    if pattern.startswith("re:"):
        try:
            rx = re.compile(pattern[3:])
            return bool(rx.search(mod_path) or rx.search(param_name))
        except re.error:
            return False
    if "*" in pattern or "?" in pattern:
        return (
            fnmatch.fnmatch(mod_path, pattern)
            or fnmatch.fnmatch(param_name, pattern)
            or fnmatch.fnmatch(mod_path.removeprefix("model."), pattern)
        )
    # Plain module name / leaf / prefix match
    parts = mod_path.split(".")
    return (
        mod_path == pattern
        or param_name == pattern
        or pattern in parts
        or mod_path.endswith(f".{pattern}")
        or mod_path.startswith(f"{pattern}.")
    )


def _extract_quant_rule_for_param(
    param_name: str,
    logical_shape: list[int],
    quant_cfg: dict[str, Any] | None,
) -> QuantRule | None:
    """Determine if `quant_cfg` quantizes this specific parameter, and return its rule."""
    if not quant_cfg or not isinstance(quant_cfg, dict):
        return None

    # 1D tensors (biases, LayerNorm/RMSNorm weights, router scales) are never quantized in HF schemes
    if len(logical_shape) < 2:
        return None
    if param_name.endswith(".bias"):
        return None
    leaf = param_name.rsplit(".", 1)[-1]
    if any(tok in param_name.lower() for tok in ("layernorm", "rmsnorm", "q_norm", "k_norm", ".norm.")):
        return None

    # Check ignore / modules_to_not_convert lists
    ignore_list = (
        quant_cfg.get("modules_to_not_convert")
        or quant_cfg.get("ignored_layers")
        or quant_cfg.get("ignore")
        or quant_cfg.get("llm_int8_skip_modules")
        or []
    )
    if isinstance(ignore_list, list):
        for pat in ignore_list:
            if isinstance(pat, str) and _matches_module_pattern(param_name, pat):
                return None

    method = str(quant_cfg.get("quant_method") or "").lower().strip()

    # compressed-tensors (Kimi-K2.5/K3 INT4, NVFP4, FP8, W4A16, etc.)
    if method == "compressed-tensors" or "config_groups" in quant_cfg:
        groups = quant_cfg.get("config_groups") or {}
        if isinstance(groups, dict):
            for gname, gcfg in groups.items():
                if not isinstance(gcfg, dict):
                    continue
                targets = gcfg.get("targets") or []
                weights = gcfg.get("weights") or {}
                if not isinstance(weights, dict) or not weights.get("num_bits"):
                    continue
                # If targets is ["Linear"] or matches this parameter, apply unless excluded
                matched = not targets or any(
                    t in ("Linear", "nn.Linear") or _matches_module_pattern(param_name, str(t))
                    for t in targets
                )
                if not matched:
                    continue
                bits = int(weights.get("num_bits", 4))
                wtype = str(weights.get("type", "int")).lower()
                group_size = weights.get("group_size")
                symmetric = bool(weights.get("symmetric", True))
                fmt = str(quant_cfg.get("format") or gcfg.get("format") or "").lower()
                if wtype == "float" and bits == 4:
                    ldtype = "nvfp4" if ("nvfp4" in fmt or group_size == 16) else "mxfp4" if group_size == 32 else "fp4"
                    storage_dt = "U8"
                    pack = 2
                    scale_bits = 8.0  # FP8 or E8M0
                elif wtype == "float" and bits == 8:
                    ldtype = "fp8_e4m3"
                    storage_dt = "F8_E4M3"
                    pack = 1
                    scale_bits = 32.0
                elif wtype == "int" and bits == 4:
                    ldtype = "int4"
                    storage_dt = "I32"
                    pack = 8
                    scale_bits = 16.0
                elif wtype == "int" and bits == 8:
                    ldtype = "int8"
                    storage_dt = "I8"
                    pack = 1
                    scale_bits = 16.0
                else:
                    ldtype = f"{wtype}{bits}"
                    storage_dt = "U8" if bits <= 8 else "I32"
                    pack = max(1, int((storage_dtype_bytes(storage_dt) * 8) // bits))
                    scale_bits = 16.0
                return QuantRule(
                    quant_method=f"compressed-tensors:{ldtype}",
                    logical_dtype=ldtype,
                    storage_dtype=storage_dt,
                    bits=float(bits),
                    pack_factor=pack,
                    group_size=int(group_size) if isinstance(group_size, int) and group_size > 0 else None,
                    scale_bits=scale_bits,
                    zero_bits=0.0 if symmetric else float(bits),
                    group_name=gname,
                )
        return None

    # MXFP4 (e.g. OpenAI gpt-oss / HF Mxfp4Config)
    if method == "mxfp4":
        return QuantRule(
            quant_method="mxfp4",
            logical_dtype="mxfp4",
            storage_dtype="U8",
            bits=4.0,
            pack_factor=2,
            group_size=int(quant_cfg.get("group_size") or 32),
            scale_bits=8.0,  # E8M0 U8 scale per 32 elements
            zero_bits=0.0,
        )

    # NVFP4 / FP4 / ModelOpt FP4
    if method in ("fp4", "nvfp4", "modelopt") and ("fp4" in str(quant_cfg).lower() or method in ("fp4", "nvfp4")):
        return QuantRule(
            quant_method=method,
            logical_dtype="nvfp4" if "nvfp4" in str(quant_cfg).lower() or method == "nvfp4" else "fp4",
            storage_dtype="U8",
            bits=4.0,
            pack_factor=2,
            group_size=int(quant_cfg.get("group_size") or 16),
            scale_bits=8.0,  # FP8_E4M3 per 16 elements
            zero_bits=0.0,
        )

    # Mixed FP8/MXFP8 + FP4 experts (e.g. MiniMax-M3.1-Flash MXFP8+NVFP4 MoE, DeepSeek-V4 FP8+FP4 experts)
    is_expert_param = ".experts." in param_name or "block_sparse_moe.experts" in param_name
    if is_expert_param and (
        str(quant_cfg.get("moe_quant_algo") or "").lower() in ("nvfp4", "fp4")
        or str(quant_cfg.get("expert_dtype") or "").lower() in ("fp4", "nvfp4", "mxfp4")
    ):
        exp_fmt = str(quant_cfg.get("moe_quant_algo") or quant_cfg.get("expert_dtype") or "fp4").lower()
        ldtype = "nvfp4" if "nvfp4" in exp_fmt else "mxfp4" if "mxfp4" in exp_fmt else "fp4"
        gsize = int(quant_cfg.get("group_size") or (16 if ldtype == "nvfp4" else 32))
        return QuantRule(
            quant_method=ldtype,
            logical_dtype=ldtype,
            storage_dtype="U8",
            bits=4.0,
            pack_factor=2,
            group_size=gsize,
            scale_bits=8.0,
            zero_bits=0.0,
        )

    # Fine-grained / FBGEMM / MXFP8 / generic FP8 (DeepSeek-V3/V4, GLM-5.3, MiniMax-M3.1, Qwen3-FP8)
    if method in ("fp8", "mxfp8", "finegrained_fp8", "fbgemm_fp8", "fp_quant"):
        block_size = quant_cfg.get("weight_block_size")
        block_elems = None
        if isinstance(block_size, (list, tuple)) and len(block_size) == 2:
            block_elems = int(block_size[0]) * int(block_size[1])
        scale_bits = 8.0 if (method == "mxfp8" or str(quant_cfg.get("scale_fmt") or "").lower() == "ue8m0") else (32.0 if block_elems else 0.0)
        return QuantRule(
            quant_method=method,
            logical_dtype="fp8_e4m3",
            storage_dtype="F8_E4M3",
            bits=8.0,
            pack_factor=1,
            group_size=block_elems,
            scale_bits=scale_bits if block_elems else 0.0,
            zero_bits=0.0,
            weight_block_size=[int(x) for x in block_size] if isinstance(block_size, (list, tuple)) else None,
        )

    # GPTQ / AWQ / Marlin (packed INT4/INT8 in I32)
    if method in ("gptq", "awq", "gptq_marlin", "awq_marlin"):
        bits = int(quant_cfg.get("bits") or 4)
        group_size = int(quant_cfg.get("group_size") or 128)
        sym = bool(quant_cfg.get("sym", method == "gptq"))
        pack = max(1, 32 // bits)
        return QuantRule(
            quant_method=method,
            logical_dtype=f"int{bits}",
            storage_dtype="I32",
            bits=float(bits),
            pack_factor=pack,
            group_size=group_size if group_size > 0 else None,
            scale_bits=16.0,
            zero_bits=0.0 if sym else float(bits),
        )

    # BitsAndBytes 4-bit / 8-bit
    if method == "bitsandbytes":
        if quant_cfg.get("load_in_4bit"):
            qtype = str(quant_cfg.get("bnb_4bit_quant_type") or "nf4").lower()
            return QuantRule(
                quant_method="bitsandbytes",
                logical_dtype=qtype,
                storage_dtype="U8",
                bits=4.0,
                pack_factor=2,
                group_size=64,
                scale_bits=8.0 if quant_cfg.get("bnb_4bit_use_double_quant") else 32.0,
                zero_bits=0.0,
            )
        if quant_cfg.get("load_in_8bit"):
            return QuantRule(
                quant_method="bitsandbytes",
                logical_dtype="int8",
                storage_dtype="I8",
                bits=8.0,
                pack_factor=1,
                group_size=None,
                scale_bits=0.0,
                zero_bits=0.0,
            )

    # Skip embeddings/lm_head by default if not explicitly matched above
    if leaf in ("embed_tokens", "lm_head"):
        return None
    return None


def resolve_param_storage(
    param_name: str,
    logical_shape: list[int],
    meta_dtype: str,
    ckpt_meta: CheckpointMetadata,
    config_dtype: str | None = None,
    quant_cfg: dict[str, Any] | None = None,
) -> ResolvedParamStorage:
    """Resolve authentic logical & packed storage dtype, shape, and exact bytes for one parameter."""
    num_params = int(math.prod(logical_shape)) if logical_shape else 0
    q_cfg = quant_cfg or ckpt_meta.summary.quantization
    q_rule = _extract_quant_rule_for_param(param_name, logical_shape, q_cfg)

    tmeta, match_tag = ckpt_meta.lookup_packed_primary(param_name)
    converted_list: list[tuple[TensorMeta, str]] = []
    if tmeta is None:
        converted_list = ckpt_meta.lookup_converted_primaries(param_name)
        if len(converted_list) == 1:
            tmeta, match_tag = converted_list[0]
            converted_list = []

    # Case 1b: Fused/stacked multi-tensor checkpoint conversion (e.g. unfused HF MoE experts -> 3D gate_up_proj)
    if tmeta is None and len(converted_list) > 1:
        sources = [t for t, _ in converted_list]
        tags = {tag for _, tag in converted_list}
        match_tag = "converted_fused" if len(tags) > 1 else f"converted_{next(iter(tags))}"
        storage_dtypes = sorted({s.dtype for s in sources})
        storage_dtype = storage_dtypes[0]
        storage_numel = sum(int(math.prod(s.shape)) if s.shape else 0 for s in sources)
        s_elem_bytes = storage_dtype_bytes(storage_dtype)
        primary_bytes = sum(
            s.byte_size if s.byte_size > 0 else int((math.prod(s.shape) if s.shape else 0) * storage_dtype_bytes(s.dtype))
            for s in sources
        )
        aux_tensors_fused: list[QuantAuxTensor] = []
        seen_aux: set[str] = set()
        for s in sources:
            for a in ckpt_meta.lookup_aux_tensors(s.name, primary_name=s.name):
                if a.name not in seen_aux:
                    seen_aux.add(a.name)
                    aux_tensors_fused.append(a)
        aux_bytes = sum(a.byte_size for a in aux_tensors_fused)
        total_bytes = primary_bytes + aux_bytes

        pack_factor = 1
        if storage_numel > 0 and num_params > storage_numel and num_params % storage_numel == 0:
            pack_factor = num_params // storage_numel
        elif q_rule is not None and any(tag != "direct" for tag in tags) and q_rule.pack_factor > 1:
            pack_factor = q_rule.pack_factor

        bits_per_elem = (s_elem_bytes * 8.0) / float(pack_factor)
        if q_rule is not None and (pack_factor > 1 or storage_dtype in ("U8", "I32", "U32", "F8_E4M3", "F8_E5M2", "I8")):
            logical_dtype = q_rule.logical_dtype
            quant_method = q_rule.quant_method
            group_size = q_rule.group_size
        elif pack_factor == 2 and storage_dtype == "U8":
            has_e8m0_scales = any(a.dtype == "U8" and a.role == "scale" for a in aux_tensors_fused)
            has_fp8_scales = any(a.dtype in ("F8_E4M3", "F8_E5M2") and a.role == "scale" for a in aux_tensors_fused)
            logical_dtype = "mxfp4" if has_e8m0_scales else "nvfp4" if has_fp8_scales else "fp4"
            quant_method = logical_dtype
            group_size = 32 if has_e8m0_scales else 16 if has_fp8_scales else None
        elif pack_factor == 8 and storage_dtype in ("I32", "U32"):
            logical_dtype = "int4"
            quant_method = "packed_i32_int4"
            group_size = None
        else:
            logical_dtype = STORAGE_TO_LOGICAL_DTYPE.get(storage_dtype, storage_dtype.lower())
            quant_method = None
            group_size = None

        storage_shape = list(logical_shape)
        if pack_factor > 1 and storage_shape and storage_shape[-1] % pack_factor == 0:
            storage_shape[-1] = storage_shape[-1] // pack_factor

        eff_bits = (total_bytes * 8.0 / num_params) if num_params > 0 else bits_per_elem
        shards_used = sorted({s.shard for s in sources if s.shard})
        shard_label = shards_used[0] if len(shards_used) == 1 else (f"{len(shards_used)} shards" if shards_used else None)
        return ResolvedParamStorage(
            logical_dtype=logical_dtype,
            storage_dtype=storage_dtype,
            storage_shape=storage_shape,
            pack_factor=pack_factor,
            bits_per_elem=bits_per_elem,
            effective_bits_per_elem=round(eff_bits, 4),
            group_size=group_size,
            quant_method=quant_method,
            dtype_source="checkpoint",
            checkpoint_dtype=storage_dtype,
            shard=shard_label,
            byte_size=primary_bytes,
            aux_bytes=aux_bytes,
            total_bytes=total_bytes,
            aux_tensors=aux_tensors_fused,
            quant_meta={
                "match_tag": match_tag,
                "source_tensors": [s.name for s in sources],
                "source_numel": storage_numel,
                "source_dtypes": storage_dtypes,
                **({} if q_rule is None else {"rule": q_rule.to_dict()}),
            },
        )

    aux_tensors = ckpt_meta.lookup_aux_tensors(param_name, primary_name=tmeta.name if tmeta else None)
    shard = tmeta.shard if tmeta else ckpt_meta.lookup_shard(param_name)

    # Case 1: Ground-truth safetensors header exists for this parameter!
    if tmeta is not None:
        storage_dtype = tmeta.dtype
        storage_shape = list(tmeta.shape)
        storage_numel = int(math.prod(storage_shape)) if storage_shape else 0
        s_elem_bytes = storage_dtype_bytes(storage_dtype)
        primary_bytes = tmeta.byte_size if tmeta.byte_size > 0 else int(storage_numel * s_elem_bytes)
        aux_bytes = sum(a.byte_size for a in aux_tensors)
        total_bytes = primary_bytes + aux_bytes

        # Infer exact pack_factor directly from logical_numel / storage_numel when packed
        pack_factor = 1
        if storage_numel > 0 and num_params > storage_numel and num_params % storage_numel == 0:
            pack_factor = num_params // storage_numel
        elif q_rule is not None and match_tag != "direct" and q_rule.pack_factor > 1:
            pack_factor = q_rule.pack_factor

        bits_per_elem = (s_elem_bytes * 8.0) / float(pack_factor)

        # Determine logical dtype from quant_rule + header clues
        if q_rule is not None and (pack_factor > 1 or storage_dtype in ("U8", "I32", "U32", "F8_E4M3", "F8_E5M2", "I8")):
            logical_dtype = q_rule.logical_dtype
            quant_method = q_rule.quant_method
            group_size = q_rule.group_size
        elif pack_factor == 2 and storage_dtype == "U8":
            # Sub-byte 4-bit packed in U8 even without quant_config
            has_e8m0_scales = any(a.dtype == "U8" and a.role == "scale" for a in aux_tensors)
            has_fp8_scales = any(a.dtype in ("F8_E4M3", "F8_E5M2") and a.role == "scale" for a in aux_tensors)
            if has_e8m0_scales or match_tag == "blocks":
                logical_dtype = "mxfp4"
                quant_method = "mxfp4"
                group_size = 32
            elif has_fp8_scales:
                logical_dtype = "nvfp4"
                quant_method = "nvfp4"
                group_size = 16
            else:
                logical_dtype = "int4" if any(a.role == "zero_point" for a in aux_tensors) else "fp4"
                quant_method = "packed_u8_4bit"
                group_size = None
        elif pack_factor == 8 and storage_dtype in ("I32", "U32"):
            logical_dtype = "int4"
            quant_method = "packed_i32_int4"
            group_size = None
        elif pack_factor == 4 and storage_dtype in ("I32", "U32"):
            logical_dtype = "int8"
            quant_method = "packed_i32_int8"
            group_size = None
        else:
            logical_dtype = STORAGE_TO_LOGICAL_DTYPE.get(storage_dtype, storage_dtype.lower())
            quant_method = None
            group_size = None

        # Infer group_size from scale tensor if not known yet
        if group_size is None and num_params > 0:
            for a in aux_tensors:
                if a.role in ("scale", "scale_inv") and a.shape:
                    a_numel = int(math.prod(a.shape))
                    if a_numel > 0 and num_params % a_numel == 0:
                        g = num_params // a_numel
                        if 8 <= g <= 65536:
                            group_size = g
                            break

        eff_bits = (total_bytes * 8.0 / num_params) if num_params > 0 else bits_per_elem
        return ResolvedParamStorage(
            logical_dtype=logical_dtype,
            storage_dtype=storage_dtype,
            storage_shape=storage_shape,
            pack_factor=pack_factor,
            bits_per_elem=bits_per_elem,
            effective_bits_per_elem=round(eff_bits, 4),
            group_size=group_size,
            quant_method=quant_method,
            dtype_source="checkpoint",
            checkpoint_dtype=storage_dtype,
            shard=shard,
            byte_size=primary_bytes,
            aux_bytes=aux_bytes,
            total_bytes=total_bytes,
            aux_tensors=aux_tensors,
            quant_meta={
                "match_tag": match_tag,
                "primary_tensor": tmeta.name,
                **({} if q_rule is None else {"rule": q_rule.to_dict()}),
            },
        )

    # Case 2: No safetensors header for this param, but quantization_config specifies packing/dtype!
    if q_rule is not None:
        pack = q_rule.pack_factor
        bits = q_rule.bits
        storage_dtype = q_rule.storage_dtype
        storage_shape = list(logical_shape)
        if pack > 1 and storage_shape and storage_shape[-1] % pack == 0:
            storage_shape[-1] = storage_shape[-1] // pack
        primary_bytes = math.ceil(num_params * bits / 8.0)
        group_size = q_rule.group_size
        scale_bits = q_rule.scale_bits
        zero_bits = q_rule.zero_bits
        aux_bytes = 0
        if group_size and group_size > 0 and (scale_bits > 0 or zero_bits > 0):
            num_groups = math.ceil(num_params / float(group_size))
            aux_bytes = math.ceil(num_groups * (scale_bits + zero_bits) / 8.0)
        total_bytes = primary_bytes + aux_bytes
        eff_bits = (total_bytes * 8.0 / num_params) if num_params > 0 else bits
        return ResolvedParamStorage(
            logical_dtype=q_rule.logical_dtype,
            storage_dtype=storage_dtype,
            storage_shape=storage_shape,
            pack_factor=pack,
            bits_per_elem=bits,
            effective_bits_per_elem=round(eff_bits, 4),
            group_size=group_size,
            quant_method=q_rule.quant_method,
            dtype_source="quant_config",
            checkpoint_dtype=None,
            shard=shard,
            byte_size=primary_bytes,
            aux_bytes=aux_bytes,
            total_bytes=total_bytes,
            aux_tensors=[],
            quant_meta={"rule": q_rule.to_dict()},
        )

    # Case 3: Unquantized parameter -> preserve authentic meta_dtype (e.g. _keep_in_fp32_modules_strict),
    # falling back to config_dtype only when meta_dtype wasn't set or matches config_dtype.
    norm_meta = normalize_torch_dtype_str(meta_dtype) if meta_dtype else ""
    norm_cfg = normalize_torch_dtype_str(config_dtype) if config_dtype else ""
    if norm_meta and norm_meta in TORCH_TO_STORAGE_DTYPE:
        dtype_src: DtypeSource = "config_dtype" if (norm_cfg and norm_meta == norm_cfg) else "meta_default"
        storage_dtype = TORCH_TO_STORAGE_DTYPE[norm_meta]
        elem_bytes = storage_dtype_bytes(storage_dtype)
        total_bytes = int(num_params * elem_bytes)
        return ResolvedParamStorage(
            logical_dtype=norm_meta,
            storage_dtype=storage_dtype,
            storage_shape=list(logical_shape),
            pack_factor=1,
            bits_per_elem=elem_bytes * 8.0,
            effective_bits_per_elem=elem_bytes * 8.0,
            group_size=None,
            quant_method=None,
            dtype_source=dtype_src,
            checkpoint_dtype=None,
            shard=shard,
            byte_size=total_bytes,
            aux_bytes=0,
            total_bytes=total_bytes,
        )

    if norm_cfg:
        storage_dtype = TORCH_TO_STORAGE_DTYPE.get(norm_cfg, "BF16")
        elem_bytes = storage_dtype_bytes(storage_dtype)
        total_bytes = int(num_params * elem_bytes)
        return ResolvedParamStorage(
            logical_dtype=norm_cfg,
            storage_dtype=storage_dtype,
            storage_shape=list(logical_shape),
            pack_factor=1,
            bits_per_elem=elem_bytes * 8.0,
            effective_bits_per_elem=elem_bytes * 8.0,
            group_size=None,
            quant_method=None,
            dtype_source="config_dtype",
            checkpoint_dtype=None,
            shard=shard,
            byte_size=total_bytes,
            aux_bytes=0,
            total_bytes=total_bytes,
        )

    storage_dtype = TORCH_TO_STORAGE_DTYPE.get(norm_meta, "F32")
    elem_bytes = storage_dtype_bytes(storage_dtype)
    total_bytes = int(num_params * elem_bytes)
    return ResolvedParamStorage(
        logical_dtype=norm_meta or "float32",
        storage_dtype=storage_dtype,
        storage_shape=list(logical_shape),
        pack_factor=1,
        bits_per_elem=elem_bytes * 8.0,
        effective_bits_per_elem=elem_bytes * 8.0,
        group_size=None,
        quant_method=None,
        dtype_source="meta_default",
        checkpoint_dtype=None,
        shard=shard,
        byte_size=total_bytes,
        aux_bytes=0,
        total_bytes=total_bytes,
    )


def _parse_safetensors_header_bytes(header_bytes: bytes, shard: str) -> dict[str, TensorMeta]:
    raw = json.loads(header_bytes.decode("utf-8"))
    out: dict[str, TensorMeta] = {}
    for name, info in raw.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            continue
        dtype = str(info.get("dtype", "UNKNOWN"))
        shape = [int(x) for x in info.get("shape", [])]
        offsets = info.get("data_offsets", [0, 0])
        byte_size = int(offsets[1] - offsets[0]) if len(offsets) == 2 else 0
        out[name] = TensorMeta(
            name=name,
            dtype=dtype,
            shape=shape,
            byte_size=byte_size,
            shard=shard,
        )
    return out


def read_local_safetensors_header(file_path: Path) -> dict[str, TensorMeta]:
    with file_path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            return {}
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > 64 * 1024 * 1024:
            return {}
        header_bytes = f.read(header_len)
    return _parse_safetensors_header_bytes(header_bytes, file_path.name)


def read_remote_safetensors_header(
    repo_id: str,
    filename: str,
    revision: str = "main",
    client: httpx.Client | None = None,
    timeout: float = 12.0,
) -> dict[str, TensorMeta]:
    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)
    headers = build_hf_headers()
    own_client = client is None
    c = client or httpx.Client(follow_redirects=True, timeout=timeout)
    try:
        r0 = c.get(url, headers={**headers, "Range": "bytes=0-7"})
        if r0.status_code not in (200, 206) or len(r0.content) < 8:
            return {}
        header_len = struct.unpack("<Q", r0.content[:8])[0]
        if header_len <= 0 or header_len > 32 * 1024 * 1024:
            return {}
        r1 = c.get(url, headers={**headers, "Range": f"bytes=8-{8 + header_len - 1}"})
        if r1.status_code not in (200, 206) or len(r1.content) < header_len:
            return {}
        return _parse_safetensors_header_bytes(r1.content[:header_len], filename)
    except Exception:
        return {}
    finally:
        if own_client:
            c.close()


def _build_summary(
    tensors: dict[str, TensorMeta],
    weight_map: dict[str, str],
    total_size_hint: int,
    source: str,
    quantization: dict[str, Any] | None = None,
) -> CheckpointSummary:
    dtype_counts: dict[str, int] = {}
    counted_bytes = 0
    shards = set(weight_map.values())
    for t in tensors.values():
        dtype_counts[t.dtype] = dtype_counts.get(t.dtype, 0) + 1
        counted_bytes += t.byte_size
        shards.add(t.shard)
    return CheckpointSummary(
        available=bool(tensors or weight_map),
        source=source,
        total_bytes=total_size_hint or counted_bytes,
        num_shards=max(len(shards), 1 if tensors else 0),
        dtypes=dtype_counts,
        quantization=quantization,
        format="safetensors" if (tensors or weight_map) else None,
    )


def load_local_checkpoint_metadata(
    local_dir: Path,
    quantization: dict[str, Any] | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> CheckpointMetadata:
    meta = CheckpointMetadata()
    index_file = local_dir / "model.safetensors.index.json"
    single_file = local_dir / "model.safetensors"
    total_size_hint = 0

    check_cancelled(cancel_event)
    if index_file.exists():
        try:
            idx = json.loads(index_file.read_text(encoding="utf-8"))
            meta.weight_map = dict(idx.get("weight_map", {}))
            total_size_hint = int(idx.get("metadata", {}).get("total_size", 0) or 0)
            shards = sorted(set(meta.weight_map.values()))
            total_shards = len(shards)
            emit_progress(
                on_progress,
                "safetensors",
                "Reading local shard headers",
                current=0,
                total=total_shards,
                detail="model.safetensors.index.json",
            )
            last_emit = time.monotonic()
            for idx_i, shard in enumerate(shards, start=1):
                check_cancelled(cancel_event)
                sp = local_dir / shard
                if sp.exists():
                    meta.tensors.update(read_local_safetensors_header(sp))
                    meta.probed_shards.add(shard)
                now = time.monotonic()
                if idx_i == total_shards or now - last_emit >= 0.08:
                    emit_progress(
                        on_progress,
                        "safetensors",
                        "Reading local shard headers",
                        current=idx_i,
                        total=total_shards,
                        detail=f"{len(meta.tensors):,} tensors",
                    )
                    last_emit = now
        except TraceCancelledError:
            raise
        except Exception:
            pass
    elif single_file.exists():
        emit_progress(
            on_progress,
            "safetensors",
            "Reading local model.safetensors header",
            current=0,
            total=1,
        )
        try:
            meta.tensors = read_local_safetensors_header(single_file)
            meta.weight_map = {k: single_file.name for k in meta.tensors}
            if meta.tensors:
                meta.probed_shards.add(single_file.name)
            emit_progress(
                on_progress,
                "safetensors",
                "Read local model.safetensors header",
                current=1,
                total=1,
            )
        except Exception:
            pass
    else:
        st_files = sorted(local_dir.glob("*.safetensors"))
        total_shards = len(st_files)
        for idx_i, sp in enumerate(st_files, start=1):
            check_cancelled(cancel_event)
            try:
                parsed = read_local_safetensors_header(sp)
                meta.tensors.update(parsed)
                if parsed:
                    meta.probed_shards.add(sp.name)
                for k in parsed:
                    meta.weight_map[k] = sp.name
            except Exception:
                pass
            if idx_i == total_shards:
                emit_progress(
                    on_progress,
                    "safetensors",
                    f"Read {total_shards} local safetensors header(s)",
                    current=idx_i,
                    total=total_shards,
                )

    meta.summary = _build_summary(
        meta.tensors, meta.weight_map, total_size_hint, str(local_dir), quantization
    )
    return meta


def load_hub_checkpoint_metadata(
    repo_id: str,
    revision: str = "main",
    quantization: dict[str, Any] | None = None,
    max_shards_to_probe: int | None = None,
    use_cache: bool = True,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    cache_dir: Path | None = None,
) -> CheckpointMetadata:
    """Fetch safetensors index + JSON headers from HF Hub via HTTP Range requests."""
    check_cancelled(cancel_event)
    target_cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    cache_key = safetensors_cache_filename(repo_id, revision)
    cache_path = target_cache_dir / cache_key
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            meta = CheckpointMetadata()
            meta.weight_map = cached.get("weight_map", {})
            for name, d in cached.get("tensors", {}).items():
                meta.tensors[name] = TensorMeta(**d)
            meta.probed_shards = set(cached.get("probed_shards", [])) or {t.shard for t in meta.tensors.values() if t.shard}
            meta.summary = CheckpointSummary(**cached["summary"])
            # If caller wants full coverage and cache only had a partial subset, re-probe missing shards
            unique_shards = set(meta.weight_map.values())
            if meta.tensors and (max_shards_to_probe is not None or not unique_shards or unique_shards.issubset(meta.probed_shards)):
                n_shards = max(1, len(meta.probed_shards))
                emit_progress(
                    on_progress,
                    "safetensors",
                    "Loaded from local header cache",
                    current=n_shards,
                    total=n_shards,
                    detail=f"header cache hit · {len(meta.tensors):,} tensors",
                )
                return meta
        except Exception:
            try:
                cache_path.unlink(missing_ok=True)
            except Exception:
                pass

    meta = CheckpointMetadata()
    headers = build_hf_headers()
    total_size_hint = 0
    had_error = False
    expected_shards: set[str] = set()

    emit_progress(
        on_progress,
        "safetensors",
        "Reading checkpoint shard index",
        detail="model.safetensors.index.json",
    )

    try:
        with httpx.Client(follow_redirects=True, timeout=12.0) as client:
            check_cancelled(cancel_event)
            idx_url = hf_hub_url(repo_id=repo_id, filename="model.safetensors.index.json", revision=revision)
            r_idx = client.get(idx_url, headers=headers)
            if r_idx.status_code == 200:
                idx = r_idx.json()
                meta.weight_map = dict(idx.get("weight_map", {}))
                total_size_hint = int(idx.get("metadata", {}).get("total_size", 0) or 0)
                unique_shards = sorted(set(meta.weight_map.values()))
                if max_shards_to_probe is None or len(unique_shards) <= max_shards_to_probe:
                    shards_to_probe = unique_shards
                else:
                    shards_to_probe = list(unique_shards[:max_shards_to_probe])
                    mid = unique_shards[len(unique_shards) // 2]
                    if mid not in shards_to_probe:
                        shards_to_probe.append(mid)
                    if unique_shards and unique_shards[-1] not in shards_to_probe:
                        shards_to_probe.append(unique_shards[-1])

                expected_shards = set(shards_to_probe)
                total_shards = len(shards_to_probe)
                emit_progress(
                    on_progress,
                    "safetensors",
                    "Reading shard headers",
                    current=0,
                    total=total_shards,
                    detail="HTTP Range · 0 tensors",
                )

                if total_shards <= 2:
                    for done_i, shard in enumerate(shards_to_probe, start=1):
                        check_cancelled(cancel_event)
                        parsed = read_remote_safetensors_header(repo_id, shard, revision=revision, client=client)
                        if parsed:
                            meta.tensors.update(parsed)
                            meta.probed_shards.add(shard)
                        emit_progress(
                            on_progress,
                            "safetensors",
                            "Reading shard headers",
                            current=done_i,
                            total=total_shards,
                            detail=f"HTTP Range · {len(meta.tensors):,} tensors",
                        )
                else:
                    def _fetch_shard(sh: str) -> tuple[str, dict[str, TensorMeta]]:
                        if cancel_event is not None and cancel_event.is_set():
                            return sh, {}
                        return sh, read_remote_safetensors_header(repo_id, sh, revision=revision)

                    done_i = 0
                    last_emit = time.monotonic()
                    with ThreadPoolExecutor(max_workers=min(8, total_shards)) as pool:
                        futures = [pool.submit(_fetch_shard, sh) for sh in shards_to_probe]
                        try:
                            for fut in as_completed(futures):
                                check_cancelled(cancel_event)
                                sh, parsed = fut.result()
                                done_i += 1
                                if parsed:
                                    meta.tensors.update(parsed)
                                    meta.probed_shards.add(sh)
                                now = time.monotonic()
                                if done_i == total_shards or done_i == 1 or now - last_emit >= 0.1:
                                    emit_progress(
                                        on_progress,
                                        "safetensors",
                                        "Reading shard headers",
                                        current=done_i,
                                        total=total_shards,
                                        detail=f"HTTP Range · {len(meta.tensors):,} tensors",
                                    )
                                    last_emit = now
                        except TraceCancelledError:
                            for fut in futures:
                                fut.cancel()
                            raise
            else:
                check_cancelled(cancel_event)
                expected_shards = {"model.safetensors"}
                emit_progress(
                    on_progress,
                    "safetensors",
                    "Reading checkpoint weight header",
                    current=0,
                    total=1,
                    detail="HTTP Range · model.safetensors",
                )
                parsed = read_remote_safetensors_header(
                    repo_id, "model.safetensors", revision=revision, client=client
                )
                if parsed:
                    meta.tensors = parsed
                    meta.weight_map = {k: "model.safetensors" for k in parsed}
                    meta.probed_shards.add("model.safetensors")
                emit_progress(
                    on_progress,
                    "safetensors",
                    "Read checkpoint weight header",
                    current=1,
                    total=1,
                    detail=f"HTTP Range · {len(meta.tensors):,} tensors",
                )
    except TraceCancelledError:
        raise
    except Exception:
        had_error = True

    meta.summary = _build_summary(
        meta.tensors, meta.weight_map, total_size_hint, f"hf://{repo_id}", quantization
    )

    all_expected_probed = bool(expected_shards) and expected_shards.issubset(meta.probed_shards)
    if (
        use_cache
        and not had_error
        and all_expected_probed
        and bool(meta.tensors)
        and meta.summary.available
        and (cancel_event is None or not cancel_event.is_set())
    ):
        try:
            target_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(
                    {
                        "repo_id": repo_id,
                        "revision": revision,
                        "summary": meta.summary.model_dump(),
                        "weight_map": meta.weight_map,
                        "probed_shards": sorted(meta.probed_shards),
                        "tensors": {
                            k: {
                                "name": v.name,
                                "dtype": v.dtype,
                                "shape": v.shape,
                                "byte_size": v.byte_size,
                                "shard": v.shard,
                            }
                            for k, v in meta.tensors.items()
                        },
                    }
                ),
                encoding="utf-8",
            )
            tmp_path.replace(cache_path)
        except Exception:
            pass

    return meta
