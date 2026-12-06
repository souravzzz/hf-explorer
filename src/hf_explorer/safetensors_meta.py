"""Zero-download safetensors header & index metadata reader.

Reads ONLY the compact JSON header (bytes 0..8+header_len) from local or remote
Hugging Face Hub `.safetensors` files using HTTP Range requests, plus
`model.safetensors.index.json` when sharded. Never downloads tensor weight bytes.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

from .schema import CheckpointSummary

CACHE_DIR = Path.home() / ".cache" / "hf-explorer" / "safetensors-meta"

DTYPE_BYTES: dict[str, float] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


@dataclass
class TensorMeta:
    name: str
    dtype: str
    shape: list[int]
    byte_size: int
    shard: str


@dataclass
class CheckpointMetadata:
    summary: CheckpointSummary = field(default_factory=CheckpointSummary)
    tensors: dict[str, TensorMeta] = field(default_factory=dict)
    weight_map: dict[str, str] = field(default_factory=dict)  # param_name -> shard

    def lookup(self, param_name: str) -> TensorMeta | None:
        if param_name in self.tensors:
            return self.tensors[param_name]
        # Handle common prefix differences (e.g., model.embed_tokens vs embed_tokens)
        for candidate in (
            f"model.{param_name}",
            param_name.removeprefix("model."),
            f"language_model.{param_name}",
            param_name.removeprefix("language_model."),
            f"model.language_model.{param_name}",
        ):
            if candidate in self.tensors:
                return self.tensors[candidate]
        return None

    def lookup_shard(self, param_name: str) -> str | None:
        if param_name in self.weight_map:
            return self.weight_map[param_name]
        for candidate in (
            f"model.{param_name}",
            param_name.removeprefix("model."),
        ):
            if candidate in self.weight_map:
                return self.weight_map[candidate]
        return None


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
) -> CheckpointMetadata:
    meta = CheckpointMetadata()
    index_file = local_dir / "model.safetensors.index.json"
    single_file = local_dir / "model.safetensors"
    total_size_hint = 0

    if index_file.exists():
        try:
            idx = json.loads(index_file.read_text(encoding="utf-8"))
            meta.weight_map = dict(idx.get("weight_map", {}))
            total_size_hint = int(idx.get("metadata", {}).get("total_size", 0) or 0)
            for shard in sorted(set(meta.weight_map.values())):
                sp = local_dir / shard
                if sp.exists():
                    meta.tensors.update(read_local_safetensors_header(sp))
        except Exception:
            pass
    elif single_file.exists():
        try:
            meta.tensors = read_local_safetensors_header(single_file)
            meta.weight_map = {k: single_file.name for k in meta.tensors}
        except Exception:
            pass
    else:
        for sp in sorted(local_dir.glob("*.safetensors")):
            try:
                parsed = read_local_safetensors_header(sp)
                meta.tensors.update(parsed)
                for k in parsed:
                    meta.weight_map[k] = sp.name
            except Exception:
                pass

    meta.summary = _build_summary(
        meta.tensors, meta.weight_map, total_size_hint, str(local_dir), quantization
    )
    return meta


def load_hub_checkpoint_metadata(
    repo_id: str,
    revision: str = "main",
    quantization: dict[str, Any] | None = None,
    max_shards_to_probe: int = 8,
    use_cache: bool = True,
) -> CheckpointMetadata:
    """Fetch safetensors index + JSON headers from HF Hub via HTTP Range requests."""
    cache_key = f"{repo_id.replace('/', '__')}__{revision}.json"
    cache_path = CACHE_DIR / cache_key
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            meta = CheckpointMetadata()
            meta.weight_map = cached.get("weight_map", {})
            for name, d in cached.get("tensors", {}).items():
                meta.tensors[name] = TensorMeta(**d)
            meta.summary = CheckpointSummary(**cached["summary"])
            return meta
        except Exception:
            pass

    meta = CheckpointMetadata()
    headers = build_hf_headers()
    total_size_hint = 0

    try:
        with httpx.Client(follow_redirects=True, timeout=12.0) as client:
            # 1. Try sharded index first
            idx_url = hf_hub_url(repo_id=repo_id, filename="model.safetensors.index.json", revision=revision)
            r_idx = client.get(idx_url, headers=headers)
            if r_idx.status_code == 200:
                idx = r_idx.json()
                meta.weight_map = dict(idx.get("weight_map", {}))
                total_size_hint = int(idx.get("metadata", {}).get("total_size", 0) or 0)
                unique_shards = sorted(set(meta.weight_map.values()))
                # Probe representative shards (first N + last shard which often holds lm_head)
                shards_to_probe = unique_shards[:max_shards_to_probe]
                if unique_shards and unique_shards[-1] not in shards_to_probe:
                    shards_to_probe.append(unique_shards[-1])
                for shard in shards_to_probe:
                    meta.tensors.update(
                        read_remote_safetensors_header(repo_id, shard, revision=revision, client=client)
                    )
            else:
                # 2. Try single model.safetensors
                parsed = read_remote_safetensors_header(
                    repo_id, "model.safetensors", revision=revision, client=client
                )
                if parsed:
                    meta.tensors = parsed
                    meta.weight_map = {k: "model.safetensors" for k in parsed}
    except Exception:
        pass

    meta.summary = _build_summary(
        meta.tensors, meta.weight_map, total_size_hint, f"hf://{repo_id}", quantization
    )

    if use_cache and meta.summary.available:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "summary": meta.summary.model_dump(),
                        "weight_map": meta.weight_map,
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
        except Exception:
            pass

    return meta
