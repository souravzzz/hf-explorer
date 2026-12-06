"""Tests for zero-download safetensors JSON header parsing and HF quantization/packing resolution."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

import hf_explorer.safetensors_meta as st_meta_mod
from hf_explorer.safetensors_meta import (
    CheckpointMetadata,
    TensorMeta,
    load_hub_checkpoint_metadata,
    load_local_checkpoint_metadata,
    read_local_safetensors_header,
    resolve_param_storage,
    safetensors_cache_filename,
)


def _write_dummy_safetensors(path: Path, header: dict) -> None:
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * 16)


def test_read_local_safetensors_header_only(tmp_path: Path):
    st_file = tmp_path / "model.safetensors"
    _write_dummy_safetensors(
        st_file,
        {
            "__metadata__": {"format": "pt"},
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [128256, 4096], "data_offsets": [0, 1050673152]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "F8_E4M3", "shape": [4096, 4096], "data_offsets": [1050673152, 1067450368]},
        },
    )
    tensors = read_local_safetensors_header(st_file)
    assert len(tensors) == 2
    assert tensors["model.embed_tokens.weight"].dtype == "BF16"
    assert tensors["model.embed_tokens.weight"].shape == [128256, 4096]
    assert tensors["model.layers.0.self_attn.q_proj.weight"].dtype == "F8_E4M3"
    assert tensors["model.layers.0.self_attn.q_proj.weight"].byte_size == 16777216

    meta = load_local_checkpoint_metadata(tmp_path)
    assert meta.summary.available is True
    assert meta.summary.num_shards == 1
    assert meta.summary.dtypes == {"BF16": 1, "F8_E4M3": 1}
    assert meta.lookup("embed_tokens.weight") is not None


def test_mxfp4_u8_2x_packed_with_e8m0_scales(tmp_path: Path):
    """Verify MXFP4: 2x FP4 elements packed in 1 U8 byte + E8M0 U8 scale per 32 elements -> 4.25 eff bits/elem."""
    # Logical expert tensor: [32, 2880, 2880] -> 265,420,800 logical params
    # Packed blocks: [32, 2880, 90, 16] U8 -> 132,710,400 bytes (pack_factor = 2)
    # Scales: [32, 2880, 90] U8 -> 8,294,400 bytes (1 byte per 32 elements = 0.25 bits/elem)
    blocks_bytes = 32 * 2880 * 90 * 16
    scales_bytes = 32 * 2880 * 90
    st_file = tmp_path / "model.safetensors"
    _write_dummy_safetensors(
        st_file,
        {
            "model.layers.0.mlp.experts.gate_up_proj_blocks": {
                "dtype": "U8",
                "shape": [32, 2880, 90, 16],
                "data_offsets": [0, blocks_bytes],
            },
            "model.layers.0.mlp.experts.gate_up_proj_scales": {
                "dtype": "U8",
                "shape": [32, 2880, 90],
                "data_offsets": [blocks_bytes, blocks_bytes + scales_bytes],
            },
        },
    )
    meta = load_local_checkpoint_metadata(tmp_path, quantization={"quant_method": "mxfp4"})
    res = resolve_param_storage(
        param_name="model.layers.0.mlp.experts.gate_up_proj",
        logical_shape=[32, 2880, 2880],
        meta_dtype="bfloat16",
        ckpt_meta=meta,
        config_dtype="bfloat16",
    )
    assert res.dtype_source == "checkpoint"
    assert res.logical_dtype == "mxfp4"
    assert res.storage_dtype == "U8"
    assert res.storage_shape == [32, 2880, 90, 16]
    assert res.pack_factor == 2
    assert res.bits_per_elem == 4.0
    assert res.effective_bits_per_elem == 4.25
    assert res.group_size == 32
    assert res.byte_size == blocks_bytes
    assert res.aux_bytes == scales_bytes
    assert res.total_bytes == blocks_bytes + scales_bytes
    assert len(res.aux_tensors) == 1
    assert res.aux_tensors[0].role == "scale"


def test_nvfp4_u8_2x_packed_with_fp8_scales_and_global_scale(tmp_path: Path):
    """Verify NVFP4: 2x FP4 in U8 + F8_E4M3 per-16 scale + F32 weight_scale_2 -> ~4.5 bits/elem."""
    # Logical [4096, 4096] -> packed [4096, 2048] U8 (8,388,608 B) + scale [4096, 256] F8_E4M3 (1,048,576 B) + scale_2 [1] F32 (4 B)
    w_bytes = 4096 * 2048
    s_bytes = 4096 * 256
    st_file = tmp_path / "model.safetensors"
    _write_dummy_safetensors(
        st_file,
        {
            "model.layers.0.self_attn.q_proj.weight_packed": {
                "dtype": "U8",
                "shape": [4096, 2048],
                "data_offsets": [0, w_bytes],
            },
            "model.layers.0.self_attn.q_proj.weight_scale": {
                "dtype": "F8_E4M3",
                "shape": [4096, 256],
                "data_offsets": [w_bytes, w_bytes + s_bytes],
            },
            "model.layers.0.self_attn.q_proj.weight_scale_2": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [w_bytes + s_bytes, w_bytes + s_bytes + 4],
            },
        },
    )
    meta = load_local_checkpoint_metadata(tmp_path)
    res = resolve_param_storage(
        param_name="model.layers.0.self_attn.q_proj.weight",
        logical_shape=[4096, 4096],
        meta_dtype="bfloat16",
        ckpt_meta=meta,
        config_dtype="bfloat16",
    )
    assert res.logical_dtype == "nvfp4"
    assert res.storage_dtype == "U8"
    assert res.pack_factor == 2
    assert res.bits_per_elem == 4.0
    assert abs(res.effective_bits_per_elem - 4.5) < 0.01
    assert res.group_size == 16
    assert len(res.aux_tensors) == 2


def test_kimi_compressed_tensors_int4_i32_8x_packed_mixed_precision(tmp_path: Path):
    """Verify Kimi-style INT4 experts (8x packed in I32 + BF16 group-32 scales) with BF16 attention."""
    # Logical expert linear: [2048, 7168] -> packed [2048, 896] I32 (pack_factor=8)
    # Scales: [2048, 224] BF16 (group_size=32 -> 16/32 = 0.5 bits/elem -> 4.5 eff bits/elem)
    q_bytes = 2048 * 896 * 4
    s_bytes = 2048 * 224 * 2
    attn_bytes = 7168 * 7168 * 2
    st_file = tmp_path / "model.safetensors"
    _write_dummy_safetensors(
        st_file,
        {
            "model.layers.3.mlp.experts.0.gate_proj.weight_packed": {
                "dtype": "I32",
                "shape": [2048, 896],
                "data_offsets": [0, q_bytes],
            },
            "model.layers.3.mlp.experts.0.gate_proj.weight_scale": {
                "dtype": "BF16",
                "shape": [2048, 224],
                "data_offsets": [q_bytes, q_bytes + s_bytes],
            },
            "model.layers.3.self_attn.o_proj.weight": {
                "dtype": "BF16",
                "shape": [7168, 7168],
                "data_offsets": [q_bytes + s_bytes, q_bytes + s_bytes + attn_bytes],
            },
        },
    )
    qcfg = {
        "quant_method": "compressed-tensors",
        "ignore": ["lm_head", "embed_tokens", "*self_attn*", "*shared_experts*"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 4, "type": "int", "group_size": 32, "symmetric": True},
            }
        },
    }
    meta = load_local_checkpoint_metadata(tmp_path, quantization=qcfg)
    exp_res = resolve_param_storage(
        param_name="model.layers.3.mlp.experts.0.gate_proj.weight",
        logical_shape=[2048, 7168],
        meta_dtype="bfloat16",
        ckpt_meta=meta,
        config_dtype="bfloat16",
    )
    assert exp_res.logical_dtype == "int4"
    assert exp_res.storage_dtype == "I32"
    assert exp_res.pack_factor == 8
    assert exp_res.bits_per_elem == 4.0
    assert exp_res.effective_bits_per_elem == 4.5
    assert exp_res.group_size == 32
    assert exp_res.total_bytes == q_bytes + s_bytes

    attn_res = resolve_param_storage(
        param_name="model.layers.3.self_attn.o_proj.weight",
        logical_shape=[7168, 7168],
        meta_dtype="bfloat16",
        ckpt_meta=meta,
        config_dtype="bfloat16",
    )
    assert attn_res.logical_dtype == "bfloat16"
    assert attn_res.storage_dtype == "BF16"
    assert attn_res.pack_factor == 1
    assert attn_res.effective_bits_per_elem == 16.0

    # Also verify config-only fallback (no safetensors headers) respects ignore patterns & packing!
    empty_meta = CheckpointMetadata()
    cfg_only_exp = resolve_param_storage(
        param_name="model.layers.3.mlp.experts.0.gate_proj.weight",
        logical_shape=[2048, 7168],
        meta_dtype="bfloat16",
        ckpt_meta=empty_meta,
        config_dtype="bfloat16",
        quant_cfg=qcfg,
    )
    assert cfg_only_exp.dtype_source == "quant_config"
    assert cfg_only_exp.logical_dtype == "int4"
    assert cfg_only_exp.pack_factor == 8
    assert cfg_only_exp.storage_shape == [2048, 896]
    assert cfg_only_exp.effective_bits_per_elem == 4.5

    cfg_only_attn = resolve_param_storage(
        param_name="model.layers.3.self_attn.o_proj.weight",
        logical_shape=[7168, 7168],
        meta_dtype="bfloat16",
        ckpt_meta=empty_meta,
        config_dtype="bfloat16",
        quant_cfg=qcfg,
    )
    assert cfg_only_attn.dtype_source == "config_dtype"
    assert cfg_only_attn.logical_dtype == "bfloat16"
    assert cfg_only_attn.pack_factor == 1


def test_hub_header_cache_skips_partial_network_failure_and_caches_complete_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_dir = tmp_path / "safetensors-meta"

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, headers: dict | None = None):
            return _FakeResp(
                200,
                {
                    "metadata": {"total_size": 1024},
                    "weight_map": {
                        "layer0.weight": "model-00001-of-00002.safetensors",
                        "layer1.weight": "model-00002-of-00002.safetensors",
                    },
                },
            )

    monkeypatch.setattr(st_meta_mod.httpx, "Client", _FakeClient)

    # 1. Partial failure: shard 1 succeeds, shard 2 fails (returns {}) -> MUST NOT cache
    def _partial_reader(repo_id: str, filename: str, revision: str = "main", client=None, timeout: float = 12.0):
        if filename == "model-00001-of-00002.safetensors":
            return {
                "layer0.weight": TensorMeta(
                    name="layer0.weight", dtype="BF16", shape=[16, 16], byte_size=512, shard=filename
                )
            }
        return {}

    monkeypatch.setattr(st_meta_mod, "read_remote_safetensors_header", _partial_reader)
    partial_meta = load_hub_checkpoint_metadata(
        "org/flaky-model", revision="refs/pr/7", use_cache=True, cache_dir=cache_dir
    )
    assert len(partial_meta.probed_shards) == 1
    cache_fp = cache_dir / safetensors_cache_filename("org/flaky-model", "refs/pr/7")
    assert not cache_fp.exists(), "Partial shard probe must not persist an incomplete cache file"

    # 2. Complete fetch: both shards succeed -> atomically cached & reused on retry
    def _complete_reader(repo_id: str, filename: str, revision: str = "main", client=None, timeout: float = 12.0):
        tname = "layer0.weight" if "00001" in filename else "layer1.weight"
        return {
            tname: TensorMeta(name=tname, dtype="BF16", shape=[16, 16], byte_size=512, shard=filename)
        }

    monkeypatch.setattr(st_meta_mod, "read_remote_safetensors_header", _complete_reader)
    full_meta = load_hub_checkpoint_metadata(
        "org/flaky-model", revision="refs/pr/7", use_cache=True, cache_dir=cache_dir
    )
    assert full_meta.probed_shards == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert cache_fp.exists()
    cached_json = json.loads(cache_fp.read_text(encoding="utf-8"))
    assert cached_json["repo_id"] == "org/flaky-model"
    assert cached_json["revision"] == "refs/pr/7"

    # 3. Subsequent load hits cache without invoking HTTP client
    def _boom(*args, **kwargs):
        raise AssertionError("Should have served from local header cache")

    monkeypatch.setattr(st_meta_mod.httpx, "Client", _boom)
    hit_meta = load_hub_checkpoint_metadata(
        "org/flaky-model", revision="refs/pr/7", use_cache=True, cache_dir=cache_dir
    )
    assert set(hit_meta.tensors.keys()) == {"layer0.weight", "layer1.weight"}
