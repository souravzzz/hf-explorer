"""Tests for zero-download safetensors JSON header parsing and HF quantization/packing resolution."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from hf_explorer.safetensors_meta import (
    CheckpointMetadata,
    load_local_checkpoint_metadata,
    read_local_safetensors_header,
    resolve_param_storage,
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
