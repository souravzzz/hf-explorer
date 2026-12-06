"""Tests for zero-download safetensors JSON header parsing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from hf_explorer.safetensors_meta import (
    load_local_checkpoint_metadata,
    read_local_safetensors_header,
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
