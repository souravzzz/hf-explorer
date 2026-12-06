"""Acceptance tests verifying zero-RAM meta tracing across modern HF architectures."""

from __future__ import annotations

import pytest

from hf_explorer.resolver import list_presets
from hf_explorer.tracer import trace_model


PRESET_IDS = [p.id for p in list_presets()]


@pytest.mark.parametrize("preset_id", PRESET_IDS)
def test_preset_meta_trace_succeeds(preset_id: str):
    ir = trace_model(preset_id, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    assert ir.model.trace_mode == "meta_dynamic", f"{preset_id} fell back: {ir.model.trace_warnings}"
    assert ir.model.total_params > 0
    assert ir.model.active_params > 0
    assert ir.model.active_params <= ir.model.total_params
    assert len(ir.sources) >= 1
    assert any(s.is_primary for s in ir.sources.values())
    assert len(ir.line_index) >= 1
    assert len(ir.edges) >= 4

    top_clean = [n for n in ir.nodes if n.parent_id is None and not n.is_plumbing]
    assert 4 <= len(top_clean) <= 18, f"Expected compact top-level spine for {preset_id}, got {len(top_clean)}"


def test_moe_active_params_substantially_smaller_than_total():
    for pid in ("qwen3-30b-a3b", "qwen4-35b-a3b", "ergo", "deepseek-v3"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        ratio = ir.model.active_params / ir.model.total_params
        assert ratio < 0.25, f"{pid} active/total ratio too high: {ratio:.3f}"


def test_tied_weights_detected_on_gemma3_and_modernbert():
    for pid in ("gemma3-12b", "modernbert-base"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        tied = [e for e in ir.edges if e.kind == "tied_weight"]
        assert len(tied) >= 1, f"Expected tied weight edge for {pid}"


def test_periodic_group_folding_on_hybrid_models():
    ergo = trace_model("ergo", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    ergo_repeats = [n for n in ergo.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 15 for n in ergo_repeats), f"Ergo repeats: {[(n.label, n.subtitle) for n in ergo_repeats]}"

    qwen4 = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    qwen4_repeats = [n for n in qwen4.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 10 for n in qwen4_repeats), f"Qwen4 repeats: {[(n.label, n.subtitle) for n in qwen4_repeats]}"
