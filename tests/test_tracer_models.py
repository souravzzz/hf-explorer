"""Acceptance & faithfulness invariant tests across modern HF architectures."""

from __future__ import annotations

import pytest

from hf_explorer.resolver import list_presets
from hf_explorer.tracer import trace_model


PRESET_IDS = [p.id for p in list_presets()]


@pytest.mark.parametrize("preset_id", PRESET_IDS)
def test_preset_meta_trace_and_all_invariants_pass(preset_id: str):
    ir = trace_model(preset_id, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    assert ir.model.trace_mode == "meta_dynamic", f"{preset_id} fell back: {ir.model.trace_warnings}"
    assert ir.model.total_params > 0
    assert ir.model.active_params > 0
    assert ir.model.active_params <= ir.model.total_params
    assert ir.model.untraced_params == 0, f"{preset_id} has {ir.model.untraced_params} untraced params"
    assert ir.model.total_weight_bytes > 0
    assert len(ir.sources) >= 1
    assert any(s.is_primary for s in ir.sources.values())
    assert len(ir.line_index) >= 1
    assert len(ir.edges) >= 4

    # Enforce EVERY faithfulness invariant!
    assert ir.validation.passed, (
        f"{preset_id} failed invariants: "
        + "; ".join(f"{c.name}: {c.summary} {c.details[:3]}" for c in ir.validation.checks if not c.passed)
    )
    for c in ir.validation.checks:
        assert c.passed, f"{preset_id} check '{c.name}' failed: {c.summary} ({c.details[:5]})"

    top_clean = [n for n in ir.nodes if n.parent_id is None and not n.is_plumbing]
    assert 4 <= len(top_clean) <= 18, f"Expected compact top-level spine for {preset_id}, got {len(top_clean)}"


def test_moe_active_params_substantially_smaller_than_total():
    for pid in ("qwen3-30b-a3b", "qwen4-35b-a3b", "ergo", "deepseek-v3"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        ratio = ir.model.active_params / ir.model.total_params
        assert ratio < 0.25, f"{pid} active/total ratio too high: {ratio:.3f}"


def test_tied_weights_detected_and_lm_head_retains_compute_flops():
    for pid in ("gemma3-12b", "modernbert-base", "t5-base"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        tied = [e for e in ir.edges if e.kind == "tied_weight"]
        assert len(tied) >= 1, f"Expected tied weight edge for {pid}"

    gemma = trace_model("gemma3-12b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    lm_head = next(n for n in gemma.nodes if n.label == "LM Head")
    # Storage is deduplicated (0 owned params), but execution still computes 2 * 3840 * 262208 FLOPs/tok!
    assert lm_head.metrics.total_params == 0
    assert lm_head.metrics.weight_bytes == 0
    assert lm_head.metrics.flops_per_token == 2 * 3840 * 262208
    assert lm_head.metrics.active_weight_bytes == 3840 * 262208 * 2


def test_deepseek_v3_mla_kv_cache_fp8_weights_and_grouped_mm_multifile_sync():
    ir = trace_model("deepseek-v3", batch_size=1, seq_len=16, fetch_safetensors_meta=False)

    # 1. MLA compressed KV cache: kv_lora_rank (512) + qk_rope_head_dim (64) = 576 elems -> 1152 B/tok in bf16
    attn = next(n for n in ir.nodes if n.label == "SelfAttention")
    assert attn.metrics.kv_elems_per_token == 576
    assert attn.metrics.kv_bytes_per_token == 1152
    # MLA quadratic attn coeff: 2 * 128 * (128+64 + 128) = 81920
    assert attn.metrics.flops_quadratic_coeff == 2 * 128 * (192 + 128)

    # 2. Mixed precision FP8 weights (blockwise 128x128) + BF16 norms/embeddings
    assert "fp8_e4m3" in ir.model.weight_dtype_summary
    assert "bfloat16" in ir.model.weight_dtype_summary

    # 3. grouped_mm links directly to transformers/integrations/moe.py (impl) AND modeling_deepseek_v3.py (call)
    grouped_nodes = [n for n in ir.nodes if n.op_name and "grouped_mm" in n.op_name]
    assert len(grouped_nodes) >= 1, "Expected grouped_mm op nodes inside DeepSeek-V3 Experts"
    for gn in grouped_nodes:
        files = [r.file for r in gn.source_refs]
        assert any("moe.py" in f for f in files), f"grouped_mm missing moe.py impl ref: {gn.source_refs}"
        assert any("modeling_deepseek_v3.py" in f for f in files), f"grouped_mm missing caller ref: {gn.source_refs}"
        assert gn.source_refs[0].role == "impl"
        assert "moe.py" in gn.source_refs[0].file
        assert gn.metrics.gemm_shapes, f"grouped_mm missing GEMM spec: {gn.id}"


def test_qwen4_dual_probe_symbolic_shapes_no_collision():
    ir = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    q_norm = next(n for n in ir.nodes if n.id.endswith("self_attn.q_norm"))
    assert q_norm.outputs
    sym = q_norm.outputs[0].sym_shape
    # Previously ['B', 'S', 'S', 'E(256)'] because seq_len=16 collided with H=16 and Dh=256 with E=256!
    assert sym == ["B", "S", "H(16)", "Dh(256)"] or sym == ["B", "H(16)", "S", "Dh(256)"], f"Bad sym shape: {sym}"

    # Verify DeltaNet fixed SSM recurrent state bytes are populated
    deltanet = next(n for n in ir.nodes if n.label == "DeltaNet")
    assert deltanet.metrics.state_bytes_per_seq > 0


def test_periodic_group_folding_on_hybrid_models():
    ergo = trace_model("ergo", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    ergo_repeats = [n for n in ergo.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 15 for n in ergo_repeats), f"Ergo repeats: {[(n.label, n.subtitle) for n in ergo_repeats]}"

    qwen4 = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    qwen4_repeats = [n for n in qwen4.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 10 for n in qwen4_repeats), f"Qwen4 repeats: {[(n.label, n.subtitle) for n in qwen4_repeats]}"


def test_compound_gemm_specs_carry_layer_names():
    ir = trace_model("llama-3-8b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    mlp = next(n for n in ir.nodes if n.label == "FeedForward")
    names = [g.name for g in mlp.metrics.gemm_shapes]
    assert set(names) >= {"gate_proj", "up_proj", "down_proj"}, f"Unexpected MLP GEMM names: {names}"

    attn = next(n for n in ir.nodes if n.label == "SelfAttention")
    attn_names = [g.name for g in attn.metrics.gemm_shapes]
    assert set(attn_names) >= {"q_proj", "k_proj", "v_proj", "o_proj"}, f"Unexpected Attn GEMM names: {attn_names}"
