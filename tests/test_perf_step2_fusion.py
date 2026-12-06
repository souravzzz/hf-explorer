"""Step 2 tests: EnginePolicy (vLLM/Eager), Fusion pass, boundary HBM traffic & activation peak."""

from __future__ import annotations

import pytest

from hf_explorer.perf import (
    WorkloadPoint,
    apply_fusion,
    evaluate_model_ir,
    lift_model_ir,
    list_engines,
    load_engine_policy,
)
from hf_explorer.tracer import trace_model


@pytest.fixture(scope="module")
def ir_llama8b():
    return trace_model("llama-3-8b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_deepseek_v3():
    return trace_model("deepseek-v3", fetch_safetensors_meta=False)


def test_engine_policy_registry_and_model_overrides() -> None:
    engines = {e.engine: e for e in list_engines()}
    assert "eager" in engines and "vllm" in engines
    vllm = load_engine_policy("vllm")

    # DeepSeek-V3 replicates attn_indexer; DeepSeek-V4 TP-shards it
    v3_rule = vllm.resolve_sharding("attn_indexer", model_type="deepseek_v3", model_id="deepseek-v3")
    v4_rule = vllm.resolve_sharding("attn_indexer", model_type="deepseek_v4", model_id="deepseek-v4-flash")
    assert v3_rule.rule == "replicated"
    assert v4_rule.rule == "col_parallel"
    assert v4_rule.axis == "tp_attn"

    # User override takes top precedence over model override
    custom = vllm.resolve_sharding(
        "attn_indexer",
        model_type="deepseek_v3",
        overrides={"attn_indexer": "col_parallel(tp_attn)"},
    )
    assert custom.rule == "col_parallel"
    assert custom.axis == "tp_attn"


def test_fusion_preserves_exact_owned_weight_bytes(ir_llama8b, ir_deepseek_v3) -> None:
    vllm = load_engine_policy("vllm")
    for ir in (ir_llama8b, ir_deepseek_v3):
        prog = lift_model_ir(ir)
        for phase in ("prefill", "decode"):
            fused, records = apply_fusion(prog, vllm, phase=phase)
            assert records, f"Expected vLLM fusions for {ir.model.id} ({phase})"
            assert fused.owned_weight_bytes() == pytest.approx(float(ir.model.total_weight_bytes), rel=1e-9)


def test_vllm_fusion_eliminates_eager_prefill_score_hbm_and_peak(ir_llama8b) -> None:
    # Long prefill where O(S^2) eager score matrix dominates activation traffic & peak memory
    p = WorkloadPoint(phase="prefill", batch_size=1, seq_len=8192)
    r_eager = evaluate_model_ir(ir_llama8b, "b200", p, engine="eager")
    r_vllm = evaluate_model_ir(ir_llama8b, "b200", p, engine="vllm", include_fusion_delta=True)

    assert r_eager.step is not None and r_vllm.step is not None
    assert r_vllm.fusion_delta is not None
    # FlashAttention + QKV + GateUp + SiLU+Mul + Add+RMSNorm dramatically cut HBM traffic & activation peak
    assert r_vllm.step.total_hbm_bytes < r_eager.step.total_hbm_bytes
    assert r_vllm.capacity.activation_peak_bytes < r_eager.capacity.activation_peak_bytes * 0.25
    assert r_vllm.step.launches_per_step < r_eager.step.launches_per_step
    assert r_vllm.step.t_step_s < r_eager.step.t_step_s
    assert "flash_attention" in r_vllm.fusion_delta.rules_applied
    assert "qkv_parallel_linear" in r_vllm.fusion_delta.rules_applied
    assert "merged_gate_up_linear" in r_vllm.fusion_delta.rules_applied


def test_mla_decode_absorption_fires_on_deepseek_v3(ir_deepseek_v3) -> None:
    vllm = load_engine_policy("vllm")
    prog = lift_model_ir(ir_deepseek_v3)
    fused_dec, rec_dec = apply_fusion(prog, vllm, phase="decode")
    fused_pre, rec_pre = apply_fusion(prog, vllm, phase="prefill")

    assert any(r.rule_name == "mla_absorbed_decode" for r in rec_dec)
    assert not any(r.rule_name == "mla_absorbed_decode" for r in rec_pre)
    # Absorbed MLA preserves 100% weight byte conservation
    assert fused_dec.owned_weight_bytes() == pytest.approx(float(ir_deepseek_v3.model.total_weight_bytes), rel=1e-9)
    assert fused_pre.owned_weight_bytes() == pytest.approx(float(ir_deepseek_v3.model.total_weight_bytes), rel=1e-9)
