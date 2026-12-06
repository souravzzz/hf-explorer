"""Step 1 tests: ExecutionIR lifting, conservation, perturbation, hardware, SoL roofline, CLI."""

from __future__ import annotations

import json
import math

import pytest
from click.testing import CliRunner

from hf_explorer.cli import main as cli_main
from hf_explorer.perf import (
    OpCost,
    SimpleSolRoofline,
    WorkloadPoint,
    evaluate_model_ir,
    lift_model_ir,
    list_hardware,
    load_hardware,
)
from hf_explorer.tracer import trace_model


@pytest.fixture(scope="module")
def ir_llama8b():
    return trace_model("llama-3-8b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_llama70b():
    return trace_model("llama-3.3-70b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_deepseek_v3():
    return trace_model("deepseek-v3", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_gemma3():
    return trace_model("gemma3-12b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_mamba2():
    return trace_model("mamba2-2.7b", fetch_safetensors_meta=False)


def test_hardware_registry_b200_and_mi355x() -> None:
    specs = {s.id: s for s in list_hardware()}
    assert "b200" in specs
    assert "mi355x" in specs
    b200 = load_hardware("b200")
    mi355x = load_hardware("mi355x")
    assert b200.hbm_gb == 192
    assert mi355x.hbm_gb == 288
    assert b200.peak_flops("fp8") == pytest.approx(4500e12)
    assert mi355x.peak_flops("fp4") == pytest.approx(10000e12)
    custom = mi355x.with_overrides({"id": "mi355x_fast", "hbm_bw_gbps": 12000})
    assert custom.id == "mi355x_fast"
    assert custom.hbm_bw_gbps == 12000
    assert mi355x.hbm_bw_gbps == 8000


@pytest.mark.parametrize(
    "fixture_name",
    ["ir_llama8b", "ir_llama70b", "ir_deepseek_v3", "ir_gemma3", "ir_mamba2"],
)
def test_lifter_exact_owned_weight_byte_conservation(request: pytest.FixtureRequest, fixture_name: str) -> None:
    ir = request.getfixturevalue(fixture_name)
    prog = lift_model_ir(ir)
    assert prog.stages, f"No stages lifted for {ir.model.id}"
    assert prog.owned_weight_bytes() == pytest.approx(float(ir.model.total_weight_bytes), rel=1e-9)
    # Every op must preserve origin provenance
    assert all(len(op.origin_node_ids) >= 1 for s in prog.stages for op in s.ops)


def test_step1_llama8b_sol_conservation_and_perturbation(ir_llama8b) -> None:
    p1 = WorkloadPoint(phase="decode", batch_size=8, seq_len=4096, kv_len=4096)
    p2 = WorkloadPoint(phase="decode", batch_size=16, seq_len=4096, kv_len=4096)
    res1 = evaluate_model_ir(ir_llama8b, "b200", p1)
    res2 = evaluate_model_ir(ir_llama8b, "b200", p2)

    assert res1.refusal is None and res1.step is not None
    assert res2.refusal is None and res2.step is not None
    assert res1.capacity.fits_weights and res1.capacity.fits_requested

    # Class-B Conservation: sum of stage FLOPs == step total FLOPs; sum of stage time == step time
    assert sum(sc.total_flops for sc in res1.stages) == pytest.approx(res1.step.total_flops, rel=1e-9)
    assert sum(sc.t_total_s for sc in res1.stages) == pytest.approx(res1.step.t_step_s, rel=1e-9)
    assert sum(res1.step.time_by_bound_s.values()) == pytest.approx(res1.step.t_step_s, rel=1e-9)

    # Class-C Perturbation: B -> 2B doubles total FLOPs exactly 2x
    assert res2.step.total_flops == pytest.approx(2.0 * res1.step.total_flops, rel=1e-6)
    # Decode at B=8 on B200 should be memory-bound
    assert res1.step.dominant_bound == "memory"


def test_prefill_prefix_cache_reduces_flops(ir_llama8b) -> None:
    p_cold = WorkloadPoint(phase="prefill", batch_size=1, seq_len=4096, prefix_len=0)
    p_warm = WorkloadPoint(phase="prefill", batch_size=1, seq_len=4096, prefix_len=3072)
    r_cold = evaluate_model_ir(ir_llama8b, "b200", p_cold)
    r_warm = evaluate_model_ir(ir_llama8b, "b200", p_warm)
    assert r_cold.step is not None and r_warm.step is not None
    assert r_warm.step.total_flops < r_cold.step.total_flops * 0.5
    assert r_warm.step.ttft_ms is not None and r_cold.step.ttft_ms is not None
    assert r_warm.step.ttft_ms < r_cold.step.ttft_ms


def test_gemma3_swa_kv_caps_at_window(ir_gemma3) -> None:
    r_2k = evaluate_model_ir(ir_gemma3, "b200", WorkloadPoint(phase="decode", batch_size=1, kv_len=2048))
    r_16k = evaluate_model_ir(ir_gemma3, "b200", WorkloadPoint(phase="decode", batch_size=1, kv_len=16384))
    # Gemma 3 has 5:1 SWA (window 1024) + Global attention; KV grows sub-linearly (< 3x for 8x context)
    ratio = r_16k.capacity.kv_bytes_per_request_per_rank / r_2k.capacity.kv_bytes_per_request_per_rank
    assert 1.5 < ratio < 4.5


def test_mamba2_state_invariant_to_kv_len(ir_mamba2) -> None:
    r_1k = evaluate_model_ir(ir_mamba2, "b200", WorkloadPoint(phase="decode", batch_size=4, kv_len=1024))
    r_64k = evaluate_model_ir(ir_mamba2, "b200", WorkloadPoint(phase="decode", batch_size=4, kv_len=65536))
    assert r_1k.capacity.state_bytes_per_request_per_rank > 0
    assert r_1k.capacity.kv_bytes_per_request_per_rank == 0.0
    assert r_1k.capacity.state_bytes_per_request_per_rank == pytest.approx(
        r_64k.capacity.state_bytes_per_request_per_rank
    )


def test_deepseek_v3_single_gpu_triggers_structured_weight_oom(ir_deepseek_v3) -> None:
    # 671B FP8 (~627 GiB) cannot fit on 1x B200 (192 GB) or 1x MI355X (288 GB)
    res = evaluate_model_ir(ir_deepseek_v3, "mi355x", WorkloadPoint(phase="decode", batch_size=1, kv_len=4096))
    assert res.refusal is not None
    assert res.refusal.code == "weight_oom"
    assert res.step is None
    assert res.capacity.weight_deficit_bytes > 0
    assert res.capacity.max_decode_batch_per_rank == 0


def test_llama70b_fits_on_1x_b200_and_1x_mi355x(ir_llama70b) -> None:
    # ~131 GiB BF16 weights fit on 1x B200 (172.8 GiB usable) and 1x MI355X (259.2 GiB usable)
    r_b200 = evaluate_model_ir(ir_llama70b, "b200", WorkloadPoint(phase="decode", batch_size=16, kv_len=4096))
    r_mi = evaluate_model_ir(ir_llama70b, "mi355x", WorkloadPoint(phase="decode", batch_size=16, kv_len=4096))
    assert r_b200.refusal is None and r_b200.step is not None
    assert r_mi.refusal is None and r_mi.step is not None
    # MI355X 288GB has significantly higher max decode batch than B200 192GB
    assert r_mi.capacity.max_decode_batch_per_rank > r_b200.capacity.max_decode_batch_per_rank


def test_pluggable_custom_cost_model_seam(ir_llama8b) -> None:
    class DoubleTimeCostModel:
        name = "double_sol_test"

        def __init__(self) -> None:
            self._inner = SimpleSolRoofline()

        def price_op(self, op, point, hw, *, comm_pricer=None) -> OpCost:
            base = self._inner.price_op(op, point, hw, comm_pricer=comm_pricer)
            return base.model_copy(update={"t_total_s": base.t_total_s * 2.0})

    p = WorkloadPoint(phase="decode", batch_size=4, kv_len=2048)
    r_sol = evaluate_model_ir(ir_llama8b, "b200", p)
    r_dbl = evaluate_model_ir(ir_llama8b, "b200", p, cost_model=DoubleTimeCostModel())
    assert r_sol.step is not None and r_dbl.step is not None
    assert r_dbl.cost_model == "double_sol_test"
    assert math.isclose(r_dbl.step.t_step_s, r_sol.step.t_step_s * 2.0, rel_tol=1e-9)


def test_cli_hardware_and_perf_commands() -> None:
    runner = CliRunner()
    hw_out = runner.invoke(cli_main, ["hardware"])
    assert hw_out.exit_code == 0
    assert "b200" in hw_out.output and "mi355x" in hw_out.output

    perf_json = runner.invoke(
        cli_main,
        ["perf", "llama-3-8b", "--hw", "b200", "--mode", "decode", "-B", "8", "--kv", "2048", "--no-safetensors-meta", "--format", "json"],
    )
    assert perf_json.exit_code == 0, perf_json.output
    data = json.loads(perf_json.output)
    assert data["hardware_id"] == "b200"
    assert data["refusal"] is None
    assert data["step"]["tpot_ms"] > 0
