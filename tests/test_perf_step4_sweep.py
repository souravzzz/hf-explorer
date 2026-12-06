"""Step 4 tests: Cell-vs-Point sweep engine, 2D Pareto skyline, SLA filter, YAML experiment runner & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from hf_explorer.cli import main as cli_main
from hf_explorer.perf import (
    SlaFilter,
    SweepSpec,
    load_experiment,
    points_to_csv,
    run_experiment_on_ir,
    run_sweep,
)
from hf_explorer.tracer import trace_model


@pytest.fixture(scope="module")
def ir_llama70b():
    return trace_model("llama-3.3-70b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_deepseek_v3():
    return trace_model("deepseek-v3", fetch_safetensors_meta=False)


def test_deepseek_v3_sweep_b200_vs_mi355x_fast_and_exact_pareto(ir_deepseek_v3) -> None:
    spec = SweepSpec(
        hardware_ids=["b200", "mi355x"],
        engine="vllm",
        phase="decode",
        gpus=[1, 2, 4, 8, 16],
        strategies=["tp", "dp_ep", "tp_ep"],
        batches=[1, 8, 32, 64, 128, "max"],
        kv_lens=[4096],
    )
    res = run_sweep(ir_deepseek_v3, spec)

    # Fast Cell-vs-Point execution (< 2 seconds on 671B MoE across 2 GPUs & 5 GPU counts!)
    assert res.elapsed_ms < 2000.0
    assert res.cells_compiled > 0
    assert len(res.points) > 10
    assert len(res.pareto_ids) > 2
    # 1x B200 & 1x MI355X must appear as structured weight_oom pruned records
    assert any(p.hardware_id == "b200" and p.total_gpus == 1 and p.refusal.code == "weight_oom" for p in res.pruned)
    assert any(p.hardware_id == "mi355x" and p.total_gpus == 1 and p.refusal.code == "weight_oom" for p in res.pruned)

    # Verify exact brute-force 2D Pareto dominance invariant per hardware_id!
    by_hw: dict[str, list] = {}
    for pt in res.points:
        by_hw.setdefault(pt.hardware_id, []).append(pt)

    for hw_id, pts in by_hw.items():
        pareto_pts = [p for p in pts if p.is_pareto]
        assert pareto_pts, f"Expected Pareto points for {hw_id}"
        for p in pareto_pts:
            # No other feasible point on the same hardware may strictly dominate `p`
            for other in pts:
                dominates = (
                    other.tok_s_per_user >= p.tok_s_per_user
                    and other.tok_s_per_gpu >= p.tok_s_per_gpu
                    and (other.tok_s_per_user > p.tok_s_per_user or other.tok_s_per_gpu > p.tok_s_per_gpu)
                )
                assert not dominates, f"{other.point_id} dominates Pareto point {p.point_id}"


def test_sweep_sla_filter_and_csv_export(ir_llama70b) -> None:
    spec = SweepSpec(
        hardware_ids=["b200", "mi355x"],
        engine="vllm",
        phase="decode",
        gpus=[1, 2, 4, 8],
        strategies=["tp", "dp_ep"],  # dp_ep auto-skipped on dense model!
        batches=[1, 8, 32, 64, "max"],
        kv_lens=[4096],
        sla=SlaFilter(max_tpot_ms=25.0),
    )
    res = run_sweep(ir_llama70b, spec)
    assert res.points
    # Every Pareto point must obey the SLA
    pareto_pts = [p for p in res.points if p.is_pareto]
    assert pareto_pts
    assert all(p.meets_sla and p.tpot_ms is not None and p.tpot_ms <= 25.0 for p in pareto_pts)
    # No EP strategies emitted on dense model
    assert all(p.strategy_family != "dp_ep" for p in res.points)

    csv_text = points_to_csv(res.points, pareto_only=True)
    lines = [ln for ln in csv_text.strip().splitlines() if ln]
    assert len(lines) == len(pareto_pts) + 1


def test_yaml_experiment_runner_with_inline_hw_override(tmp_path: Path, ir_deepseek_v3) -> None:
    exp_yaml = tmp_path / "exp.yaml"
    exp_yaml.write_text(
        """
name: test_hw_whatif
model: deepseek-v3
engine: vllm
hardware:
  - mi355x
  - id: mi355x_fast_hbm
    extends: mi355x
    hbm_bw_gbps: 12000
sharding_overrides:
  attn_indexer: col_parallel(tp_attn)
workload:
  phase: decode
  kv_len: 4096
  batch: [8, 32, max]
sweep:
  gpus: [4, 8]
  strategies: [dp_ep]
outputs:
  pareto_csv: out/pareto.csv
  full_json: out/sweep.json
""",
        encoding="utf-8",
    )
    spec = load_experiment(exp_yaml)
    res = run_experiment_on_ir(spec, ir_deepseek_v3, base_dir=tmp_path)
    assert set(res.hardware_ids) == {"mi355x", "mi355x_fast_hbm"}
    assert (tmp_path / "out" / "pareto.csv").exists()
    assert (tmp_path / "out" / "sweep.json").exists()

    # Faster HBM BW (12 TB/s vs 8 TB/s) strictly improves memory-bound decode tok/s/user!
    base_pt = next(p for p in res.points if p.hardware_id == "mi355x" and p.total_gpus == 8 and p.batch_size == 8)
    fast_pt = next(p for p in res.points if p.hardware_id == "mi355x_fast_hbm" and p.total_gpus == 8 and p.batch_size == 8)
    assert fast_pt.tok_s_per_user > base_pt.tok_s_per_user


def test_cli_sweep_and_run_commands() -> None:
    runner = CliRunner()
    out = runner.invoke(
        cli_main,
        [
            "sweep",
            "llama-3-8b",
            "--hw",
            "b200,mi355x",
            "--gpus",
            "1,2,4",
            "--strategies",
            "tp",
            "--batch",
            "1,8,32",
            "--no-safetensors-meta",
            "--format",
            "json",
        ],
    )
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert len(data["points"]) > 0
    assert len(data["pareto_ids"]) > 0

    ex_path = Path(__file__).resolve().parents[1] / "examples" / "dsv3_b200_vs_mi355x.yaml"
    run_out = runner.invoke(cli_main, ["run", str(ex_path)])
    assert run_out.exit_code == 0, run_out.output
    assert "Experiment: deepseek_v3_b200_vs_mi355x_decode" in run_out.output
