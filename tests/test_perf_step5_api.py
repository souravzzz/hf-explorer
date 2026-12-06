"""Step 5A tests: FastAPI /api/perf/{hardware,evaluate,sweep} endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from hf_explorer.server import create_app


def test_perf_api_hardware_evaluate_and_sweep(tmp_path: Path) -> None:
    app = create_app(cache_dir=tmp_path / "ir", safetensors_cache_dir=tmp_path / "st")
    client = TestClient(app)

    # 1. Hardware + engine metadata
    hw_resp = client.get("/api/perf/hardware")
    assert hw_resp.status_code == 200
    meta = hw_resp.json()
    hw_ids = {h["id"] for h in meta["hardware"]}
    eng_ids = {e["engine"] for e in meta["engines"]}
    assert {"b200", "mi355x"}.issubset(hw_ids)
    assert {"vllm", "eager"}.issubset(eng_ids)

    # 2. Single-point evaluate (DeepSeek-V3 on 8x B200 DP8·EP8)
    eval_resp = client.post(
        "/api/perf/evaluate",
        json={
            "target": "deepseek-v3",
            "fetch_safetensors_meta": False,
            "hardware_id": "b200",
            "engine": "vllm",
            "parallel": {"tp_attn": 1, "tp_ffn": 1, "tp_moe": 1, "ep": 8, "dp_attn": 8, "pp": 1},
            "workload": {"phase": "decode", "batch_size": 64, "seq_len": 4096, "kv_len": 4096},
            "include_fusion_delta": True,
        },
    )
    assert eval_resp.status_code == 200, eval_resp.text
    ev = eval_resp.json()
    assert ev["refusal"] is None
    assert ev["step"]["tpot_ms"] > 0
    assert ev["fusion_delta"] is not None
    assert ev["total_gpus"] == 8

    # 3. Sweep + Pareto (reuses cached DeepSeek-V3 IR instantaneously!)
    sweep_resp = client.post(
        "/api/perf/sweep",
        json={
            "target": "deepseek-v3",
            "fetch_safetensors_meta": False,
            "spec": {
                "hardware_ids": ["b200", "mi355x"],
                "engine": "vllm",
                "phase": "decode",
                "gpus": [1, 4, 8],
                "strategies": ["tp", "dp_ep"],
                "batches": [8, 32, "max"],
                "kv_lens": [4096],
            },
        },
    )
    assert sweep_resp.status_code == 200, sweep_resp.text
    sw = sweep_resp.json()
    assert len(sw["points"]) > 4
    assert len(sw["pareto_ids"]) >= 2
    assert len(sw["pruned"]) >= 2

    # 4. Separate PerfCache populated without touching IRCache, and independently purgeable
    stats = client.get("/api/perf/cache").json()
    assert stats["program_entries"] >= 1
    assert stats["sweep_disk_entries"] >= 1

    # Second identical sweep hits PerfCache cleanly
    sw2 = client.post(
        "/api/perf/sweep",
        json={
            "target": "deepseek-v3",
            "fetch_safetensors_meta": False,
            "spec": {
                "hardware_ids": ["b200", "mi355x"],
                "engine": "vllm",
                "phase": "decode",
                "gpus": [1, 4, 8],
                "strategies": ["tp", "dp_ep"],
                "batches": [8, 32, "max"],
                "kv_lens": [4096],
            },
        },
    )
    assert sw2.status_code == 200
    assert sw2.json()["pareto_ids"] == sw["pareto_ids"]

    cleared = client.delete("/api/perf/cache")
    assert cleared.status_code == 200
    assert client.get("/api/perf/cache").json()["sweep_disk_entries"] == 0
    # IRCache remains intact after perf cache purge
    assert client.get("/api/cache").json()["ir_entries"] >= 1
