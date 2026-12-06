"""Tests for preset catalog metadata, URL/revision normalization, disk IR cache, and API responses."""

from __future__ import annotations

from pathlib import Path

import transformers
from fastapi.testclient import TestClient

from hf_explorer.resolver import list_presets, normalize_model_target
from hf_explorer.server import _format_trace_http_error, create_app
from hf_explorer.tracer import trace_model


def test_normalize_model_target_urls_and_revisions():
    assert normalize_model_target("deepseek-ai/DeepSeek-V3") == ("deepseek-ai/DeepSeek-V3", "main")
    assert normalize_model_target("https://huggingface.co/deepseek-ai/DeepSeek-V3") == (
        "deepseek-ai/DeepSeek-V3",
        "main",
    )
    assert normalize_model_target("https://huggingface.co/openai/gpt-oss-120b/tree/fp4-exp") == (
        "openai/gpt-oss-120b",
        "fp4-exp",
    )
    assert normalize_model_target("Qwen/Qwen3-30B-A3B@refs/pr/12") == (
        "Qwen/Qwen3-30B-A3B",
        "refs/pr/12",
    )
    assert normalize_model_target("/tmp/my@dir/model", "main") == ("/tmp/my@dir/model", "main")


def test_preset_catalog_categories_and_structured_fields():
    presets = list_presets()
    assert len(presets) >= 18
    categories = {p.category for p in presets}
    assert categories == {"dense", "moe", "hybrid_ssm", "encoder_vision"}
    for p in presets:
        assert p.total_params_label, f"{p.id} missing total_params_label"
        assert p.precision, f"{p.id} missing precision"
        assert p.attention_kind, f"{p.id} missing attention_kind"
        assert p.routing_summary, f"{p.id} missing routing_summary"
        assert p.tags, f"{p.id} missing facet tags"


def test_quantized_and_ssm_presets_authentic_metrics():
    gpt = trace_model("gpt-oss-120b", fetch_safetensors_meta=False)
    assert gpt.validation.passed
    assert "mxfp4" in gpt.model.weight_dtype_summary
    assert gpt.model.active_params < gpt.model.total_params * 0.15

    mamba = trace_model("mamba2-2.7b", fetch_safetensors_meta=False)
    assert mamba.validation.passed
    assert sum(n.metrics.state_bytes_per_seq for n in mamba.nodes if n.parent_id is None) > 0

    nem = trace_model("nemotron-h-56b", fetch_safetensors_meta=False)
    assert nem.validation.passed
    assert sum(n.metrics.state_bytes_per_seq for n in nem.nodes if n.parent_id is None) > 0

    g4 = trace_model("gemma-4-26b-a4b", fetch_safetensors_meta=False)
    assert g4.validation.passed
    assert g4.model.active_params < g4.model.total_params * 0.35


def test_server_disk_ir_cache_presets_and_gated_error(tmp_path: Path):
    cache_dir = tmp_path / "ir-cache"
    app = create_app(initial_model=None, cache_dir=cache_dir)
    client = TestClient(app)

    r0 = client.get("/api/presets")
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0["initial_model"] is None
    assert body0["transformers_version"] == transformers.__version__
    assert body0["recent"] == []
    assert not any(p["cached"] for p in body0["presets"])

    # Trace a fast preset -> persists to disk cache
    r_trace = client.post(
        "/api/models/trace",
        json={"target": "modernbert-base", "fetch_safetensors_meta": False},
    )
    assert r_trace.status_code == 200
    assert r_trace.json()["model"]["id"] == "modernbert-base"

    # Fresh app instance pointing to the same disk cache dir loads instantly from disk
    app2 = create_app(initial_model=None, cache_dir=cache_dir)
    client2 = TestClient(app2)
    r1 = client2.get("/api/presets")
    assert r1.status_code == 200
    body1 = r1.json()
    mb = next(p for p in body1["presets"] if p["id"] == "modernbert-base")
    assert mb["cached"] is True
    assert any(r["target"] == "modernbert-base" for r in body1["recent"])

    r_hit = client2.post(
        "/api/models/trace",
        json={"target": "modernbert-base", "fetch_safetensors_meta": False},
    )
    assert r_hit.status_code == 200
    assert r_hit.json()["model"]["id"] == "modernbert-base"

    # Verify actionable gated-repo error formatting
    class GatedRepoError(Exception):
        pass

    http_exc = _format_trace_http_error(
        "meta-llama/Llama-3.3-70B-Instruct",
        GatedRepoError("403 Client Error: Cannot access gated repo"),
    )
    assert http_exc.status_code == 403
    assert "hf auth login" in http_exc.detail
    assert "HF_TOKEN" in http_exc.detail
