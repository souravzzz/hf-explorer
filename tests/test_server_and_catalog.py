"""Tests for preset catalog metadata, URL/revision normalization, disk IR cache, and API responses."""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

import pytest
import torch
import transformers
from click.testing import CliRunner
from fastapi.testclient import TestClient
from transformers.models.llama import LlamaConfig, LlamaForCausalLM

import hf_explorer.cache as cache_mod
from hf_explorer.cli import main as cli_main
from hf_explorer.progress import ProgressEvent, TraceCancelledError
from hf_explorer.resolver import list_presets, normalize_model_target
from hf_explorer.safetensors_meta import safetensors_cache_filename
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


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append((ev_name, json.loads("\n".join(data_lines))))
    return frames


def test_sse_stream_cold_and_cached_progress_events(tmp_path: Path):
    cache_dir = tmp_path / "sse-cache"
    app = create_app(initial_model=None, cache_dir=cache_dir)
    client = TestClient(app)

    # 1. Cold SSE stream emits ordered progress phases and `ready`
    r_cold = client.post(
        "/api/models/trace/stream",
        json={"target": "modernbert-base", "fetch_safetensors_meta": False},
    )
    assert r_cold.status_code == 200
    assert r_cold.headers["content-type"].startswith("text/event-stream")
    assert r_cold.headers.get("x-accel-buffering") == "no"

    frames = _parse_sse_frames(r_cold.text)
    phases = [payload["phase"] for ev, payload in frames if ev == "progress"]
    assert "resolve" in phases
    assert "trace" in phases
    assert "lift" in phases
    assert "validate" in phases
    assert phases.index("resolve") < phases.index("trace") < phases.index("lift") < phases.index("validate")

    ready_events = [payload for ev, payload in frames if ev == "ready"]
    assert len(ready_events) == 1
    assert ready_events[0]["target"] == "modernbert-base"
    assert ready_events[0]["cached"] is False

    # 2. Warm SSE stream takes instant cache fast-path
    r_warm = client.post(
        "/api/models/trace/stream",
        json={"target": "modernbert-base", "fetch_safetensors_meta": False},
    )
    assert r_warm.status_code == 200
    warm_frames = _parse_sse_frames(r_warm.text)
    assert any(ev == "progress" and p["phase"] == "cache" for ev, p in warm_frames)
    assert any(ev == "ready" and p["cached"] is True for ev, p in warm_frames)


def test_sse_stream_local_sharded_safetensors_progress_and_cancel(tmp_path: Path):
    # Create tiny local sharded checkpoint (2 shards)
    model_dir = tmp_path / "tiny-sharded-llama"
    model_dir.mkdir()
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    cfg.save_pretrained(str(model_dir))
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    params = list(m.named_parameters())
    mid = len(params) // 2
    shards = [("model-00001-of-00002.safetensors", params[:mid]), ("model-00002-of-00002.safetensors", params[mid:])]
    weight_map: dict[str, str] = {}
    for sname, sparam_list in shards:
        hdr: dict = {"__metadata__": {"format": "pt"}}
        off = 0
        for pname, p in sparam_list:
            nb = int(p.numel()) * 2
            hdr[pname] = {"dtype": "BF16", "shape": list(p.shape), "data_offsets": [off, off + nb]}
            off += nb
            weight_map[pname] = sname
        hb = json.dumps(hdr).encode("utf-8")
        (model_dir / sname).write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1024}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    app = create_app(initial_model=None, cache_dir=tmp_path / "cache2")
    client = TestClient(app)
    res = client.post(
        "/api/models/trace/stream",
        json={"target": str(model_dir), "fetch_safetensors_meta": True},
    )
    assert res.status_code == 200
    frames = _parse_sse_frames(res.text)
    st_events = [p for ev, p in frames if ev == "progress" and p["phase"] == "safetensors"]
    assert st_events, "Expected safetensors progress events for local sharded model"
    assert any(p.get("total") == 2 and p.get("current") == 2 for p in st_events)
    assert any(ev == "ready" for ev, _ in frames)

    # Cooperative cancellation aborts immediately without falling back to static_fallback
    cancel = threading.Event()

    def _cancel_on_trace(ev: ProgressEvent) -> None:
        if ev.phase == "trace":
            cancel.set()

    with pytest.raises(TraceCancelledError):
        trace_model(
            "llama-3-8b",
            fetch_safetensors_meta=False,
            on_progress=_cancel_on_trace,
            cancel_event=cancel,
        )


def _seed_safetensors_cache_file(st_dir: Path, repo_id: str, revision: str = "main") -> Path:
    st_dir.mkdir(parents=True, exist_ok=True)
    fp = st_dir / safetensors_cache_filename(repo_id, revision)
    fp.write_text(
        json.dumps(
            {
                "repo_id": repo_id,
                "revision": revision,
                "summary": {
                    "available": True,
                    "source": f"hf://{repo_id}",
                    "total_bytes": 1024,
                    "num_shards": 1,
                    "dtypes": {"BF16": 1},
                    "format": "safetensors",
                },
                "weight_map": {"w": "model.safetensors"},
                "probed_shards": ["model.safetensors"],
                "tensors": {
                    "w": {
                        "name": "w",
                        "dtype": "BF16",
                        "shape": [16, 16],
                        "byte_size": 512,
                        "shard": "model.safetensors",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return fp


def test_cache_api_list_remove_clear_and_corrupt_ir_recovery(tmp_path: Path):
    ir_dir = tmp_path / "ir-cache"
    st_dir = tmp_path / "safetensors-meta"
    app = create_app(initial_model=None, cache_dir=ir_dir, safetensors_cache_dir=st_dir)
    client = TestClient(app)

    # Trace a preset into IR cache (memory + disk) and seed two safetensors header revisions
    r = client.post(
        "/api/models/trace",
        json={"target": "modernbert-base", "fetch_safetensors_meta": False},
    )
    assert r.status_code == 200
    st_main = _seed_safetensors_cache_file(st_dir, "org/demo-model", "main")
    st_fp4 = _seed_safetensors_cache_file(st_dir, "org/demo-model", "fp4")

    # GET /api/cache lists both IR and safetensors header entries
    c0 = client.get("/api/cache")
    assert c0.status_code == 200
    body0 = c0.json()
    assert body0["ir_entries"] == 1
    assert body0["safetensors_entries"] == 2
    assert body0["total_bytes"] > 0
    targets = {(e["target"], e["revision"]) for e in body0["entries"]}
    assert targets == {
        ("modernbert-base", "main"),
        ("org/demo-model", "main"),
        ("org/demo-model", "fp4"),
    }

    # DELETE /api/cache?target=... removes a single model (evicting both memory & disk)
    d1 = client.delete("/api/cache", params={"target": "modernbert-base"})
    assert d1.status_code == 200
    assert d1.json()["removed_ir"] == 1
    assert d1.json()["freed_bytes"] > 0

    presets_after = client.get("/api/presets").json()
    mb = next(p for p in presets_after["presets"] if p["id"] == "modernbert-base")
    assert mb["cached"] is False
    assert not any(rec["target"] == "modernbert-base" for rec in presets_after["recent"])

    # Revision-scoped removal via HF URL removes only fp4, leaving main intact
    d2 = client.delete(
        "/api/cache",
        params={"target": "https://huggingface.co/org/demo-model/tree/fp4"},
    )
    assert d2.status_code == 200
    assert d2.json()["removed_safetensors"] == 1
    assert not st_fp4.exists()
    assert st_main.exists()

    # Corrupt IR file self-heals on read
    ir_cache = cache_mod.IRCache(cache_dir=ir_dir, safetensors_cache_dir=st_dir)
    bad_key = ("modernbert-base", "main", 1, 16, False)
    bad_fp = ir_dir / f"{ir_cache._key_hash(bad_key)}.json"
    bad_fp.write_text("{truncated json", encoding="utf-8")
    assert ir_cache.get(bad_key) is None
    assert not bad_fp.exists()

    # DELETE /api/cache (no target) purges everything owned by hf-explorer
    d_all = client.delete("/api/cache")
    assert d_all.status_code == 200
    assert d_all.json()["removed_safetensors"] == 1
    assert not st_main.exists()

    c_empty = client.get("/api/cache").json()
    assert c_empty["ir_entries"] == 0
    assert c_empty["safetensors_entries"] == 0
    assert c_empty["entries"] == []


def test_cli_cache_list_rm_and_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ir_dir = tmp_path / "ir-cache"
    st_dir = tmp_path / "safetensors-meta"
    monkeypatch.setattr(cache_mod, "IR_CACHE_DIR", ir_dir)
    monkeypatch.setattr(cache_mod, "SAFETENSORS_CACHE_DIR", st_dir)

    runner = CliRunner()
    res_empty = runner.invoke(cli_main, ["cache", "list"])
    assert res_empty.exit_code == 0
    assert "empty" in res_empty.output.lower()

    # Populate IR + safetensors header caches
    ir = trace_model("modernbert-base", fetch_safetensors_meta=False)
    cache_mod.IRCache().put(("modernbert-base", "main", 1, 16, False), ir)
    st_fp = _seed_safetensors_cache_file(st_dir, "org/sample-moe", "main")

    res_list = runner.invoke(cli_main, ["cache", "list"])
    assert res_list.exit_code == 0
    assert "modernbert-base" in res_list.output
    assert "org/sample-moe" in res_list.output

    res_rm = runner.invoke(cli_main, ["cache", "rm", "modernbert-base"])
    assert res_rm.exit_code == 0
    assert "Removed 1 IR trace(s)" in res_rm.output
    assert st_fp.exists()

    res_clear = runner.invoke(cli_main, ["cache", "clear"])
    assert res_clear.exit_code == 0
    assert "Cleared 0 IR trace(s) and 1 header file(s)" in res_clear.output
    assert not st_fp.exists()
