"""FastAPI backend serving traced Hugging Face ModelIR JSON and the React X-Ray SPA."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import transformers
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cache import (
    IR_CACHE_DIR,
    SAFETENSORS_CACHE_DIR,
    CacheRemoveResult,
    CacheSummary,
    IRCache,
    RecentModelSummary,
)
from .perf import (
    PERF_CACHE_DIR,
    EvalResult,
    HardwareSpec,
    ParallelConfig,
    PerfCache,
    PerfCacheStats,
    SweepResult,
    SweepSpec,
    WorkloadPoint,
    compile_cell,
    compute_fusion_delta,
    evaluate_cell,
    lift_model_ir,
    list_engines,
    list_hardware,
    load_engine_policy,
    load_hardware,
    run_sweep,
)
from .progress import ProgressEvent, TraceCancelledError
from .resolver import list_presets, normalize_model_target
from .schema import ModelIR, PresetSummary
from .tracer import trace_model

STATIC_DIR = Path(__file__).parent / "static"
_IRCache = IRCache


class TraceRequest(BaseModel):
    target: str
    revision: str = "main"
    batch_size: int = Field(default=1, ge=1, le=64)
    seq_len: int = Field(default=16, ge=2, le=2048)
    fetch_safetensors_meta: bool = True


class HubSearchHit(BaseModel):
    id: str
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str | None = None
    library_name: str | None = None


class PresetsResponse(BaseModel):
    initial_model: str | None = None
    transformers_version: str = transformers.__version__
    presets: list[PresetSummary]
    recent: list[RecentModelSummary] = Field(default_factory=list)


class EngineSummary(BaseModel):
    engine: str
    display_name: str
    version_note: str


class PerfMetaResponse(BaseModel):
    hardware: list[HardwareSpec]
    engines: list[EngineSummary]


class PerfEvaluateRequest(BaseModel):
    target: str
    revision: str = "main"
    fetch_safetensors_meta: bool = True
    hardware_id: str = "b200"
    engine: str = "vllm"
    cost_model: str = "sol_roofline"
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    workload: WorkloadPoint = Field(default_factory=WorkloadPoint)
    include_fusion_delta: bool = True


class PerfSweepRequest(BaseModel):
    target: str
    revision: str = "main"
    fetch_safetensors_meta: bool = True
    spec: SweepSpec = Field(default_factory=SweepSpec)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _format_trace_http_error(target: str, exc: Exception) -> HTTPException:
    """Convert raw HF Hub / resolver exceptions into actionable HTTP responses."""
    cls_name = type(exc).__name__
    msg = str(exc)
    low = msg.lower()
    if (
        "gatedrepoerror" in cls_name.lower()
        or "gated repo" in low
        or "cannot access gated repo" in low
        or "401 client error" in low
        or "403 client error" in low
    ):
        return HTTPException(
            status_code=403,
            detail=(
                f"Access to '{target}' is gated on Hugging Face Hub. "
                f"Request access on https://huggingface.co/{target}, then run `hf auth login` "
                f"(or set HF_TOKEN) and retry."
            ),
        )
    if "repositorynotfounderror" in cls_name.lower() or "404 client error" in low:
        return HTTPException(
            status_code=404,
            detail=f"Model '{target}' was not found on Hugging Face Hub or locally ({cls_name}). Check the org/repo spelling or revision.",
        )
    return HTTPException(status_code=400, detail=f"Failed to trace '{target}': {cls_name}: {exc}")


def create_app(
    initial_model: str | None = None,
    cache_dir: Path | None = IR_CACHE_DIR,
    safetensors_cache_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="hf-explorer", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if safetensors_cache_dir is not None:
        st_cache_dir: Path | None = safetensors_cache_dir
    elif cache_dir == IR_CACHE_DIR:
        st_cache_dir = SAFETENSORS_CACHE_DIR
    elif cache_dir is not None:
        st_cache_dir = cache_dir.parent / "safetensors-meta"
    else:
        st_cache_dir = None

    cache = IRCache(maxsize=16, cache_dir=cache_dir, safetensors_cache_dir=st_cache_dir)
    perf_cache_dir: Path | None = (
        PERF_CACHE_DIR
        if cache_dir == IR_CACHE_DIR
        else (cache_dir.parent / "perf-cache" if cache_dir is not None else None)
    )
    perf_cache = PerfCache(cache_dir=perf_cache_dir)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/cache", response_model=CacheSummary)
    def get_cache() -> CacheSummary:
        return cache.list_entries()

    @app.delete("/api/cache", response_model=CacheRemoveResult)
    def delete_cache(
        target: str | None = Query(default=None),
        revision: str | None = Query(default=None),
    ) -> CacheRemoveResult:
        if target:
            return cache.remove(target, revision=revision)
        return cache.clear()

    @app.get("/api/perf/hardware", response_model=PerfMetaResponse)
    def get_perf_hardware() -> PerfMetaResponse:
        return PerfMetaResponse(
            hardware=list_hardware(),
            engines=[
                EngineSummary(
                    engine=e.engine,
                    display_name=e.display_name or e.engine,
                    version_note=e.version_note,
                )
                for e in list_engines()
            ],
        )

    def _get_or_trace_cached_ir(target: str, revision: str, fetch_safetensors_meta: bool) -> ModelIR:
        norm_target, norm_rev = normalize_model_target(target, revision)
        # Prefer exact cache key, then fallback to alternate fetch_safetensors_meta flag if cached
        for st_flag in (fetch_safetensors_meta, not fetch_safetensors_meta):
            cached = cache.get((norm_target, norm_rev, 1, 16, st_flag))
            if cached is not None:
                return cached
        try:
            ir = trace_model(
                norm_target,
                revision=norm_rev,
                batch_size=1,
                seq_len=16,
                fetch_safetensors_meta=fetch_safetensors_meta,
            )
        except Exception as exc:
            raise _format_trace_http_error(norm_target, exc)
        cache.put((norm_target, norm_rev, 1, 16, fetch_safetensors_meta), ir)
        return ir

    @app.get("/api/perf/cache", response_model=PerfCacheStats)
    def get_perf_cache() -> PerfCacheStats:
        return perf_cache.stats()

    @app.delete("/api/perf/cache", response_model=PerfCacheStats)
    def delete_perf_cache() -> PerfCacheStats:
        return perf_cache.clear()

    @app.post("/api/perf/evaluate", response_model=EvalResult)
    def post_perf_evaluate(req: PerfEvaluateRequest) -> EvalResult:
        ir = _get_or_trace_cached_ir(req.target, req.revision, req.fetch_safetensors_meta)
        try:
            pkey = PerfCache.program_key(
                ir.model.id, req.revision, ir.model.total_weight_bytes, ir.schema_version
            )
            prog = perf_cache.get_program(pkey)
            if prog is None:
                prog = lift_model_ir(ir)
                perf_cache.put_program(pkey, prog)
            cell = compile_cell(
                prog,
                phase=req.workload.phase,
                engine=req.engine,
                parallel=req.parallel,
                keep_eager_program=req.include_fusion_delta,
            )
            res = evaluate_cell(
                cell,
                req.hardware_id,
                req.workload,
                cost_model=req.cost_model,
                include_fusion_delta=req.include_fusion_delta,
            )
            if (
                req.include_fusion_delta
                and req.engine == "eager"
                and res.refusal is None
                and res.fusion_delta is None
            ):
                vllm_cell = compile_cell(
                    prog,
                    phase=req.workload.phase,
                    engine="vllm",
                    parallel=req.parallel,
                    keep_eager_program=False,
                )
                if vllm_cell.refusal is None:
                    vllm_res = evaluate_cell(
                        vllm_cell,
                        req.hardware_id,
                        req.workload,
                        cost_model=req.cost_model,
                        include_fusion_delta=False,
                    )
                    if vllm_res.refusal is None:
                        res = res.model_copy(
                            update={"fusion_delta": compute_fusion_delta(res, vllm_res)}
                        )
            return res
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/perf/sweep", response_model=SweepResult)
    def post_perf_sweep(req: PerfSweepRequest, bypass_cache: bool = Query(default=False)) -> SweepResult:
        ir = _get_or_trace_cached_ir(req.target, req.revision, req.fetch_safetensors_meta)
        try:
            pkey = PerfCache.program_key(
                ir.model.id, req.revision, ir.model.total_weight_bytes, ir.schema_version
            )
            prog = perf_cache.get_program(pkey)
            if prog is None:
                prog = lift_model_ir(ir)
                perf_cache.put_program(pkey, prog)
            hw_specs = [load_hardware(hid) for hid in req.spec.hardware_ids]
            policy = load_engine_policy(req.spec.engine)
            skey = PerfCache.sweep_key(pkey, req.spec, hw_specs, policy)
            if not bypass_cache:
                cached_sweep = perf_cache.get_sweep(skey)
                if cached_sweep is not None:
                    return cached_sweep
            result = run_sweep(prog, req.spec, hardware_specs=hw_specs, engine_policy=policy)
            perf_cache.put_sweep(skey, result)
            return result
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/presets", response_model=PresetsResponse)
    def get_presets() -> PresetsResponse:
        return PresetsResponse(
            initial_model=initial_model,
            transformers_version=transformers.__version__,
            presets=list_presets(cached_ids=cache.cached_preset_ids()),
            recent=cache.recent_models(limit=10),
        )

    @app.post("/api/models/trace", response_model=ModelIR)
    def post_trace_model(req: TraceRequest) -> ModelIR:
        norm_target, norm_rev = normalize_model_target(req.target, req.revision)
        key = (norm_target, norm_rev, req.batch_size, req.seq_len, req.fetch_safetensors_meta)
        cached = cache.get(key)
        if cached is not None:
            return cached
        try:
            ir = trace_model(
                norm_target,
                revision=norm_rev,
                batch_size=req.batch_size,
                seq_len=req.seq_len,
                fetch_safetensors_meta=req.fetch_safetensors_meta,
            )
        except Exception as exc:
            raise _format_trace_http_error(norm_target, exc)
        cache.put(key, ir)
        return ir

    @app.post("/api/models/trace/stream")
    async def post_trace_model_stream(req: TraceRequest, request: Request) -> StreamingResponse:
        norm_target, norm_rev = normalize_model_target(req.target, req.revision)
        key = (norm_target, norm_rev, req.batch_size, req.seq_len, req.fetch_safetensors_meta)

        async def event_generator() -> AsyncIterator[str]:
            cached = cache.get(key)
            if cached is not None:
                yield _format_sse(
                    "progress",
                    {
                        "phase": "cache",
                        "message": f"Loaded {cached.model.display_name} from cache",
                    },
                )
                yield _format_sse(
                    "ready",
                    {
                        "target": norm_target,
                        "revision": norm_rev,
                        "cached": True,
                    },
                )
                return

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            cancel_event = threading.Event()
            last_phase = "resolve"

            def _push(ev_name: str, payload: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (ev_name, payload))

            def _finish() -> None:
                loop.call_soon_threadsafe(queue.put_nowait, None)

            def _on_progress(ev: ProgressEvent) -> None:
                nonlocal last_phase
                last_phase = ev.phase
                _push("progress", ev.to_dict())

            def _worker() -> None:
                try:
                    ir = trace_model(
                        norm_target,
                        revision=norm_rev,
                        batch_size=req.batch_size,
                        seq_len=req.seq_len,
                        fetch_safetensors_meta=req.fetch_safetensors_meta,
                        on_progress=_on_progress,
                        cancel_event=cancel_event,
                    )
                    if cancel_event.is_set():
                        return
                    cache.put(key, ir)
                    _push(
                        "ready",
                        {
                            "target": norm_target,
                            "revision": norm_rev,
                            "cached": False,
                        },
                    )
                except TraceCancelledError:
                    return
                except Exception as exc:
                    http_exc = _format_trace_http_error(norm_target, exc)
                    _push(
                        "error",
                        {
                            "status": http_exc.status_code,
                            "detail": http_exc.detail,
                            "phase": last_phase,
                        },
                    )
                finally:
                    _finish()

            worker = threading.Thread(
                target=_worker,
                name=f"hf-trace-{norm_target[:24]}",
                daemon=True,
            )
            worker.start()

            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        return
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.2)
                    except TimeoutError:
                        continue
                    if item is None:
                        return
                    ev_name, payload = item
                    yield _format_sse(ev_name, payload)
            except (asyncio.CancelledError, GeneratorExit):
                cancel_event.set()
                raise
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/hub/search", response_model=list[HubSearchHit])
    def search_hub(
        q: str = Query(..., min_length=2),
        limit: int = Query(default=10, ge=1, le=25),
    ) -> list[HubSearchHit]:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            models = api.list_models(
                search=q,
                filter="transformers",
                sort="downloads",
                limit=limit,
            )
            return [
                HubSearchHit(
                    id=m.id,
                    downloads=int(getattr(m, "downloads", 0) or 0),
                    likes=int(getattr(m, "likes", 0) or 0),
                    pipeline_tag=getattr(m, "pipeline_tag", None),
                    library_name=getattr(m, "library_name", None),
                )
                for m in models
            ]
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Hub search unavailable: {exc}")

    # Mount static frontend bundle if present
    assets_dir = STATIC_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", response_model=None)
    @app.get("/{full_path:path}", response_model=None)
    def serve_spa(full_path: str = ""):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        index_html = STATIC_DIR / "index.html"
        if index_html.exists():
            # Serve exact static file if it exists (e.g. favicon.svg)
            candidate = STATIC_DIR / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(index_html))
        return HTMLResponse(
            "<h2>hf-explorer frontend not built yet</h2>"
            "<p>Run <code>cd frontend && npm install && npm run build</code> to bundle the UI into <code>src/hf_explorer/static/</code>.</p>",
            status_code=200,
        )

    return app
