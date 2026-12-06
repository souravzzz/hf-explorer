"""FastAPI backend serving traced Hugging Face ModelIR JSON and the React X-Ray SPA."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import transformers
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .progress import ProgressEvent, TraceCancelledError
from .resolver import list_presets, normalize_model_target
from .schema import ModelIR, PresetSummary
from .tracer import trace_model

STATIC_DIR = Path(__file__).parent / "static"
IR_CACHE_DIR = Path.home() / ".cache" / "hf-explorer" / "ir-cache"
_IR_CACHE_SCHEMA_REV = "2.1"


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


class RecentModelSummary(BaseModel):
    target: str
    revision: str = "main"
    display_name: str
    source_kind: str = "preset"
    total_params: int = 0
    active_params: int = 0
    weight_dtype_summary: str = ""
    fetch_safetensors_meta: bool = True
    updated_at: float = 0.0


class PresetsResponse(BaseModel):
    initial_model: str | None = None
    transformers_version: str = transformers.__version__
    presets: list[PresetSummary]
    recent: list[RecentModelSummary] = Field(default_factory=list)


class _IRCache:
    """Two-tier LRU (in-memory + persistent JSON disk cache in `~/.cache/hf-explorer/ir-cache`)."""

    def __init__(self, maxsize: int = 16, cache_dir: Path | None = IR_CACHE_DIR) -> None:
        self._data: OrderedDict[tuple[Any, ...], ModelIR] = OrderedDict()
        self._maxsize = maxsize
        self._cache_dir = cache_dir
        self._index_path = (cache_dir / "index.json") if cache_dir is not None else None
        self._index: dict[str, dict[str, Any]] = self._load_index()

    def _key_hash(self, key: tuple[Any, ...]) -> str:
        payload = json.dumps(
            [*key, transformers.__version__, _IR_CACHE_SCHEMA_REV],
            sort_keys=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if self._index_path is None or not self._index_path.exists():
            return {}
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
        return {}

    def _save_index(self) -> None:
        if self._index_path is None or self._cache_dir is None:
            return
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._index_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._index, indent=2), encoding="utf-8")
            tmp.replace(self._index_path)
        except Exception:
            pass

    def cached_preset_ids(self) -> set[str]:
        ids: set[str] = set()
        for entry in self._index.values():
            if (
                entry.get("source_kind") == "preset"
                and entry.get("transformers_version") == transformers.__version__
                and entry.get("schema_rev") == _IR_CACHE_SCHEMA_REV
                and isinstance(entry.get("target"), str)
                and self._cache_dir is not None
                and (self._cache_dir / f"{entry.get('hash')}.json").exists()
            ):
                ids.add(entry["target"])
        for key in self._data:
            if isinstance(key[0], str):
                ids.add(key[0])
        return ids

    def recent_models(self, limit: int = 10) -> list[RecentModelSummary]:
        by_target: dict[tuple[str, str], dict[str, Any]] = {}
        for entry in self._index.values():
            if (
                entry.get("transformers_version") != transformers.__version__
                or entry.get("schema_rev") != _IR_CACHE_SCHEMA_REV
            ):
                continue
            t = entry.get("target")
            rev = entry.get("revision", "main")
            if not isinstance(t, str):
                continue
            if self._cache_dir is not None and not (self._cache_dir / f"{entry.get('hash')}.json").exists():
                continue
            k = (t, str(rev))
            if k not in by_target or float(entry.get("updated_at", 0)) > float(by_target[k].get("updated_at", 0)):
                by_target[k] = entry
        ordered = sorted(by_target.values(), key=lambda x: float(x.get("updated_at", 0)), reverse=True)
        out: list[RecentModelSummary] = []
        for e in ordered[:limit]:
            out.append(
                RecentModelSummary(
                    target=str(e["target"]),
                    revision=str(e.get("revision", "main")),
                    display_name=str(e.get("display_name") or e["target"]),
                    source_kind=str(e.get("source_kind") or "preset"),
                    total_params=int(e.get("total_params") or 0),
                    active_params=int(e.get("active_params") or 0),
                    weight_dtype_summary=str(e.get("weight_dtype_summary") or ""),
                    fetch_safetensors_meta=bool(e.get("fetch_safetensors_meta", True)),
                    updated_at=float(e.get("updated_at") or 0.0),
                )
            )
        return out

    def get(self, key: tuple[Any, ...]) -> ModelIR | None:
        if key in self._data:
            self._data.move_to_end(key)
            self._touch_index(key)
            return self._data[key]
        if self._cache_dir is None:
            return None
        h = self._key_hash(key)
        fp = self._cache_dir / f"{h}.json"
        if not fp.exists():
            return None
        try:
            ir = ModelIR.model_validate_json(fp.read_text(encoding="utf-8"))
        except Exception:
            return None
        self._data[key] = ir
        self._data.move_to_end(key)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)
        self._touch_index(key, ir=ir)
        return ir

    def _touch_index(self, key: tuple[Any, ...], ir: ModelIR | None = None) -> None:
        h = self._key_hash(key)
        entry = self._index.get(h)
        if entry is not None:
            entry["updated_at"] = time.time()
            self._save_index()
        elif ir is not None:
            self._record_index(key, ir)

    def _record_index(self, key: tuple[Any, ...], ir: ModelIR) -> None:
        h = self._key_hash(key)
        target, revision, _b, _s, fetch_st = key
        self._index[h] = {
            "hash": h,
            "target": target,
            "revision": revision,
            "display_name": ir.model.display_name,
            "source_kind": ir.model.source_kind,
            "total_params": ir.model.total_params,
            "active_params": ir.model.active_params,
            "weight_dtype_summary": ir.model.weight_dtype_summary,
            "fetch_safetensors_meta": bool(fetch_st),
            "transformers_version": transformers.__version__,
            "schema_rev": _IR_CACHE_SCHEMA_REV,
            "updated_at": time.time(),
        }
        self._save_index()

    def put(self, key: tuple[Any, ...], value: ModelIR) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)
        if self._cache_dir is not None:
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                h = self._key_hash(key)
                fp = self._cache_dir / f"{h}.json"
                tmp = self._cache_dir / f"{h}.json.tmp"
                tmp.write_text(value.model_dump_json(), encoding="utf-8")
                tmp.replace(fp)
                self._record_index(key, value)
            except Exception:
                pass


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


def create_app(initial_model: str | None = None, cache_dir: Path | None = IR_CACHE_DIR) -> FastAPI:
    app = FastAPI(title="hf-explorer", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    cache = _IRCache(maxsize=16, cache_dir=cache_dir)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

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
