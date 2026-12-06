"""FastAPI backend serving traced Hugging Face ModelIR JSON and the React X-Ray SPA."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .resolver import list_presets
from .schema import ModelIR, PresetSummary
from .tracer import trace_model

STATIC_DIR = Path(__file__).parent / "static"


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
    presets: list[PresetSummary]


class _IRCache:
    def __init__(self, maxsize: int = 16) -> None:
        self._data: OrderedDict[tuple[Any, ...], ModelIR] = OrderedDict()
        self._maxsize = maxsize

    def get(self, key: tuple[Any, ...]) -> ModelIR | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: tuple[Any, ...], value: ModelIR) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)


def create_app(initial_model: str | None = None) -> FastAPI:
    app = FastAPI(title="hf-explorer", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    cache = _IRCache(maxsize=16)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/presets", response_model=PresetsResponse)
    def get_presets() -> PresetsResponse:
        return PresetsResponse(initial_model=initial_model, presets=list_presets())

    @app.post("/api/models/trace", response_model=ModelIR)
    def post_trace_model(req: TraceRequest) -> ModelIR:
        key = (req.target.strip(), req.revision, req.batch_size, req.seq_len, req.fetch_safetensors_meta)
        cached = cache.get(key)
        if cached is not None:
            return cached
        try:
            ir = trace_model(
                req.target.strip(),
                revision=req.revision,
                batch_size=req.batch_size,
                seq_len=req.seq_len,
                fetch_safetensors_meta=req.fetch_safetensors_meta,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to trace '{req.target}': {type(exc).__name__}: {exc}")
        cache.put(key, ir)
        return ir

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
                direction=-1,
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
