"""Cache management for hf-explorer's owned local caches.

Scope is strictly limited to caches owned by hf-explorer:
- Traced Model IR cache (in-memory LRU + `~/.cache/hf-explorer/ir-cache`)
- Safetensors HTTP header metadata cache (`~/.cache/hf-explorer/safetensors-meta`)

Upstream Hugging Face Hub cache (`~/.cache/huggingface`) is never touched.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import transformers
from pydantic import BaseModel, Field

from .resolver import normalize_model_target
from .safetensors_meta import (
    CACHE_DIR as SAFETENSORS_CACHE_DIR,
)
from .safetensors_meta import safetensors_cache_filename
from .schema import ModelIR

IR_CACHE_DIR = Path.home() / ".cache" / "hf-explorer" / "ir-cache"
IR_CACHE_SCHEMA_REV = "2.1"

_EXPLICIT_MAIN_URL_RE = re.compile(r"/(?:tree|blob|resolve|raw)/main(?:/|$)")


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


class CacheEntrySummary(BaseModel):
    target: str
    revision: str = "main"
    display_name: str
    source_kind: str = "preset"
    ir_count: int = 0
    ir_bytes: int = 0
    safetensors_cached: bool = False
    safetensors_bytes: int = 0
    total_bytes: int = 0
    updated_at: float = 0.0


class CacheSummary(BaseModel):
    ir_cache_dir: str | None = None
    safetensors_cache_dir: str | None = None
    ir_entries: int = 0
    safetensors_entries: int = 0
    total_bytes: int = 0
    entries: list[CacheEntrySummary] = Field(default_factory=list)


class CacheRemoveResult(BaseModel):
    removed_ir: int = 0
    removed_safetensors: int = 0
    freed_bytes: int = 0


def _safe_file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _unlink_with_size(path: Path) -> int:
    size = _safe_file_size(path)
    try:
        path.unlink(missing_ok=True)
        return size
    except OSError:
        return 0


def _normalize_removal_target(target: str, revision: str | None) -> tuple[str, str | None]:
    """Normalize a removal target while preserving whether revision was explicitly specified."""
    if revision is not None and revision.strip():
        return normalize_model_target(target, revision)
    raw = target.strip()
    norm_target, norm_rev = normalize_model_target(raw, "main")
    if norm_rev != "main":
        return norm_target, norm_rev
    if (
        (not raw.startswith(("/", "~", ".")) and raw.endswith("@main"))
        or _EXPLICIT_MAIN_URL_RE.search(raw) is not None
    ):
        return norm_target, "main"
    return norm_target, None


def _parse_safetensors_identity(path: Path) -> tuple[str, str] | None:
    """Return `(repo_id, revision)` for a safetensors header cache file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            repo = data.get("repo_id")
            rev = data.get("revision")
            if isinstance(repo, str) and repo:
                return repo, str(rev or "main")
            summary = data.get("summary")
            if isinstance(summary, dict):
                src = summary.get("source")
                if isinstance(src, str) and src.startswith("hf://"):
                    repo_from_src = src.removeprefix("hf://")
                    prefix = f"{repo_from_src.replace('/', '__')}__"
                    if path.stem.startswith(prefix):
                        rev_part = path.stem[len(prefix) :].replace("__", "/") or "main"
                        return repo_from_src, rev_part
                    return repo_from_src, "main"
    except Exception:
        pass

    parts = path.stem.split("__")
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    return None


_UNSET: Any = object()


class IRCache:
    """Two-tier LRU (in-memory + disk JSON) for ModelIR plus safetensors header cache management."""

    def __init__(
        self,
        maxsize: int = 16,
        cache_dir: Path | None = _UNSET,
        safetensors_cache_dir: Path | None = _UNSET,
    ) -> None:
        resolved_ir_dir = IR_CACHE_DIR if cache_dir is _UNSET else cache_dir
        resolved_st_dir = (
            SAFETENSORS_CACHE_DIR if safetensors_cache_dir is _UNSET else safetensors_cache_dir
        )
        self._data: OrderedDict[tuple[Any, ...], ModelIR] = OrderedDict()
        self._maxsize = maxsize
        self._cache_dir = resolved_ir_dir
        self._safetensors_cache_dir = resolved_st_dir
        self._index_path = (resolved_ir_dir / "index.json") if resolved_ir_dir is not None else None
        self._index: dict[str, dict[str, Any]] = self._load_index()

    def _key_hash(self, key: tuple[Any, ...]) -> str:
        payload = json.dumps(
            [*key, transformers.__version__, IR_CACHE_SCHEMA_REV],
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
                and entry.get("schema_rev") == IR_CACHE_SCHEMA_REV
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
                or entry.get("schema_rev") != IR_CACHE_SCHEMA_REV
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
            # Self-heal corrupt or truncated IR cache file
            _unlink_with_size(fp)
            if h in self._index:
                self._index.pop(h, None)
                self._save_index()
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
            "schema_rev": IR_CACHE_SCHEMA_REV,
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

    def list_entries(self) -> CacheSummary:
        """Return a unified summary of cached ModelIR traces and safetensors header files."""
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        ir_file_count = 0
        st_file_count = 0

        # 1. Model IR disk cache entries
        if self._cache_dir is not None:
            for h, entry in self._index.items():
                t = entry.get("target")
                if not isinstance(t, str):
                    continue
                fp = self._cache_dir / f"{entry.get('hash') or h}.json"
                if not fp.exists():
                    continue
                rev = str(entry.get("revision") or "main")
                size = _safe_file_size(fp)
                ir_file_count += 1
                k = (t, rev)
                row = grouped.setdefault(
                    k,
                    {
                        "target": t,
                        "revision": rev,
                        "display_name": str(entry.get("display_name") or t),
                        "source_kind": str(entry.get("source_kind") or "preset"),
                        "ir_count": 0,
                        "ir_bytes": 0,
                        "safetensors_cached": False,
                        "safetensors_bytes": 0,
                        "updated_at": 0.0,
                    },
                )
                row["ir_count"] += 1
                row["ir_bytes"] += size
                row["updated_at"] = max(row["updated_at"], float(entry.get("updated_at") or 0.0))
        else:
            for key, ir in self._data.items():
                t = str(key[0])
                rev = str(key[1]) if len(key) > 1 else "main"
                ir_file_count += 1
                k = (t, rev)
                row = grouped.setdefault(
                    k,
                    {
                        "target": t,
                        "revision": rev,
                        "display_name": ir.model.display_name,
                        "source_kind": ir.model.source_kind,
                        "ir_count": 0,
                        "ir_bytes": 0,
                        "safetensors_cached": False,
                        "safetensors_bytes": 0,
                        "updated_at": time.time(),
                    },
                )
                row["ir_count"] += 1

        # 2. Safetensors HTTP header cache entries
        if self._safetensors_cache_dir is not None and self._safetensors_cache_dir.exists():
            for fp in sorted(self._safetensors_cache_dir.glob("*.json")):
                if not fp.is_file():
                    continue
                ident = _parse_safetensors_identity(fp)
                if ident is None:
                    continue
                repo_id, rev = ident
                size = _safe_file_size(fp)
                st_file_count += 1
                try:
                    mtime = fp.stat().st_mtime
                except OSError:
                    mtime = 0.0
                k = (repo_id, rev)
                row = grouped.setdefault(
                    k,
                    {
                        "target": repo_id,
                        "revision": rev,
                        "display_name": repo_id.split("/")[-1],
                        "source_kind": "hub",
                        "ir_count": 0,
                        "ir_bytes": 0,
                        "safetensors_cached": False,
                        "safetensors_bytes": 0,
                        "updated_at": mtime,
                    },
                )
                row["safetensors_cached"] = True
                row["safetensors_bytes"] += size
                row["updated_at"] = max(row["updated_at"], mtime)

        entries = [
            CacheEntrySummary(
                target=r["target"],
                revision=r["revision"],
                display_name=r["display_name"],
                source_kind=r["source_kind"],
                ir_count=r["ir_count"],
                ir_bytes=r["ir_bytes"],
                safetensors_cached=r["safetensors_cached"],
                safetensors_bytes=r["safetensors_bytes"],
                total_bytes=r["ir_bytes"] + r["safetensors_bytes"],
                updated_at=r["updated_at"],
            )
            for r in sorted(grouped.values(), key=lambda x: x["updated_at"], reverse=True)
        ]

        total_bytes = sum(e.total_bytes for e in entries)
        return CacheSummary(
            ir_cache_dir=str(self._cache_dir) if self._cache_dir is not None else None,
            safetensors_cache_dir=(
                str(self._safetensors_cache_dir) if self._safetensors_cache_dir is not None else None
            ),
            ir_entries=ir_file_count,
            safetensors_entries=st_file_count,
            total_bytes=total_bytes,
            entries=entries,
        )

    def remove(self, target: str, revision: str | None = None) -> CacheRemoveResult:
        """Remove a specific model's IR traces (memory + disk) and safetensors header cache."""
        norm_target, target_rev = _normalize_removal_target(target, revision)
        removed_ir = 0
        removed_st = 0
        freed_bytes = 0

        def _matches(t: Any, rev: Any) -> bool:
            if str(t) != norm_target:
                return False
            return target_rev is None or str(rev or "main") == target_rev

        # 1. Evict from in-memory LRU
        mem_keys = [k for k in self._data if len(k) >= 2 and _matches(k[0], k[1])]
        for k in mem_keys:
            self._data.pop(k, None)

        # 2. Remove from IR disk cache + index
        removed_disk_ir = 0
        stale_hashes = [
            h
            for h, entry in self._index.items()
            if _matches(entry.get("target"), entry.get("revision", "main"))
        ]
        for h in stale_hashes:
            entry = self._index.pop(h, None)
            if self._cache_dir is not None and entry is not None:
                fname = f"{entry.get('hash') or h}.json"
                fp = self._cache_dir / fname
                if fp.exists():
                    freed_bytes += _unlink_with_size(fp)
                    removed_disk_ir += 1
                tmp = self._cache_dir / f"{fname}.tmp"
                if tmp.exists():
                    freed_bytes += _unlink_with_size(tmp)
        if stale_hashes:
            self._save_index()

        removed_ir = max(len(mem_keys), removed_disk_ir)

        # 3. Remove from safetensors header cache
        if self._safetensors_cache_dir is not None and self._safetensors_cache_dir.exists():
            removed_paths: set[Path] = set()
            if target_rev is not None:
                exact = self._safetensors_cache_dir / safetensors_cache_filename(norm_target, target_rev)
                if exact.exists() and exact.is_file():
                    freed_bytes += _unlink_with_size(exact)
                    removed_st += 1
                    removed_paths.add(exact)
                exact_tmp = exact.with_suffix(".json.tmp")
                if exact_tmp.exists():
                    freed_bytes += _unlink_with_size(exact_tmp)
            for fp in list(self._safetensors_cache_dir.glob("*.json")):
                if fp in removed_paths or not fp.is_file():
                    continue
                ident = _parse_safetensors_identity(fp)
                if ident is not None and _matches(ident[0], ident[1]):
                    freed_bytes += _unlink_with_size(fp)
                    removed_st += 1
                    removed_paths.add(fp)
                    tmp = fp.with_suffix(".json.tmp")
                    if tmp.exists():
                        freed_bytes += _unlink_with_size(tmp)

        return CacheRemoveResult(
            removed_ir=removed_ir,
            removed_safetensors=removed_st,
            freed_bytes=freed_bytes,
        )

    def clear(self) -> CacheRemoveResult:
        """Purge all hf-explorer IR traces (memory + disk) and safetensors header caches."""
        mem_count = len(self._data)
        self._data.clear()
        self._index.clear()

        disk_ir_count = 0
        removed_st = 0
        freed_bytes = 0

        if self._cache_dir is not None and self._cache_dir.exists():
            for fp in list(self._cache_dir.iterdir()):
                if not fp.is_file():
                    continue
                if fp.name.endswith(".json") or fp.name.endswith(".tmp"):
                    is_ir_data = fp.name.endswith(".json") and fp.name != "index.json"
                    freed_bytes += _unlink_with_size(fp)
                    if is_ir_data:
                        disk_ir_count += 1

        if self._safetensors_cache_dir is not None and self._safetensors_cache_dir.exists():
            for fp in list(self._safetensors_cache_dir.iterdir()):
                if not fp.is_file():
                    continue
                if fp.name.endswith(".json") or fp.name.endswith(".tmp"):
                    is_st_data = fp.name.endswith(".json")
                    freed_bytes += _unlink_with_size(fp)
                    if is_st_data:
                        removed_st += 1

        return CacheRemoveResult(
            removed_ir=max(mem_count, disk_ir_count),
            removed_safetensors=removed_st,
            freed_bytes=freed_bytes,
        )
