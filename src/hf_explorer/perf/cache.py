"""Separate content-addressed cache for lifted ExecutionPrograms & SweepResults.

Strictly independent from IRCache (~/.cache/hf-explorer/ir-cache/) and safetensors-meta:
- Content key hashes (model_ir_identity, perf_schema_rev, engine_policy_json, hw_specs_json, sweep_spec_json)
  so any edit to hw_profiles/*.yaml, engines/*.yaml, or sweep parameters auto-invalidates cleanly.
- Supports independent purge (`PerfCache.clear()` / `DELETE /api/perf/cache`) without touching traced ModelIRs.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .engine_policy import EnginePolicy
from .hardware import HardwareSpec
from .ir import ExecutionProgram
from .sweep import SweepResult, SweepSpec

PERF_CACHE_DIR = Path.home() / ".cache" / "hf-explorer" / "perf-cache"
PERF_CACHE_SCHEMA_REV = "1.0"


class PerfCacheStats(BaseModel):
    program_entries: int = 0
    sweep_mem_entries: int = 0
    sweep_disk_entries: int = 0
    disk_bytes: int = 0


def _stable_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PerfCache:
    """Two-tier (in-memory LRU + optional disk JSON) cache for perf sweeps and lifted programs."""

    def __init__(
        self,
        *,
        max_programs: int = 16,
        max_sweeps: int = 64,
        cache_dir: Path | None = PERF_CACHE_DIR,
    ) -> None:
        self._lock = threading.Lock()
        self._max_programs = max(1, max_programs)
        self._max_sweeps = max(1, max_sweeps)
        self._cache_dir = cache_dir
        self._programs: OrderedDict[str, ExecutionProgram] = OrderedDict()
        self._sweeps: OrderedDict[str, SweepResult] = OrderedDict()

    @staticmethod
    def program_key(
        model_id: str,
        revision: str,
        total_weight_bytes: int,
        ir_schema_version: str,
    ) -> str:
        return _stable_digest(
            {
                "rev": PERF_CACHE_SCHEMA_REV,
                "model_id": model_id,
                "revision": revision,
                "total_weight_bytes": total_weight_bytes,
                "ir_schema": ir_schema_version,
            }
        )

    @staticmethod
    def sweep_key(
        prog_key: str,
        spec: SweepSpec,
        hw_specs: list[HardwareSpec],
        policy: EnginePolicy,
    ) -> str:
        return _stable_digest(
            {
                "rev": PERF_CACHE_SCHEMA_REV,
                "prog_key": prog_key,
                "spec": spec.model_dump(mode="json"),
                "hw": [h.model_dump(mode="json") for h in hw_specs],
                "policy": policy.model_dump(mode="json"),
            }
        )

    def get_program(self, key: str) -> ExecutionProgram | None:
        with self._lock:
            prog = self._programs.get(key)
            if prog is not None:
                self._programs.move_to_end(key)
            return prog

    def put_program(self, key: str, program: ExecutionProgram) -> None:
        with self._lock:
            self._programs[key] = program
            self._programs.move_to_end(key)
            while len(self._programs) > self._max_programs:
                self._programs.popitem(last=False)

    def _disk_path(self, key: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"sweep_{key[:24]}.json"

    def get_sweep(self, key: str) -> SweepResult | None:
        with self._lock:
            res = self._sweeps.get(key)
            if res is not None:
                self._sweeps.move_to_end(key)
                return res

        path = self._disk_path(key)
        if path is not None and path.exists():
            try:
                loaded = SweepResult.model_validate_json(path.read_text(encoding="utf-8"))
                with self._lock:
                    self._sweeps[key] = loaded
                    self._sweeps.move_to_end(key)
                    while len(self._sweeps) > self._max_sweeps:
                        self._sweeps.popitem(last=False)
                return loaded
            except Exception:
                # Corrupt or schema-drifted cache file: ignore and re-compute
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        return None

    def put_sweep(self, key: str, result: SweepResult) -> None:
        with self._lock:
            self._sweeps[key] = result
            self._sweeps.move_to_end(key)
            while len(self._sweeps) > self._max_sweeps:
                self._sweeps.popitem(last=False)

        path = self._disk_path(key)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(result.model_dump_json(), encoding="utf-8")
                tmp.replace(path)
            except OSError:
                pass

    def stats(self) -> PerfCacheStats:
        with self._lock:
            p_cnt = len(self._programs)
            s_mem = len(self._sweeps)
        disk_files = list(self._cache_dir.glob("sweep_*.json")) if (self._cache_dir and self._cache_dir.exists()) else []
        disk_bytes = sum(f.stat().st_size for f in disk_files if f.exists())
        return PerfCacheStats(
            program_entries=p_cnt,
            sweep_mem_entries=s_mem,
            sweep_disk_entries=len(disk_files),
            disk_bytes=disk_bytes,
        )

    def clear(self) -> PerfCacheStats:
        before = self.stats()
        with self._lock:
            self._programs.clear()
            self._sweeps.clear()
        if self._cache_dir and self._cache_dir.exists():
            for f in self._cache_dir.glob("sweep_*.json"):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
        return before
