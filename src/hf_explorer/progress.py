"""Progress event primitives and cooperative cancellation for long-running model traces."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

ProgressPhase = Literal[
    "cache",
    "resolve",
    "safetensors",
    "trace",
    "lift",
    "validate",
    "ready",
]


class TraceCancelledError(RuntimeError):
    """Raised cooperatively when a client disconnects or aborts an in-flight trace."""


@dataclass(frozen=True)
class ProgressEvent:
    phase: ProgressPhase
    message: str
    current: int | None = None
    total: int | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


ProgressCallback = Callable[[ProgressEvent], None]


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TraceCancelledError("Trace cancelled by client")


def emit_progress(
    on_progress: ProgressCallback | None,
    phase: ProgressPhase,
    message: str,
    *,
    current: int | None = None,
    total: int | None = None,
    detail: str | None = None,
) -> None:
    if on_progress is None:
        return
    try:
        on_progress(
            ProgressEvent(
                phase=phase,
                message=message,
                current=current,
                total=total,
                detail=detail,
            )
        )
    except TraceCancelledError:
        raise
    except Exception:
        pass
