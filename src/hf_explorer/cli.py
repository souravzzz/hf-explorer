"""Command-line interface for hf-explorer."""

from __future__ import annotations

import threading
import time
import webbrowser
from pathlib import Path

import click
import uvicorn

from .resolver import list_presets
from .server import create_app
from .tracer import trace_model


@click.group()
def main() -> None:
    """Interactive browser-based X-Ray model explorer for Hugging Face transformers."""


@main.command("serve")
@click.argument("model", required=False, default=None)
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host.")
@click.option("--port", default=8765, show_default=True, type=int, help="Bind port.")
@click.option("--no-browser", is_flag=True, help="Do not automatically open the browser.")
def serve_cmd(model: str | None, host: str, port: int, no_browser: bool) -> None:
    """Launch the local hf-explorer web app (optionally pre-loading MODEL)."""
    url = f"http://{host}:{port}"
    click.echo(f"Starting hf-explorer at {url}" + (f" (initial model: {model})" if model else ""))
    if not no_browser:
        def _open():
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    app = create_app(initial_model=model)
    uvicorn.run(app, host=host, port=port, log_level="info")


@main.command("trace")
@click.argument("model")
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None, help="Output JSON path.")
@click.option("--revision", default="main", show_default=True, help="Hub revision.")
@click.option("--batch-size", default=1, show_default=True, type=int)
@click.option("--seq-len", default=16, show_default=True, type=int)
@click.option("--no-safetensors-meta", is_flag=True, help="Skip remote safetensors header probing.")
def trace_cmd(
    model: str,
    output: Path | None,
    revision: str,
    batch_size: int,
    seq_len: int,
    no_safetensors_meta: bool,
) -> None:
    """Trace MODEL on meta device and emit the Unified X-Ray JSON IR."""
    ir = trace_model(
        model,
        revision=revision,
        batch_size=batch_size,
        seq_len=seq_len,
        fetch_safetensors_meta=not no_safetensors_meta,
    )
    payload = ir.model_dump_json(indent=2)
    if output is not None:
        output.write_text(payload, encoding="utf-8")
        click.echo(
            f"Wrote {output} ({len(ir.nodes)} nodes, {len(ir.edges)} edges, "
            f"{ir.model.total_params:,} total / {ir.model.active_params:,} active params)"
        )
    else:
        click.echo(payload)


@main.command("presets")
def presets_cmd() -> None:
    """List built-in offline Hugging Face architecture presets."""
    cat_titles = {
        "dense": "Dense Baselines",
        "moe": "Frontier Sparse MoE",
        "hybrid_ssm": "Hybrid SSM & Linear-Attention",
        "encoder_vision": "Encoders, Seq2Seq & Vision",
    }
    by_cat: dict[str, list] = {}
    for p in list_presets():
        by_cat.setdefault(p.category, []).append(p)
    for cat in ("dense", "moe", "hybrid_ssm", "encoder_vision"):
        items = by_cat.get(cat)
        if not items:
            continue
        click.echo(f"\n[{cat_titles[cat]}]")
        for p in items:
            click.echo(
                f"  {p.id:<20} {p.approx_params:<19} {p.precision:<12} {p.attention_kind:<26} {p.routing_summary}"
            )


if __name__ == "__main__":
    main()
