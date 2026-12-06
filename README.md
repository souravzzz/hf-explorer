# hf-explorer

Interactive browser-based architectural X-Ray explorer for Hugging Face `transformers` models, inspired by ByHand diagrams.

## Features

- **Zero Weight Downloads & Authentic Quant/Packing**: Instantiates models on `torch.device("meta")` with authentic `config.dtype` and probes `.safetensors` JSON headers via HTTP Range requests, resolving packed sub-byte formats (`MXFP4`/`NVFP4` 2× packed in `U8`, `INT4` GPTQ/AWQ/`compressed-tensors` 8× packed in `I32`, blockwise `FP8` + scale/zero-point overhead) per tensor.
- **Verified Semantic X-Ray (`v2.0` IR)**: Traces real forward passes with `nn.Module` hooks + `TorchFunctionMode` (dual-probe prime-sized symbolic shape solving, `__setitem__`/in-place tracking, eval-mode identity elision, explicit container input/output ports, periodic repeat folding, and 6 hard IR faithfulness invariants enforced in `validate_ir()`).
- **Multi-File Bi-Directional HF Code Sync**: Links every diagram node and op to full multi-file Hugging Face call stacks (e.g. `modeling_deepseek_v3.py:219 → moe.py:415` for `grouped_mm`) with live-recomputed inline tensor shape/dtype ghosts, column-aware line clicks, and call-chain breadcrumbs.
- **HW-Independent Structural Prefill/Decode Lab**: Switch between **Prefill** (`S = prompt`) and **Decode** (`S = 1, KV = context`) with live `B / S / KV` controls, exact GEMM `M×K×N` geometry, authentic weight/KV/SSM-state bytes, pure HW-independent `FLOPs/Byte`, clickable labeled activation arrows, WASD/keyboard navigation, and CSV/JSON IR export.

## Quickstart

```bash
# Launch the local web app (opens directly on the zero-wait Architecture Catalog Launchpad)
uv run hf-explorer serve

# Or pre-load any preset, local config dir, or Hugging Face Hub repo_id
uv run hf-explorer serve deepseek-v3
uv run hf-explorer serve Qwen/Qwen3-30B-A3B

# List built-in offline architecture presets (grouped by Dense, MoE, Hybrid SSM, Encoder/Vision)
uv run hf-explorer presets

# Export a model's Unified X-Ray JSON IR from the CLI
uv run hf-explorer trace llama-3-8b -o llama3.json

# Inspect or remove local IR trace & safetensors header caches (never touches ~/.cache/huggingface)
uv run hf-explorer cache list
uv run hf-explorer cache rm Qwen/Qwen3-30B-A3B
uv run hf-explorer cache clear
```

## Cache Management

`hf-explorer` caches traced ModelIR JSON files (`~/.cache/hf-explorer/ir-cache/`) and probed safetensors HTTP headers (`~/.cache/hf-explorer/safetensors-meta/`), plus a browser `Recent & Disk-Cached` list. Partial/failed network header probes are never persisted, and upstream `~/.cache/huggingface/` is never modified.

- **UI**: Click `×` on any pill in **Recent & Disk-Cached** to evict a single model, or click **Clear cache** (two-click confirm) to purge all `hf-explorer` traces, header caches, and browser recents.
- **CLI**: `hf-explorer cache list`, `hf-explorer cache rm <target> [--revision REV]` (accepts preset IDs, `org/repo[@rev]`, HF URLs, or local paths), and `hf-explorer cache clear`.
- **API**: `GET /api/cache` to inspect entries, `DELETE /api/cache?target=<target>[&revision=<rev>]` to remove one model, or `DELETE /api/cache` to purge all.

## Development

```bash
# Run backend acceptance tests (21 modern HF architectures + safetensors header reader + server/cache)
uv run pytest

# Rebuild the React/TypeScript frontend bundle into src/hf_explorer/static/
npm --prefix frontend run build
```

## Design & Architecture Docs

- [docs/architecture-principles.md](docs/architecture-principles.md) — Core architectural laws, lessons learned from HuggingArch, and anti-patterns to avoid.
- [docs/execution-ir-and-perf-design.md](docs/execution-ir-and-perf-design.md) — `ExecutionIR`, minimal parallelism compiler seam, `vLLM` fusion/sharding policy, `B200`/`MI355X` hardware specs, pluggable SoL cost model, YAML experiment specs, and Tracer Bullet roadmap.
- [docs/ui-ux-workbench-design.md](docs/ui-ux-workbench-design.md) — Cross-tab performance profiling & Pareto exploration UI/UX architecture.
- [docs/byhand-research.md](docs/byhand-research.md) — Preserved ByHand Pro & ByHand Library (`<flowml>`) analysis for future Phase 4 (Micro Operator Matrix-Geometry Lab).
