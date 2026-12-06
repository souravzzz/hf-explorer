# hf-explorer

Interactive browser-based architectural X-Ray explorer for Hugging Face `transformers` models, inspired by ByHand diagrams.

## Features

- **Zero Weight Downloads**: Instantiates models on `torch.device("meta")` from `AutoConfig` (supporting Hub `repo_id` with automatic `trust_remote_code`, local directories, and offline presets) and probes `.safetensors` JSON headers via HTTP Range requests for true checkpoint dtypes and shard maps.
- **Automated Semantic X-Ray**: Traces real forward passes with `nn.Module` hooks + `TorchFunctionMode` (including synthetic proxies for MoE `.nonzero()`/`torch.where()` dispatch), automatically folds sequential and periodic repeating layer groups (`DecoderLayer × 32`, `Group × 15`, `Group × 10`), detects tied weights, and renders semantic shapes (trapezoids, hexagons, inline activation plots, RoPE/Attention glyphs).
- **Bi-Directional HF Code Sync**: Links every diagram node and op directly to the authentic Hugging Face `modeling_*.py` source in CodeMirror 6 with live-recomputed inline tensor shape ghosts. Clicking a code line automatically expands collapsed ancestor blocks and centers the matching op.
- **Prefill vs. Decode What-If Lab**: Switch between **Prefill** (`S = prompt`) and **Decode** (`S = 1, KV = context`) with live `B / S / KV / dtype` controls, arithmetic intensity (`Compute` vs `Mem-bound`), and X-Ray node overlays (`Family`, `Params`, `FLOPs`, `KV Cache`, `Dtype`).

## Quickstart

```bash
# Launch the local web app (defaults to Qwen4 35B-A3B preset)
uv run hf-explorer serve

# Or pre-load any preset, local config dir, or Hugging Face Hub repo_id
uv run hf-explorer serve deepseek-v3
uv run hf-explorer serve Qwen/Qwen3-30B-A3B

# List built-in offline architecture presets
uv run hf-explorer presets

# Export a model's Unified X-Ray JSON IR from the CLI
uv run hf-explorer trace llama-3-8b -o llama3.json
```

## Development

```bash
# Run backend acceptance tests (8 modern HF architectures + safetensors header reader)
uv run pytest

# Rebuild the React/TypeScript frontend bundle into src/hf_explorer/static/
npm --prefix frontend run build
```

See [docs/byhand-research.md](docs/byhand-research.md) for preserved ByHand Pro & ByHand Library (`<flowml>`) analysis for future Phase 4 (Micro Operator Matrix-Geometry Lab).
