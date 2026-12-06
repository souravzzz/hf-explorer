# Architecture Principles, Lessons Learned & Anti-Patterns

> Living engineering constitution for evolving `hf-explorer` into an end-to-end analytical performance modeling and projection platform.
> Distilled from our deep architectural analysis of `HuggingArch` and grounded in `hf-explorer`'s own zero-download tracing foundation.

---

## 1. Core Architectural Laws (Non-Negotiable Invariants)

### Law 1 — Strict Two-IR Separation (`ModelIR` vs. `ExecutionIR`)
- **`ModelIR` (`src/hf_explorer/schema.py`, IR-0)** is the **immutable, hardware-agnostic, engine-agnostic ground-truth trace** produced by `meta`-device forward tracing + HTTP Range safetensors header probing. It must continue passing all 13 `validate_ir()` invariants unchanged.
- **`ExecutionIR` (`src/hf_explorer/perf/ir.py`, IR-1)** is a **derived, lowerable analytical graph** built deterministically from a cached `ModelIR`. All deployment transforms (precision overrides, sharding, collective insertion, cast hoisting, runtime fusion, and cost attachment) operate exclusively on `ExecutionIR`.
- **Never** mutate `ModelIR` during performance analysis, and **never** add hardware, parallelism, fusion, or latency fields to `ModelIR` / `GraphNode`.

### Law 2 — Unidirectional Dependency Boundary
Data flows strictly one way:

```
tracer/ (ModelIR)  ──▶  perf/ (ExecutionIR, Lowering, Cost, Sweep)  ──▶  cli.py / server.py / frontend/
```

- `perf/` consumes `ModelIR` as a pure data object and **must never import `torch` or `transformers`**, never re-run model tracing, and never re-fetch Hugging Face Hub metadata.
- `server.py`, `cli.py`, and `frontend/` **must never re-implement roofline, sharding, collective, or fusion math**—they read projections produced by the shared `perf/` substrate.
- Enforce this mechanically with a lightweight pytest import-boundary check (`tests/test_perf_boundaries.py`).

### Law 3 — Separate Capability, Placement, and Execution Degrees
Never collapse what a model *can* shard with how a runtime *chooses* to shard it:

1. **Model Lifter (`ModelIR → ExecutionIR`)** owns **Capability**: assigns semantic `OpRole`s (`attn_qkv`, `attn_indexer`, `moe_gate_up`, …) and formal shardable axes (`H`, `Hkv`, `F`, `Fe`, `E`, `V`). It makes **zero** engine-specific placement decisions.
2. **Engine Policy (`engines/<engine>.yaml`)** owns **Placement & Fusion**: maps roles to default sharding rules (`attn_qkv → col_parallel(tp_attn)`), declares narrow model-family exceptions (e.g., `deepseek_v3` replicates `attn_indexer` while `deepseek_v4` TP-shards it), and declares fusion patterns.
3. **User / CLI / YAML Experiment Spec** owns **Degrees & Overrides**: sets `(tp, ep, pp, dp_attn, dp_replicas, sp)` and optional explicit role overrides (`--shard-override` / `shard_overrides:`) for what-if exploration.

### Law 4 — Canonical Pass Ordering (`Lift → Precision → Parallelism/Comm → Cast → Fusion → Boundary Traffic → Cost`)
- **Insert collectives *before* fusion.** Making collectives first-class `ExecOp(kind="comm")` nodes prior to fusion lets patterns like `allreduce_fused_rmsnorm` match uniformly without special cases.
- **Hoist activation casts *after* collectives and *before* fusion** (when cast support is added), so EP `AllToAll` exchanges automatically carry narrow FP8/FP4 payloads and fused norms can absorb trailing quantization casts.
- **Derive HBM activation traffic from post-fusion graph boundaries.** Compute activation read/write bytes from tensors crossing *live edges* of the rewritten graph—never compute eager traffic and try to subtract eliminated intermediates. Fusion savings (`pre_fusion - post_fusion`) become exact by construction.

### Law 5 — Three Distinct Node Identities
Keep three identities strictly decoupled so UI polish never breaks lowering or cost rollup:
1. `origin_node_ids: tuple[str, ...]` — back-references into `ModelIR` (`GraphNode.id`) for X-Ray highlighting and HF `modeling_*.py` source sync.
2. `exec_op_id: str` — stable structural key used by sharding, fusion, cost maps, and diffs.
3. `display_label: str` — human-readable UI label only; never parsed by compiler passes.

### Law 6 — Columnar Pass Outputs (No God-Object `ExecOp`)
Keep `ExecOp` lean (topology, role, typed shapes, weight/cache refs). Store pass-derived state in separate pass-owned maps keyed by `exec_op_id`:
- `ShardPlan: dict[OpId, ShardAssignment]`
- `FusionMap: dict[OpId, FusionRecord]`
- `CostTable: dict[OpId, OpCost]`

This keeps each pass testable in isolation and prevents `ExecOp` from turning into a 50-field monolith.

### Law 7 — Cell-vs-Point Separation for Sweeps
- **Cell** (lowered once): Everything that changes the graph structure or operator shapes' algebraic form—`(model_ir, engine, hardware_env, parallel_config, precision_override)`.
- **Point** (evaluated cheaply, µs): Workload counts `(phase, batch_size, seq_len, kv_len, prefix_len, output_tokens)` and numeric hardware rates `(peak_tflops, hbm_bw, comm_bw, launch_floor)`.
- Compiling a lowered `CellPlan` once and evaluating hundreds of workload points against it makes interactive Pareto sweeps instantaneous without re-lowering graphs.

### Law 8 — Fail-Closed Diagnostics & Structured Refusals
- Never silently return `0 FLOPs`, `0 bytes`, or silently drop an infeasible sweep point.
- Every infeasibility returns a typed `Refusal(code, message, details)`—e.g. `weight_oom` (with exact `deficit_bytes`), `kv_oom`, `head_indivisible`, `expert_indivisible`, `unsupported_dtype`, `unmodeled_op`.
- Unmodeled or approximated ops emit explicit `AssumptionWarning`s visible in both CLI output and UI tooltips.

### Law 9 — Vendor-Agnostic Hardware Substrate from Day 1
Starting MVP with **NVIDIA B200** and **AMD MI355X** is an intentional architectural forcing function:
- Core passes must never branch on `"nvlink"`, `"nvls"`, `"cuda"`, or `"compute_capability"`.
- Model hardware via vendor-neutral primitives: `peak_tflops: dict[str, float]`, `hbm_gb`, `hbm_bw_gbps`, `scale_up_bw_gbps`, `scale_up_domain_size`, `in_network_reduction: bool`, `scale_out_bw_gbps`, `intra_hop_latency_us`, `inter_hop_latency_us`, `launch_floor_us`, `arch_family`.

### Law 10 — Conservation & Perturbation Verification Discipline
Every performance pass must be guarded by automated invariants in `pytest`:
- **Conservation (Class B)**: `sum(op.flops) == stage.flops`, `sum(op.weight_bytes) == rank_resident_weight_bytes`, post-fusion HBM activation bytes $\le$ pre-fusion HBM activation bytes, total MoE wire bytes conserved across intra/inter-node split.
- **Perturbation (Class C)**: Doubling `B → 2B` doubles linear/attention FLOPs exactly `2×`; sliding-window KV bytes cap cleanly at `kv_window_size`; SSM/DeltaNet state bytes stay invariant to `kv_len`; increasing `TP` reduces per-rank weights monotonically while adding expected collective volume; `S_prefix → S_in` reduces prefill compute monotonically.
- **Formula-Number Identity**: Display formula strings and evaluated numbers must come from the same calculation record so tooltips can never drift from displayed values.

### Law 11 — Separate Trace Cache (`IRCache`) vs. Content-Addressed Perf Cache (`PerfCache`)
- **Never couple perf sweeps into model import/trace.** Tracing (`ModelIR`, Layer 0) is HW/engine-invariant and persisted in `~/.cache/hf-explorer/ir-cache/`.
- **Keep `PerfCache` strictly separate (`~/.cache/hf-explorer/perf-cache/`):**
  - Caches lifted `ExecutionProgram`s in memory and compact `SweepResult` JSONs on disk (never giant per-op tables for every sweep point; full single-point `EvalResult` computes in milliseconds on demand).
  - Keys hash `(ir_identity, perf_schema_rev, hw_yamls_json, engine_policy_json, sweep_spec_json)` so editing `b200.yaml` or `vllm.yaml` auto-invalidates stale sweeps with 100% determinism and reproducibility.
  - Exposes independent purge (`DELETE /api/perf/cache`) and `?bypass_cache=true` re-eval without touching traced `ModelIR`s or safetensors headers.
  - Durable what-if analyses are saved as diffable **YAML Experiment Specs** (`hf-explorer run exp.yaml`), while interactive browser sessions persist via URL params + pinned local configs.

---

## 2. High-Leverage Techniques Borrowed from HuggingArch

| Technique | Why It Works So Well | How `hf-explorer` Adopts It |
|---|---|---|
| **Cell-vs-Point Sweep Separation** | Separates graph lowering (ms) from workload/SKU pricing (µs), enabling interactive sweeps. | `CellPlan` compiled once per `(model, parallel, engine, hw_env)`, evaluated across `(B, S, KV, prefix)` grids. |
| **Post-Fusion Boundary `Traffic`** | Eliminates fragile "subtract fused intermediate" logic; fusion savings are exact by construction. | Compute activation HBM I/O strictly from live tensors entering/leaving post-fusion `ExecOp`s. |
| **4-Bound Per-Op Roofline** | `max(t_compute, t_memory, t_comm, t_launch)` summed per op prevents compute-heavy GEMMs from hiding memory-bound norms or comm-bound collectives. | MVP `SimpleSolRoofline` behind the pluggable `OpCostModel` Protocol. |
| **Post-Fusion DAG Liveness Peak** | Automatically eliminates FlashAttention's $O(S^2)$ score matrix from prefill activation peak memory. | Run topological liveness over post-fusion `StageBlock` DAGs for `max_prefill_batch`. |
| **Comm-Before-Fusion Ordering** | Lets `AllReduce + Add + RMSNorm` fuse with the exact same matcher as `Add + RMSNorm`. | `ParallelismCompiler` runs before `FusionPass`. |
| **Structured Sweep Refusals** | Users learn *why* a configuration isn't on the Pareto frontier (OOM cliff, indivisible heads/experts, missing FP4 peak). | Every sweep cell emits either `SweepPoint`s or a typed `Refusal`. |
| **Source-Anchored Engine Rules** | Pinning engine sharding/fusion rules to concrete upstream commits/files makes model assumptions auditable by runtime devs. | Optional `source_anchor` metadata on rules in `engines/vllm.yaml` (paired with `hf-explorer`'s live HF `modeling_*.py` source links). |
| **Three-Axis Attention Abstraction** | Separating (1) compute pairs, (2) KV storage law, and (3) KV read cardinality unifies MHA, GQA, MLA, SWA, DSA/QSA, and SSM/DeltaNet. | Modeled directly in `CacheContract` on `ExecutionIR`. |

---

## 3. Anti-Patterns & Mistakes to Explicitly Avoid

1. **Do NOT build a hand-authored YAML model specification DSL or LLM spec-synthesis agent.**
   - *Lesson from HuggingArch:* Maintaining 100+ model YAMLs, 186 component YAMLs, a 2,188-LOC schema migration engine, and an agent repair loop is a massive tax that exists only because HuggingArch doesn't trace PyTorch.
   - *Our rule:* Use YAML for **engine policies**, **hardware specs**, and **experiment configs**—never for authoring model architectures. Keep dynamic `meta`-device tracing + safetensors header probing as our sole model ingestion path.
2. **Do NOT store sharding placement on the model IR.**
   - *Lesson from HuggingArch (`known_limitations.md §1.3`):* Putting `weight_axes` on the model spec prevented vLLM and SGLang from sharding the same projection differently.
   - *Our rule:* Placement belongs in `engines/<engine>.yaml` (plus user overrides), keyed by semantic `OpRole` and optional `model_type` predicates.
3. **Do NOT build a monolithic 50-field `OpSpec` / `Node` god-object.**
   - *Lesson from HuggingArch:* Coupling geometry, storage, sharding, KV laws, fusion, and measurement keys onto one giant node class makes every subsystem depend on one brittle hub.
   - *Our rule:* Lean `ExecOp` + columnar pass outputs.
4. **Do NOT build a full DTensor layout-algebra compiler before proving the vertical slice.**
   - *Lesson:* A full `ProcessGroupFamily` + `Product`/`Segmented` + `foldlaw` + `dcp_trio` compiler is ~5,000+ LOC of edge cases.
   - *Our rule:* Lock the `ParallelismCompiler` Protocol now, implement a clean ~300-LOC rule-driven MVP compiler for `TP`, `DP+EP`, `TP+EP`, `PP`, `DP`, and keep the seam ready to swap in a stronger compiler later.
5. **Do NOT hard-code NVIDIA-specific concepts into core IR or lowering passes.**
   - *Lesson from HuggingArch:* Baking `nvlink`, `nvls`, and CUDA `compute_capability` directly into dispatch conditions locks out AMD MI355X, TPUs, and custom ASICs.
   - *Our rule:* Express everything via vendor-neutral fabric & compute capabilities.
6. **Do NOT ignore MoE group-limited routing (`n_group` / `topk_group`) or shared-expert multiplicity.**
   - *Lesson from HuggingArch:* Uniform hypergeometric MoE fanout over-counted DeepSeek-V3 EP64 RDMA bytes by ~46%, and `repeat:` on shared experts under-billed leaving edges.
   - *Our rule:* Read `n_group`/`topk_group` directly from `ModelIR.model.config`, and track explicit `copy_count` on repeated banks.
7. **Do NOT over-engineer cache invalidation (`sys.monitoring` AST tracers) or a multi-million-row benchmark database prematurely.**
   - *Our rule:* Content-addressed caching keyed by `(ir_cache_key, engine_policy_hash, hw_hash, parallel_key)` is fast, deterministic, and trivial to maintain. Stay purely analytical for now, keeping `OpCostModel` clean for future compiler-based cost models.
8. **Do NOT conflate Eager Prefill memory with Decode KV memory, or mix UI state with backend calculations.**
   - *Our rule:* Report `max_prefill_batch` (post-fusion activation liveness) and `max_decode_batch` (KV-cache budget) separately, and keep all calculations in `src/hf_explorer/perf/`.
