# ExecutionIR, Minimal Parallelism Compiler & Performance Platform Design

> Technical architecture and Tracer Bullet MVP specification for `hf-explorer`'s analytical performance modeling substrate (`src/hf_explorer/perf/`).
>
> **MVP Scope:** Hardware = `B200`, `MI355X` · Runtime = `vLLM` · Cost Model = Pluggable simple SoL Roofline (analytical only) · Interfaces = Shared Python substrate → CLI (+ YAML experiment specs) + Multi-Tab Web UI.

---

## 1. End-to-End Pipeline & Module Layout

```mermaid
flowchart LR
  subgraph L0["Layer 0: Ground-Truth Trace (Immutable)"]
    IR0["ModelIR v2.0<br/>(Cached)"]
  end

  subgraph L1["Layer 1: Semantic Lifting"]
    LIFT["lifter.py<br/>ModelIR → ExecutionProgram"]
  end

  subgraph L2["Layer 2: Cell Lowering (Once per Cell)"]
    PAR["parallel.py<br/>ParallelismCompiler Protocol<br/>(MVP: StrategyRuleCompiler)"]
    FUS["fusion.py<br/>Engine Fusion + Boundary Traffic<br/>(engines/vllm.yaml)"]
    CELL["CellPlan<br/>Lowered Ops + Memory + Comm"]
    PAR --> FUS --> CELL
  end

  subgraph L3["Layer 3: Point & Sweep Evaluation"]
    COST["cost_model.py<br/>OpCostModel + StepScheduler<br/>(MVP: SimpleSolRoofline + Serial)"]
    SWEEP["sweep.py + pareto.py<br/>Point Eval, Strategy Sweep, 2D Pareto"]
    COST --> SWEEP
  end

  subgraph L4["Interfaces (Zero Business Logic)"]
    CLI["CLI + YAML Experiment Runner<br/>hf-explorer perf | sweep | run"]
    API["FastAPI /api/perf/*<br/>→ Multi-Tab React Workbench"]
  end

  IR0 --> LIFT --> PAR
  CELL --> COST
  SWEEP --> CLI
  SWEEP --> API
```

### Target Package Layout (`src/hf_explorer/perf/`)
```text
src/hf_explorer/perf/
├── __init__.py          # Public Python SDK exports
├── ir.py                # ExecutionIR dataclasses/Pydantic models (ExecutionProgram, StageBlock, ExecOp, AxisExpr)
├── lifter.py            # ModelIR v2.0 → ExecutionProgram deterministic lifter
├── hardware.py          # Vendor-neutral HardwareSpec + registry loader
├── hw_profiles/
│   ├── b200.yaml        # NVIDIA B200 (192GB HBM3e, NVLink5, NVLS, 8/node)
│   └── mi355x.yaml      # AMD Instinct MI355X (288GB HBM3e, xGMI, 8/node)
├── engines/
│   └── vllm.yaml        # vLLM sharding placement policy + model-family overrides + fusion recipes
├── engine_policy.py     # Loader & validator for EnginePolicy YAML
├── parallel.py          # ParallelConfig + ParallelismCompiler Protocol + MVP StrategyRuleCompiler
├── comm.py              # Vendor-neutral α-β collective cost + hierarchical multi-node + MoE RouteFanout
├── fusion.py            # Declarative post-comm fusion pass + boundary HBM traffic + activation liveness peak
├── cost_model.py        # OpCostModel & StepScheduler Protocols + SimpleSolRoofline + SerialScheduler
├── capacity.py          # Per-rank HBM budget, KV/SSM cache ceilings, activation peak, Refusal reporting
├── evaluator.py         # Single-cell compile + single-point evaluation + E2E TTFT/TPOT/throughput projection
├── sweep.py             # Cell-vs-Point strategy sweep engine + pruning + structured refusals
├── pareto.py            # 2D skyline Pareto frontier + SLA filtering
└── experiment.py        # YAML experiment spec schema & runner (`hf-explorer run exp.yaml`)
```

---

## 2. `ExecutionIR` Design (`src/hf_explorer/perf/ir.py`)

### 2.1 Why `ExecutionIR` Is Designed This Way
1. **Lean, composable ops**: `ExecOp` describes *what* executes, not *how* it's sharded or priced. Pass results live in columnar dictionaries (`dict[str, ShardAssignment]`, `dict[str, OpCost]`).
2. **Formal symbolic axes**: Every tensor dimension is a typed `AxisExpr` (not a display string like `"B*S"` or `"D(4096)"`), enabling exact phase substitution (`S_q`, `S_kv`, `S_prefix`) and exact per-rank axis division without string regexes.
3. **Zero-copy provenance back to `ModelIR`**: Every `ExecOp` keeps `origin_node_ids: tuple[str, ...]` so any op in the Perf Profiler, Roofline scatter, or Fusion diff maps directly back to the X-Ray diagram node and HF `modeling_*.py` lines.
4. **Stage-folded representation**: Directly preserves `ModelIR`'s verified `repeat_count` / `repeat_indices` into `StageBlock`s, so a 61-layer DeepSeek-V3 lowers only ~3 distinct `StageBlock`s (embedding, dense layers `×3`, MoE layers `×58`, head) instead of unrolling 61 copies.

### 2.2 Core Schema

```python
OpKind = Literal[
    "gemm",         # Dense Linear / Conv1d-as-GEMM / MatMul
    "grouped_mm",   # Routed MoE expert GEMM bank
    "attention",    # SDPA / GQA / MLA / SWA / Sparse Attn core
    "ssm_scan",     # Mamba-2 / GatedDeltaNet / Linear Attn recurrence
    "norm",         # RMSNorm / LayerNorm
    "elementwise",  # SiLU, GELU, RoPE, Softmax, Add, Mul, Residual
    "router",       # MoE gating / top-k dispatch & combine
    "embedding",    # Token / position lookup table
    "comm",         # Materialized collective (AllReduce, AllToAll, AllGather, ReduceScatter, P2P)
    "cast",         # Activation quantization / dtype conversion
    "fused",        # Post-fusion composite kernel (retains fused_children provenance)
]

OpRole = Literal[
    "embed", "lm_head", "final_norm",
    "attn_norm", "attn_qkv", "attn_q", "attn_k", "attn_v",
    "attn_kv_a", "attn_kv_b", "attn_q_a", "attn_q_b",
    "attn_core", "attn_out", "attn_indexer",
    "ssm_in_proj", "ssm_conv", "ssm_core", "ssm_out_proj",
    "ffn_norm", "ffn_gate_up", "ffn_gate", "ffn_up", "ffn_act", "ffn_down",
    "moe_router", "moe_permute", "moe_gate_up", "moe_gate", "moe_up",
    "moe_act", "moe_down", "moe_combine",
    "moe_shared_gate_up", "moe_shared_down",
    "residual_add", "comm", "other",
]
```

#### Formal Axis & Tensor Descriptions
```python
class AxisTerm(BaseModel):
    """Atomic symbolic or constant dimension factor, e.g. ('B', 1), ('S_q', 1), ('H', 64)."""
    symbol: Literal[
        "B", "S_q", "S_kv", "S_prefix", "T",      # Workload symbols (T = B * S_q)
        "V", "D", "H", "Hkv", "Dh", "Rkv", "Rqk", # Model structural axes
        "F", "Fe", "E", "K", "H_idx", "const",    # FFN / MoE / Indexer / constant
    ]
    static_size: int | None = None  # Concrete model constant (None for B, S_q, S_kv, T)
    scale_num: int = 1              # Rational multiplier numerator (for sharding / ratios)
    scale_den: int = 1              # Rational multiplier denominator (e.g. / TP or / EP)

class TensorDesc(BaseModel):
    tensor_id: str
    axes: tuple[AxisTerm, ...]
    dtype: str                      # Logical compute/activation dtype ("bfloat16", "fp8_e4m3", ...)
    is_kv_cache: bool = False
    is_recurrent_state: bool = False
```

#### Weight, Cache, GEMM & Collective Descriptors
```python
class WeightRef(BaseModel):
    param_name: str
    logical_shape: tuple[int, ...]
    logical_dtype: str              # e.g. "mxfp4", "fp8_e4m3", "bfloat16"
    total_bytes: int                # byte_size + aux_bytes (exact from ModelIR)
    aux_bytes: int = 0
    is_tied: bool = False           # 0 owned resident bytes if tied, full read bytes when executed
    expert_count: int = 1           # >1 for routed MoE banks
    active_experts: int = 1         # top_k for routed MoE banks
    shard_axes: tuple[str, ...] = () # Semantic capability per weight dim, e.g. ("E", "Fe", "D")

class CacheContract(BaseModel):
    """Three-axis attention/state contract (compute pairs, KV storage, KV read)."""
    attn_kind: Literal["mha", "gqa", "mla", "swa", "sparse", "ssm", "none"] = "none"
    kv_elems_per_token: int = 0     # Unsharded logical elements per token
    kv_head_axis_shardable: bool = True  # False for MLA latent (replicated under TP)
    kv_window_size: int | None = None    # SWA storage & read cap
    sparse_topk_keys: int | None = None  # DSA/QSA read cap (storage stays full S_kv)
    state_bytes_per_seq: int = 0         # Fixed SSM / DeltaNet state per sequence
    is_causal: bool = True
    flops_per_pair: float = 0.0          # Unsharded FLOPs per (q, k) pair

class CommSpec(BaseModel):
    comm_op: Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"]
    group_size: int
    group_axis: Literal["tp_attn", "tp_ffn", "tp_moe", "ep", "pp", "cp"]
    payload_axes: tuple[AxisTerm, ...]   # Evaluates to per-rank payload elements
    dtype: str
    # MoE AllToAll enrichment
    moe_num_experts: int = 0
    moe_top_k: int = 0
    moe_n_group: int = 1            # DeepSeek/Kimi group-limited routing (from ModelIR.model.config)
    moe_topk_group: int = 1
    dedup_dispatch: bool = True     # True for DeepEP normal; False for non-dedup A2A
```

#### `ExecOp`, `StageBlock`, and `ExecutionProgram`
```python
class ExecOp(BaseModel):
    exec_op_id: str
    display_label: str
    origin_node_ids: tuple[str, ...] = ()
    kind: OpKind
    role: OpRole = "other"
    inputs: tuple[TensorDesc, ...] = ()
    outputs: tuple[TensorDesc, ...] = ()
    weights: tuple[WeightRef, ...] = ()
    gemm: GemmSpec | None = None          # Reused directly from hf_explorer.schema!
    cache: CacheContract | None = None
    comm: CommSpec | None = None
    compute_dtype: str = "bfloat16"
    fused_from: tuple[str, ...] = ()      # Original exec_op_ids absorbed if kind == "fused"

class StageBlock(BaseModel):
    stage_id: str                         # e.g. "embed", "layers_0_2", "layers_3_60", "head"
    kind: Literal["embed", "decoder_layer", "encoder_layer", "head", "mtp_head"]
    repeat_count: int = 1
    layer_indices: tuple[int, ...] = ()
    ops: list[ExecOp] = Field(default_factory=list)
    live_inputs: tuple[str, ...] = ()     # Tensor IDs entering the block
    live_outputs: tuple[str, ...] = ()    # Tensor IDs leaving the block

class ExecutionProgram(BaseModel):
    model_id: str
    architecture: str
    model_type: str
    task_archetype: TaskArchetype
    named_dims: dict[str, int]            # V, D, H, Hkv, Dh, Rkv, F, Fe, E, K, n_group, topk_group, ...
    activation_dtype: str
    stages: list[StageBlock]
    # Provenance & diagnostics
    ir_schema_version: str = "2.0"
    warnings: list[str] = Field(default_factory=list)
```

### 2.3 `ModelIR → ExecutionProgram` Lifter (`lifter.py`)
How the lifter bridges `ModelIR v2.0` cleanly without modifying the tracer:
1. **Stage extraction**: Walks top-level `ModelIR` roots via `ir.node_index()`. Each `repeat` container becomes a `StageBlock(kind="decoder_layer", repeat_count=node.repeat_count, layer_indices=...)`; standalone embeddings/norms/heads become `embed` / `head` blocks.
2. **Leaf op harvesting**: Inside each `StageBlock`, traverses non-plumbing compute leaves (respecting `ModelIR`'s already-delegated leaf `parameters` and `gemm_shapes`).
3. **Deterministic `OpRole` classification**: Combines `node.family`, `node.module_path` (e.g. `*.q_proj`, `*.kv_b_proj`, `*.indexer.*`, `*.gate_proj`, `*.shared_experts.*`, `*.mlp.experts.*`), `node.op_name`, and `node.metrics` (e.g., `moe_num_experts > 0`, `kv_elems_per_token > 0`, `state_bytes_per_seq > 0`).
4. **Non-GEMM op completeness**: Assigns analytical FLOP formulas for `norm` (`~5·D/tok`), `elementwise` (`SiLU/GELU/add/mul/RoPE`), `router`, `ssm_scan`, and `embedding` (0 FLOPs, 1-row lookup weight read), plus exact input/output `TensorDesc`s so boundary HBM traffic works on every op.
5. **Config enrichment**: Pulls `n_group`, `topk_group`, `kv_lora_rank`, `qk_rope_head_dim`, `qk_nope_head_dim`, `v_head_dim`, and `max_position_embeddings` directly from `ModelIR.model.config`.

---

## 3. Minimal Parallelism Strategy Compiler & Swap-In Seam

### 3.1 The Permanent Compiler Seam (`parallel.py`)
Designed explicitly so you can replace the MVP rule-based compiler with a full DTensor / layout-propagation / collective-derivation compiler later **without touching `fusion.py`, `cost_model.py`, `sweep.py`, `cli.py`, or the frontend**:

```python
class ParallelConfig(BaseModel):
    tp_attn: int = 1
    tp_ffn: int = 1
    tp_moe: int = 1
    ep: int = 1
    dp_attn: int = 1
    pp: int = 1
    dp_replicas: int = 1
    sequence_parallel: bool = False
    # Optional per-role sharding overrides (CLI / YAML experiment programmability)
    shard_overrides: dict[OpRole, str] = Field(default_factory=dict)

    @property
    def per_stage_gpus(self) -> int:
        return max(self.tp_attn * self.dp_attn, self.tp_ffn * self.dp_attn, self.tp_moe * self.ep)

    @property
    def total_gpus(self) -> int:
        return self.pp * self.per_stage_gpus * self.dp_replicas

class DistributedProgram(BaseModel):
    program: ExecutionProgram                   # Per-rank scaled ops + inserted ExecOp(kind="comm")
    parallel: ParallelConfig
    shard_plan: dict[str, ShardAssignment]      # Columnar map: exec_op_id -> how it was sharded
    pp_stage_map: dict[int, list[str]]          # pp_stage_idx -> list of stage_ids assigned
    refusal: Refusal | None = None              # Non-None if strategy is illegal for this model/engine

class ParallelismCompiler(Protocol):
    """Swap-in seam: MVP StrategyRuleCompiler today, full layout compiler tomorrow."""
    def compile(
        self,
        program: ExecutionProgram,
        parallel: ParallelConfig,
        policy: EnginePolicy,
    ) -> DistributedProgram: ...
```

### 3.2 MVP Implementation: `StrategyRuleCompiler` (~300 LOC)
1. **Legality & Divisibility Gate (Fail-Closed)**:
   - Checks stage-filling consistency (`attn_group == dense_group == moe_group` when >1).
   - Checks `H % tp_attn == 0` (and handles `Hkv < tp_attn` via explicit KV head replication with a warning, matching vLLM!).
   - Checks `E % ep == 0` on MoE models (refuses `ep > 1` on dense models with `Refusal(code="ep_on_dense")`).
   - Checks `F % tp_ffn == 0` and `Fe % tp_moe == 0`.
2. **Placement Resolution (3-Tier Precedence)**:
   For each `ExecOp`:
   1. `parallel.shard_overrides.get(op.role)` *(highest priority: CLI / YAML experiment what-if)*
   2. `policy.model_overrides[model_type].get(op.role)` *(e.g. `deepseek_v3` → `attn_indexer: replicated`; `deepseek_v4` → `attn_indexer: col_parallel(tp_attn)`)*
   3. `policy.default_sharding[op.role]` *(e.g. `attn_qkv → col_parallel(tp_attn)`, `attn_out → row_parallel(tp_attn)`)*
3. **Per-Rank Scaling & Collective Insertion**:
   - **TP (`tp_attn > 1` / `tp_ffn > 1`)**: Scales column/row GEMM `N` or `K` and weights by `1/tp`; scales GQA KV elems by `1/min(Hkv, tp_attn)` (MLA latent stays unsharded under TP!); inserts `AllReduce` after `attn_out` and `ffn_down` (or `ReduceScatter` + `AllGather` if `sequence_parallel=True`), plus vocab `AllGather` after `lm_head`.
   - **EP + Attention-DP (`ep > 1`, `dp_attn >= 1`)**: Scales local attention batch by `1/dp_attn`; scales routed expert bank weights by `1/ep` and sets `active_experts` / local routed tokens `M_local = (B * S_q * K / E) * (dp_attn / 1)` (Wait: per-rank attention produces `B_local = B / dp_attn` tokens, and `dp_attn` ranks feed the shared EP pool, so each expert sees `B_global * S_q * K / E` tokens!). Inserts `AllToAll(dispatch)` before `moe_gate_up` and `AllToAll(combine)` after `moe_down` (or `AllReduce` if all ranks already hold replicated tokens, i.e., `dp_attn == 1` and `tp_attn == 1`).
   - **Hybrid `TP × EP`**: Composes cleanly—attention/dense FFN split by `tp_attn`, MoE experts split by `ep` (and `tp_moe` if >1).
   - **PP (`pp > 1`)**: Partitions decoder layers using vLLM's balanced stage rule, inserts `P2P(send_recv)` at stage exits, and marks `pp_stage_map` so `capacity.py` binds on the heaviest stage.

---

## 4. Engine Policy & Fusion Spec (`engines/vllm.yaml`)

Both **sharding placement** and **fusion recipes** live per engine in `engines/vllm.yaml` (clean, human-auditable, version-stamped):

```yaml
engine: vllm
version_note: "MVP analytical baseline modeled after vLLM v0.8+"

sharding:
  defaults:
    embed:            { rule: vocab_parallel, axis: tp_attn }
    attn_qkv:         { rule: col_parallel,   axis: tp_attn }
    attn_q:           { rule: col_parallel,   axis: tp_attn }
    attn_k:           { rule: col_parallel,   axis: tp_attn, kv_replicate_if_needed: true }
    attn_v:           { rule: col_parallel,   axis: tp_attn, kv_replicate_if_needed: true }
    attn_kv_a:        { rule: replicated }                         # MLA latent projection
    attn_kv_b:        { rule: col_parallel,   axis: tp_attn }
    attn_out:         { rule: row_parallel,   axis: tp_attn, emits_comm: all_reduce }
    attn_indexer:     { rule: replicated }                         # Conservative default
    ffn_gate_up:      { rule: col_parallel,   axis: tp_ffn }
    ffn_gate:         { rule: col_parallel,   axis: tp_ffn }
    ffn_up:           { rule: col_parallel,   axis: tp_ffn }
    ffn_down:         { rule: row_parallel,   axis: tp_ffn,  emits_comm: all_reduce }
    moe_router:       { rule: replicated }
    moe_gate_up:      { rule: expert_col,     ep_axis: ep, tp_axis: tp_moe }
    moe_down:         { rule: expert_row,     ep_axis: ep, tp_axis: tp_moe }
    moe_shared_gate_up: { rule: col_parallel, axis: tp_ffn }
    moe_shared_down:  { rule: row_parallel,   axis: tp_ffn,  emits_comm: all_reduce }
    lm_head:          { rule: col_parallel,   axis: tp_attn, emits_comm: all_gather }

  model_overrides:
    deepseek_v3:
      attn_indexer:   { rule: replicated, note: "vLLM replicates DSA/V3.2 indexer across TP ranks" }
    deepseek_v4:
      attn_indexer:   { rule: col_parallel, axis: tp_attn, note: "V4 shards indexer heads with TP" }

fusion:
  # Ordered by specificity; applied AFTER collective insertion
  rules:
    - name: allreduce_fused_rmsnorm
      pattern: [comm:all_reduce, residual_add, attn_norm|ffn_norm|final_norm]
      when: { tp_gt_1: true }
      effect: merge_single_launch
    - name: fused_add_rmsnorm
      pattern: [residual_add, attn_norm|ffn_norm|final_norm]
      effect: merge_single_launch
    - name: flash_attention
      pattern: [attn_core]
      effect: eliminate_score_matrix_hbm
    - name: mla_absorbed_decode
      when: { phase: decode, attn_kind: mla }
      effect: absorb_kv_b_into_q_o
    - name: qkv_parallel_linear
      siblings: [attn_q, attn_k, attn_v]
      effect: merge_horizontal_gemm
    - name: merged_gate_up_linear
      siblings: [ffn_gate, ffn_up]
      effect: merge_horizontal_gemm
    - name: silu_and_mul
      pattern: [ffn_act, elementwise:mul]
      effect: merge_single_launch
    - name: fused_moe_grouped_gemm
      pattern: [moe_permute, moe_gate_up, moe_act, moe_down, moe_combine]
      effect: merge_moe_block_intermediates
```

---

## 5. Vendor-Neutral Hardware Spec (`hw_profiles/{b200,mi355x}.yaml`)

```yaml
# hw_profiles/b200.yaml
id: b200
display_name: "NVIDIA B200 (SXM)"
vendor: nvidia
arch_family: cuda_sm100
hbm_gb: 192
hbm_bw_gbps: 8000
peak_tflops:
  fp32: 80
  bf16: 2250
  fp16: 2250
  fp8:  4500
  int8: 4500
  fp4:  9000
scale_up_domain_size: 8           # 8 GPUs per HGX node
scale_up_bw_gbps: 900             # Per-direction NVLink 5
in_network_reduction: true        # NVLS / SHARP
scale_out_bw_gbps: 50             # 400Gb/s InfiniBand per GPU per dir
intra_hop_latency_us: 2.0
inter_hop_latency_us: 6.4
launch_floor_us: 1.0
tdp_w: 1000
```

```yaml
# hw_profiles/mi355x.yaml
id: mi355x
display_name: "AMD Instinct MI355X"
vendor: amd
arch_family: rocm_gfx950
hbm_gb: 288
hbm_bw_gbps: 8000
peak_tflops:
  fp32: 157
  bf16: 2500
  fp16: 2500
  fp8:  5000
  int8: 5000
  fp4:  10000
scale_up_domain_size: 8           # 8 GPUs per UBB node
scale_up_bw_gbps: 537             # Per-direction xGMI (tunable via YAML override)
in_network_reduction: false
scale_out_bw_gbps: 50             # 400Gb/s RoCE/IB per GPU per dir
intra_hop_latency_us: 2.5
inter_hop_latency_us: 6.9
launch_floor_us: 1.5
tdp_w: 1400
```
*(All numeric fields are easy-to-edit YAML specs and overridable in experiment YAML for HW-architect exploration.)*

---

## 6. Pluggable Cost Model & Scheduler Seams (`cost_model.py`)

```python
class WorkloadPoint(BaseModel):
    phase: Literal["prefill", "decode"]
    batch_size: int = 1
    seq_len: int = 4096          # Prompt length (prefill) or current context (decode)
    kv_len: int = 4096           # Cached KV length (decode)
    prefix_len: int = 0          # Prefix-cache hit tokens (prefill / agentic reuse)
    output_tokens: int = 512     # Average output length (for decode KV sizing / P:D ratio)
    kv_dtype: str | None = None  # Optional deployment override (e.g. "fp8_e4m3")

class OpCost(BaseModel):
    exec_op_id: str
    flops: float
    weight_bytes: float
    kv_bytes: float
    state_bytes: float
    act_io_bytes: float
    comm_bytes: float
    t_compute_s: float
    t_memory_s: float
    t_comm_s: float
    t_launch_s: float
    t_total_s: float
    bound_by: Literal["compute", "memory", "comm", "launch", "zero"]
    formula: str                 # Exact human-readable formula generated alongside numbers

class OpCostModel(Protocol):
    name: str
    def price_op(self, op: ExecOp, point: WorkloadPoint, hw: HardwareSpec) -> OpCost: ...

class StepScheduler(Protocol):
    name: str
    def schedule(self, stage_costs: list[StageCostResult], parallel: ParallelConfig) -> StepSummary: ...
```

- **MVP `SimpleSolRoofline`**: Pure 4-bound SoL (`max(t_compute, t_memory, t_comm, t_launch)`), zero fudge factors, with clean α-β collective timing (`one_shot`/`two_shot`/`nvls`/`ring` envelope + group-limited hypergeometric MoE `RouteFanout`).
- **MVP `SerialStepScheduler`**: Sums `op.t_total_s * stage.repeat_count`.
- **Future swap-in**: A compiler-based operator cost model (or overlap DAG scheduler) implements `OpCostModel` / `StepScheduler` and registers via `--cost-model` or experiment YAML—zero changes anywhere else.

---

## 7. CLI & YAML Experiment Spec Design

### Ergonomic Direct CLI (Quick Exploration)
```bash
# Single-point projection (table, JSON, or CSV)
hf-explorer perf deepseek-v3 --hw mi355x --engine vllm --mode decode \
  --dp-attn 8 --ep 8 --batch 64 --kv 8192 --breakdown ops

# Strategy sweep + Pareto frontier
hf-explorer sweep deepseek-v3 --hw b200,mi355x --engine vllm --mode decode \
  --gpus 1,2,4,8,16 --strategies tp,dp_ep,tp_ep \
  --kv 4096,32768 --batch 1,8,32,64,128,max \
  --max-tpot-ms 50 --out pareto.json

# Run a declarative YAML experiment spec (for power users & CI)
hf-explorer run experiments/dsv3_b200_vs_mi355x.yaml
```

### Composable YAML Experiment Spec (`experiment.py`)
Used whenever sweeps, hardware overrides, custom sharding overrides, or cost-model plugins outgrow CLI flags:

```yaml
name: deepseek_v3_b200_vs_mi355x_decode
model: deepseek-v3               # Preset ID, HF repo_id, or local path
engine: vllm
cost_model: sol_roofline         # Pluggable: "sol_roofline" or "my_pkg.cost:CompilerOpModel"

hardware:
  - b200
  - mi355x
  - id: mi355x_custom_bw         # Inline HW-architect what-if override!
    extends: mi355x
    hbm_bw_gbps: 10000
    scale_up_bw_gbps: 900

sharding_overrides:              # Optional per-role experimentation
  attn_indexer: col_parallel(tp_attn)

workload:
  phase: decode
  kv_len: [4096, 32768]
  prefix_len: 0
  output_tokens: 1024
  batch: [1, 8, 16, 32, 64, 128, 256, max]
  kv_dtype: fp8_e4m3

sweep:
  gpus: [1, 2, 4, 8, 16, 32]
  strategies: [tp, dp_ep, tp_ep]
  sla:
    max_tpot_ms: 50.0
    max_ttft_ms: 5000.0

outputs:
  pareto_csv: out/dsv3_pareto.csv
  full_json:  out/dsv3_sweep.json
```

---

## 8. Tracer Bullet Milestone Plan & Acceptance Gates

Build strictly vertically on **`llama-3-70b`** (Dense GQA) and **`deepseek-v3`** (MoE + MLA) across **`b200`** and **`mi355x`** on **`vllm`**:

| Step | Scope | Acceptance Gate |
|---|---|---|
| **Step 1** | `ExecutionIR` + `lifter.py` + `b200`/`mi355x` YAML + `SimpleSolRoofline` + `capacity.py` + `hf-explorer perf` CLI (1-GPU) | Exact TTFT/TPOT/VRAM/op table on both models; passes conservation + `B → 2B` + SWA/SSM perturbation tests + `perf/` zero-`torch` boundary test. |
| **Step 2** | `engines/vllm.yaml` fusion pass + post-fusion boundary HBM traffic + DAG liveness activation peak | `--engine eager` vs `--engine vllm` shows exact HBM bytes & latency delta; FlashAttention eliminates $O(S^2)$ prefill score traffic & peak memory. |
| **Step 3** | `ParallelismCompiler` Protocol + MVP `StrategyRuleCompiler` (`TP`, `DP+EP`, `TP+EP`, `PP`, `SP`) + `comm.py` (α-β + group-limited MoE `RouteFanout`) + `vllm.yaml` sharding policy (including V3 vs V4 indexer) | Multi-GPU `perf` CLI works across all 4 strategies; `allreduce_fused_rmsnorm` fires when `TP > 1`; OOM & indivisibility emit structured `Refusal`s. |
| **Step 4** | Cell-vs-Point `sweep.py` + `pareto.py` + `hf-explorer sweep` & `hf-explorer run exp.yaml` | Sweeping `deepseek-v3` across `b200` + `mi355x`, 1–32 GPUs, full batch ladder completes in `< 1s`; Pareto frontier matches brute-force skyline test. |
| **Step 5** | FastAPI `/api/perf/{evaluate,sweep,hardware}` + Multi-Tab React Workbench (see [ui-ux-workbench-design.md](ui-ux-workbench-design.md)) | Full cross-tab flow: click Pareto dot → inspect Roofline/Bottlenecks → click op → auto-reveal X-Ray block + exact HF `modeling_*.py` line. |
| **Step 6** | Incremental Serving Extensions: P/D Disaggregation (`disagg.py`) → Speculative Decoding (`K, α, MTP`) → Pluggable richer `OpCostModel`s | Clean additive modules requiring zero changes to `ModelIR` or `ExecutionIR` core. |
