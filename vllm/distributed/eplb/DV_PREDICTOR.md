# Default-Vector (DV) Expert Predictor for Proactive EPLB

A content-based predictor that, while computing MoE layer *i*, predicts layer
*i+1*'s **per-logical-expert load**, so the proactive EPLB controller can move
experts ahead of time and have layer *i+1* already balanced when it runs.

It is the online replacement for the trace-backed oracle in `predictor.py`. Based
on the router-based ("quasi-hidden-state") prefetch scheme from
**arXiv:2603.19289** ("Speculating Experts Accelerates Inference for MoE").

Everything here is **env-gated and a no-op unless `VLLM_DV_PREDICT=1`.**

---

## The schemes (`VLLM_DV_SCHEME`)

Per MoE layer the predictor evaluates the *next* layer's router on an approximation
of its input, and bincounts the resulting top-k → the predicted load. Two schemes:

- **`residual`** (default-portable, **no extra data needed**):
  ```
  next_ids = topk( h @ M )            M = next_norm_weight ⊙ next_router_weight   [H,E]
  ```
  `h` is the post-attention residual stream. This is `topk(rmsnorm(h) @ next_router)`
  with the RMSNorm **algebraically folded into `M`** (the per-row RMS scalar doesn't
  change the top-k set; the elementwise norm weight folds into the gate). `M` is
  **just model weights** — no calibration vectors. If the next router has a **bias**
  (e.g. gpt-oss), the RMS scalar is *not* droppable, so the path keeps it:
  `next_ids = topk( rinv·(h@M) + bias )`, `rinv = rsqrt(mean(h²)+eps)`.

- **`default_vector`** (higher accuracy where it matters; needs per-expert vectors):
  adds the current layer's MoE-output term: `topk( h@M + W @ dvM )`, where `W` is the
  current routing (scattered top-k weights) and `dvM = default_vect @ M` is
  precomputed. Requires `VLLM_DV_BUFF_DIR` with `buff_{layer}.pt` (`default_vect
  [E,H]`). On Qwen3 this term added ~0 accuracy (residual == default_vector); on
  gpt-oss it helps (paper finds `d_l` matters more there).

`M` / `dvM` are precomputed once on the first forward (model weights aren't loaded
at wiring time) and cached. The next-layer top-k is a hand-Triton kernel; falls back
to torch off-GPU.

---

## Wiring a model (2 touch points)

`wire_dv_predictor()` does all the registration. To add a new MoE model you set
`gate_attr` (the router module name on `layer.mlp`) and the counts:

```python
# 1) in the Model.__init__, AFTER the decoder layers are built:
from vllm.distributed.eplb.dv_predictor import wire_dv_predictor
wire_dv_predictor(
    self.layers,
    top_k=config.num_experts_per_tok,
    num_experts=config.num_experts,        # gpt-oss: config.num_local_experts (GLOBAL)
    renormalize=getattr(config, "norm_topk_prob", True),
    gate_attr="gate",                      # gpt-oss: "router"
)

# 2) in the DecoderLayer.forward, right AFTER the post-attention RMSNorm
#    (so `residual` is the post-attn h and `hidden_states` is the MoE input):
from vllm.distributed.eplb.dv_predictor import get_dv_harness
_dv = get_dv_harness()
if _dv is not None and self.layer_idx in _dv.gate:
    _dv.step(self.layer_idx, residual, hidden_states)
hidden_states = self.mlp(hidden_states)
```

Assumes `layer.layer_idx`, `layer.post_attention_layernorm`, and
`layer.mlp.<gate_attr>` exist, and every MoE layer is `mlp.<gate_attr>`-bearing.
See `qwen3_moe.py` (bias-free `gate`) and `gpt_oss.py` (biased `router`).

---

## Running it

**Accuracy only** (record mode → npz of predicted vs actual; analyze with
`MoEInf/analysis/dv_accuracy.py`). TP-rank-0 records; periodic flush.
```
VLLM_DV_PREDICT=1 VLLM_DV_SCHEME=residual \
VLLM_DV_DUMP=/path/out.npz
# (default_vector also needs VLLM_DV_BUFF_DIR=/path/dv_buff_dir)
```

**Live proactive placement** (predictor drives the MinMove controller). Activates
on ALL EP ranks (identical placement → collective mover stays in lock-step):
```
VLLM_DV_PREDICT=1 VLLM_DV_SCHEME=residual \
VLLM_PROACTIVE_EPLB=1 VLLM_PROACTIVE_PREDICTOR=dv \
VLLM_PROACTIVE_MODE=per_layer_overlap VLLM_PROACTIVE_K=1 \
VLLM_PROACTIVE_NBUF=2 VLLM_PROACTIVE_GATE_INVERT=1 VLLM_PROACTIVE_DECODE_THRESHOLD=1024 \
CUDA_DEVICE_MAX_CONNECTIONS=8
```
torch.compile + CUDA graphs (vLLM defaults) are supported: the model calls
`dv_ops.dv_step` (custom op `vllm::moeinf_dv_step`, opaque to Dynamo,
`mutates_args=["moe_input"]` so it stays ordered), and the placement hook runs at the
top of the `moe_forward` op body (`moe_runner._moeinf_pre_moe`) instead of as a module
pre-hook (Dynamo would trace a pre-hook once and freeze it). Both are no-ops during
CUDA-graph capture: graph-replayed steps (decode / small mixed steps up to the capture
size) are not balanced, which the gate (DP-mean tokens >= 1024 > capture size) already
implies. `enforce_eager=True` still works and is what the synthetic boards use.
`num_redundant_experts=0` (MinMove needs `num_replicas == num_logical`).

### Env vars
| var | meaning |
|---|---|
| `VLLM_DV_PREDICT=1` | enable the harness (else everything no-ops) |
| `VLLM_DV_SCHEME` | `residual` (default; no vectors) \| `default_vector` |
| `VLLM_DV_BUFF_DIR` | dir of `buff_{layer}.pt` (only for `default_vector`) |
| `VLLM_DV_DUMP` | npz path for accuracy recording (record mode) |
| `VLLM_DV_K` | look-ahead depth. Multi-hop is wired (record mode scores all hops 1..K; `VLLM_PROACTIVE_PIPELINE=1` predicts layer i+K). The controller refuses `PREDICTOR=dv` with `K != 1` unless pipelined — stale-read footgun. |
| `VLLM_DV_FLUSH` | record flush interval (default 200) |
| `VLLM_PROACTIVE_PREDICTOR=dv` | select the DV predictor in the controller |

---

## Validated results (2026-06; A100 4×80GB, EP4 intra-node, diverse prefill)

| model | scheme | recall@k | notes |
|---|---|---|---|
| Qwen3-30B-A3B-Instruct | residual | 0.867 (top-8) | == default_vector here |
| gpt-oss-20B | residual | 0.823 (top-4) | |
| gpt-oss-120B | residual | 0.802 (top-4) | eval target; load-cosine 0.965 |

Live proactive moves correctly (gpt-oss-120B 6–84 experts/forward; Qwen 28–120).

---

## Side-apply (VLLM_PROACTIVE_SIDE_APPLY=1) — MEASURED REGRESSION, default off

The mover's buffer→weight copies run on the MAIN stream at the target layer's
pre-hook (~0.4–0.6 ms/moved layer of critical-path time). SIDE_APPLY moves the
copies to the side stream at issue time — correct (asserts fixed in v2, see
below) but **~100 ms/batch SLOWER at bs64** (1359 vs 1253 median): same-device
`tensor.copy_` is an SM-based elementwise kernel, so overlapped copies steal
SMs + HBM bandwidth from the concurrent MoE GEMMs — costing far more than the
~15 ms/batch they save serialized. (The P2P overlaps cheaply because NVLink
DMA barely touches SMs/HBM; D2D copy kernels do not.) The real fix, if the
serialized cost ever matters, is to eliminate the copy: double-buffered expert
weights with a pointer/indirection swap, or copy-engine DMA (cudaMemcpyAsync),
not naive stream overlap.

**Hard-won constraint: the MAP update must stay on the main stream.** The
routing path reads `logical_to_physical_map` through its own references, and a
side-stream `fill_(-1)` → scatter window is visible to it → IndexKernel
out-of-bounds asserts on the first moved forwards (reproduced twice). Weights
are safe to write early (no reader until the target layer, ordered by the
event wait); maps are not. Also: in-flight side-apply entries must be FLUSHED
at pass boundaries (event wait + map flip), never dropped — dropped entries
would leave moved weights under the old map. `VLLM_PROACTIVE_TOL` tightens
MinMove's stop tolerance (default 0.05); profiling showed imbalance is paid
per layer inside the combine all-reduce, so judge placements by the allreduce
tail, not summed MoE kernel time (see MoEInf/docs/SPRINT_LOG_2026-07.md 2026-07-11).

## Current state / known overhead (the open work)

The **predictor itself is cheap** (residual = 1 GEMM + topk + scatter_add per layer;
~10ms harness overhead after the `bincount→scatter_add` fix). The remaining cost is
the **controller's CPU placement path**: `MinMove` + `_compute_placement` do
`.cpu().numpy()` per layer to hand the numpy mover its indices, and each `.cpu()`
drains the GPU queue — serializing the placement behind in-flight MoE compute
(~280ms wall on a 16k-token forward; net e2e gpt-oss-120B-EP4 was **+76ms** vs
contiguous, since the EP4 placement *benefit* there is only ~−30ms).

**Fix in progress:** GPU-native placement. A fixed-round parallel hi/lo-swap MinMove
matches the numpy policy exactly (straggler 1.213) with no `.cpu()`/`.item()` — but a
naive multi-op port is 3.7ms/layer (launch-bound) and CUDA-graphed is 28ms/forward,
so it must be **one fused kernel**, *and* the **mover must go GPU-native** (any
remaining `.cpu()` keeps the stall). Pragmatic intermediate: **batch the placement to
once-per-forward** (one `.cpu()` for all layers instead of 48 → ~6ms). Intra-node,
the mover can use Triton P2P symmetric kernels (NVLink). The payoff grows with EP
degree / NVLink-domain size and expert size (gpt-oss EP4 is near the low-benefit end).

**Approaches already ruled out (don't re-try without new information):**
- Side-stream prediction overlap — the MoE GEMM saturates all SMs, so a plain side
  stream can't overlap (green contexts can't partition the model's own kernels).
- Reusing the model's gate output instead of recomputing — ~neutral (gate is
  cache-warm). torch.compile over the fused core — a wash (GEMM epilogues are
  reductions). vLLM's `fused_topk` wrapper — slower than the hand-Triton topk here
  (per-call allocations). Naive multi-op or CUDA-graphed GPU MinMove — launch-bound
  (177ms / 28ms per forward); only a single fused kernel reaches ~µs.

---

## Handoff — open work, in priority order (for a fresh agent)

**State:** predictor validated + committed + port-ready. **Prefill only** (see #3).
The predictor cost is solved; the controller-side cost is not. Research harness
(microbenchmarks, offline validators, run scripts) lives in the **sibling MoEInf
repo**, not this fork: `MoEInf/analysis/{dv_accuracy,check_minmove_offline,
gpu_minmove_validate}.py`, `MoEInf/experiments/{dv_microbench*,dv_algebra,
dv_core_final,offline_mn.sh,run_varbatch.py}`.

1. **~~Decompose move cost vs placement cost ONLINE~~ — DONE 2026-07-10** (see
   `MoEInf/docs/SPRINT_LOG_2026-07.md`). Qwen3-30B EP4 diverse, live DV, median ms/batch:
   contiguous **393** | full **940** | no-transfer **957**. The transfer is free
   even online; the **entire +547ms/batch is the host placement path**
   (~13ms/layer × 48: `.cpu()` queue-drain + MinMove + plan_move — the numpy
   compute itself is ~0.1ms; the cost is sync semantics).

2. **Pipelined same-pass placement at k≈3 (the main lever — REVISED).**
   - (a) ~~Batch placement once-per-forward from the PREV forward's predictions~~
     — **DEAD, measured** (`MoEInf/analysis/lag_check.py`): 1-forward-lag
     placement captures only 20–30% of the contig→oracle headroom on diverse
     (== static EPLB; *worse* than EPLB at EP8/16 on gpt-oss). Even lag with
     PERFECT load knowledge caps at ~32%. Same-pass prediction captures 77–94%.
     Any once-per-forward batching that uses stale predictions forfeits the win.
   - (b) **Multi-hop prediction is viable, measured** (`qwen_multihop.npz`):
     residual recall@8 by hop = 0.86/0.81/0.77/0.75 (hops 1–4), headroom lost
     20/26/33/36% at EP4 — hop 3–4 still inside the winning band from the
     oracle-noise sweep. So: predict layer i+k at step(i) (one GEMM,
     `h @ M_{i+k-1}`), non-blocking pinned D2H + event, host consumes the event
     1–2 layers later (run-ahead makes it complete → no drain), numpy
     MinMove + plan off the sync path, side-stream move, apply at i+k.
   - (c) Fused GPU MinMove + GPU-native mover — only if (b)'s pipelined host
     path still exposes stalls at higher EP; keep `gpu_minmove_validate.py`.
   - Payoff scales with EP degree / NVLink-domain size / expert size.
   NOTE: `defaultvect/dv_buff_qwen_instruct/` vectors are **all zero** (YALIS
   originals too) — every "default_vector" result so far was pure residual;
   the chained scheme is untested until real vectors exist (collaborator, or
   generate: mean expert-FFN output over calibration tokens).

3. **Decode is NOT supported (prefill only) and needs a DIFFERENT policy.** Today the
   controller gates decode out (`GATE_INVERT` + `DECODE_THRESHOLD` hold small
   forwards) and MinMove balances **per-rank token load** — the prefill objective.
   Decode is **active-expert-count-bound**: with ~batch_size tokens, tokens/expert is
   tiny so the fixed per-expert cost (load weights + launch) dominates, and per-rank
   time ≈ `(# distinct active experts on that rank)`. Balancing token load does NOT
   balance active-expert count. For decode: threshold the predicted load to
   active/inactive and use a policy that minimizes `max(distinct-active-experts /
   rank)` (a different packing problem), and move much LESS often (decode compute is
   tiny, so per-step movement doesn't amortize). The DV predictor's *set* output
   already gives what's needed; only the policy objective + move cadence change.

**Key numbers to anchor on:** Qwen3-30B recall@8 0.867, gpt-oss-120B recall@4 0.802
(residual, no vectors); actual straggler contiguous 1.408 → MinMove 1.214 →
greedy-pack 1.113 (gpt-oss-120B EP4); live moves 6–84 experts/forward.
