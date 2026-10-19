# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default-vector (YALIS) layer-ahead expert predictor + accuracy harness.

This is the *content-driven* predictor that replaces the trace-backed
``OracleLoadPredictor`` (see ``predictor.py`` / ``DEFAULT_VECTOR_INTEGRATION.md``).
While computing MoE layer ``i`` it predicts layer ``i + k``'s routing **online**
from the live activations, using YALIS's default-vector approximation:

    dv     = (w * default_vect[ids]).sum(over top-k)   # ~ this layer's MoE output
    quasi  = next_layer_post_attn_norm(h_resid + dv)    # ~ next layer's MoE input
                                                        #   (skips next attention)
    logits = next_layer_gate(quasi)
    next_ids = topk(logits)                             # predicted expert set i+1

``default_vect[e]`` is a precomputed representative residual-stream embedding for
expert ``e`` (``defaultvect/dv_buff_*/buff_{layer}.pt`` -> key ``default_vect``,
shape ``[n_expert, n_embd]``). It stands in for actually running expert ``e``'s
FFN so the next layer's gate can be evaluated without running the experts.

This module is **diagnostic-first**: its primary job right now is to measure how
well the prediction matches the model's *actual* routing one layer later (the
"predictor accuracy vs oracle" question). Because layer ``i + 1`` recomputes its
true routing anyway, the ground truth is self-contained in a single forward --
no recorded oracle trace is needed. The same predicted load vector is what a
``DefaultVectorLoadPredictor`` will later feed to the proactive EPLB controller.

Activation by env (all no-ops when unset):
  VLLM_DV_PREDICT=1            enable the harness
  VLLM_DV_BUFF_DIR=<path>      dir holding buff_{layer}.pt default-vector files
  VLLM_DV_K=1                  look-ahead depth in layers (k>1 chains the approx)
  VLLM_DV_DUMP=<path.npz>      where to write per-(pass,layer) accuracy records

Eager only: the topk + bincount + host copy cannot run inside a CUDA graph, the
same constraint the expert-load dump plugin has. Run with ``enforce_eager=True``.
Routing is identical eager vs graph, so this is not a measurement compromise.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

__all__ = [
    "DefaultVectorHarness",
    "get_dv_harness",
    "maybe_init_dv_harness",
    "wire_dv_predictor",
]

# ---------------------------------------------------------------------------
# Fused kernels for the prediction hot path. top-k (top-8 of 128) and the
# residual-add + RMSNorm dominate the non-GEMM cost. Hand-Triton top-k beats
# torch.topk 6.8x AND beats vLLM's fused_topk on this large-prefill workload:
# fused_topk's wrapper allocates 3 buffers/call (+18ms in-harness), and direct
# ops.topk_softmax wins at small T but loses at the dominant 16k shape and emits
# int32 (needs a conversion for scatter) -- benchmarked in experiments/bench_*.
# All three give the IDENTICAL routing set (1.0). So Triton is primary; both fall
# back to torch off-GPU. add-rmsnorm has no non-mutating vLLM op -> Triton too.
# cuBLAS does the three GEMMs.
# ---------------------------------------------------------------------------
from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - import guarded for CPU-only environments
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n_rows"])
    def _topk_kernel(x_ptr, val_ptr, idx_ptr, n_rows, E: tl.constexpr,
                     K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < n_rows
        eoffs = tl.arange(0, BLOCK_E)
        emask = eoffs < E
        x = tl.load(x_ptr + rows[:, None] * E + eoffs[None, :],
                    mask=rmask[:, None] & emask[None, :],
                    other=-float("inf")).to(tl.float32)
        for k in range(K):
            m = tl.max(x, axis=1)
            idx = tl.argmax(x, axis=1)
            tl.store(val_ptr + rows * K + k, m, mask=rmask)
            tl.store(idx_ptr + rows * K + k, idx, mask=rmask)
            x = tl.where(eoffs[None, :] == idx[:, None], -float("inf"), x)

    @triton.jit(do_not_specialize=["n_tok"])
    def _topk_halves_kernel(x_ptr, idx_ptr, n_tok, S: tl.constexpr,
                            E: tl.constexpr, K: tl.constexpr,
                            BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
        """Top-k of each [T, E] half of a column-concatenated [T, S*E] logits
        matrix, in ONE launch. Row r of the S*T virtual rows maps to
        (half = r // n_tok, token = r % n_tok); ids land half-major in idx_ptr
        ([S, T, K] layout). Set-only (no values kept)."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < n_tok * S
        half = rows // n_tok
        token = rows % n_tok
        eoffs = tl.arange(0, BLOCK_E)
        emask = eoffs < E
        x = tl.load(x_ptr + token[:, None] * (S * E) + half[:, None] * E
                    + eoffs[None, :],
                    mask=rmask[:, None] & emask[None, :],
                    other=-float("inf")).to(tl.float32)
        for k in range(K):
            idx = tl.argmax(x, axis=1)
            tl.store(idx_ptr + rows * K + k, idx, mask=rmask)
            x = tl.where(eoffs[None, :] == idx[:, None], -float("inf"), x)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n_rows"])
    def predict_next_layer_load_kernel(h_ptr, lg_ptr, bias_ptr, load_ptr, n_rows, eps,
                                       H: tl.constexpr, E: tl.constexpr, K: tl.constexpr, HAS_BIAS: tl.constexpr,
                                       SIGMOID: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_H: tl.constexpr):
        """Fused predictor tail (live path): from the router GEMM output lg = h @ M and the residual h, compute
        rinv = 1/rms(h) per row, scale, add the next router's bias (or sigmoid(scaled) + bias), take the top-K
        experts per row and accumulate the predicted load histogram with atomics. Replaces norm + 6 elementwise
        + top-k + scatter_add (9 launches per layer) with one; the load buffer must be zero on entry (the publish
        kernel re-zeroes it after copying)."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < n_rows
        eoffs = tl.arange(0, BLOCK_E)
        emask = eoffs < E
        x = tl.load(lg_ptr + rows[:, None] * E + eoffs[None, :], mask=rmask[:, None] & emask[None, :],
                    other=-float("inf")).to(tl.float32)
        if HAS_BIAS or SIGMOID:
            ss = tl.zeros([BLOCK_M], tl.float32)
            for h0 in range(0, H, BLOCK_H):
                hoffs = h0 + tl.arange(0, BLOCK_H)
                hv = tl.load(h_ptr + rows[:, None] * H + hoffs[None, :], mask=rmask[:, None] & (hoffs[None, :] < H),
                             other=0.0).to(tl.float32)
                ss += tl.sum(hv * hv, axis=1)
            rinv = tl.rsqrt(ss / H + eps)
            x = x * rinv[:, None]
            if SIGMOID:
                x = tl.sigmoid(x)
            b = tl.load(bias_ptr + eoffs, mask=emask, other=0.0).to(tl.float32)
            x = tl.where(emask[None, :], x + b[None, :], -float("inf"))
        for k in range(K):
            idx = tl.argmax(x, axis=1)
            tl.atomic_add(load_ptr + idx, 1.0, mask=rmask)
            x = tl.where(eoffs[None, :] == idx[:, None], -float("inf"), x)

    _predict_tail_kernel = predict_next_layer_load_kernel     # old name (tests, older scripts)


# OFFLINE-tuned configs (experiments/dv_autotune_offline.py, A100; regenerate per
# GPU). Plain bucket lookup -> shape-adaptive, NO @triton.autotune runtime re-tune.
def _savez_atomic(path: str, **arrays) -> None:
    """Write <path>.tmp.npz then rename: a worker killed mid-write never leaves a corrupt npz."""
    tmp = f"{path}.tmp{os.getpid()}.npz"   # per-process temp: several workers may write the same path
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _topk_cfg(n: int) -> tuple[int, int]:
    """(BLOCK_M, num_warps) for an n-row top-k (good cluster is ~flat; avoids the
    bad corners)."""
    if n <= 512:
        return 16, 4
    return 32, 8


def _route_topk(
    logits: torch.Tensor, top_k: int, renormalize: bool,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(renormalized softmax weights fp32, ids int64)`` for the top-k.

    The SET equals ``topk(logits)`` (softmax is monotonic) -- identical to vLLM's
    routing kernel (verified 1.0). The renormalized weights are ``softmax`` over the
    k selected logits (== norm_topk_prob renorm). Callers needing only the SET pass
    ``renormalize=False`` and ignore the weights.
    """
    if _HAS_TRITON and logits.is_cuda:
        n, e = logits.shape
        if out is not None:
            vals, ids = out          # preallocated [n, top_k] fp32 / int64 (no per-call allocation)
        else:
            vals = torch.empty(n, top_k, device=logits.device, dtype=torch.float32)
            ids = torch.empty(n, top_k, device=logits.device, dtype=torch.int64)
        BLOCK_M, nw = _topk_cfg(n)
        _topk_kernel[(triton.cdiv(n, BLOCK_M),)](
            logits, vals, ids, n, e, top_k, BLOCK_M,
            triton.next_power_of_2(e), num_warps=nw,
        )
    else:
        vals, ids = torch.topk(logits.float(), top_k, dim=-1)
    # callers that only need the SET pass renormalize=False and get the raw top-k logits back
    return (torch.softmax(vals, dim=-1) if renormalize else vals), ids


def _route_topk_halves(
    logits_cat: torch.Tensor, s: int, num_experts: int, top_k: int
) -> torch.Tensor:
    """Set-only top-k over each [T, E] half of a [T, s*E] concatenated logits
    matrix. Returns ids as [s, T, top_k] int64 (indices within each half's
    0..E-1 range). One kernel launch for all halves on GPU; torch fallback."""
    n_tok = logits_cat.shape[0]
    if _HAS_TRITON and logits_cat.is_cuda:
        ids = torch.empty(s, n_tok, top_k, device=logits_cat.device,
                          dtype=torch.int64)
        BLOCK_M, nw = _topk_cfg(n_tok * s)
        _topk_halves_kernel[(triton.cdiv(n_tok * s, BLOCK_M),)](
            logits_cat, ids, n_tok, s, num_experts, top_k, BLOCK_M,
            triton.next_power_of_2(num_experts), num_warps=nw,
        )
        return ids
    halves = logits_cat.float().view(n_tok, s, num_experts)
    _, ids = torch.topk(halves, top_k, dim=-1)  # [T, s, K]
    return ids.permute(1, 0, 2).contiguous().long()


class DefaultVectorHarness:
    """Holds per-layer default vectors + next-layer refs and scores predictions.

    Wired once after model construction (``maybe_init_dv_harness``); the decoder
    layer calls :meth:`step` each MoE layer with the post-attention residual and
    the MoE input. Predictions for layer ``i + k`` are stashed and compared
    against the actual routing when layer ``i + k`` runs.
    """

    def __init__(
        self,
        *,
        buff_dir: str,
        top_k: int,
        renormalize: bool,
        num_experts: int,
        k: int,
        dump_path: str | None,
        record: bool = True,
    ) -> None:
        self.buff_dir = buff_dir
        self.top_k = top_k
        self.renormalize = renormalize
        self.num_experts = num_experts
        self.k = max(1, k)
        self.dump_path = dump_path
        # When False (proactive controller path) skip the per-token accuracy
        # scoring -- it does a host copy per layer; the controller only needs the
        # GPU `pred_load_by_layer` below, which stays device-resident (no sync).
        self.record = record
        # Predicted per-logical-expert load for each target layer, refreshed every
        # forward and kept ON GPU for `DefaultVectorLoadPredictor` -> MinMove.
        # {target_layer: [num_experts] float load}.
        self.pred_load_by_layer: dict[int, torch.Tensor] = {}
        # Pipelined host-side view (proactive only): {target: (pinned [E] float32,
        # event)}. The copy is issued non-blocking at step(target - k); by the
        # time the controller consumes it (target - 1) the event has completed
        # under normal host run-ahead, so reading it never drains the GPU queue.
        self.pred_host: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        # Batched multi-target prediction (VLLM_DV_STRIDE=s, live path only):
        # every s-th layer predicts s consecutive targets with ONE GEMM against
        # a column-concatenated [H, s*E] folded router, one strided top-k
        # launch, one scatter and one pinned D2H for the whole block -- the
        # predictor is launch-bound, so this divides its cost by ~s. Targets
        # alternate hop distances k..k+s-1 (accuracy mix). Default 1 = off.
        self.stride = max(1, int(os.environ.get("VLLM_DV_STRIDE", "1")))
        self.next_Mcat: dict[int, torch.Tensor] = {}
        self.next_bias_cat: dict[int, torch.Tensor | None] = {}
        self._pin_cat: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        self._half_off: torch.Tensor | None = None
        # Persistent [max_tokens, num_experts] scratch for the scatter-GEMM, so the
        # hot path never allocates (token count varies per forward under chunked
        # prefill -> a fresh torch.zeros each call would churn the allocator).
        self._wbuf: torch.Tensor | None = None
        # Prediction scheme (paper arXiv 2603.19289 router-based prefetching):
        #   "default_vector" = topk(h@M + W@dvM)  (full router-based, ~90% recall)
        #   "residual"       = topk(h@M)          (drop the d_l term; 1 GEMM, cheaper,
        #                                          lower recall -- latency/accuracy knob)
        # Both use the algebra that folds RMSNorm into M = norm_w ⊙ next_gate_w.
        self.scheme = os.environ.get("VLLM_DV_SCHEME", "default_vector")
        self.next_M: dict[int, torch.Tensor] = {}     # [H, E] per layer
        self.next_dvM: dict[int, torch.Tensor] = {}   # [E, E] per layer
        self.next_bias: dict[int, torch.Tensor | None] = {}  # next router bias [E]
        # Router scoring per layer: "softmax" (Qwen3/gpt-oss: topk over logits, plus
        # an additive router bias for gpt-oss) or "sigmoid" (Nemotron-3: topk over
        # sigmoid(logits) + e_score_correction_bias). Sigmoid is not scale-invariant,
        # so the RMSNorm scalar rinv is mandatory there.
        self.scoring: dict[int, str] = {}
        self.score_bias: dict[int, torch.Tensor | None] = {}
        self.next_scoring: dict[int, str] = {}
        self.next_score_bias: dict[int, torch.Tensor | None] = {}
        self._ones: torch.Tensor | None = None        # scatter_add src for load hist
        # Grow-only work buffers for the live path (logits, biased logits, top-k values/ids, per-target
        # load vectors). Serving steps vary in token count; allocating token-sized temporaries per layer
        # (a [T, hidden] fp32 copy of the residual alone was 94 MB at T=8192) made the caching allocator
        # free-and-retry under a full KV cache: ~1.2 s single-rank stalls at every prefill wave (719227).
        self._wbufs: dict[str, torch.Tensor] = {}
        self._load_bufs: dict[int, torch.Tensor] = {}
        self._timing = os.environ.get("VLLM_PROACTIVE_GPU_TIMING", "0") == "1"   # host time of step() per forward
        # Periodic flush: the harness lives in a TP-worker process whose atexit
        # does not reliably fire on worker kill (see project gotchas), so write
        # the npz incrementally every `flush_every` records.
        self.flush_every = int(os.environ.get("VLLM_DV_FLUSH", "200"))
        # Sum predicted load across the EP group before stashing (DP replicas
        # see different batches but share one map). Set for the live proactive
        # path when VLLM_PROACTIVE_DP_AWARE=1.
        self._dp_reduce = (
            not record
            and os.environ.get("VLLM_PROACTIVE_DP_AWARE", "0") == "1"
        )

        # Per-layer wiring, filled by register_layer(). Keyed by MoE layer index.
        self.default_vect: dict[int, torch.Tensor] = {}
        self.gate: dict[int, torch.nn.Module] = {}
        self.next_norm: dict[int, torch.nn.Module] = {}
        self.next_gate: dict[int, torch.nn.Module] = {}
        # Next layer's RMSNorm weight + eps, for the fused add-rmsnorm kernel.
        self.next_norm_weight: dict[int, torch.Tensor] = {}
        self.next_norm_eps: dict[int, float] = {}
        self._layers: list[int] = []
        self._first_layer: int | None = None

        # Predictions awaiting their actual layer, keyed by
        # (target_layer, scheme, hop) where scheme is "residual" (pure, same h
        # for every hop) or "chained" (h propagated via W @ dv per hop).
        self._pending: dict[tuple[int, str, int], torch.Tensor] = {}
        self._pass: int = -1

        # Accumulated per-(pass, layer, scheme, hop) records.
        self._rec_pass: list[int] = []
        self._rec_layer: list[int] = []
        self._rec_recall: list[float] = []
        self._rec_ntok: list[int] = []
        self._rec_cos: list[float] = []
        self._rec_hop: list[int] = []
        self._rec_scheme: list[int] = []  # 0 = residual (pure), 1 = chained
        self._pred_load: list[np.ndarray] = []
        self._actual_load: list[np.ndarray] = []
        self._registered = False

    # -- wiring -----------------------------------------------------------
    def register_layer(
        self,
        layer_idx: int,
        gate: torch.nn.Module,
        next_norm: torch.nn.Module | None,
        next_gate: torch.nn.Module | None,
    ) -> None:
        """Load ``buff_{layer_idx}.pt`` and record this layer's refs.

        ``next_norm`` / ``next_gate`` are the *next* MoE layer's
        ``post_attention_layernorm`` and router ``gate`` (None for the last
        layer, which makes no prediction).
        """
        # The "residual" scheme (topk(h@M)) needs only model weights -> NO default
        # vectors. Skip loading buff_*.pt (e.g. gpt-oss, where we have no vectors).
        if self.scheme != "residual":
            path = os.path.join(self.buff_dir, f"buff_{layer_idx}.pt")
            state = torch.load(path, map_location="cpu")
            dv = state["default_vect"]
            assert dv.shape[0] == self.num_experts, (
                f"buff_{layer_idx} has {dv.shape[0]} experts, model has "
                f"{self.num_experts} -- wrong default-vector set for this model"
            )
            self.default_vect[layer_idx] = dv
        self.gate[layer_idx] = gate
        sb = getattr(gate, "e_score_correction_bias", None)
        self.scoring[layer_idx] = "sigmoid" if sb is not None else "softmax"
        self.score_bias[layer_idx] = sb
        if next_norm is not None and next_gate is not None:
            nsb = getattr(next_gate, "e_score_correction_bias", None)
            self.next_scoring[layer_idx] = "sigmoid" if nsb is not None else "softmax"
            self.next_score_bias[layer_idx] = nsb
            self.next_norm[layer_idx] = next_norm
            self.next_gate[layer_idx] = next_gate
            # Pull the RMSNorm weight + eps for the fused add-rmsnorm kernel
            # (matches vLLM RMSNorm: fp32 var, cast-to-dtype, then * weight).
            self.next_norm_weight[layer_idx] = next_norm.weight.data
            self.next_norm_eps[layer_idx] = float(
                getattr(next_norm, "variance_epsilon", 1e-6)
            )
            # Next router bias (gpt-oss: nn.Linear has one; Qwen3: None). With a
            # bias the RMSNorm's per-row scalar can't be dropped (it scales x@M
            # relative to the constant bias), so the predict path keeps `rinv`.
            self.next_bias[layer_idx] = getattr(next_gate, "bias", None)
        self._layers.append(layer_idx)
        self._first_layer = min(self._layers)
        self._registered = True

    def _dv_on(self, layer_idx: int, like: torch.Tensor) -> torch.Tensor:
        dv = self.default_vect[layer_idx]
        if dv.device != like.device or dv.dtype != like.dtype:
            dv = dv.to(device=like.device, dtype=like.dtype)
            self.default_vect[layer_idx] = dv  # cache the moved copy
        return dv

    # -- per-layer step ---------------------------------------------------
    @torch.no_grad()
    def step(
        self,
        layer_idx: int,
        h_resid: torch.Tensor,
        moe_input: torch.Tensor,
    ) -> None:
        """Score the pending prediction for this layer and predict ``+k``.

        Args:
            layer_idx: index of the MoE layer currently executing.
            h_resid: post-attention residual stream ``h`` (= YALIS ``sattn``),
                shape ``[num_tokens, hidden]``.
            moe_input: the MoE block input ``post_attn_norm(h)``, ``[T, hidden]``.
        """
        if self._timing:
            _t0 = time.perf_counter()
            try:
                return self._step_impl(layer_idx, h_resid, moe_input)
            finally:
                self._step_host = getattr(self, "_step_host", 0.0) + (time.perf_counter() - _t0)
        return self._step_impl(layer_idx, h_resid, moe_input)

    def _step_impl(self, layer_idx: int, h_resid: torch.Tensor, moe_input: torch.Tensor) -> None:
        if layer_idx == self._first_layer:
            # New forward pass: bump the pass counter and drop stale predictions
            # that crossed the forward boundary (e.g. last layer's +k).
            self._pass += 1
            self._pending.clear()
            # Proactive path: also drop last forward's load predictions, so a
            # controller read that outruns this forward's steps gets the
            # uniform fallback (no move) instead of silently stale data.
            if not self.record:
                self.pred_load_by_layer.clear()

        h_resid = h_resid.reshape(-1, h_resid.shape[-1])

        # Current router logits are needed by the record (scoring) path and by the
        # default_vector scheme (its W@dvM term). The "residual" scheme predicts
        # from h alone (topk(h@M)), so it needs NO gate -> skip the GEMM there.
        need_logits = self.record or self.scheme == "default_vector"
        logits = None
        if need_logits:
            out = self.gate[layer_idx](moe_input.reshape(-1, moe_input.shape[-1]))
            # ReplicatedLinear (Qwen3) returns (logits, bias); nn.Linear (gpt-oss
            # router) returns the logits tensor directly.
            logits = out[0] if isinstance(out, tuple) else out

        # Diagnostic accuracy path (record=True): score every pending prediction
        # targeting this layer against its actual routing (host copies, so off
        # the proactive path), then predict layers +1..+k with both schemes.
        if self.record:
            _, ids = _route_topk(
                self._actual_scores(layer_idx, logits), self.top_k, renormalize=False
            )
            for key in [k for k in self._pending if k[0] == layer_idx]:
                self._score(layer_idx, self._pending.pop(key), ids,
                            scheme=key[1], hop=key[2])
            self._predict_hops(layer_idx, h_resid, logits)
            return

        # Proactive path: predict layer i+k's load (consumed by the controller).
        # k = VLLM_DV_K is the PREDICTION depth: producing target t's load k
        # layers early is what lets the controller read it with a completed
        # event instead of draining the GPU queue (see pred_host).
        # Rank-consistent pass gate (no sync): decode / dummy passes skip the predictor GEMM,
        # the DP all-reduce of the load and the publish. vLLM's DP metadata holds every rank's
        # token count for this forward, identical on all ranks, so the all-reduce is skipped
        # everywhere or nowhere. Measured: 36 per-layer all-reduces on a 4-token decode step
        # cost ~12 ms per step (+19% end-to-end on a 16k prefill + 32 decode batch).
        if self._skip_small_pass(h_resid.shape[0]):
            return
        target = layer_idx + self.k
        if self.stride > 1:
            if (layer_idx - (self._first_layer or 0)) % self.stride == 0:
                with torch.profiler.record_function(f"moeinf/predict L{layer_idx}"):
                    self._predict_batched(layer_idx, h_resid)
        elif self.k == 1:
            if layer_idx in self.next_norm:
                with torch.profiler.record_function(f"moeinf/predict L{layer_idx}"):
                    self._predict_full(layer_idx, h_resid, logits)
                self._stash_host(layer_idx + 1)
        elif (target - 1) in self.next_norm:
            # hop-k pure residual: one GEMM against the TARGET's folded router
            # (M keyed by target-1). The W@dvM term is a hop-1 construct;
            # chained multi-hop lives in record mode only (needs real vectors).
            with torch.profiler.record_function(f"moeinf/predict L{layer_idx}"):
                lg = h_resid @ self._ensure_M(target - 1, h_resid)
                lg = self._apply_bias(target - 1, lg, h_resid)
                _, ids = _route_topk(lg, self.top_k, renormalize=False)
                self._store_load(target, ids)
                self._stash_host(target)

    def warmup(self, device) -> None:
        """Compile the predictor's Triton top-k before serving (the first real forward otherwise pays the JIT)."""
        try:
            for n in (1, 8, 64, 512, 513, 4096, 8192, 16384):
                for dt in (torch.float32, torch.bfloat16):
                    _route_topk(torch.zeros(n, self.num_experts, device=device, dtype=dt), self.top_k,
                                renormalize=False, out=self._topk_out(n, device))
            # fused tail for every (bias / sigmoid) combination the wired layers use
            H = next(iter(self.gate.values())).weight.shape[1] if self.gate else None
            if H is not None:
                e_pow2 = 1
                while e_pow2 < self.num_experts: e_pow2 *= 2
                hz = torch.zeros(64, H, device=device, dtype=torch.bfloat16); lz = torch.zeros(64, self.num_experts, device=device, dtype=torch.bfloat16)
                bz = torch.zeros(self.num_experts, device=device); ld = torch.zeros(self.num_experts, device=device)
                for hb, sg in {(self.next_bias.get(l) is not None or self.next_scoring.get(l) == "sigmoid", self.next_scoring.get(l) == "sigmoid") for l in self.next_norm}:
                    predict_next_layer_load_kernel[(4,)](hz, lz, bz, ld, 64, 1e-5, H=H, E=self.num_experts, K=self.top_k, HAS_BIAS=hb, SIGMOID=sg,
                                               BLOCK_M=16, BLOCK_E=e_pow2, BLOCK_H=512, num_warps=4)
            torch.cuda.synchronize()
        except Exception as ex:  # noqa: BLE001
            logger.warning("DV predictor warm-up skipped: %r", ex)

    def _skip_small_pass(self, local_tokens: int) -> bool:
        """Pass gate, decided once per forward (first layer) and cached: identical on every DP rank."""
        thr = getattr(self, "_pass_threshold", None)
        if thr is None:
            gate_invert = os.environ.get("VLLM_PROACTIVE_GATE_INVERT", "0") == "1"
            thr = int(os.environ.get("VLLM_PROACTIVE_DECODE_THRESHOLD", "0")) if gate_invert else 0
            self._pass_threshold = thr
            self._gate_pass = None
        if thr <= 0:
            return False
        if self._gate_pass != self._pass:
            n = dp_gate_tokens(local_tokens)
            self._gate_pass, self._gate_skip = self._pass, (n is not None and n < thr)
        return self._gate_skip

    def _ensure_M(self, layer_idx: int, like: torch.Tensor) -> torch.Tensor:
        """Precompute (once) ``M = norm_weight ⊙ next_gate_weight`` as [H, E].

        The prediction needs only the next-layer expert SET, so the RMSNorm's
        per-row positive scale is irrelevant to ``topk`` and is dropped, and its
        elementwise weight folds into the gate:
            topk(rmsnorm(x) @ ngate) == topk(x @ M),  M[h,e] = norm_w[h]·ngate_w[e,h].
        Eliminates the RMSNorm kernel entirely (see experiments/dv_algebra.py)."""
        M = self.next_M.get(layer_idx)
        if M is None:
            nw = self.next_norm_weight[layer_idx].to(like.device, torch.float32)
            ngw = self.next_gate[layer_idx].weight.to(torch.float32)  # [E, H]
            M = (nw.unsqueeze(0) * ngw).t().contiguous().to(like.dtype)  # [H, E]
            self.next_M[layer_idx] = M
        return M

    def _ensure_dvM(self, layer_idx: int, like: torch.Tensor) -> torch.Tensor:
        """Precompute (once) ``dvM = dv @ M`` as [E, E]. Then the default-vector
        term ``(W@dv)@M`` collapses to ``W @ dvM`` -- a tiny [T,E]@[E,E] GEMM
        instead of the big [T,E]@[E,H] ``W@dv`` (N: H->E)."""
        dvM = self.next_dvM.get(layer_idx)
        if dvM is None:
            dv = self._dv_on(layer_idx, like).to(torch.float32)  # [E, H]
            M = self._ensure_M(layer_idx, like).to(torch.float32)
            self.next_dvM[layer_idx] = dvM = (dv @ M).contiguous().to(like.dtype)
        return dvM

    def _apply_bias(
        self, src_layer: int, logits_n: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """If the next router has a bias (gpt-oss), the RMSNorm per-row scalar is
        NOT droppable (it scales x@M against the constant bias) -> apply
        ``rinv·(x@M) + bias`` with rinv from the (approximate) residual ``x``."""
        if self.next_scoring.get(src_layer) == "sigmoid":
            # Nemotron-style router: scores = sigmoid(logits) + correction bias,
            # top-k over the scores. rinv restores the true logits scale.
            eps = self.next_norm_eps[src_layer]
            out = self._work_view("lg32", x.shape[0], logits_n.shape[1], torch.float32, x.device)
            torch.mul(logits_n, self._rinv(x, eps), out=out)
            return out.sigmoid_().add_(self.next_score_bias[src_layer])
        bias = self.next_bias.get(src_layer)
        if bias is None:
            return logits_n
        eps = self.next_norm_eps[src_layer]
        # fp32 result in a work buffer (the top-k kernel reads any dtype as fp32; the former cast back to
        # the logits dtype only re-introduced bf16 ties)
        out = self._work_view("lg32", x.shape[0], logits_n.shape[1], torch.float32, x.device)
        torch.mul(logits_n, self._rinv(x, eps), out=out)
        return out.add_(bias)

    def _actual_scores(self, layer_idx: int, logits: torch.Tensor) -> torch.Tensor:
        """The CURRENT layer's routing scores from its real gate logits, so the
        recorded 'actual' top-k set matches the model's selection rule."""
        if self.scoring.get(layer_idx) == "sigmoid":
            return torch.sigmoid(logits.float()) + self.score_bias[layer_idx].float()
        return logits

    def _scatter_w(
        self, w: torch.Tensor, ids: torch.Tensor, like: torch.Tensor
    ) -> torch.Tensor:
        """Scatter top-k routing weights to a dense [T, E] matrix (persistent
        scratch, so the hot path never allocates)."""
        n_tok = w.shape[0]
        if (
            self._wbuf is None
            or self._wbuf.shape[0] < n_tok
            or self._wbuf.dtype != like.dtype
            or self._wbuf.device != like.device
        ):
            self._wbuf = torch.empty(
                n_tok, self.num_experts, device=like.device, dtype=like.dtype
            )
        W = self._wbuf[:n_tok]
        W.zero_()
        W.scatter_(1, ids, w.to(like.dtype))
        return W

    def _predict_hops(
        self, layer_idx: int, h_resid: torch.Tensor, logits: torch.Tensor
    ) -> None:
        """Record-mode multi-hop prediction: from layer ``i``, predict the expert
        set of layers ``i+1 .. i+k`` (k = VLLM_DV_K).

        Two schemes, both scored per hop when possible:
          - "residual" (pure): ``topk(h_i @ M_{t-1})`` -- the SAME ``h`` for every
            hop (assumes the residual stream barely moves). No vectors needed.
          - "chained" (needs default vectors): propagate the approximate residual
            ``h <- h + W_{t-1} @ dv[t-1]`` through each intermediate MoE layer;
            hop 1 uses the layer's ACTUAL routing for W, later hops use the
            PREDICTED routing of the previous hop. Hop 1 == the wired
            ``default_vector`` scheme; hop j compounds its own set errors.
        """
        # (a) pure residual: one GEMM per hop, h unchanged.
        for j in range(1, self.k + 1):
            t = layer_idx + j
            if (t - 1) not in self.next_norm:
                break
            lg = h_resid @ self._ensure_M(t - 1, h_resid)
            lg = self._apply_bias(t - 1, lg, h_resid)
            _, ids_j = _route_topk(lg, self.top_k, renormalize=False)
            self._pending[(t, "residual", j)] = ids_j
        # (b) dv-chained: only when this model has default vectors loaded.
        if not self.default_vect:
            return
        w, ids = _route_topk(logits, self.top_k, renormalize=self.renormalize)
        cum = h_resid
        for j in range(1, self.k + 1):
            t = layer_idx + j
            if (t - 1) not in self.next_norm or (t - 1) not in self.default_vect:
                break
            dv = self._dv_on(t - 1, h_resid)  # [E, H] vectors of layer t-1
            W = self._scatter_w(w, ids, h_resid)
            cum = cum + W @ dv  # h_{t} ~= h_{t-1} + moe_out_{t-1} (skip attn)
            lg = cum @ self._ensure_M(t - 1, h_resid)
            lg = self._apply_bias(t - 1, lg, cum)
            w, ids = _route_topk(lg, self.top_k, renormalize=self.renormalize)
            self._pending[(t, "chained", j)] = ids

    def _work_view(self, name: str, n: int, width: int, dtype: torch.dtype, device) -> torch.Tensor:
        """[n, width] view of a grow-only buffer (rows rounded up to a power of two): after the profile
        run (max tokens) the per-layer predictor path allocates nothing."""
        buf = self._wbufs.get(name)
        if (buf is None or buf.shape[0] < n or buf.shape[1] != width or buf.dtype != dtype
                or buf.device != device):
            cap = max(64, 1 << max(0, n - 1).bit_length())
            buf = torch.empty(cap, width, dtype=dtype, device=device)
            self._wbufs[name] = buf
        return buf[:n]

    def _topk_out(self, n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        return (self._work_view("tk_val", n, self.top_k, torch.float32, device),
                self._work_view("tk_idx", n, self.top_k, torch.int64, device))

    @staticmethod
    def _rinv(x: torch.Tensor, eps: float) -> torch.Tensor:
        """RMSNorm 1/rms(x) per row in fp32 WITHOUT materializing x in fp32 ([T, 1] only)."""
        ss = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return torch.rsqrt(ss.square_().div_(x.shape[-1]).add_(eps))

    def predict_next_layer_load(self, layer_idx: int, h_resid: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """GPU-mover live path: this rank's predicted token count per expert for layer_idx + 1 ([E] fp32, in
        pred_load_by_layer[layer_idx + 1]). Two launches: the folded router GEMM lg = h @ M, then
        predict_next_layer_load_kernel (RMSNorm scale + bias/sigmoid + top-K + atomic histogram). The kernel ADDS
        into the buffer, so it must be zero on entry: the consumer re-zeroes it after reading (publish_pred_kernel, or
        the planner after the one-shot all-reduce); a buffer nobody consumed is reset here."""
        logits_n = torch.matmul(h_resid, M, out=self._work_view("lg", h_resid.shape[0], M.shape[1], M.dtype, h_resid.device))  # x@M
        T, E = logits_n.shape
        load = self._load_bufs.get(layer_idx + 1)
        if load is None or load.device != h_resid.device:
            load = torch.zeros(self.num_experts, device=h_resid.device, dtype=torch.float32); self._load_bufs[layer_idx + 1] = load
        sig = self.next_scoring.get(layer_idx) == "sigmoid"
        bias = self.next_score_bias.get(layer_idx) if sig else self.next_bias.get(layer_idx)
        e_pow2 = 1
        while e_pow2 < E: e_pow2 *= 2
        if getattr(load, "_moeinf_dirty", False):
            load.zero_()        # last forward's count was never consumed (layer not issued): reset before adding
        predict_next_layer_load_kernel[(triton.cdiv(T, 16),)](
            h_resid, logits_n, bias if bias is not None else logits_n, load, T, float(self.next_norm_eps.get(layer_idx, 1e-5)),
            H=h_resid.shape[1], E=E, K=self.top_k, HAS_BIAS=bias is not None, SIGMOID=sig, BLOCK_M=16, BLOCK_E=e_pow2, BLOCK_H=512, num_warps=4)
        load._moeinf_dirty = True   # cleared by whoever zeroes it on the GPU (publish kernel, or the planner after the all-reduce)
        self.pred_load_by_layer[layer_idx + 1] = load
        return load

    def _predict_full(
        self, layer_idx: int, h_resid: torch.Tensor, logits: torch.Tensor | None
    ) -> torch.Tensor:
        """Predict ``layer_idx + 1``'s expert SET and store its GPU load vector.

        Both schemes use the algebraic form (RMSNorm folded into ``M``):
          residual:        next_ids = topk(h @ M)               -- 1 GEMM, no routing
          default_vector:  next_ids = topk(h @ M + W @ dvM)     -- adds the d_l term
        ``W`` is the current routing scattered to [T, E]. With a next-router BIAS
        (gpt-oss) the RMSNorm scalar can't be dropped, so we apply
        ``logits_n = rinv·(x@M) + bias``, rinv from the residual ``h``. Returns ids."""
        M = self._ensure_M(layer_idx, h_resid)
        if (_HAS_TRITON and getattr(self, "gpu_publish", None) is not None and self.scheme != "default_vector"
                and os.environ.get("VLLM_PROACTIVE_FUSED_TAIL", "1") == "1"):
            self.predict_next_layer_load(layer_idx, h_resid, M)
            return None
        logits_n = torch.matmul(h_resid, M, out=self._work_view("lg", h_resid.shape[0], M.shape[1], M.dtype, h_resid.device))  # x@M
        if self.scheme == "default_vector" and logits is not None:
            w, ids = _route_topk(logits, self.top_k, renormalize=self.renormalize)
            W = self._scatter_w(w, ids, h_resid)
            logits_n = logits_n + W @ self._ensure_dvM(layer_idx, h_resid)
        # rinv uses x=h (exact for residual; default_vector+bias would need approx,
        # but that path needs vectors we only have for Qwen3, which is bias-free).
        logits_n = self._apply_bias(layer_idx, logits_n, h_resid)
        _, next_ids = _route_topk(logits_n, self.top_k, renormalize=False,
                                  out=self._topk_out(logits_n.shape[0], logits_n.device))
        self._store_load(layer_idx + 1, next_ids)
        return next_ids

    def _store_load(self, target: int, next_ids: torch.Tensor) -> None:
        """GPU load histogram for ``target`` via scatter_add, NOT torch.bincount:
        bincount is launch-bound (~5ms/forward of pure dispatch overhead,
        T-independent); scatter_add with a persistent ones buffer is ~3x cheaper
        (see dv_resid_decomp.py)."""
        flat = next_ids.reshape(-1)
        n = flat.numel()
        if self._ones is None or self._ones.shape[0] < n or self._ones.device != flat.device:
            self._ones = torch.ones(n, device=flat.device, dtype=torch.float32)
        load = self._load_bufs.get(target)
        if load is None or load.device != flat.device:
            load = torch.zeros(self.num_experts, device=flat.device, dtype=torch.float32)
            self._load_bufs[target] = load
        else:
            load.zero_()          # persistent per-target vector: consumed (published / all-reduced) at this layer
        load.scatter_add_(0, flat, self._ones[:n])
        self.pred_load_by_layer[target] = load

    def _predict_batched(self, layer_idx: int, h_resid: torch.Tensor) -> None:
        """Predict targets ``layer_idx+k .. layer_idx+k+stride-1`` in one shot
        (live path): one GEMM against the column-concatenated folded routers,
        one strided top-k, one scatter, one pinned D2H + event for the block."""
        s = self.stride
        t0 = layer_idx + self.k
        targets = [t for t in range(t0, t0 + s) if (t - 1) in self.next_norm]
        if any(self.next_scoring.get(t - 1) == "sigmoid" for t in targets):
            raise NotImplementedError(
                "VLLM_DV_STRIDE>1 is not wired for sigmoid+bias routers "
                "(Nemotron); use the default stride=1."
            )
        if not targets:
            return
        s_eff = len(targets)
        E = self.num_experts
        Mcat = self.next_Mcat.get(layer_idx)
        if Mcat is None or Mcat.shape[1] != s_eff * E:
            Mcat = torch.cat(
                [self._ensure_M(t - 1, h_resid) for t in targets], dim=1
            ).contiguous()
            self.next_Mcat[layer_idx] = Mcat
            biases = [self.next_bias.get(t - 1) for t in targets]
            self.next_bias_cat[layer_idx] = (
                torch.cat([b.float() for b in biases], dim=0)
                if all(b is not None for b in biases) else None
            )
        lg = h_resid @ Mcat  # [T, s_eff*E] -- one GEMM for the whole block
        bias_cat = self.next_bias_cat.get(layer_idx)
        if bias_cat is not None:
            # rinv from h is shared by all targets (same eps across layers).
            eps = self.next_norm_eps[targets[0] - 1]
            rinv = torch.rsqrt(
                h_resid.float().pow(2).mean(-1, keepdim=True) + eps
            )
            lg = (lg.float() * rinv + bias_cat).to(h_resid.dtype)
        ids = _route_topk_halves(lg, s_eff, E, self.top_k)  # [s_eff, T, K]
        # One scatter for every half: offset half j's ids by j*E.
        if (self._half_off is None or self._half_off.shape[0] < s
                or self._half_off.device != ids.device):
            self._half_off = (
                torch.arange(s, device=ids.device) * E
            ).view(-1, 1, 1)
        flat = (ids + self._half_off[:s_eff]).reshape(-1)
        n = flat.numel()
        if (self._ones is None or self._ones.shape[0] < n
                or self._ones.device != flat.device):
            self._ones = torch.ones(n, device=flat.device, dtype=torch.float32)
        load_cat = torch.zeros(
            s_eff * E, device=flat.device, dtype=torch.float32
        )
        load_cat.scatter_add_(0, flat, self._ones[:n])
        load2d = load_cat.view(s_eff, E)
        for j, t in enumerate(targets):
            self.pred_load_by_layer[t] = load2d[j]
        if not load2d.is_cuda:  # CPU (unit tests): no pinned stash
            return
        # One pinned D2H + ONE event for the block; per-target row views.
        ent = self._pin_cat.get(layer_idx)
        if ent is None or ent[0].shape[0] < s_eff:
            ent = (
                torch.empty(s_eff, E, dtype=torch.float32, pin_memory=True),
                torch.cuda.Event(),
            )
            self._pin_cat[layer_idx] = ent
        pin, ev = ent
        pin[:s_eff].copy_(load2d, non_blocking=True)
        ev.record()
        for j, t in enumerate(targets):
            self.pred_host[t] = (pin[j], ev)

    def _stash_host(self, target: int) -> None:
        """Issue a non-blocking D2H of ``target``'s predicted load into a pinned
        per-target buffer and record a completion event. The controller consumes
        it at hook (target-1); with prediction depth k >= 2 the copy was enqueued
        k-1 layers of GPU work earlier, so the event is already complete and the
        read costs ~0 (no queue drain). Buffers/events are reused across passes;
        an entry is always rewritten (step target-k) before it is consumed
        (hook target-1), so no cross-forward staleness."""
        load = self.pred_load_by_layer.get(target)
        if load is None or not load.is_cuda:
            return
        # DP-aware: under data parallelism each replica predicts from ITS OWN
        # batch but all replicas share one physical map -> sum the load across
        # the EP group so every rank's pinned prediction (and hence placement)
        # is identical. Collective: every rank runs step() for every layer, so
        # all ranks reach it in lock-step. No-op cost for pure-TP (equal loads).
        pub = getattr(self, "gpu_publish", None)
        if pub is not None:
            # GPU mover with fabric sync: the LOCAL load goes into symmetric memory with a flag; the planner
            # gathers and sums all ranks' vectors when it issues the layer (no NCCL collective here)
            pub(target, load)
            return
        if self._dp_reduce:
            import torch.distributed as dist

            from vllm.distributed.parallel_state import get_ep_group

            dist.all_reduce(load, group=get_ep_group().device_group)
        if os.environ.get("VLLM_PROACTIVE_MODE") == "gpu":
            return  # GPU planner consumes pred_load_by_layer[target] (now global) directly
        ent = self.pred_host.get(target)
        if ent is None:
            buf = torch.empty(
                self.num_experts, dtype=torch.float32, pin_memory=True
            )
            self.pred_host[target] = ent = (buf, torch.cuda.Event())
        buf, ev = ent
        buf.copy_(load, non_blocking=True)
        ev.record()

    def _score(
        self,
        layer_idx: int,
        pred_ids: torch.Tensor,
        actual_ids: torch.Tensor,
        scheme: str = "residual",
        hop: int = 1,
    ) -> None:
        """Record per-token set recall@k + load-vector cosine for this layer."""
        n_tok = actual_ids.shape[0]
        if pred_ids.shape[0] != n_tok:
            # Token count changed between layers (should not happen within a
            # forward); skip rather than mis-align.
            return
        k = self.top_k
        # Per-token set overlap: |pred ∩ actual| / k, averaged over tokens.
        # Build boolean membership masks over experts and AND them.
        pred_mask = torch.zeros(
            n_tok, self.num_experts, dtype=torch.bool, device=actual_ids.device
        )
        act_mask = torch.zeros_like(pred_mask)
        pred_mask.scatter_(1, pred_ids, True)
        act_mask.scatter_(1, actual_ids, True)
        overlap = (pred_mask & act_mask).sum(dim=1).float()  # [n_tok]
        recall = (overlap / k).mean().item()

        pred_load = pred_mask.sum(dim=0).float()
        act_load = act_mask.sum(dim=0).float()
        cos = torch.nn.functional.cosine_similarity(
            pred_load, act_load, dim=0
        ).item()

        self._rec_pass.append(self._pass)
        self._rec_layer.append(layer_idx)
        self._rec_recall.append(recall)
        self._rec_ntok.append(n_tok)
        self._rec_cos.append(cos)
        self._rec_hop.append(hop)
        self._rec_scheme.append(0 if scheme == "residual" else 1)
        self._pred_load.append(pred_load.to("cpu", dtype=torch.int32).numpy())
        self._actual_load.append(act_load.to("cpu", dtype=torch.int32).numpy())

        if self.flush_every > 0 and len(self._rec_recall) % self.flush_every == 0:
            self.dump()

    # -- output -----------------------------------------------------------
    def summary(self) -> str:
        if not self._rec_recall:
            return "[dv] no records"
        rec = np.asarray(self._rec_recall)
        cos = np.asarray(self._rec_cos)
        hop = np.asarray(self._rec_hop)
        sch = np.asarray(self._rec_scheme)
        lines = [f"[dv] k={self.k} records={len(rec)}"]
        for s, name in ((0, "residual"), (1, "chained")):
            for j in sorted(set(hop[sch == s].tolist())):
                m = (sch == s) & (hop == j)
                lines.append(
                    f"  {name} hop={j}: recall@{self.top_k}={rec[m].mean():.3f} "
                    f"load-cos={cos[m].mean():.3f} (n={int(m.sum())})"
                )
        return "\n".join(lines)

    def dump(self) -> None:
        if not self.dump_path or not self._rec_recall:
            return
        os.makedirs(os.path.dirname(self.dump_path) or ".", exist_ok=True)
        # one file per DP rank (each rank scores its own text): <path>_r<rank>.npz
        rank = int(os.environ.get("VLLM_DP_RANK", "0"))
        path = (self.dump_path[:-4] if self.dump_path.endswith(".npz") else self.dump_path) + f"_r{rank}.npz"
        _savez_atomic(
            path,
            pass_id=np.asarray(self._rec_pass, dtype=np.int64),
            layer=np.asarray(self._rec_layer, dtype=np.int64),
            recall=np.asarray(self._rec_recall, dtype=np.float32),
            num_tokens=np.asarray(self._rec_ntok, dtype=np.int64),
            load_cos=np.asarray(self._rec_cos, dtype=np.float32),
            pred_load=np.stack(self._pred_load).astype(np.int32),
            actual_load=np.stack(self._actual_load).astype(np.int32),
            top_k=np.int64(self.top_k),
            k=np.int64(self.k),
            hop=np.asarray(self._rec_hop, dtype=np.int64),
            scheme=np.asarray(self._rec_scheme, dtype=np.int64),
        )
        print(f"[dv] wrote {len(self._rec_recall)} records -> {path}")


# Module-global singleton (one engine/worker process).
_HARNESS: DefaultVectorHarness | None = None


_GATE_STAT = os.environ.get("VLLM_PROACTIVE_GATE_STAT", "mean")


def dp_gate_tokens(local_tokens: int | None) -> int | None:
    """DP-consistent token statistic for the pass gate. vLLM's DP metadata holds every rank's token count
    for this forward (the same CPU vector on all ranks). Default "mean" = tokens per rank averaged over the
    DP group: the controller's cost per forward is fixed while its gain scales with the total MoE work, so
    a step where one rank prefills and the rest decode (mean small, max large) is skipped along with pure
    decode steps. VLLM_PROACTIVE_GATE_STAT=max restores the any-rank-prefilling rule. Without DP metadata
    the local count is returned."""
    try:
        from vllm.forward_context import get_forward_context
        dpm = getattr(get_forward_context(), "dp_metadata", None)
        if dpm is not None:
            tok = dpm.num_tokens_across_dp_cpu
            if _GATE_STAT == "max":
                return int(tok.max())
            return int(tok.sum()) // max(1, int(tok.numel()))
    except Exception:  # noqa: BLE001
        pass
    return local_tokens


def get_dv_harness() -> DefaultVectorHarness | None:
    return _HARNESS


def wire_dv_predictor(
    layers,
    *,
    top_k: int,
    num_experts: int,
    renormalize: bool,
    gate_attr: str,
    mlp_attr: str = "mlp",
    norm_attr: str = "post_attention_layernorm",
):
    """Wire the DV-predictor harness onto a model's decoder layers (no-op unless
    VLLM_DV_PREDICT=1). Call once from the model's ``Model.__init__`` after the
    decoder layers are built; then, in the MoE decoder layer's forward right after
    the pre-MoE norm, add::

        _dv = get_dv_harness()
        if _dv is not None and getattr(self, "dv_key", None) is not None:
            _dv.step(self.dv_key, residual, hidden_states)

    To support a NEW model you set ``gate_attr`` (the router module on the MoE
    block: 'gate' for Qwen3/Nemotron-3, 'router' for gpt-oss), ``mlp_attr`` (the
    MoE block attribute on the decoder layer: 'mlp', or 'mixer' for Nemotron-H)
    and ``norm_attr`` (the norm feeding the MoE block: 'post_attention_layernorm',
    or 'norm' for Nemotron-H), plus the expert/top-k counts. A decoder layer is an
    MoE layer iff its ``mlp_attr`` module has both ``gate_attr`` and ``experts``.

    Every harness key is the **MoE ordinal** (enumerate(model.moe_layers)), which
    is what the proactive controller and the EPLB maps use; the ordinal is stamped
    on the layer as ``layer.dv_key``. For all-MoE stacks it equals ``layer_idx``;
    for interleaved models (Nemotron-3: Mamba/attention between MoE layers) the
    two differ and only the ordinal is correct.
    """
    harness = maybe_init_dv_harness(
        top_k=top_k, renormalize=renormalize, num_experts=num_experts
    )
    if harness is None:
        return None

    def _moe_block(layer):
        blk = getattr(layer, mlp_attr, None)
        if blk is not None and hasattr(blk, gate_attr) and hasattr(blk, "experts"):
            return blk
        return None

    moe = [layer for layer in layers if _moe_block(layer) is not None]
    if not moe:
        raise RuntimeError(
            f"DV predictor: no MoE layers found (mlp_attr={mlp_attr!r}, "
            f"gate_attr={gate_attr!r})."
        )
    for pos, layer in enumerate(moe):
        layer.dv_key = pos
        nxt = moe[pos + 1] if pos + 1 < len(moe) else None
        harness.register_layer(
            pos,
            gate=getattr(_moe_block(layer), gate_attr),
            next_norm=getattr(nxt, norm_attr) if nxt is not None else None,
            next_gate=getattr(_moe_block(nxt), gate_attr) if nxt is not None else None,
        )
    return harness


def maybe_init_dv_harness(
    *, top_k: int, renormalize: bool, num_experts: int
) -> DefaultVectorHarness | None:
    """Build the singleton harness if ``VLLM_DV_PREDICT`` is set; else None."""
    global _HARNESS
    if os.environ.get("VLLM_DV_PREDICT", "0") != "1":
        return None
    if _HARNESS is not None:
        return _HARNESS
    # When the proactive controller consumes the predictions, EVERY EP rank needs
    # them (each rank computes an identical placement, so the collective mover
    # stays in lock-step). For accuracy-only diagnostic runs there is no
    # controller, so activate on TP rank 0 only -- a single writer that records
    # once and owns the dump path (else workers race/overwrite VLLM_DV_DUMP).
    proactive = os.environ.get("VLLM_PROACTIVE_EPLB", "0") == "1"
    if not proactive:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            if get_tensor_model_parallel_rank() != 0:
                return None
        except Exception:
            pass  # offline / no distributed init -> assume single writer
    # The residual scheme uses only model weights (M = norm_w ⊙ next_gate_w), so it
    # needs NO default vectors -> VLLM_DV_BUFF_DIR is optional there (e.g. gpt-oss).
    scheme = os.environ.get("VLLM_DV_SCHEME", "default_vector")
    buff_dir = os.environ.get("VLLM_DV_BUFF_DIR", "")
    if scheme != "residual" and (not buff_dir or not os.path.isdir(buff_dir)):
        raise RuntimeError(
            f"VLLM_DV_SCHEME={scheme} needs default vectors but VLLM_DV_BUFF_DIR is "
            f"unset/invalid: {buff_dir!r} (use VLLM_DV_SCHEME=residual for none)"
        )
    if (proactive and scheme != "residual"
            and (int(os.environ.get("VLLM_DV_K", "1")) > 1
                 or int(os.environ.get("VLLM_DV_STRIDE", "1")) > 1)):
        raise RuntimeError(
            "Live multi-hop/batched prediction (VLLM_DV_K>1 or VLLM_DV_STRIDE>1 "
            "under VLLM_PROACTIVE_EPLB) supports only VLLM_DV_SCHEME=residual "
            "(the dv term is hop-1-only)."
        )
    _HARNESS = DefaultVectorHarness(
        buff_dir=buff_dir,
        top_k=top_k,
        renormalize=renormalize,
        num_experts=num_experts,
        k=int(os.environ.get("VLLM_DV_K", "1")),
        dump_path=os.environ.get("VLLM_DV_DUMP") or None,
        # Under the proactive controller, skip the diagnostic host-copy scoring;
        # only the GPU pred_load_by_layer is consumed.
        record=(not proactive) and (os.environ.get("VLLM_DV_DUMP") is not None),
    )
    print(
        f"[dv] default-vector harness on: buff_dir={buff_dir} "
        f"top_k={top_k} renorm={renormalize} experts={num_experts} "
        f"k={_HARNESS.k} record={_HARNESS.record} proactive={proactive}"
    )
    import atexit

    atexit.register(lambda: (print(_HARNESS.summary()), _HARNESS.dump()))
    return _HARNESS


class DefaultVectorLoadPredictor:
    """``LoadPredictor``-compatible view over the live default-vector harness.

    ``predict(pass_id, layer, k)`` returns the harness's GPU-resident predicted
    load for ``layer + k`` -- the bincount of the default-vector forward's
    predicted top-k ids -- which ``MinMoveEplbPolicy`` consumes directly. Online
    (no precompute): predictions exist only once the forward has reached the
    predicting layer, so the controller must run live (``_precompute = False``).

    Availability (k=1, the wired depth): at MoE layer ``i``'s expert pre-hook the
    harness has already run its ``step`` for layers ``< i`` (sync, k=0 -> reads
    ``[i]`` produced at step ``i-1``) and for layer ``i`` itself (overlap, k=1 ->
    reads ``[i+1]`` produced at step ``i``, which runs just before ``self.mlp``).
    Layer 0 has no predictor upstream -> uniform fallback = "balanced", so MinMove
    leaves it unmoved.
    """

    def __init__(
        self,
        harness: DefaultVectorHarness,
        num_moe_layers: int,
        num_logical_experts: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.harness = harness
        self.num_moe_layers = num_moe_layers
        self.num_logical_experts = num_logical_experts
        self.device = device

    def predict(self, pass_id: int, layer: int, k: int) -> torch.Tensor:
        target = min(layer + k, self.num_moe_layers - 1)
        load = self.harness.pred_load_by_layer.get(target)
        if load is None:
            # No upstream prediction (e.g. layer 0) -> uniform load = balanced, so
            # the min-move policy makes no move for this layer.
            return torch.ones(self.num_logical_experts, device=self.device)
        return load

    def predict_pass(self, pass_id: int, k: int) -> torch.Tensor:
        rows = [self.predict(pass_id, layer, k) for layer in range(self.num_moe_layers)]
        return torch.stack(rows, dim=0)
