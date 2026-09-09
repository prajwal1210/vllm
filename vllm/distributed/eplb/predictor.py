# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-ahead expert load predictors for *proactive* EPLB.

Reactive EPLB (``eplb_state.py``) rebalances from a trailing window of *past*
physical load. The proactive controller instead asks a predictor, while we are
computing layer ``i`` in forward pass ``p``, for the *logical* expert load that
layer ``i + k`` will see -- so we can move experts during the k-layer compute
window and have layer ``i + k`` already balanced when it executes.

This module defines the pluggable predictor interface and an **oracle**
implementation that reads a recorded routing trace (the MoEInf
``vllm_expert_load`` dump) and returns the *actual* future load. The oracle
isolates the load-balancing mechanism from prediction error; a real
default-vector predictor swaps in behind the same interface later.

Load vectors are over **logical** experts (placement-independent), shape
``[num_logical_experts]`` -- exactly what ``DefaultEplbPolicy.rebalance_experts``
consumes as its ``weight`` row.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

__all__ = ["LoadPredictor", "OracleLoadPredictor", "build_dense_load"]


class LoadPredictor(ABC):
    """Predicts per-logical-expert load ``k`` layers ahead.

    Implementations must be deterministic given ``(pass_id, layer, k)`` so that
    every EP rank computes an identical placement and the collective weight
    movement stays in lock-step.
    """

    #: number of logical experts the predictor returns load for
    num_logical_experts: int
    #: number of MoE layers (load for layer >= this is clamped to the last)
    num_moe_layers: int

    @abstractmethod
    def predict(self, pass_id: int, layer: int, k: int) -> torch.Tensor:
        """Return predicted load for ``layer + k`` as ``[num_logical_experts]``.

        Args:
            pass_id: index of the current forward pass.
            layer: index of the MoE layer currently executing.
            k: look-ahead depth in layers (``1 <= k <= 4`` in this study).
        """
        raise NotImplementedError

    def predict_pass(self, pass_id: int, k: int) -> torch.Tensor:
        """Predicted load for every layer of a pass: ``[num_moe_layers, E]``.

        Default loops ``predict`` per layer; subclasses with a dense backing
        store may override for speed.
        """
        rows = [self.predict(pass_id, layer, k) for layer in range(self.num_moe_layers)]
        return torch.stack(rows, dim=0)


def build_dense_load(
    counts: np.ndarray,
    pass_id: np.ndarray,
    layer_idx: np.ndarray,
    num_layers: int,
) -> np.ndarray:
    """Scatter per-record histograms into a dense ``L[pass, layer, expert]``.

    Mirrors ``MoEInf/analysis/analyze_imbalance.build_dense`` (kept here so the
    fork is self-contained). ``counts`` is ``[num_records, num_experts]`` and
    ``pass_id`` / ``layer_idx`` are ``[num_records]``. Passes are renumbered to a
    dense ``0..P-1`` range in first-seen order.
    """
    num_records, num_experts = counts.shape
    uniq_passes = np.unique(pass_id)
    pass_pos = {int(p): i for i, p in enumerate(uniq_passes)}
    n_pass = len(uniq_passes)
    dense = np.zeros((n_pass, num_layers, num_experts), dtype=np.int64)
    for r in range(num_records):
        p = pass_pos[int(pass_id[r])]
        l = int(layer_idx[r])
        if 0 <= l < num_layers:
            dense[p, l] += counts[r]
    return dense


class OracleLoadPredictor(LoadPredictor):
    """Perfect predictor backed by a recorded routing trace.

    ``predict(pass_id, layer, k)`` returns ``L[pass_id, min(layer + k, last), :]``
    -- the true future load -- where ``L`` is the dense logical-expert histogram
    built from a ``vllm_expert_load`` dump (recorded with expert parallelism
    *disabled*, so ids are global logical experts).

    The dump's pass axis is renumbered densely; ``pass_id`` passed to ``predict``
    is taken modulo the number of recorded passes so a live run longer than the
    trace wraps around rather than clamping to a single stale pass.
    """

    def __init__(
        self,
        dense_load: np.ndarray,
        *,
        tokens_per_pass: np.ndarray | None = None,
        device: str | torch.device = "cpu",
    ):
        assert dense_load.ndim == 3, "expected L[pass, layer, expert]"
        # VLLM_PROACTIVE_ORACLE_NOISE=n in [0,1): emulate a predictor of accuracy
        # (1-n). pred = (1-n)*true + n*perm(true) per (pass,layer), seeded so all EP
        # ranks agree -> a fraction n of the hot-expert mass is misplaced (errors are
        # harmful). Lets us measure how the proactive win degrades with accuracy
        # before the real default-vector predictor is in. See DEFAULT_VECTOR_INTEGRATION.md
        import os as _os
        _noise = float(_os.environ.get("VLLM_PROACTIVE_ORACLE_NOISE", "0") or "0")
        if _noise > 0:
            _rng = np.random.default_rng(0)
            _Ln = np.asarray(dense_load, dtype=np.float32).copy()
            _P, _NL, _E = _Ln.shape
            for _p in range(_P):
                for _l in range(_NL):
                    _Ln[_p, _l] = (1 - _noise) * _Ln[_p, _l] + _noise * _Ln[_p, _l][_rng.permutation(_E)]
            dense_load = _Ln
            print(f"[OracleLoadPredictor] noise={_noise:.2f} (accuracy={1 - _noise:.2f})", flush=True)
        self._L = torch.as_tensor(dense_load, dtype=torch.float32, device=device)
        self.num_passes = self._L.shape[0]
        self.num_moe_layers = self._L.shape[1]
        self.num_logical_experts = self._L.shape[2]
        # Per-pass token count (= topk_ids.shape[0]); lets callers tell decode
        # passes (small) from prefill/mixed (large). None if unavailable.
        self._tok = tokens_per_pass

    @classmethod
    def from_dump(
        cls,
        dump_path: str,
        *,
        num_layers: int | None = None,
        decode_threshold: int | None = None,
        device: str | torch.device = "cpu",
    ) -> "OracleLoadPredictor":
        """Load an ``expert_load_rank*.npz`` dump into an oracle.

        Args:
            dump_path: path to the ``.npz`` written by the plugin.
            num_layers: MoE layer count; defaults to ``meta['num_layers']``.
            decode_threshold: if set, keep only passes whose ``num_tokens`` is
                ``<= threshold`` (isolates decode steps, the load-balancing
                regime of interest).
        """
        data = np.load(dump_path, allow_pickle=True)
        counts = data["counts"]
        pass_id = data["pass_id"]
        layer_idx = data["layer_idx"]
        num_tokens = data["num_tokens"]
        meta = data["meta"].item() if "meta" in data else {}
        if num_layers is None:
            num_layers = int(meta.get("num_layers", int(layer_idx.max()) + 1))

        dense = build_dense_load(counts, pass_id, layer_idx, num_layers)

        # tokens-per-pass from any one layer's record (= topk_ids.shape[0]);
        # NOT the histogram sum (which is num_tokens * top_k). Densely aligned
        # with `dense`'s pass axis.
        uniq_passes = np.unique(pass_id)
        tok_pp = np.zeros(len(uniq_passes), dtype=np.int64)
        seen = set()
        pass_pos = {int(p): i for i, p in enumerate(uniq_passes)}
        for r in range(len(pass_id)):
            pid = int(pass_id[r])
            if pid not in seen:
                tok_pp[pass_pos[pid]] = int(num_tokens[r])
                seen.add(pid)

        if decode_threshold is not None:
            keep = np.where(tok_pp <= decode_threshold)[0]
            dense = dense[keep]
            tok_pp = tok_pp[keep]

        return cls(dense, tokens_per_pass=tok_pp, device=device)

    def predict(self, pass_id: int, layer: int, k: int) -> torch.Tensor:
        p = pass_id % self.num_passes
        target = min(layer + k, self.num_moe_layers - 1)
        return self._L[p, target]

    def predict_pass(self, pass_id: int, k: int) -> torch.Tensor:
        p = pass_id % self.num_passes
        # shift each layer's load up by k, clamping the top k layers to the last
        idx = torch.arange(self.num_moe_layers) + k
        idx = torch.clamp(idx, max=self.num_moe_layers - 1)
        return self._L[p].index_select(0, idx)


class TokenOracleLoadPredictor(LoadPredictor):
    """Exact per-batch oracle keyed by token identity.

    Loads a per-token routing table ``(prompt_id, position) -> [layer, topk]``
    recorded by ``token_recorder`` (under batch-invariant determinism the routing
    is a function of the token alone, not its batch). Each forward, it looks up
    the *actual current batch's* tokens and sums their layer-(i+k) routing -> the
    exact load that layer will see. This is the batch-correct oracle: unlike the
    pass-indexed ``OracleLoadPredictor``, it never assumes pass alignment.
    """

    def __init__(
        self,
        dump_path: str,
        *,
        num_layers: int,
        num_logical: int,
    ):
        data = np.load(dump_path, allow_pickle=True)
        pid, pos, layer, topk = (
            data["pid"], data["pos"], data["layer"], data["topk"]
        )
        self.num_moe_layers = num_layers
        self.num_logical_experts = num_logical
        self.num_passes = 1  # not pass-indexed
        self.top_k = int(topk.shape[1])
        # (pid, pos) -> int32[num_layers, top_k] routing table
        table: dict[tuple, np.ndarray] = {}
        for i in range(len(pid)):
            key = (int(pid[i]), int(pos[i]))
            arr = table.get(key)
            if arr is None:
                arr = np.full((num_layers, self.top_k), -1, dtype=np.int32)
                table[key] = arr
            arr[int(layer[i])] = topk[i]
        self._table = table
        self._last_keyid: int | None = None
        self._batch_routing: np.ndarray | None = None  # [N, num_layers, top_k]

    def _ensure_batch(self) -> None:
        from .token_recorder import current_batch_keys

        cur_pid, cur_pos = current_batch_keys()
        if cur_pid is None:
            self._batch_routing = None
            return
        keyid = id(cur_pid)
        if keyid == self._last_keyid:
            return  # same forward, reuse
        n = len(cur_pid)
        routing = np.full((n, self.num_moe_layers, self.top_k), -1, dtype=np.int32)
        tbl = self._table
        hits = 0
        for i in range(n):
            arr = tbl.get((int(cur_pid[i]), int(cur_pos[i])))
            if arr is not None:
                routing[i] = arr
                hits += 1
        self._batch_routing = routing
        self._last_keyid = keyid
        # match-rate instrumentation (the load-bearing check: did the token-keyed
        # lookup actually hit the recorded table for this batch?)
        self._dbg_batches = getattr(self, "_dbg_batches", 0) + 1
        self._dbg_hits = getattr(self, "_dbg_hits", 0) + hits
        self._dbg_tok = getattr(self, "_dbg_tok", 0) + n
        if self._dbg_batches % 50 == 0:
            import logging
            logging.getLogger("vllm").info(
                "TokenOracle match: batch n=%d hits=%d (%.1f%%) | cumulative %d/%d (%.1f%%)",
                n, hits, 100.0 * hits / max(n, 1),
                self._dbg_hits, self._dbg_tok,
                100.0 * self._dbg_hits / max(self._dbg_tok, 1),
            )

    def predict(self, pass_id: int, layer: int, k: int) -> torch.Tensor:
        self._ensure_batch()
        if self._batch_routing is None:
            return torch.zeros(self.num_logical_experts)
        target = min(layer + k, self.num_moe_layers - 1)
        tk = self._batch_routing[:, target, :].ravel()
        tk = tk[tk >= 0]
        load = np.bincount(tk, minlength=self.num_logical_experts).astype(np.float32)
        return torch.from_numpy(load)

    def predict_pass(self, pass_id: int, k: int) -> torch.Tensor:
        return torch.stack(
            [self.predict(pass_id, l, k) for l in range(self.num_moe_layers)]
        )
