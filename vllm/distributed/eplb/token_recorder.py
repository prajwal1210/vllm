# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-token MoE routing recorder.

Records, for every token, its expert routing at every MoE layer, keyed by
``(prompt_id, position, layer)`` where ``prompt_id = hash(prompt_token_ids)`` is
stable across runs (same prompt -> same tokens -> same id). This keying is
immune to the run-to-run batching nondeterminism (async request arrival): the
same ``(prompt, position)`` token routes identically under batch-invariant
kernels regardless of which batch it lands in.

Two records of the same workload can then be aligned **by token key** (not by
pass index), and a token-keyed oracle can, at replay time, look up the *actual*
current batch's tokens to get the exact per-layer load.

Enable by setting ``VLLM_TOKEN_RECORD=<out_dir>``. Captured in the fork:
  - the per-forward token->(prompt_id, position) map is set in the model runner
    just before the forward (`set_batch`);
  - each MoE router records its layer's topk ids (`record_layer`).
Output: ``<out_dir>/token_routes_rank{R}.npz`` written at exit.
"""

from __future__ import annotations

import atexit
import os

import numpy as np

_recorder: "TokenRouteRecorder | None" = None

# Process-wide per-forward token keys, shared by the recorder (write routing) and
# the token oracle (read the current batch). Set once per forward by the model
# runner via capture_batch_keys(); read via current_batch_keys().
_pid_cache: dict = {}
_cur_pid: np.ndarray | None = None
_cur_pos: np.ndarray | None = None
_capture: bool | None = None


def should_capture() -> bool:
    """Whether to capture per-token (prompt_id, position) this run (record mode
    or token-oracle replay)."""
    global _capture
    if _capture is None:
        _capture = bool(
            os.environ.get("VLLM_TOKEN_RECORD")
            or os.environ.get("VLLM_PROACTIVE_TOKEN_ORACLE")
        )
    return _capture


def _hash_prompt(prompt_token_ids) -> int:
    return hash(tuple(int(t) for t in prompt_token_ids)) & 0x7FFFFFFFFFFFFFFF


def capture_batch_keys(req_ids, num_scheduled, positions_np, requests) -> None:
    """Set this forward's per-token (prompt_id, position). Tokens are laid out by
    request in req_ids order, num_scheduled[req] each (the order the routers see)."""
    global _cur_pid, _cur_pos
    pids: list[int] = []
    for req in req_ids:
        n = int(num_scheduled[req])
        state = requests.get(req)
        if state is None or getattr(state, "prompt_token_ids", None) is None:
            pid = -1
        else:
            pid = _pid_cache.get(req)
            if pid is None:
                pid = _hash_prompt(state.prompt_token_ids)
                _pid_cache[req] = pid
        pids.extend([pid] * n)
    ntok = len(pids)
    _cur_pid = np.asarray(pids, dtype=np.int64)
    _cur_pos = np.asarray(positions_np[:ntok], dtype=np.int32)


def current_batch_keys():
    """(pid_array, pos_array) for the current forward, or (None, None)."""
    return _cur_pid, _cur_pos


def get_token_recorder() -> "TokenRouteRecorder | None":
    """Return the process-wide recorder, constructing it if VLLM_TOKEN_RECORD set."""
    global _recorder
    if _recorder is None:
        out = os.environ.get("VLLM_TOKEN_RECORD")
        if out:
            _recorder = TokenRouteRecorder(out)
    return _recorder


class TokenRouteRecorder:
    def __init__(self, out_dir: str, flush_every: int = 200):
        self.out_dir = out_dir
        # stable prompt id per request (assigned on first sight)
        self._req_pid: dict[str, int] = {}
        # per-MoE-layer index per router object (first-seen order)
        self._router_layer: dict[int, int] = {}
        self._next_layer = 0
        # current forward's per-token keys (set by set_batch, read by record_layer)
        self._cur_pid: np.ndarray | None = None
        self._cur_pos: np.ndarray | None = None
        # accumulated flat records
        self._pid: list[np.ndarray] = []
        self._pos: list[np.ndarray] = []
        self._layer: list[np.ndarray] = []
        self._topk: list[np.ndarray] = []
        self._rank: int | None = None
        self._world: int | None = None
        self._flush_every = flush_every
        self._forwards = 0
        atexit.register(self._dump)

    def record_layer(self, router, topk_ids_np: np.ndarray) -> None:
        """Record one MoE layer's per-token topk for the current forward."""
        cur_pid, cur_pos = current_batch_keys()
        if cur_pid is None:
            return
        key = id(router)
        layer = self._router_layer.get(key)
        if layer is None:
            layer = self._next_layer
            self._router_layer[key] = layer
            self._next_layer += 1
        n = topk_ids_np.shape[0]
        if n != cur_pid.shape[0]:
            n = min(n, cur_pid.shape[0])  # be defensive about padding
        self._pid.append(cur_pid[:n].copy())
        self._pos.append(cur_pos[:n].copy())
        self._layer.append(np.full(n, layer, dtype=np.int16))
        self._topk.append(topk_ids_np[:n].astype(np.int32, copy=True))
        if layer == 0:
            self._forwards += 1
            if self._forwards % self._flush_every == 0:
                self._dump()

    def capture_rank(self) -> None:
        if self._rank is None:
            try:
                from vllm.distributed.parallel_state import get_ep_group

                g = get_ep_group().device_group
                self._rank, self._world = g.rank(), g.size()
            except Exception:
                self._rank, self._world = 0, 1

    def _dump(self) -> None:
        if not self._pid:
            return
        self.capture_rank()
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"token_routes_rank{self._rank}.npz")
        tmp = path + ".tmp.npz"
        np.savez(
            tmp,
            pid=np.concatenate(self._pid),
            pos=np.concatenate(self._pos),
            layer=np.concatenate(self._layer),
            topk=np.concatenate(self._topk, axis=0),
            meta=np.array(
                {"rank": self._rank, "world": self._world,
                 "num_layers": self._next_layer},
                dtype=object,
            ),
        )
        os.replace(tmp, path)
