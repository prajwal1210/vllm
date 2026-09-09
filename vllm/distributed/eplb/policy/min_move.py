# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal-move EPLB placement policy for *proactive* per-step rebalancing.

``DefaultEplbPolicy`` recomputes the whole expert->GPU assignment from scratch
every call (greedy LPT packing). That is straggler-optimal but, driven per step,
churns most experts between GPUs even when the load is temporally stable -- far
too much weight movement to hide in a k-layer compute window.

This policy instead starts from the *current* placement (``old_global_expert
_indices``) and applies the fewest swaps that bring the layer within a tolerance
of balance: repeatedly swap the hottest expert on the busiest GPU with the
coldest expert on the emptiest GPU, stopping when balanced or when a swap would
only relocate the peak. Experts that are already well-placed never move, so the
per-step move count tracks load *volatility*, not load *magnitude* -- the
property the proactive controller needs.

This is the production port of ``MoEInf/analysis/balance_sim.rebalance_
incremental`` (the Phase-0 feasibility model). It supports only the
no-redundancy case (``num_replicas == num_logical_experts``), which is the
regime under study; with redundant experts it defers to ``DefaultEplbPolicy``.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from .abstract import AbstractEplbPolicy
from .default import DefaultEplbPolicy

# Balance tolerance: stop swapping once max GPU load <= mean * (1 + TOL).
# Profiling showed the imbalance is paid per layer inside the combine
# all-reduce; a 5% stop tolerance left the pipelined placement at straggler
# 1.023 vs EPLB's 1.011 -- override via VLLM_PROACTIVE_TOL to trade a few more
# swaps for a tighter tail.
DEFAULT_TOL = float(os.environ.get("VLLM_PROACTIVE_TOL", "0.05"))


def _rebalance_layer_inplace(
    phy2log: np.ndarray,
    load: np.ndarray,
    num_ranks: int,
    tol: float,
    cap: int,
) -> None:
    """Minimal-move incremental rebalance of one layer, mutating ``phy2log``.

    ``phy2log``: [num_replicas] permutation of logical ids (slot -> logical).
    ``load``: [num_logical_experts] load per logical id.
    Swaps are done on *slots* (so unchanged experts keep their exact slot),
    which is the minimal-movement realization of a GPU<->GPU expert exchange.
    """
    num_replicas = phy2log.shape[0]
    slots_per_rank = num_replicas // num_ranks
    moves = 0
    while moves < cap:
        per_phys = load[phy2log]
        gpu_load = per_phys.reshape(num_ranks, slots_per_rank).sum(axis=1)
        m = gpu_load.mean()
        if m <= 0 or gpu_load.max() <= m * (1 + tol):
            break
        hi = int(gpu_load.argmax())
        lo = int(gpu_load.argmin())
        hi_base, lo_base = hi * slots_per_rank, lo * slots_per_rank
        hi_slots = per_phys[hi_base : hi_base + slots_per_rank]
        lo_slots = per_phys[lo_base : lo_base + slots_per_rank]
        slot_h = hi_base + int(hi_slots.argmax())  # hottest on busiest GPU
        slot_l = lo_base + int(lo_slots.argmin())  # coldest on emptiest GPU
        eh, el = int(phy2log[slot_h]), int(phy2log[slot_l])
        if load[eh] <= load[el]:
            break  # swap would not move load from hi to lo
        # Stop if the swap merely relocates the peak (e.g. one dominant expert
        # no placement can balance) instead of lowering it -- prevents churn.
        if gpu_load[lo] + load[eh] - load[el] >= gpu_load[hi]:
            break
        phy2log[slot_h], phy2log[slot_l] = el, eh
        moves += 2


class MinMoveEplbPolicy(AbstractEplbPolicy):
    """Incremental, movement-bounded placement policy (see module docstring)."""

    tol: float = DEFAULT_TOL

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_layers, num_logical_experts = weight.shape

        # Redundancy / cold-start are out of scope for the incremental policy;
        # defer to the from-scratch default (correctness over move-count there).
        if num_replicas != num_logical_experts or old_global_expert_indices is None:
            return DefaultEplbPolicy.rebalance_experts(
                weight, num_replicas, num_groups, num_nodes, num_ranks,
                old_global_expert_indices,
            )

        weight_np = weight.float().cpu().numpy()
        old_np = old_global_expert_indices.cpu().numpy().astype(np.int64)
        assert old_np.shape == (num_layers, num_replicas)
        cap = 2 * num_replicas  # bound on swaps per layer

        phy2log_np = old_np.copy()
        for layer in range(num_layers):
            _rebalance_layer_inplace(
                phy2log_np[layer], weight_np[layer], num_ranks, cls.tol, cap
            )

        # v0.27.1 policy contract: return only phy2log (CPU). Logical maps are derived by
        # the caller with eplb_state.compute_logical_maps (no redundancy -> one replica each).
        return torch.from_numpy(phy2log_np)
