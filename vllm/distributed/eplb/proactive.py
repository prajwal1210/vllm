# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Proactive, per-layer expert placement controller.

Given a predicted *logical* load vector for a single MoE layer, compute the
target ``physical_to_logical`` map for that layer with the existing EPLB policy
(``DefaultEplbPolicy.rebalance_experts``), then diff it against the layer's
current map to obtain the cross-rank weight moves the mover must execute.

This is the planning half of the proactive controller: it produces the same
``new_physical_to_logical_map`` that ``rearrange_expert_weights_inplace`` /
``move_to_buffer`` consume, but driven per layer by a predictor instead of the
whole-model trailing-window load. The execution half (issuing the moves on a
side stream during the k-layer window, advancing the per-layer maps) is wired
into ``EplbState`` separately; this module is pure planning so it is unit
testable on CPU without a GPU or a process group.

Reusing the policy means we inherit ``preserve_intragpu_slots`` -- experts that
stay on a GPU keep their slot, so consecutive placements differ only by the
experts that actually change GPU. Combined with temporal load stability, the
per-step move count stays small (the Phase-0 bet).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .policy import AbstractEplbPolicy, MinMoveEplbPolicy
from .predictor import LoadPredictor


@dataclass
class ProactivePlanConfig:
    """Static expert-parallel geometry needed to plan a placement.

    Mirrors the quantities ``EplbState.rearrange`` passes to the policy.
    """

    num_logical_experts: int
    num_replicas: int  # == num_physical_experts (logical + redundant)
    num_groups: int
    num_nodes: int
    num_ranks: int  # EP size
    num_moe_layers: int

    def __post_init__(self) -> None:
        assert self.num_replicas % self.num_ranks == 0, (
            "num_replicas must be divisible by num_ranks"
        )
        assert self.num_logical_experts % self.num_groups == 0
        assert self.num_groups % self.num_nodes == 0

    @property
    def slots_per_rank(self) -> int:
        return self.num_replicas // self.num_ranks


@dataclass
class LayerPlan:
    """Result of planning one layer's placement."""

    new_physical_to_logical_map: torch.Tensor  # [num_replicas]
    new_logical_to_physical_map: torch.Tensor  # [num_logical_experts, maxslots]
    new_logical_replica_count: torch.Tensor  # [num_logical_experts]
    incoming_moves: int  # expert weights this rank-set must fetch over the net
    changed_slots: int  # physical slots whose logical id changed


class ProactivePlacementController:
    """Plans proactive per-layer expert placements from predicted load."""

    def __init__(
        self,
        config: ProactivePlanConfig,
        predictor: LoadPredictor,
        *,
        k: int = 1,
        policy: type[AbstractEplbPolicy] = MinMoveEplbPolicy,
    ):
        self.config = config
        self.predictor = predictor
        self.k = k
        self.policy = policy

    # -- core planning ------------------------------------------------------

    def plan_layer(
        self,
        layer: int,
        predicted_load: torch.Tensor,
        old_physical_to_logical_map: torch.Tensor,
    ) -> LayerPlan:
        """Plan the target placement for one layer.

        Args:
            layer: MoE layer index (only used for bookkeeping by callers).
            predicted_load: ``[num_logical_experts]`` predicted logical load.
            old_physical_to_logical_map: ``[num_replicas]`` current map for this
                layer (the policy uses it to preserve in-GPU slots).

        Returns:
            A :class:`LayerPlan` carrying the new per-layer maps plus the move
            counts (for cost / overlap-budget accounting).
        """
        cfg = self.config
        weight = predicted_load.reshape(1, cfg.num_logical_experts)
        old = old_physical_to_logical_map.reshape(1, cfg.num_replicas)

        # v0.27.1: the policy returns only phy2log ([1, num_replicas], CPU); derive the
        # logical maps the same way EplbState does. Local import: eplb_state imports us.
        from .eplb_state import compute_logical_maps

        phy2log = self.policy.rebalance_experts(
            weight,
            cfg.num_replicas,
            cfg.num_groups,
            cfg.num_nodes,
            cfg.num_ranks,
            old,
        )
        log2phy, logcnt = compute_logical_maps(phy2log, cfg.num_logical_experts)
        new_phy2log = phy2log[0]
        incoming, changed = self.count_cross_rank_moves(
            old_physical_to_logical_map, new_phy2log, cfg.num_ranks
        )
        return LayerPlan(
            new_physical_to_logical_map=new_phy2log,
            new_logical_to_physical_map=log2phy[0],
            new_logical_replica_count=logcnt[0],
            incoming_moves=incoming,
            changed_slots=changed,
        )

    def plan_layer_ahead(
        self,
        pass_id: int,
        layer: int,
        old_physical_to_logical_map: torch.Tensor,
    ) -> LayerPlan:
        """Convenience: predict ``layer + k`` load then plan that layer.

        The plan targets layer ``layer + k`` (clamped); callers issue its moves
        during the compute of layers ``layer .. layer + k``.
        """
        target_layer = min(layer + self.k, self.config.num_moe_layers - 1)
        load = self.predictor.predict(pass_id, layer, self.k)
        return self.plan_layer(target_layer, load, old_physical_to_logical_map)

    # -- move accounting ----------------------------------------------------

    @staticmethod
    def count_cross_rank_moves(
        old_phy2log: torch.Tensor,
        new_phy2log: torch.Tensor,
        num_ranks: int,
    ) -> tuple[int, int]:
        """Count weight moves implied by ``old -> new`` physical maps.

        Returns ``(incoming_moves, changed_slots)``:
            incoming_moves: number of expert weights that must be *received over
                the network* -- for each rank, logical experts present in its new
                slot set but absent from its old slot set (a local copy already on
                the rank is free). This is the NVLink-cost metric.
            changed_slots: physical slots whose logical id changed (a superset of
                incoming, includes within-rank relabels that cost only a buffer
                copy).
        """
        old = old_phy2log.cpu().numpy()
        new = new_phy2log.cpu().numpy()
        num_replicas = old.shape[0]
        slots_per_rank = num_replicas // num_ranks
        changed = int(np.sum(old != new))
        incoming = 0
        for r in range(num_ranks):
            sl = slice(r * slots_per_rank, (r + 1) * slots_per_rank)
            old_set = set(int(x) for x in old[sl])
            new_set = set(int(x) for x in new[sl])
            incoming += len(new_set - old_set)
        return incoming, changed
