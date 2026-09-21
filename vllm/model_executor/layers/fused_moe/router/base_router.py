# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Callable

import torch

from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.distributed.eplb.token_recorder import get_token_recorder
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.platforms import current_platform

# MoEInf force-balance switch (measurement only): cached env reads.
import os as _os

from vllm.model_executor.layers.fused_moe import moeinf_instrument as _mi

_FORCE_BALANCE: bool | None = None
_FB_N: int | None = None
_EP_R: int | None = None
_FB_NPR: "list | None" = None
_FB_NR_CACHE: dict = {}

# MoEInf controlled imbalance (measurement only): VLLM_FORCE_STRAGGLER=S overwrites the
# routing so that ONE hot rank receives a fraction S/R of all activations and the other
# R-1 ranks share the rest evenly -> per-rank token straggler = max/mean = S exactly
# (S=1.0 is perfect balance, i.e. VLLM_FORCE_BALANCE). Within a rank the activations
# round-robin over its local experts. Output is garbage; timing is the point. Can be
# changed at runtime in the workers via set_force_straggler (collective_rpc).
_FORCE_STRAGGLER: float | None = (
    float(_os.environ["VLLM_FORCE_STRAGGLER"]) if _os.environ.get("VLLM_FORCE_STRAGGLER") else None
)
_FS_PATTERN_CACHE: dict = {}
_FS_PERIOD = 4096


def set_force_straggler(*args) -> None:
    """Set (or clear with None) the forced per-rank straggler in THIS process.

    Callable directly (``set_force_straggler(2.0)``) or through
    ``LLM.collective_rpc(set_force_straggler, args=(2.0,))``, where vLLM prepends
    the worker object; the last positional argument is the value either way."""
    global _FORCE_STRAGGLER
    s = args[-1] if args else None
    _FORCE_STRAGGLER = float(s) if s is not None else None


def _fs_rank_pattern(R: int, S: float, device) -> torch.Tensor:
    """Position -> rank pattern with period _FS_PERIOD: a fraction S/R of the positions go to rank 0
    (hot), the rest cycle over ranks 1..R-1. Hot positions are spread EVENLY over the period
    (Bresenham), so the hot fraction holds for any prefix of the period. (The earlier form put all
    hot positions at the START of the period, which was right only when a forward covers whole
    periods, e.g. prefill with >= 4096 assignments per rank; a 128-token decode step uses 512
    positions and S=1 then sent HALF of every rank's assignments to rank 0 -- effective S = R/2,
    and S >= 2 sent everything to rank 0. Found 2026-09-21, jobs 815308/815368.)"""
    key = (R, round(S, 4), device)
    pat = _FS_PATTERN_CACHE.get(key)
    if pat is None:
        P = _FS_PERIOD
        f = min(max(S / R, 1.0 / R), 1.0)
        pat_np = []
        n_cold = 0
        for pos in range(P):
            if int((pos + 1) * f) > int(pos * f):      # evenly spread hot positions
                pat_np.append(0)
            else:
                pat_np.append(1 + (n_cold % (R - 1)) if R > 1 else 0)
                n_cold += 1
        pat = torch.tensor(pat_np, device=device, dtype=torch.long)
        _FS_PATTERN_CACHE[key] = pat
    return pat


def _force_balance() -> bool:
    global _FORCE_BALANCE
    if _FORCE_BALANCE is None:
        _FORCE_BALANCE = _os.environ.get("VLLM_FORCE_BALANCE", "0") == "1"
    return _FORCE_BALANCE


def _fb_experts_per_rank() -> int:
    """Active experts per EP rank under force-balance (VLLM_FORCE_BALANCE_N).
    0 (default) => all experts on the rank (max spread); 1 => single hot expert
    per rank; etc. Lets us sweep the GEMM-shape/padding axis at fixed per-rank
    balance."""
    global _FB_N
    if _FB_N is None:
        _FB_N = int(_os.environ.get("VLLM_FORCE_BALANCE_N", "0"))
    return _FB_N


def _ep_world_size() -> int:
    global _EP_R
    if _EP_R is None:
        try:
            from vllm.distributed.parallel_state import get_ep_group

            _EP_R = max(1, get_ep_group().world_size)
        except Exception:
            _EP_R = 1
    return _EP_R


def _fb_n_per_rank(R: int, epr: int) -> list:
    """Within-rank active-expert count for EACH of the R ranks. Set
    VLLM_FORCE_BALANCE_N_PER_RANK="2 4 8 16" to give rank0 2 experts, rank1 4, ...
    (all still token-balanced across ranks). If unset, falls back to a single
    VLLM_FORCE_BALANCE_N for every rank (0 => all epr). Values clamped to
    [1, epr]; the list is tiled/truncated to length R."""
    global _FB_NPR
    if _FB_NPR is None:
        s = _os.environ.get("VLLM_FORCE_BALANCE_N_PER_RANK", "")
        _FB_NPR = [int(x) for x in s.replace(",", " ").split()] if s else []
    if _FB_NPR:
        out = [_FB_NPR[r % len(_FB_NPR)] for r in range(R)]
    else:
        N = _fb_experts_per_rank()
        out = [(epr if N <= 0 else N)] * R
    return [max(1, min(v, epr)) for v in out]

from vllm.triton_utils import tl, triton
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if current_platform.is_cuda_alike():

    @triton.jit
    def _eplb_map_and_record_i32_kernel(
        topk_ids_ptr,
        logical_replica_count_ptr,
        logical_to_physical_ptr,
        out_ids_ptr,
        out_ptr,
        record_enabled_ptr,
        num_unpadded_tokens_ptr,
        num_logical_experts,
        map_slots,
        out_size,
        numel,
        num_active_experts,
        HAS_NUM_UNPADDED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
        valid_expert = (expert_id >= 0) & (expert_id < num_logical_experts)
        safe_expert_id = tl.where(valid_expert, expert_id, 0)

        # 1. Convert the logical expert ids to physical expert ids
        replica_count = tl.load(
            logical_replica_count_ptr + safe_expert_id,
            mask=mask & valid_expert,
            other=1,
        )
        # Avoid invalid modulo/div by forcing at least 1.
        replica_count = tl.maximum(replica_count, 1)
        # floor(2^32 / phi), classic Knuth multiplicative hash multiplier.
        KNUTH_MULTIPLIER = 2654435769
        token_idx = (offs // num_active_experts).to(tl.int64)
        hashed = (token_idx * KNUTH_MULTIPLIER) & 0xFFFFFFFF
        replica_idx = hashed % replica_count
        map_index = safe_expert_id * map_slots + replica_idx
        physical_id = tl.load(
            logical_to_physical_ptr + map_index,
            mask=mask & valid_expert,
            other=-1,
        )
        tl.store(out_ids_ptr + offs, physical_id, mask=mask)

        # 2. Record expert load metrics.

        # TODO(bowen): When using `FusedMoEModularKernel`, this
        # can be done in a more unified way, since
        # `FusedMoEPrepareAndFinalize` will return the expert
        # token count, in some cases directly from the kernel.
        # However, now there are many code paths not using
        # the modular kernel, e.g. calling `fused_experts`,
        # so we decide to keep the logic here.
        #
        # If later refactor moved all the MoE kernel calls
        # to the modular kernel, we can move this logic there
        # to achieve better efficiency.

        record_enabled = tl.load(record_enabled_ptr) != 0
        # Skip padded tokens when recording.
        if HAS_NUM_UNPADDED:
            num_unpadded_tokens = tl.load(num_unpadded_tokens_ptr)
            is_unpadded = offs < num_unpadded_tokens * num_active_experts
        else:
            is_unpadded = True
        valid = (
            mask
            & record_enabled
            & is_unpadded
            & (physical_id >= 0)
            & (physical_id < out_size)
        )
        safe_physical_id = tl.where(physical_id >= 0, physical_id, 0)
        tl.atomic_add(out_ptr + safe_physical_id, 1, mask=valid)

    def _eplb_map_and_record_triton(
        topk_ids: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        expert_load_view: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        topk_ids_in = topk_ids.contiguous().to(dtype=torch.int32)
        numel = topk_ids_in.numel()
        if numel == 0:
            return topk_ids
        num_active_experts = topk_ids_in.shape[-1]
        out_flat = torch.empty((numel,), device=topk_ids.device, dtype=topk_ids.dtype)
        grid = lambda meta: (triton.cdiv(numel, meta["BLOCK_SIZE"]),)
        assert expert_load_view.is_contiguous()
        _eplb_map_and_record_i32_kernel[grid](
            topk_ids_in,
            logical_replica_count.contiguous(),
            logical_to_physical_map.contiguous(),
            out_flat,
            expert_load_view,
            record_enabled,
            num_unpadded_tokens,
            logical_replica_count.shape[0],
            logical_to_physical_map.shape[1],
            expert_load_view.shape[0],
            numel,
            num_active_experts,
            HAS_NUM_UNPADDED=num_unpadded_tokens is not None,
            BLOCK_SIZE=256,
        )
        return out_flat.reshape(topk_ids.shape)

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Fused triton implementation: mapping + optional recording in one kernel.
        return _eplb_map_and_record_triton(
            topk_ids=topk_ids,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            expert_load_view=expert_load_view,
            record_enabled=record_enabled,
            num_unpadded_tokens=num_unpadded_tokens,
        )
else:

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return topk_ids


class BaseRouter(FusedMoERouter):
    """
    Base router class that provides common functionality for all router implementations.

    This class implements the template method pattern where select_experts() handles
    common pre-processing and post-processing, delegating the actual routing logic
    to the abstract _compute_routing() method.
    """

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        eplb_state: EplbLayerState | None = None,
    ):
        """
        Args:
            top_k: Number of experts to select per token
            global_num_experts: Total number of experts
            eplb_state: Optional EPLBLayerState for load balancing
        """
        super().__init__(eplb_state=eplb_state)
        self.top_k = top_k
        self.global_num_experts = global_num_experts
        self.capture_fn: Callable[[torch.Tensor], None] | None = None

    def set_capture_fn(self, capture_fn: Callable[[torch.Tensor], None] | None) -> None:
        """Set a capture callback for logical routed expert IDs."""
        self.capture_fn = capture_fn

    def _validate_eplb_state(self) -> None:
        """Validate that EPLB state is properly initialized if EPLB is enabled."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            if eplb_state.expert_load_view is None:
                raise ValueError("EPLB requires expert_load_view != None")
            if eplb_state.logical_to_physical_map is None:
                raise ValueError("EPLB requires logical_to_physical_map != None")
            if eplb_state.logical_replica_count is None:
                raise ValueError("EPLB requires logical_replica_count != None")
            if eplb_state.should_record_tensor is None:
                raise ValueError("EPLB requires should_record_tensor != None")
            if eplb_state.num_unpadded_tokens_tensors is None:
                raise ValueError("EPLB requires num_unpadded_tokens_tensors != None")

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Apply EPLB mapping to convert logical expert IDs to physical expert IDs."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            assert eplb_state.expert_load_view is not None
            assert eplb_state.logical_to_physical_map is not None
            assert eplb_state.logical_replica_count is not None
            assert eplb_state.should_record_tensor is not None
            assert eplb_state.num_unpadded_tokens_tensors is not None
            return eplb_map_to_physical_and_record(
                topk_ids=topk_ids,
                logical_to_physical_map=eplb_state.logical_to_physical_map,
                logical_replica_count=eplb_state.logical_replica_count,
                expert_load_view=eplb_state.expert_load_view,
                record_enabled=eplb_state.should_record_tensor,
                num_unpadded_tokens=eplb_state.num_unpadded_tokens_tensors[
                    dbo_current_ubatch_id()
                ],
            )
        return topk_ids

    def _convert_indices_dtype(
        self, topk_ids: torch.Tensor, indices_type: torch.dtype | None
    ) -> torch.Tensor:
        """Convert topk_ids to the desired dtype if needed."""
        if (indices_type is not None) and topk_ids.dtype != indices_type:
            topk_ids = topk_ids.to(dtype=indices_type)

        assert topk_ids.dtype == indices_type or indices_type is None
        return topk_ids

    @abstractmethod
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the actual routing logic.

        This method must be implemented by subclasses to provide the specific
        routing algorithm (e.g., grouped_topk, fused_topk, custom routing, etc.).

        Args:
            hidden_states: Input hidden states
            router_logits: Router logits for expert selection
            indices_type: Desired dtype for expert indices (may be None)

        Returns:
            tuple of (topk_weights, topk_ids)
        """
        raise NotImplementedError

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Route the input hidden states to the top-k experts based on the
        router logits.

        This method implements the template method pattern:
        1. Validates EPLB state
        2. Calls _compute_routing() to get topk_weights and topk_ids
        3. Applies EPLB mapping if enabled
        4. Converts indices dtype if needed

        Returns:
            (topk_weights, topk_ids)
            (tuple[torch.Tensor, torch.Tensor]):
            The weights and expert ids computation result.

            **Compatibility**: When EPLB is not enabled, the returned ids are
            equivalent to global logical ids, so should be compatible with
            plain MoE implementations without redundant experts.
        """
        # Step 1: Validate EPLB state
        self._validate_eplb_state()

        # Step 2: Compute routing (delegated to subclass)
        topk_weights, topk_ids = self._compute_routing(
            hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
        )

        # Capture logical ids before EPLB mapping.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        # MoEInf FORCE-BALANCE (measurement only): overwrite the learned routing so
        # every EP rank gets EXACTLY equal activations (per-rank balance, straggler
        # -> 1.0), spread round-robin over the first N experts of each rank
        # (VLLM_FORCE_BALANCE_N; 0 => all E/R experts/rank). Output is garbage.
        # Construction: activation i -> rank (i % R); within rank r the j-th of
        # its activations goes round-robin over its first N_r experts.
        if _FORCE_STRAGGLER is not None:
            # Controlled imbalance (see _fs_rank_pattern). Device-side only.
            n, k = topk_ids.shape
            R = _ep_world_size()
            epr = max(1, self.global_num_experts // R)
            flat = torch.arange(n * k, device=topk_ids.device)
            rank = _fs_rank_pattern(R, _FORCE_STRAGGLER, topk_ids.device)[flat % _FS_PERIOD]
            within = flat % epr
            topk_ids = (rank * epr + within).reshape(n, k).to(topk_ids.dtype)
        elif _force_balance():
            # Device-side only: NO per-layer host->device copies. (A per-layer
            # torch.tensor(list, device=cuda) here is a synchronous copy that drains
            # the GPU queue every MoE layer and made the "perfect balance" arm 2x
            # SLOWER than contiguous on GB300, 2026-09-09.)
            n, k = topk_ids.shape
            R = _ep_world_size()
            epr = max(1, self.global_num_experts // R)
            key = (R, epr, topk_ids.device)
            Nr = _FB_NR_CACHE.get(key)
            if Nr is None:
                Nr = torch.tensor(
                    _fb_n_per_rank(R, epr), device=topk_ids.device, dtype=torch.long
                )
                _FB_NR_CACHE[key] = Nr
            flat = torch.arange(n * k, device=topk_ids.device)
            rank = flat % R
            j = torch.div(flat, R, rounding_mode="floor")
            within = j % Nr[rank]
            topk_ids = (rank * epr + within).reshape(n, k).to(topk_ids.dtype)

        # MoEInf per-token recorder: this layer's LOGICAL routing (pre-EPLB
        # mapping, so it is placement-independent) keyed by token identity.
        _trec = get_token_recorder()
        if _trec is not None:
            _trec.record_layer(self, topk_ids.detach().to("cpu").numpy())
        # MoEInf route trace / run-average load (logical ids, EP rank 0).
        _mi.record_routes(self, topk_ids)

        # Step 3: Apply EPLB mapping
        topk_ids = self._apply_eplb_mapping(topk_ids)

        # Step 4: Convert indices dtype
        topk_ids = self._convert_indices_dtype(topk_ids, topk_indices_dtype)

        return topk_weights, topk_ids
