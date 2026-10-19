# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Expert parallelism load balancer (EPLB) metrics and states.

# Glossary

- **Logical Expert**: An expert that is part of the model's logical structure.
  It holds a set of weights and is replicated across multiple physical
  experts.
- **Redundant Expert**: To achieve load balancing, for some popular logical
  experts, we create additional copies of the expert weights. During inference,
  each of these copies can be routed to by the same set of tokens.
- **Physical Expert**: An expert that is instantiated on a specific device.
  It is a replica of a logical expert and can be rearranged across devices.
  I.e., one logical expert may have multiple sets of weights initialized on
  different devices, and each of these sets is a physical expert.
- **Local Physical Expert**: A physical expert that is instantiated on the
  current device.

For example: DeepSeek-R1 has 256 logical experts, so each MoE layer
has 256 sets of linear layer weights in the model parameters. If we add 32
redundant experts, DeepSeek-R1 will have 256 + 32 = 288 physical experts in
total. And when deploying, we'll have 288 sets of linear layer weights for each
MoE layer. If we have 32 EP ranks, then each GPU will hold 288 / 32 = 9 local
physical experts.
"""

import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.distributed import ProcessGroup, all_reduce

from vllm.config import ModelConfig, ParallelConfig
from vllm.config.utils import compute_hash_cached
from vllm.distributed.parallel_state import (
    get_ep_group,
    get_eplb_group,
    get_node_count,
    in_the_same_node_as,
)
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.platforms import current_platform

from .async_worker import start_async_worker
from .dv_predictor import DefaultVectorLoadPredictor, get_dv_harness
from .eplb_communicator import (
    EplbCommunicator,
    TorchDistNcclEplbCommunicator,
    create_eplb_communicator,
)
from .eplb_utils import CpuGpuEvent
from .policy import (
    EPLB_POLICIES,
    AbstractEplbPolicy,
    DefaultEplbPolicy,
    MinMoveEplbPolicy,
)
from .policy.min_move import _rebalance_layer_inplace
from .predictor import LoadPredictor, OracleLoadPredictor, TokenOracleLoadPredictor
from .rebalance_execute import (
    AsyncEplbLayerResult,
    execute_move_plan,
    move_from_buffer,
    plan_move,
    rearrange_expert_weights_inplace,
)
from .token_recorder import current_batch_keys

logger = init_logger(__name__)


# ---- MoEInf profiler ranges (torch.profiler.record_function; ~1 us each when no profiler) ----
def _prof_call(name, fn, *args, **kwargs):
    with torch.profiler.record_function(name):
        return fn(*args, **kwargs)


def _lpt_layer_inplace(phy2log, load, num_ranks: int) -> None:
    """Full re-placement on the (predicted) load, mutating ``phy2log`` [num_replicas]
    (slot -> logical). Capacity-balanced LPT: experts in descending load go to the least
    loaded rank with a free slot. Realised with minimal movement: an expert whose target rank
    is the rank it already sits on keeps its slot; the others fill the freed slots. This is
    the MoonEP-style 'plan the whole layer every forward' policy (VLLM_PROACTIVE_POLICY=lpt);
    MinMove (default) does a few hottest<->coldest swaps instead."""
    import numpy as _np
    n = phy2log.shape[0]; spr = n // num_ranks
    load = _np.asarray(load, dtype=_np.float64)
    order = _np.argsort(-load[phy2log])           # slots by load, hottest first
    rank_load = _np.zeros(num_ranks); count = _np.zeros(num_ranks, dtype=_np.int64)
    target = _np.empty(n, dtype=_np.int64)         # slot index (old) -> target rank
    for s_ in order:
        cand = _np.where(count < spr)[0]
        r = cand[_np.argmin(rank_load[cand])]
        target[s_] = r; rank_load[r] += load[phy2log[s_]]; count[r] += 1
    new = _np.empty_like(phy2log)
    old_rank = _np.arange(n) // spr
    for r in range(num_ranks):
        base = r * spr
        stay = [s_ for s_ in range(base, base + spr) if target[s_] == r]
        incoming = [s_ for s_ in range(n) if target[s_] == r and old_rank[s_] != r]
        free = [s_ for s_ in range(base, base + spr) if target[s_] != r]
        for s_ in stay:
            new[s_] = phy2log[s_]
        for dst, src in zip(free, incoming):
            new[dst] = phy2log[src]
    phy2log[:] = new


def _prof_wait(evt, timeout=0.1):
    with torch.profiler.record_function("moeinf/plan_wait"):
        evt.wait(timeout)


def _prof_sync(ev):
    with torch.profiler.record_function("moeinf/plan_evsync"):
        ev.synchronize()


@dataclass
class EplbStats:
    """
    Model stats used in EPLB rebalancing algorithm.
    """

    global_expert_load_window: torch.Tensor
    """
    Experts load window.
    Shape: (window_size, num_moe_layers, num_physical_experts)
    """
    num_replicas: int
    """
    Number of physical experts.
    """
    num_groups: int
    """
    Number of expert groups.
    """
    num_nodes: int
    """
    Number of nodes.
    """
    num_gpus: int
    """
    Number of GPUs.
    """


@dataclass
class EplbModelState:
    """EPLB metrics."""

    physical_to_logical_map: torch.Tensor
    """
    Mapping from physical experts to logical experts.

    Shape: (num_moe_layers, num_physical_experts)

    # Example

    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the mapping could look like this:

    ```
    [[0, 1, 2, 3, 0, 1],
     [0, 2, 0, 1, 0, 3]]
    ```
    """
    logical_to_physical_map: torch.Tensor
    """
    Mapping from logical experts to physical experts.

    This is a sparse matrix, where -1 indicates no mapping.

    Shape: (num_moe_layers, num_logical_experts, num_redundant_experts + 1)

    # Example

    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the mapping could look like this:

    ```
    [[[0, 4, -1],
      [1, 5, -1],
      [2, -1, -1],
      [3, -1, -1]],
     [[0, 2, 4],
      [3, -1, -1],
      [1, -1, -1],
      [5, -1, -1]]]
    ```
    """
    logical_replica_count: torch.Tensor
    """
    Number of replicas for each logical expert.
    This is exactly the non-`-1` count in the `logical_to_physical_map`.

    Shape: (num_moe_layers, num_logical_experts)

    # Example
    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the count could look like this:

    ```
    [[2, 2, 1, 1],
     [3, 1, 1, 1]]
    """

    expert_load_pass: torch.Tensor
    """
    Expert load during this forward pass. 
    We use the token count each expert processes as the load.

    Shape: (num_moe_layers, num_physical_experts)
    """
    expert_load_window: torch.Tensor
    """
    A sliding window of expert load.

    Shape: (window_size, num_moe_layers, num_physical_experts)

    NOTE: The expert_load_view now records load for all physical experts
    rather than just local experts. This ensures consistent load statistics
    across different dispatch methods (naive all-to-all, DeepEP).
    The recorded load will be multiplied by dp_size when using naive all-to-all
    due to each DP rank contributing the same token set to the calculation.
    See:
    https://github.com/vllm-project/vllm/pull/22167#pullrequestreview-3086143856
    """
    model_name: str
    model: MixtureOfExperts
    expert_buffer: list[torch.Tensor]
    """
    The buffer to store the expert weights during transfer.
    """
    rebalanced: bool
    """
    This flag is only used when running Async EPLB. It is set to True by the main thread
    after the new expert maps have been computed. This indicates that the async worker
    should start transferring weights. move_to_workspace sets this flag to False when
    all weights have been transferred and the new map has been successfully committed.

    rebalanced relies on the GIL to synchronize access between the main thread and
    the async worker.
    """
    eplb_stats: EplbStats | None
    """
    EPLB stats for the model.
    """
    cuda_device_index: int | None
    """
    CUDA device index for the async EPLB worker thread.
    """
    communicator: EplbCommunicator
    """
    The communicator for expert weight transfers.
    """
    pending_result: AsyncEplbLayerResult | None = None
    """
    Set by the async worker after all writes to expert_buffer are done. Consumed
    and reset to None by the main thread in move_to_workspace() after the contents of
    expert_buffer have been transferred out. At most one result is pending at a time.

    pending_result relies on the GIL to synchronize access between the main thread and
    the async worker.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Per-ubatch scalar int32 tensors holding the number of real (non-padding)
    tokens.  Allocated once in :meth:`EplbState.add_model` so that device
    pointers remain stable across CUDA-graph replays.  The router kernel
    indexes this list with ``dbo_current_ubatch_id()``.
    """


class EplbState:
    """
    EplbState of each expert parallel model. Key is the model config hash.
    """

    def __init__(self, parallel_config: ParallelConfig, device: torch.device):
        self.parallel_config = parallel_config
        self.device = device
        self.model_states: dict[str, EplbModelState] = {}
        self.policy: type[AbstractEplbPolicy] = DefaultEplbPolicy
        """
        Selected EPLB algorithm class
        """
        self.expert_load_window_step: int = 0
        """
        Current step in the sliding window.

        Different from `expert_rearrangement_step`, 
        each EP rank may have its own `expert_load_window_step`.
        """
        self.expert_load_window_size: int = 0
        """
        Size of the expert load sliding window.
        This is a constant and is taken from the config.
        """
        self.expert_rearrangement_step: int = 0
        """
        Steps after last rearrangement.
        Will trigger a rearrangement if it exceeds the threshold.

        NOTE: Keep in mind that all EP ranks need to have the same
        `expert_rearrangement_step` value to ensure synchronization.
        Otherwise, the rearrangement will hang at collective
        communication calls.
        """
        self.expert_rearrangement_step_interval: int = 0
        """
        Interval for expert rearrangement steps.
        This is a constant and is taken from the config.
        """
        self.should_record_tensor: torch.Tensor | None = None
        """
        Shared scalar bool tensor for all layers.  Every
        :class:`EplbLayerState` holds a reference to the **same** object so
        a single ``.fill_()`` updates all layers at once.  Allocated on the
        first call to :meth:`_propagate_shared_tensors`.
        """
        self.is_async: bool = False
        """
        The flag indicates whether the EPLB is running in async mode.
        """
        self.rearrange_event: CpuGpuEvent = CpuGpuEvent()
        """
        Event to signal when a new rearrangement is needed for the async thread.
        """
        self.async_worker: threading.Thread | None = None
        """
        Background thread handling async transfers.
        """
        self.cuda_device_index: int | None = None
        """
        CUDA device index for the async EPLB worker thread.
        """
        self.num_valid_physical_experts: int = 0
        """
        Number of valid physical experts.
        This is the number of physical experts that are
        actually mapped to logical experts. In elastic EP,
        newly started EP ranks may not have physical experts
        mapped yet.
        """
        if self.device.type == "cuda":
            self.cuda_device_index = self.device.index
            if self.cuda_device_index is None and torch.cuda.is_available():
                self.cuda_device_index = torch.accelerator.current_device_index()

        # ---- Proactive (predictor-driven) EPLB (MoEInf) ------------------
        # Opt-in via env so the stock reactive path is untouched when off.
        #   VLLM_PROACTIVE_EPLB=1            enable proactive rebalancing
        #   VLLM_PROACTIVE_ORACLE_DUMP=...   .npz trace for the oracle predictor
        #   VLLM_PROACTIVE_K=0               look-ahead depth (0 = whole next pass)
        #   VLLM_PROACTIVE_INTERVAL=1        rebalance every N steps
        # When on we drive placement from the predictor with MinMoveEplbPolicy
        # and the existing (synchronous) mover, bypassing the reactive trigger.
        self.proactive_enabled: bool = (
            os.environ.get("VLLM_PROACTIVE_EPLB", "0") == "1"
        )
        # Mode: "whole_pass" = rearrange all layers between passes at eplb_step
        # (graph-safe, coarse). "per_layer_sync" = L1: synchronous per-layer
        # placement via forward pre-hooks before each MoE layer (eager only;
        # tests the straggler benefit of the real per-layer design).
        self.proactive_mode: str = os.environ.get(
            "VLLM_PROACTIVE_MODE", "whole_pass"
        )
        self.proactive_dump: str | None = os.environ.get("VLLM_PROACTIVE_ORACLE_DUMP")
        # Token-keyed oracle: a per-token routing table (token_recorder dump). When
        # set, the predictor looks up the actual current batch's tokens -> exact
        # per-layer load (batch-correct), and precompute is disabled (online).
        self.proactive_token_oracle: str | None = os.environ.get(
            "VLLM_PROACTIVE_TOKEN_ORACLE"
        )
        self.proactive_k: int = int(os.environ.get("VLLM_PROACTIVE_K", "0"))
        self.proactive_interval: int = int(
            os.environ.get("VLLM_PROACTIVE_INTERVAL", "1")
        )
        self.predictor: LoadPredictor | None = None
        self.pass_counter: int = 0
        # per_layer_sync bookkeeping
        self._proactive_seen_layer0: bool = False
        self._proactive_hooks_registered: bool = False
        # Gate the actual weight movement to real serving steps. The mid-forward
        # EP collective deadlocks during profile/dummy/warmup runs (those forwards
        # don't expect an injected EP P2P), so we advance the pass counter on every
        # forward (to stay aligned with the recorder's all-pass numbering) but only
        # *move* once a real (non-dummy, non-profile) step has been seen.
        self.proactive_active: bool = False
        # L2 overlap (per_layer_overlap): a dedicated NCCL group for the move P2P
        # (so it overlaps with the EP all-to-all instead of serializing on the same
        # communicator), a side stream, ping-pong buffers, and the in-flight moves.
        self._move_group = None
        self._move_stream: torch.cuda.Stream | None = None
        self._move_buffers: list[list[torch.Tensor]] = []
        self._inflight: dict[int, dict | None] = {}
        # Precompute (oracle only): all (pass, layer) placements computed once at
        # setup, so the per-layer hook does no CPU MinMove and no GPU<->CPU syncs.
        self._precompute: bool = os.environ.get("VLLM_PROACTIVE_PRECOMPUTE", "1") == "1"
        # Only balance decode passes: prefill/mixed batches (token count above this)
        # are volatile pass-to-pass, so per-pass moves thrash and inflate TTFT for
        # no benefit. Such passes keep the previous (decode) placement -> no move.
        self._decode_threshold: int = int(
            os.environ.get("VLLM_PROACTIVE_DECODE_THRESHOLD", "256")
        )
        # Invert the gate for PREFILL balancing: default acts on SMALL passes
        # (tok <= threshold = decode) and HOLDS large ones. With invert on it acts
        # on LARGE passes (tok >= threshold = prefill) and skips small ones -- so
        # async-scheduled 1-request (512-tok) forwards don't trigger wasted moves;
        # only the big batched prefill forward gets re-placed.
        self._gate_invert: bool = (
            os.environ.get("VLLM_PROACTIVE_GATE_INVERT", "0") == "1"
        )
        # DP-aware mode (EP via data parallelism, e.g. DP2xTP4 -> EP8): the EP
        # group spans replicas with different batches but one shared map, so
        # (a) the predicted load is all-reduced across the EP group, and (b) the
        # per-rank decode gate is DISABLED -- moving every step keeps all ranks on
        # identical collective paths (no deadlock from one replica gating out
        # while another moves). For measurement; per-step prefill moves are fine.
        self._dp_aware: bool = os.environ.get("VLLM_PROACTIVE_DP_AWARE", "0") == "1"
        # VLLM_PROACTIVE_PIPELINE=1 (DV predictor only): consume the harness's
        # pinned host-side load predictions (produced VLLM_DV_K layers early)
        # and run MinMove directly on numpy against a host placement mirror --
        # no .cpu()/queue-drain on the critical path. Needs VLLM_DV_K >= 2 to
        # actually hide the D2H (at k=1 the event wait degenerates to the old
        # stall).
        self._pipeline: bool = (
            os.environ.get("VLLM_PROACTIVE_PIPELINE", "0") == "1"
        )
        # VLLM_PROACTIVE_SIDE_APPLY=1: run the buffer->weight copies and map
        # updates on the side stream at ISSUE time (fully hidden movement);
        # the target layer's pre-hook keeps only the event wait. Default off
        # for A/B against the main-stream apply.
        self._side_apply: bool = (
            os.environ.get("VLLM_PROACTIVE_SIDE_APPLY", "0") == "1"
        )
        # Skip moves whose predicted max-rank-load gain is below this fraction
        # of the mean rank load (0 = move whenever MinMove finds any swap).
        self._min_gain: float = float(
            os.environ.get("VLLM_PROACTIVE_MIN_GAIN", "0")
        )
        # VLLM_PROACTIVE_PLANNER_THREAD=1: run event-wait + MinMove + plan_move
        # on a worker thread so the kernel-launch thread's per-layer footprint
        # is a dict pop (per-layer host jitter was measured to stagger ranks
        # into the combine all-reduce). CUDA/NCCL stays on the main thread.
        self._planner_enabled: bool = (
            os.environ.get("VLLM_PROACTIVE_PLANNER_THREAD", "0") == "1"
        )
        # VLLM_PROACTIVE_CE_MOVER=1: pull incoming experts straight from peer
        # ranks' weights via cross-GPU copy-engine DMA (IPC-shared tensors)
        # instead of SM-resident NCCL send/recv. Falls back to NCCL if IPC
        # sharing is unavailable. Intra-node only.
        self._ce_enabled: bool = (
            os.environ.get("VLLM_PROACTIVE_CE_MOVER", "0") == "1"
        )
        self._ce_mover = None
        self._planner: threading.Thread | None = None
        self._plan_tasks = None
        self._plan_evts: dict = {}
        self._plans_ready: dict = {}
        self._enq_seen: set = set()
        # Cost profiling (VLLM_PROACTIVE_TIMING=1): per-call wall times for the
        # CPU oracle/placement compute (predict + MinMove) and the GPU expert
        # movement (P2P). Compared across EP4 (single-node NVLink) vs EP8 (cross-
        # node Slingshot) to attribute the movement-overlap failure.
        self._timing: bool = os.environ.get("VLLM_PROACTIVE_TIMING", "0") == "1"
        self._t_cpu_ms: list[float] = []   # predict + policy.rebalance (numpy)
        self._t_move_ms: list[float] = []  # GPU P2P expert weight movement
        self._t_log_every: int = 200
        self._precomp_np = None  # [P, L, num_replicas] int64 (CPU, for move indices)
        self._precomp_gpu = None  # [P, L, num_replicas] (GPU, for map update)
        self._current_np = None  # [L, num_replicas] actual applied placement (CPU)
        self._precomp_plans = None  # [P][L] MovePlan|None (precomputed send/recv plan)
        self._contig_np = None  # contiguous map (assumed-old for pass 0 plans)

        # v0.27.1: P2P goes through EplbCommunicator; one per stream (see
        # _setup_proactive_overlap).
        self._move_comm = None

    @staticmethod
    def build_initial_global_physical_to_logical_map(
        num_routed_experts: int,
        num_redundant_experts: int,
    ) -> Sequence[int]:
        """
        Build an initial expert arrangement using the following structure:
        [original routed experts, redundant experts]

        Returns:
            physical_to_logical_map (Sequence[int]): A list of integers,
                where each integer is the index of the logical expert
                that the corresponding physical expert maps to.
        """
        # MoEInf replication layout (VLLM_PROACTIVE_REDUNDANT_LAYOUT=1): rank r holds its SPR-RR home
        # experts [r*hp, (r+1)*hp) in its first slots and RR redundant copies (of its own homes, until
        # the planner re-fills them) in its last slots. Every expert has exactly one home.
        if os.environ.get("VLLM_PROACTIVE_REDUNDANT_LAYOUT", "0") == "1" and num_redundant_experts > 0:
            try:
                from vllm.distributed.parallel_state import get_ep_group
                world = int(get_ep_group().world_size)
            except Exception:  # noqa: BLE001
                world = 0
            P = num_routed_experts + num_redundant_experts
            if world > 0 and P % world == 0 and num_redundant_experts % world == 0 and num_routed_experts % world == 0:
                spr = P // world; rr = num_redundant_experts // world; hp = spr - rr
                m: list[int] = []
                for r in range(world):
                    m += [r * hp + j for j in range(hp)]
                    m += [(r * hp + k) % num_routed_experts for k in range(rr)]
                return m
        seed = os.environ.get("VLLM_MOEINF_INIT_PERM_SEED")
        if seed is not None and num_redundant_experts == 0:
            # MoEInf control: a seeded random permutation, loaded directly by the weight loader
            import random
            perm = list(range(num_routed_experts)); random.Random(int(seed)).shuffle(perm)
            return perm
        global_physical_to_logical_map = list(range(num_routed_experts))
        global_physical_to_logical_map += [
            i % num_routed_experts for i in range(num_redundant_experts)
        ]
        return global_physical_to_logical_map

    def validate_ep_configuration(self, new_model: MixtureOfExperts):
        """
        Validate that the expert parallel configuration of
        the new model is the same as the existing models.
        """
        if len(self.model_states) > 0:
            model = next(iter(self.model_states.values())).model
            if (
                model.num_routed_experts != new_model.num_routed_experts
                or model.num_redundant_experts != new_model.num_redundant_experts
                or model.num_physical_experts != new_model.num_physical_experts
                or model.num_logical_experts != new_model.num_logical_experts
                or model.num_expert_groups != new_model.num_expert_groups
            ):
                raise RuntimeError(
                    "Model: {} "
                    "with config {} "
                    "{} {} {} {} "
                    "mismatch with new model {} "
                    "with config {} "
                    "{} {} {} {}".format(
                        type(model),
                        model.num_routed_experts,
                        model.num_redundant_experts,
                        model.num_physical_experts,
                        model.num_logical_experts,
                        model.num_expert_groups,
                        type(new_model),
                        new_model.num_routed_experts,
                        new_model.num_redundant_experts,
                        new_model.num_physical_experts,
                        new_model.num_logical_experts,
                        new_model.num_expert_groups,
                    )
                )

    def add_model(
        self,
        model: MixtureOfExperts,
        model_config: ModelConfig,
    ):
        """
        Build the initial EPLB state.
        """
        self.validate_ep_configuration(model)
        self.is_async = self.parallel_config.eplb_config.use_async

        physical_to_logical_map_list = (
            EplbState.build_initial_global_physical_to_logical_map(
                model.num_routed_experts,
                model.num_redundant_experts,
            )
        )
        physical_to_logical_map = torch.tensor(
            physical_to_logical_map_list,
            device=self.device,
        )
        # Assuming 8 GPUs per node, this supports up to
        # (1023 + 1) / 8 = 128 nodes for now.
        # TODO(rui): make this configurable
        MAX_EXPERT_REDUNDANCY = 1023
        assert model.num_redundant_experts <= MAX_EXPERT_REDUNDANCY, (
            f"num_redundant_experts {model.num_redundant_experts} "
            f"must be less than or equal to {MAX_EXPERT_REDUNDANCY}"
        )
        max_slots_per_logical_expert = MAX_EXPERT_REDUNDANCY + 1
        logical_to_physical_map = torch.full(
            (model.num_logical_experts, max_slots_per_logical_expert),
            -1,
            device=self.device,
        )
        logical_replica_count = torch.zeros(
            (model.num_logical_experts,),
            device=self.device,
            dtype=torch.long,
        )

        for i in range(model.num_physical_experts):
            logical_idx = physical_to_logical_map[i]
            logical_to_physical_map[logical_idx, logical_replica_count[logical_idx]] = i
            logical_replica_count[logical_idx] += 1

        # Duplicate initial mapping for all layers
        physical_to_logical_map = (
            physical_to_logical_map.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
            )
            .contiguous()
        )
        logical_to_physical_map = (
            logical_to_physical_map.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
                -1,
            )
            .contiguous()
        )
        logical_replica_count = (
            logical_replica_count.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
            )
            .contiguous()
        )

        expert_load_pass = torch.zeros(
            (model.num_moe_layers, model.num_physical_experts),
            dtype=torch.int32,
            device=self.device,
        )
        self.expert_load_window_size = self.parallel_config.eplb_config.window_size
        expert_load_window = torch.zeros(
            (
                self.expert_load_window_size,
                model.num_moe_layers,
                model.num_physical_experts,
            ),
            dtype=torch.int32,
            device=self.device,
        )

        # Set the initial progress of rearrangement to 3/4
        eplb_step_interval = self.parallel_config.eplb_config.step_interval
        self.expert_rearrangement_step = max(
            0, eplb_step_interval - eplb_step_interval // 4
        )
        self.expert_rearrangement_step_interval = eplb_step_interval

        policy_type = self.parallel_config.eplb_config.policy
        self.policy = EPLB_POLICIES[policy_type]
        logger.debug("Selected EPLB policy: %s", policy_type)

        # Proactive mode: movement-bounded policy + load predictor (built once,
        # on first model). Each rank loads the same global oracle, so all ranks
        # compute an identical placement and the collective mover stays in step.
        if self.proactive_enabled and self.predictor is None:
            self.policy = MinMoveEplbPolicy
            if os.environ.get("VLLM_PROACTIVE_PREDICTOR") == "dv":
                # Real online default-vector predictor (replaces the oracle). Its
                # predicted load is produced GPU-resident during the forward by the
                # harness wired in the model; no precompute (online).
                harness = get_dv_harness()
                if harness is None:
                    raise RuntimeError(
                        "VLLM_PROACTIVE_PREDICTOR=dv requires VLLM_DV_PREDICT=1 "
                        "(+ VLLM_DV_BUFF_DIR) so the model wires the predictor."
                    )
                # The harness only produces layer i+1 predictions during the
                # forward (hop 1). K>1 would silently read the PREVIOUS
                # forward's prediction for layer+K -- refuse loudly.
                if self.proactive_k != 1:
                    raise RuntimeError(
                        f"VLLM_PROACTIVE_PREDICTOR=dv supports only "
                        f"VLLM_PROACTIVE_K=1 (wired hop depth); got "
                        f"K={self.proactive_k}. Multi-hop prediction is not "
                        f"wired into the live path yet."
                    )
                # Under DP each replica sees a different batch -> different
                # predictions -> divergent placements on the SHARED map ->
                # collective mover deadlock. _dp_aware all-reduces the load.
                if (self.parallel_config.data_parallel_size > 1
                        and not self._dp_aware):
                    raise RuntimeError(
                        "VLLM_PROACTIVE_PREDICTOR=dv with data_parallel_size>1 "
                        "requires VLLM_PROACTIVE_DP_AWARE=1 (per-rank content "
                        "predictions diverge -> mover deadlock)."
                    )
                # Pipelined + DP: the DP load all-reduce happens in the
                # harness's stash path (_stash_host, _dp_reduce) since the
                # pipelined branch bypasses _compute_placement.
                self.predictor = DefaultVectorLoadPredictor(
                    harness,
                    num_moe_layers=model.num_moe_layers,
                    num_logical_experts=model.num_logical_experts,
                    device=self.device,
                )
                self._precompute = False
                logger.info(
                    "Proactive EPLB: DEFAULT-VECTOR predictor (online), "
                    "policy=MinMove, mode=%s, k=%d",
                    self.proactive_mode,
                    self.proactive_k,
                )
            elif self.proactive_token_oracle:
                # Batch-correct token-keyed oracle (online -> no precompute).
                # RANK-AWARE table: under DP each replica processes a DIFFERENT
                # batch, so a rank must load ITS OWN rank's recorded table (the
                # one holding the prompts its replica saw). The env path ends in
                # rank0.npz; rewrite to this EP rank. TP ranks within a replica
                # share identical tokens, so their tables match -- harmless for
                # the single-replica (pure-TP) case where all ranks are rank-equal.
                # Match the recorder's rank numbering (device_group.rank()).
                ep_rank = get_ep_group().device_group.rank()
                oracle_path = self.proactive_token_oracle.replace(
                    "rank0.npz", f"rank{ep_rank}.npz"
                )
                self.predictor = TokenOracleLoadPredictor(
                    oracle_path,
                    num_layers=model.num_moe_layers,
                    num_logical=model.num_logical_experts,
                )
                self._precompute = False
                logger.info(
                    "Proactive EPLB: TOKEN oracle (%s), policy=MinMove, mode=%s, "
                    "k=%d, dp_aware=%s (%d tokens in table)",
                    oracle_path,
                    self.proactive_mode,
                    self.proactive_k,
                    self._dp_aware,
                    len(self.predictor._table),
                )
            else:
                if not self.proactive_dump:
                    raise RuntimeError(
                        "VLLM_PROACTIVE_EPLB=1 requires VLLM_PROACTIVE_ORACLE_DUMP"
                    )
                self.predictor = OracleLoadPredictor.from_dump(
                    self.proactive_dump,
                    num_layers=model.num_moe_layers,
                    device="cpu",
                )
                logger.info(
                    "Proactive EPLB on: policy=MinMove, mode=%s, oracle=%s "
                    "(passes=%d, layers=%d, experts=%d), k=%d, interval=%d",
                    self.proactive_mode,
                    self.proactive_dump,
                    self.predictor.num_passes,
                    self.predictor.num_moe_layers,
                    self.predictor.num_logical_experts,
                    self.proactive_k,
                    self.proactive_interval,
                )
            if self.proactive_mode in ("per_layer_sync", "per_layer_overlap", "gpu"):
                self._register_proactive_layer_hooks(model)
            # NOTE: overlap buffers need model.expert_weights, which is only
            # populated by model.set_eplb_state() below -> set up overlap after it.

        # num_ubatches is 0 when DBO is disabled.
        num_ubatches = max(1, self.parallel_config.num_ubatches)
        num_unpadded_tokens_tensors = [
            torch.tensor(0, dtype=torch.int32, device=self.device)
            for _ in range(num_ubatches)
        ]

        model.set_eplb_state(
            expert_load_pass,
            logical_to_physical_map,
            logical_replica_count,
        )
        self._propagate_shared_tensors(model, num_unpadded_tokens_tensors)
        expert_buffer = [torch.empty_like(w) for w in model.expert_weights[0]]

        assert self.parallel_config.eplb_config.communicator is not None, (
            "EPLB communicator backend must be set by ParallelConfig"
        )
        communicator = create_eplb_communicator(
            group_coordinator=get_eplb_group(),
            backend=self.parallel_config.eplb_config.communicator,
            expert_weights=model.expert_weights,
            expert_buffer=expert_buffer,
        )

        model_state = EplbModelState(
            physical_to_logical_map=physical_to_logical_map,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            expert_load_pass=expert_load_pass,
            expert_load_window=expert_load_window,
            model_name=model_config.model,
            model=model,
            expert_buffer=expert_buffer,
            rebalanced=False,
            eplb_stats=None,
            cuda_device_index=self.cuda_device_index,
            communicator=communicator,
            num_unpadded_tokens_tensors=num_unpadded_tokens_tensors,
        )
        self.model_states[model_config.compute_hash()] = model_state
        self.num_valid_physical_experts = model.num_physical_experts

        # MoEInf: static-balance baseline (needs the communicator/buffers above).
        self._apply_static_balance_map(model_state)
        if self.proactive_enabled and self.proactive_mode == "per_layer_sync":
            self._warmup_move_group(get_eplb_group().device_group, None)
        # Overlap setup needs model.expert_weights (populated by set_eplb_state
        # above). Done once, on the first model.
        if self.proactive_mode in ("per_layer_overlap", "gpu") and self._move_group is None:
            self._setup_proactive_overlap(model)
            if self.proactive_mode == "gpu":
                from vllm.distributed.eplb.gpu_mover import GpuMover
                _h = getattr(self.predictor, "harness", None)
                _k = getattr(_h, "top_k", 1) or 1
                assert _h is not None, "VLLM_PROACTIVE_MODE=gpu needs the DV harness (VLLM_DV_PREDICT=1)"
                # VLLM_PROACTIVE_FOLD=1: ride the model's all-to-all instead of separate cross-rank waits (see
                # _fold_post_dispatch). Needs fabric sync (the gather reads the published vectors).
                self._fold = (os.environ.get("VLLM_PROACTIVE_FOLD", "0") == "1"
                              and os.environ.get("VLLM_PROACTIVE_GPU_SYNC", "fabric") == "fabric")
                self._fold_pending = None
                self._fold_lead = int(os.environ.get("VLLM_PROACTIVE_GPU_LEAD", "2"))
                self._gpu = GpuMover(
                    model, model_state, self._move_stream, self._move_group,
                    int(os.environ.get("VLLM_PROACTIVE_NBUF", "2")), self.device,
                    os.environ.get("VLLM_PROACTIVE_GPU_POLICY", "swap"),
                    int(os.environ.get("VLLM_PROACTIVE_GPU_SWAPS", "8")),
                    float(self._decode_threshold * _k) if self._gate_invert else 0.0,
                    seq_fn=lambda: _h._pass + 2, fold=self._fold,
                )
                if self._gpu.sync == "fabric":
                    _h.gpu_publish = self._gpu.publish     # predictor publishes its local load instead of all-reducing
                if self._fold:
                    from vllm.model_executor.layers.fused_moe import modular_kernel as _mk
                    _mk._moeinf_post_dispatch = self._fold_post_dispatch
                    logger.info("MoEInf folded controller ON: map flip pre-router, weight copy + next-layer gather/plan/pull post-dispatch")
                if hasattr(_h, "warmup"):
                    _h.warmup(self.device)

    def prepare_forward(
        self,
        model_config: ModelConfig,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
    ) -> None:
        """Fill the per-[u]batch ``num_unpadded_tokens`` tensors before a
        forward pass.

        Args:
            model_config: Identifies which ``EplbModelState`` to update.
            num_unpadded_tokens: Total number of real (non-padding) tokens
                in the batch.
            ubatch_slices: When DBO is active, a list of
                ``UBatchSlice`` objects describing each micro-batch's
                token range.  When ``None``, only ``tensors[0]`` is filled.
        """
        model_state = self.model_states.get(compute_hash_cached(model_config))
        if model_state is None or model_state.num_unpadded_tokens_tensors is None:
            return
        tensors = model_state.num_unpadded_tokens_tensors
        if ubatch_slices is None:
            tensors[0].fill_(num_unpadded_tokens)
        else:
            for i, ubatch_slice in enumerate(ubatch_slices):
                ts = ubatch_slice.token_slice
                # Real tokens in this ubatch: clamp the global count into
                # the slice range so partially-filled ubatches get the
                # correct count.
                val = max(0, min(num_unpadded_tokens, ts.stop) - ts.start)
                tensors[i].fill_(val)

    def step(
        self,
        is_dummy: bool = False,
        is_profile: bool = False,
        log_stats: bool = False,
    ) -> None:
        """
        Step the EPLB state.

        Args:
            is_dummy (bool): If `True`, this is a dummy step and the load
                metrics recorded in this forward pass will not count.
                Defaults to `False`.
            is_profile (bool): If `True`, perform a dummy rearrangement
                with maximum communication cost. This is used in
                `profile_run` to reserve enough memory
                for the communication buffer.
            log_stats (bool): If `True`, log the expert load metrics.

        # Stats
            The metrics are all summed up across layers.
            - `avg_tokens`: The average load across ranks.
            - `max_tokens`: The maximum load across ranks.
            - `balancedness`: The ratio of average load to maximum load.
        """
        ep_group = get_ep_group().device_group
        if is_profile:
            self.rearrange(is_profile=True)
            return

        if is_dummy:
            # Do not record load metrics for dummy steps
            for eplb_model_state in self.model_states.values():
                eplb_model_state.expert_load_pass.zero_()

        if (
            log_stats
            and self.expert_rearrangement_step
            % self.parallel_config.eplb_config.log_balancedness_interval
            == 0
        ):
            # Sync the expert load pass for each model (main and drafter).
            # expert_load_pass: (num_moe_layers, num_physical_experts)
            expert_load_pass_list = self._sync_load_pass()
            ep_group = get_ep_group().device_group
            for expert_load_pass, eplb_model_state in zip(
                expert_load_pass_list, self.model_states.values()
            ):
                # num_tokens_per_rank: (num_moe_layers, num_ranks)
                num_tokens_per_rank = (
                    expert_load_pass.reshape(
                        expert_load_pass.shape[0], ep_group.size(), -1
                    )
                    .sum(dim=-1)
                    .float()
                )

                # Compute balancedness ratio:
                # for each layer:
                #   (mean load across ranks) / (max load across ranks)
                avg_tokens_tensor = num_tokens_per_rank.mean(dim=0).sum(dim=0)
                max_tokens_tensor = num_tokens_per_rank.max(dim=0).values.sum(dim=0)

                # Just to make type checker happy
                tokens_tensors: list[float] = torch.stack(
                    [avg_tokens_tensor, max_tokens_tensor]
                ).tolist()
                avg_tokens, max_tokens = tokens_tensors
                balancedness = avg_tokens / max_tokens if max_tokens > 0 else 0.0

                # TRUE per-layer straggler (max_rank / mean_rank, averaged over
                # layers) computed from the SAME measured load -- the metric the
                # proactive controller targets. This is the apples-to-apples
                # number for static vs proactive (the aggregate `balancedness`
                # above takes Σ_r max_l, which conflates layers).
                _ntr = num_tokens_per_rank.float()  # (num_moe_layers, num_ranks)
                _mean_r = _ntr.mean(dim=1)
                _max_r = _ntr.max(dim=1).values
                _valid = _mean_r > 0
                _perlayer_strag = (
                    (_max_r[_valid] / _mean_r[_valid]).mean().item()
                    if _valid.any() else 0.0
                )
                _tot_tokens = float(_ntr.sum().item())

                if ep_group.rank() == 0:
                    logger.info(
                        "EPLB step: %d for model %s: avg_tokens=%.2f, "
                        "max_tokens=%d, balancedness=%.4f, perlayer_strag=%.4f, "
                        "tot_tokens=%.0f, "
                        "steps until the next rearrangement: %d",
                        self.expert_rearrangement_step,
                        eplb_model_state.model_name,
                        avg_tokens,
                        max_tokens,
                        balancedness,
                        _perlayer_strag,
                        _tot_tokens,
                        self.expert_rearrangement_step_interval
                        - self.expert_rearrangement_step,
                    )

        # Update the expert load sliding window
        if not is_dummy:
            should_record = self._should_record_current_step(log_stats=log_stats)
            for eplb_model_state in self.model_states.values():
                if should_record:
                    eplb_model_state.expert_load_window[
                        self.expert_load_window_step
                    ].copy_(eplb_model_state.expert_load_pass)
                    eplb_model_state.expert_load_pass.zero_()

            if should_record:
                self.expert_load_window_step += 1
                if self.expert_load_window_step >= self.expert_load_window_size:
                    self.expert_load_window_step = 0

        # Step the expert rearrangement step
        # Note that even if this is a dummy step, we still increment the
        # rearrangement step and perform rearrangement to ensure all ranks are
        # performing collective communication.
        self.expert_rearrangement_step += 1

        if self.is_async:
            # Run _move_to_workspace if all ranks have finished transferring the
            # new weights to the intermediate buffer
            for eplb_model_state in self.model_states.values():
                # rebalanced must remain consistent amongst all ranks otherwise the
                # all_reduce in _all_ranks_result_ready will hang
                if eplb_model_state.rebalanced and self._all_ranks_result_ready(
                    eplb_model_state
                ):
                    _move_to_workspace(
                        model_state=eplb_model_state,
                        ep_rank=ep_group.rank(),
                    )

        # Proactive (predictor-driven) path supersedes the reactive trigger:
        # every `proactive_interval` real steps, place experts for the upcoming
        # pass from the predictor's load via the synchronous mover.
        if self.proactive_enabled:
            # per_layer_sync places experts in the MoE forward pre-hooks; here we
            # only keep the balancedness logging (above) and skip the reactive
            # trigger. A real (non-dummy, non-profile) step having run means the
            # next forward's hooks may safely move weights. whole_pass rearranges
            # all layers between passes.
            # Activation must be identical on every DP rank: under serving the first real requests land
            # on one rank while the others run dummy forwards, and a rank that activates alone issues
            # pulls + barriers that nobody else enters (deadlock, seen at EP16 serving). The per-layer
            # gate is DP-consistent (DP-wide token count), so activation itself can be unconditional.
            if self.proactive_mode in ("per_layer_sync", "per_layer_overlap", "gpu"):
                self.proactive_active = True
            if (
                self.proactive_mode == "whole_pass"
                and not is_dummy
                and self.predictor is not None
                and self.expert_rearrangement_step >= self.proactive_interval
            ):
                self.expert_rearrangement_step = 0
                self._proactive_rearrange()
            # Keep load recording ON: with a huge step_interval upstream would
            # gate it off and perlayer_strag would read 0.
            if self.should_record_tensor is not None:
                self.should_record_tensor.fill_(True)
            return

        if self.expert_rearrangement_step >= self.expert_rearrangement_step_interval:
            if self.is_async and any(
                eplb_model_state.rebalanced
                for eplb_model_state in self.model_states.values()
            ):
                # Still performing asynchronous rearrangement; update
                # should_record (step > step_interval, so always True) and
                # bail out before the step counter is reset.
                self._update_layer_should_record(log_stats=log_stats)
                return
            self.expert_rearrangement_step = 0
            self.rearrange()

        self._update_layer_should_record(log_stats=log_stats)

    def _should_record_current_step(self, log_stats: bool = False) -> bool:
        """Return whether expert-load recording should be enabled this step.

        Recording is enabled when we are close to either:
        1) The next rearrangement step, so the sliding window is ready.
        2) The next balancedness logging step, when log_stats is enabled.
        """
        steps_remaining = (
            self.expert_rearrangement_step_interval - self.expert_rearrangement_step
        )
        should_record_for_rearrange = steps_remaining <= self.expert_load_window_size

        if not log_stats:
            return should_record_for_rearrange

        log_interval = self.parallel_config.eplb_config.log_balancedness_interval
        steps_until_next_log = (
            log_interval - (self.expert_rearrangement_step % log_interval)
        ) % log_interval
        should_record_for_log = steps_until_next_log <= self.expert_load_window_size
        return should_record_for_rearrange or should_record_for_log

    def _update_layer_should_record(self, log_stats: bool = False) -> None:
        """Update the shared ``should_record_tensor`` for all layers."""
        if self.should_record_tensor is not None:
            self.should_record_tensor.fill_(
                self._should_record_current_step(log_stats=log_stats)
            )

    def _propagate_shared_tensors(
        self,
        model: "MixtureOfExperts",  # type: ignore[name-defined]
        num_unpadded_tokens_tensors: list[torch.Tensor],
    ) -> None:
        """Propagate shared tensors to every :class:`EplbLayerState`.

        Allocates ``should_record_tensor`` on the first call and then
        assigns both it and ``num_unpadded_tokens_tensors`` to every
        MoE layer's :class:`EplbLayerState`.  All layers reference the
        **same** objects so a single update is visible everywhere.

        Must be called after :meth:`model.set_eplb_state` so that each
        layer's ``eplb_state`` is already populated.
        """
        layer_states = [
            layer.eplb_state
            for layer in model.moe_layers
            if hasattr(layer, "eplb_state")
            and isinstance(layer.eplb_state, EplbLayerState)
        ]

        if self.should_record_tensor is None and layer_states:
            self.should_record_tensor = torch.ones(
                (), dtype=torch.bool, device=self.device
            )

        for ls in layer_states:
            if ls is not None:
                ls.should_record_tensor = self.should_record_tensor
                ls.num_unpadded_tokens_tensors = num_unpadded_tokens_tensors

    def _proactive_rearrange(self) -> None:
        """Rebalance from predicted load (proactive EPLB).

        Queries the predictor for each model's per-layer logical load for the
        upcoming pass and calls ``_rearrange_from_logical_load`` -- which
        skips the trailing-window computation and runs the (MinMove) policy +
        synchronous mover + map update directly on the supplied load. Every EP
        rank passes the identical global oracle load, so placements match and
        the collective weight movement stays in lock-step.
        """
        assert self.predictor is not None
        loads: list[torch.Tensor] = []
        for eplb_model_state in self.model_states.values():
            device = eplb_model_state.expert_load_window.device
            pred = self.predictor.predict_pass(self.pass_counter, self.proactive_k)
            loads.append(pred.to(device=device))
        self.pass_counter += 1
        self._rearrange_from_logical_load(loads)

    def _register_proactive_layer_hooks(self, model: MixtureOfExperts) -> None:
        """Attach a forward pre-hook to each MoE layer so its experts are placed
        for the predicted load *before* it routes/computes (L1, eager only --
        pre-hooks do not run inside a captured CUDA graph)."""
        if self._proactive_hooks_registered:
            return
        moe_layers = list(model.moe_layers)

        def make_hook(idx: int):
            def _pre_hook(_module, _args, _kwargs):
                # Live per-forward token count from the MoE input (any tensor
                # arg has shape [num_tokens, ...]) -- the decode/prefill gate
                # must not depend on the token recorder being enabled.
                num_tokens = None
                for a in list(_args) + list(_kwargs.values()):
                    if isinstance(a, torch.Tensor) and a.dim() >= 2:
                        num_tokens = a.shape[0]
                        break
                self._proactive_layer_hook(idx, num_tokens)
                return None

            return _pre_hook

        for layer_idx, module in enumerate(moe_layers):
            module.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
        self._proactive_hooks_registered = True
        logger.info(
            "Registered proactive per-layer hooks on %d MoE layers", len(moe_layers)
        )

    def _warmup_move_group(self, group, stream: torch.cuda.Stream | None) -> None:
        """Eagerly create the NCCL communicator of ``group`` with EVERY rank present.

        torch's batched P2P lazily creates the group communicator on first use, and
        that creation is a collective: a rank whose first move plan has no send and
        no recv never calls into NCCL, so the other ranks hang inside their first
        ``batch_isend_irecv`` (observed on GB300 at the very first proactive move,
        all ranks agreeing on the placement). A tiny all-reduce plus a one-slot
        ring send/recv on the move stream initialises everything up front.
        Collective: called from add_model on all ranks."""
        rank, world = group.rank(), group.size()
        warm = torch.zeros(1, device=self.device)
        torch.distributed.all_reduce(warm, group=group)
        if world > 1:
            from torch.distributed import P2POp, batch_isend_irecv

            send = torch.zeros(1, device=self.device)
            recv = torch.empty(1, device=self.device)
            ops = [
                P2POp(torch.distributed.isend, send, (rank + 1) % world, group),
                P2POp(torch.distributed.irecv, recv, (rank - 1) % world, group),
            ]
            with torch.cuda.stream(stream):
                for req in batch_isend_irecv(ops):
                    req.wait()
        torch.cuda.synchronize()

    def _setup_proactive_overlap(self, model: MixtureOfExperts) -> None:
        """Create the dedicated move communicator, side stream and ping-pong
        buffers for overlapped per-layer movement (k>=1)."""
        ep_ranks = torch.distributed.get_process_group_ranks(
            get_ep_group().device_group
        )
        # A separate NCCL communicator for the move P2P lets it run concurrently
        # with the EP collectives (same ranks, different communicator) instead of
        # serializing. v0.27.1 already creates such a group for EPLB
        # (get_eplb_group()); VLLM_PROACTIVE_NEW_GROUP=1 creates a fresh one.
        if os.environ.get("VLLM_PROACTIVE_NEW_GROUP", "0") == "1":
            self._move_group = torch.distributed.new_group(
                ranks=ep_ranks, backend="nccl"
            )
        else:
            self._move_group = get_eplb_group().device_group
        self._move_stream = torch.cuda.Stream(device=self.device)
        self._move_comm = TorchDistNcclEplbCommunicator(
            self._move_group, cuda_stream=self._move_stream
        )
        self._warmup_move_group(self._move_group, self._move_stream)
        # VLLM_PROACTIVE_DEBUG=1: per-rank plan digests at issue time (to catch
        # rank-divergent placements = collective deadlock) and a Python stack dump
        # of every thread every 120 s (to see where a hung rank sits).
        self._debug = os.environ.get("VLLM_PROACTIVE_DEBUG", "0") == "1"
        if self._debug:
            import faulthandler
            import sys

            faulthandler.dump_traceback_later(120, repeat=True, file=sys.stderr)
            logger.info("PROACTIVE debug on: rank %d/%d", self._move_group.rank(),
                        self._move_group.size())
        first = list(model.expert_weights[0])
        # Need >= k+1 buffers: a move issued at layer i lives until applied at
        # layer i+k, so up to k+1 moves are in flight. With only 2 buffers, moves
        # k apart alias the same buffer (target%2) and serialize -> exposed move.
        # ~1.6GB/buffer (a full layer's local experts), so allow an env cap.
        _nbuf = int(os.environ.get("VLLM_PROACTIVE_NBUF",
                                   str(max(2, self.proactive_k + 1))))
        self._move_buffers = [
            [torch.empty_like(w) for w in first] for _ in range(_nbuf)
        ]
        self._inflight = {}
        logger.info(
            "Proactive overlap ready: move group ranks=%s, side stream, %d buffers (k=%d)",
            ep_ranks, _nbuf, self.proactive_k,
        )
        if self._pipeline:
            # Host placement mirror, needed by _planner_task from either
            # thread (initial physical map is contiguous, no redundancy).
            if self._current_np is None:
                self._current_np = np.tile(
                    np.arange(model.num_physical_experts, dtype=np.int64),
                    (model.num_moe_layers, 1),
                )
            if self._ce_enabled:
                from .rebalance_execute import CEMover

                self._ce_mover = CEMover.setup(
                    list(model.expert_weights),
                    get_ep_group().device_group,
                )
            if self._planner_enabled:
                import queue as _queue

                self._plan_tasks = _queue.Queue()
                self._plan_evts = {}
                self._plans_ready = {}
                self._enq_seen = set()
                self._planner = threading.Thread(
                    target=self._planner_loop, daemon=True,
                    name="eplb-planner",
                )
                self._planner.start()
                logger.info("Proactive planner worker thread started")
        if self._precompute and hasattr(self.predictor, "_L"):
            self._precompute_oracle_placements(model)

    def _precompute_oracle_placements(self, model: MixtureOfExperts) -> None:
        """Evolve the MinMove placement over every gold pass once, so the per-layer
        hook only looks up a precomputed map (no CPU MinMove / GPU<->CPU sync on the
        critical path). Each rank computes the identical sequence."""
        ep_group = get_ep_group().device_group
        num_replicas = model.num_physical_experts
        num_groups = model.num_expert_groups
        num_nodes = get_node_count()
        num_ranks = ep_group.size()
        if num_groups % num_nodes != 0:
            num_nodes = 1
        num_layers = model.num_moe_layers
        loads = self.predictor._L.numpy()  # [P, num_layers, num_logical]
        n_pass = loads.shape[0]
        # Per-pass token count: only rebalance decode passes; prefill/mixed passes
        # keep the previous placement (no move) to avoid TTFT-thrashing.
        tok = getattr(self.predictor, "_tok", None)
        contig = np.arange(num_replicas, dtype=np.int64)
        precomp = np.empty((n_pass, num_layers, num_replicas), dtype=np.int64)
        cur = np.tile(contig, (num_layers, 1))  # [num_layers, num_replicas]
        n_decode = 0
        for p in range(n_pass):
            is_decode = tok is None or (
                int(tok[p]) >= self._decode_threshold if self._gate_invert
                else int(tok[p]) <= self._decode_threshold
            )
            if is_decode:
                weight = torch.from_numpy(loads[p])  # [num_layers, num_logical]
                old = torch.from_numpy(cur)  # [num_layers, num_replicas]
                new_phy2log = self.policy.rebalance_experts(
                    weight, num_replicas, num_groups, num_nodes, num_ranks, old
                )
                cur = new_phy2log.numpy()
                n_decode += 1
            # prefill/mixed pass: cur unchanged -> precomp[p] == precomp[p-1] -> no move
            precomp[p] = cur
        self._precomp_np = precomp
        self._precomp_gpu = torch.from_numpy(precomp).to(self.device)
        self._current_np = np.tile(contig, (num_layers, 1))
        self._contig_np = contig
        logger.info(
            "Precomputed oracle placements: %d passes (%d decode rebalanced, "
            "%d prefill/mixed held) x %d layers (%.0f MB on GPU)",
            n_pass,
            n_decode,
            n_pass - n_decode,
            num_layers,
            self._precomp_gpu.element_size() * self._precomp_gpu.nelement() / 1e6,
        )

        # Precompute the send/recv plan for each (pass, layer) transition so the
        # per-layer hook does no numpy planning either. plan[p][l] assumes old =
        # precomp[p-1, l] (or contiguous for p=0); the runtime verifies the actual
        # old matches and falls back to plan_move otherwise (e.g. first active pass
        # / trace wrap).
        num_local = model.num_local_physical_experts
        n_moves = 0
        plans: list = [[None] * num_layers for _ in range(n_pass)]
        for p in range(n_pass):
            for l in range(num_layers):
                old_l = contig if p == 0 else precomp[p - 1, l]
                new_l = precomp[p, l]
                if np.array_equal(old_l, new_l):
                    continue
                plans[p][l] = plan_move(num_local, old_l, new_l, ep_group.rank())
                n_moves += 1
        self._precomp_plans = plans
        logger.info(
            "Precomputed %d move plans (%d (pass,layer) transitions changed)",
            n_moves,
            n_moves,
        )

    def _update_layer_maps_gpu(self, model_state, layer: int, phy2log_row) -> None:
        """In-place per-layer map update from a physical_to_logical row, entirely on
        GPU (no CPU sync); handles replicas (several slots per logical expert)."""
        device = model_state.physical_to_logical_map.device
        row = phy2log_row.to(device)
        model_state.physical_to_logical_map[layer].copy_(row)
        l2p = model_state.logical_to_physical_map[layer]
        E = l2p.shape[0]
        l2p.fill_(-1)
        cnt = torch.bincount(row.long(), minlength=E)
        order = torch.argsort(row.long(), stable=True)          # slots grouped by logical id
        vals = row.long()[order]
        starts = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(row.shape[0], device=device) - starts[vals]
        l2p[vals, pos] = order.to(l2p.dtype)
        model_state.logical_replica_count[layer].copy_(cnt.to(model_state.logical_replica_count.dtype))

    def _proactive_layer_hook(self, *args, **kwargs):
        _k = kwargs.get("layer_idx", args[0] if args else "?")
        with torch.profiler.record_function(f"moeinf/hook L{_k}"):
            return self._proactive_layer_hook_impl(*args, **kwargs)

    def _proactive_layer_hook_impl(
        self, layer_idx: int, num_tokens: int | None = None
    ) -> None:
        """Per-layer pre-hook dispatch: advance the (recorder-aligned) pass
        counter, gate on real serving, then place/move per mode."""
        if self.predictor is None or not self.model_states:
            return
        # Pass boundary: each forward starts at layer 0 (mirrors the recorder's
        # pass numbering, so pass_counter aligns with the gold dump). Advance on
        # EVERY forward -- including profile/dummy -- even though we only *move* on
        # real serving steps.
        if layer_idx == 0:
            if self._proactive_seen_layer0:
                # DBG: total experts moved across all layers of the forward just
                # finished (distinguishes "moved nothing" from "I only sampled
                # quiet layers"). Cheap: nmoved is already host-side.
                logger.info(
                    "PROACTIVE fwd %d: total experts moved = %d, CPU place = %.1f ms",
                    self.pass_counter, getattr(self, "_fwd_moved", 0),
                    getattr(self, "_fwd_cpu_ms", 0.0))
                self._fwd_moved = 0
                self._fwd_cpu_ms = 0.0
                self.pass_counter += 1
            else:
                self._proactive_seen_layer0 = True
                self.pass_counter = 0
            # No in-flight move crosses a pass boundary. Side-apply entries have
            # ALREADY copied weights on the side stream, so they must be FLUSHED
            # (event-waited + MAP flipped + host mirror updated), never dropped
            # -- dropping would leave moved weights under the old map (silently
            # wrong routing). Identical on every rank -> consistent.
            for _t, _st in self._inflight.items():
                if _st and _st.get("weights_applied"):
                    torch.cuda.current_stream().wait_event(_st["event"])
                    _ms = next(iter(self.model_states.values()))
                    self._update_layer_maps_gpu(_ms, _t, _st["new_phy2log_gpu"])
                    if self._current_np is not None:
                        self._current_np[_t] = _st["new_np"]
            self._inflight.clear()
            # Planner-thread bookkeeping: results/events keyed by the old pass
            # are dead (the worker discards stale tasks); reset for the new
            # forward.
            if self._planner is not None:
                self._plan_evts.clear()
                self._plans_ready.clear()
                self._enq_seen.clear()
        # Skip movement (the mid-forward EP collective) until real serving begins,
        # to avoid deadlocking profile/dummy forwards.
        if not self.proactive_active:
            return
        # Decode/prefill gate: skip the pass-regime we're not balancing (their
        # load is volatile so moving thrashes for no benefit). Token count comes
        # from the hook's live MoE input; fall back to the token recorder's batch
        # keys only when the hook could not see a tensor. (Previously this gate
        # depended on the recorder being enabled -- silently inert otherwise.)
        # Per-rank gate. DISABLED under DP: replicas have independent batch
        # compositions, so a per-rank gate would let one replica skip the move
        # while another runs the all-reduce/move collectives -> deadlock. With it
        # off, every rank moves every step (collective-consistent).
        if not self._dp_aware:
            if num_tokens is None:
                cur_pid, _ = current_batch_keys()
                num_tokens = len(cur_pid) if cur_pid is not None else None
            if num_tokens is not None and (
                num_tokens < self._decode_threshold if self._gate_invert
                else num_tokens > self._decode_threshold
            ):
                return
        if self.proactive_mode == "per_layer_overlap":
            # Planner thread: enqueue planning for targets whose predictions
            # were produced THIS forward (t <= layer_idx + hop + stride - 1;
            # older keys in pred_host are stale) and whose issue is >= 2 hooks
            # away, so the worker's result is ready when the pop happens.
            if self._planner is not None:
                h = getattr(self.predictor, "harness", None)
                if h is not None:
                    hi = layer_idx + h.k + getattr(h, "stride", 1) - 1
                    for t in list(h.pred_host.keys()):
                        if (layer_idx + 2 <= t <= hi
                                and t not in self._enq_seen):
                            self._enq_seen.add(t)
                            key = (self.pass_counter, t)
                            self._plan_evts[key] = threading.Event()
                            self._plan_tasks.put(key)
            # Apply the move issued k layers ago for THIS layer, then issue the
            # move for layer (idx + k) on the side stream to overlap with compute.
            self._apply_move(layer_idx)
            num_layers = next(iter(self.model_states.values())).model.num_moe_layers
            target = layer_idx + self.proactive_k
            if target < num_layers:
                self._issue_move(layer_idx, target)
        elif self.proactive_mode == "gpu":
            self._gpu_hook(layer_idx, num_tokens)
        else:  # per_layer_sync
            self._place_layer_sync(layer_idx)

    def _gpu_hook(self, layer_idx: int, num_tokens: int | None = None) -> None:
        """GPU-side planner + peer-pull mover: apply layer_idx's pending move, then plan and
        pull layer_idx+LEAD from the predictor's global GPU load. No host sync anywhere."""
        g = self._gpu
        if g.timing:
            _t0 = perf_counter()
            try:
                return self._gpu_hook_impl(layer_idx, num_tokens)
            finally:
                _h = getattr(self.predictor, "harness", None)
                self._hook_host = getattr(self, "_hook_host", 0.0) + (perf_counter() - _t0)
                _ev = g.timing_every
                if layer_idx == 0 and getattr(self, "_hook_host_n", 0) % _ev == _ev - 1:
                    logger.info("HOOK TIMING fwd %d: hook host %.1f ms/forward, predictor step host %.1f ms/forward (%d-forward means)",
                                self.pass_counter, self._hook_host * 1e3 / _ev, getattr(_h, "_step_host", 0.0) * 1e3 / _ev, _ev)
                    self._hook_host = 0.0
                    if _h is not None: _h._step_host = 0.0
                if layer_idx == 0: self._hook_host_n = getattr(self, "_hook_host_n", 0) + 1
        return self._gpu_hook_impl(layer_idx, num_tokens)

    def _gpu_hook_impl(self, layer_idx: int, num_tokens: int | None = None) -> None:
        g = self._gpu
        model_state = next(iter(self.model_states.values()))
        upd = lambda t, row: self._update_layer_maps_gpu(model_state, t, row)
        if layer_idx == 0:
            g.report(self.pass_counter)
            g.flush(upd)
        # Rank-consistent CPU gate, decided ONCE per forward at layer 0 and cached: vLLM's DP metadata
        # holds every rank's token count for this forward (same vector on all ranks), so decode, dummy
        # and mixed (one rank prefilling) passes skip the whole controller step -- no planner, pulls,
        # flags or apply launches -- with every rank deciding identically (the barrier needs that).
        # Statistic: DP-wide mean tokens per rank (VLLM_PROACTIVE_GATE_STAT, see dp_gate_tokens).
        if self._gate_invert:
            if layer_idx == 0 or getattr(self, "_gpu_gate_pass", None) != self.pass_counter:
                from vllm.distributed.eplb.dv_predictor import dp_gate_tokens
                n_glob = dp_gate_tokens(num_tokens)
                self._gpu_gate_pass = self.pass_counter
                self._gpu_gate_run = not (n_glob is not None and n_glob < self._decode_threshold)
                _dbg = os.environ.get("VLLM_PROACTIVE_DEBUG", "0")
                if _dbg in ("1", "2"):
                    logger.info("DBG pass %d L%d: local_tokens=%s gate_tokens=%s gate=%s pending_issued=%s",
                                self.pass_counter, layer_idx, num_tokens, n_glob,
                                "run" if self._gpu_gate_run else "skip",
                                [t for t in range(len(g.issued)) if g.issued[t]][:6])
            if not self._gpu_gate_run:
                return
        if self._fold:
            # Folded ordering: pre-router = wait for my own pulls of this layer + flip its map; the weight copy and
            # the next layer's gather/plan/pull run after this layer's dispatch (_fold_post_dispatch).
            with torch.profiler.record_function(f"moeinf/wait_for_expert_moves L{layer_idx}"):
                g.wait_for_expert_moves(layer_idx, upd)
            self._fold_pending = layer_idx
            return
        with torch.profiler.record_function(f"moeinf/gpu_apply L{layer_idx}"):
            g.apply(layer_idx, upd)
        if os.environ.get("VLLM_PROACTIVE_DEBUG", "0") == "2":
            logger.info("DBG pass %d L%d: apply done", self.pass_counter, layer_idx)
        # Issue LEAD layers ahead (default 2; the DV harness predicts DV_K=3 ahead, so the load
        # for layer_idx+2 exists): the side-stream pulls + barrier get an extra layer to finish
        # before layer t's apply waits on them. Correct for any lead: the barrier still precedes
        # every rank's apply of t, and issue(t) runs after apply(layer_idx) in stream order so
        # the two staging sets alternate safely.
        lead = int(os.environ.get("VLLM_PROACTIVE_GPU_LEAD", "2"))
        n_layers = model_state.model.num_moe_layers
        for t in ([layer_idx + lead] if layer_idx > 0 else list(range(1, lead + 1))):
            if t < n_layers and not g.issued[t]:
                load = self.predictor.harness.pred_load_by_layer.get(t)
                if load is not None and load.is_cuda:
                    with torch.profiler.record_function(f"moeinf/gpu_issue L{t}"):
                        g.issue(t, load)
                    if os.environ.get("VLLM_PROACTIVE_DEBUG", "0") == "2":
                        logger.info("DBG pass %d L%d: issued L%d", self.pass_counter, layer_idx, t)

    _fold = False
    _fold_pending = None

    def _fold_post_dispatch(self) -> None:
        """Called by the modular kernel right after a MoE layer's dispatch is enqueued (VLLM_PROACTIVE_FOLD=1). Every
        rank is past this layer's all-to-all in stream order, so (a) every rank finished its own pulls of this layer
        -> copy my staged weights now, and (b) every rank already published load(layer+lead) (the predictor runs
        before the MoE) -> the gather finds all flags set and is a plain local sum; plan and pull the next layer."""
        layer_idx = self._fold_pending
        if layer_idx is None:
            return
        self._fold_pending = None
        g = self._gpu
        with torch.profiler.record_function(f"moeinf/copy_rebalance_experts L{layer_idx}"):
            g.copy_rebalance_experts(layer_idx)
        lead = self._fold_lead
        for t in ([layer_idx + lead] if layer_idx > 0 else list(range(1, lead + 1))):
            if t < g.L and not g.issued[t]:
                load = self.predictor.harness.pred_load_by_layer.get(t)
                if load is not None and load.is_cuda:
                    with torch.profiler.record_function(f"moeinf/fold_issue L{t}"):
                        g.issue(t, load)

    def _compute_placement(self, model_state, source_layer: int, target_layer: int,
                           return_pred: bool = False):
        """Predict target_layer's load (from source_layer; k = target - source)
        and compute its new physical placement via the policy. Returns
        (new_phy2log [1, num_replicas] CPU, old_np, new_np)."""
        model = model_state.model
        ep_group = get_ep_group().device_group
        num_replicas = model.num_physical_experts
        num_groups = model.num_expert_groups
        num_nodes = get_node_count()
        num_ranks = ep_group.size()
        if num_groups % num_nodes != 0:
            num_nodes = 1
        device = model_state.physical_to_logical_map.device
        k = target_layer - source_layer
        _t0 = perf_counter() if self._timing else 0.0
        pred = self.predictor.predict(self.pass_counter, source_layer, k)
        weight = pred.reshape(1, -1).to(device)
        # DP-aware load aggregation: under data parallelism the EP group spans
        # multiple DP replicas, each with a DIFFERENT batch, but they share ONE
        # physical expert map. Sum the predicted load across the whole EP group
        # so every rank computes an IDENTICAL placement (else replicas diverge on
        # a shared map). TP ranks within a replica hold the same batch, adding a
        # uniform factor that does not change packing -- so this is a no-op for
        # the single-replica (pure-TP) case. Collective: ALL ranks must reach it,
        # which is why the DP decode gate (below) is collective-consistent.
        if num_ranks > 1 and self._dp_aware:
            torch.distributed.all_reduce(weight, group=ep_group)
        old_row = model_state.physical_to_logical_map[
            target_layer : target_layer + 1
        ].cpu()
        # v0.27.1 policies take CPU tensors and return only phy2log (CPU).
        new_phy2log = self.policy.rebalance_experts(
            weight.cpu(), num_replicas, num_groups, num_nodes, num_ranks, old_row
        )
        old_np = old_row[0].numpy()
        new_np = new_phy2log[0].numpy()
        if self._timing:
            # predict + DP all-reduce (if any) + policy + .cpu() = full oracle/
            # placement compute cost for this layer.
            dt = (perf_counter() - _t0) * 1e3
            self._t_cpu_ms.append(dt)
            self._fwd_cpu_ms = getattr(self, "_fwd_cpu_ms", 0.0) + dt
        if return_pred:
            return new_phy2log, old_np, new_np, pred
        return new_phy2log, old_np, new_np

    def _update_layer_maps(self, model_state, layer, new_phy2log) -> None:
        """In-place update of one layer's maps from a CPU phy2log row (routing
        follows). Sync path only; the overlap path uses _update_layer_maps_gpu."""
        _commit_eplb_maps_for_layer(model_state, new_phy2log[0], layer)

    def _place_layer_sync(self, layer_idx: int) -> None:
        """Synchronous per-layer placement (L1). The move is enqueued on the
        default stream before the layer's compute, so FIFO ordering guarantees
        the new weights/map are in place when it routes and runs."""
        model_state = next(iter(self.model_states.values()))
        ep_group = get_ep_group().device_group
        num_local = model_state.model.num_local_physical_experts
        new_phy2log, old_np, new_np = self._compute_placement(
            model_state, layer_idx, layer_idx
        )
        if (old_np == new_np).all():
            return
        expert_weights = model_state.model.expert_weights[layer_idx]
        buffers = model_state.expert_buffer
        # Time the GPU P2P expert movement (default stream). enable_timing events
        # bracket the whole buffer-out + buffer-in transfer; sync to read elapsed.
        _ev0 = _ev1 = None
        if self._timing:
            _ev0 = torch.cuda.Event(enable_timing=True)
            _ev1 = torch.cuda.Event(enable_timing=True)
            _ev0.record()
        plan = _prof_call("moeinf/plan_move", plan_move, num_local, old_np, new_np, ep_group.rank())
        meta = _prof_call("moeinf/move_enqueue", execute_move_plan,
            plan, expert_weights, buffers, model_state.communicator, layer_idx
        )
        _prof_call("moeinf/move_from_buffer", move_from_buffer,
            expert_weights=expert_weights,
            expert_weights_buffers=buffers,
            transfer_metadata=meta,
            new_indices=new_np,
            ep_rank=ep_group.rank(),
        )
        if self._timing:
            _ev1.record()
            _ev1.synchronize()
            self._t_move_ms.append(_ev0.elapsed_time(_ev1))
            self._maybe_log_timing()
        self._update_layer_maps(model_state, layer_idx, new_phy2log)

    def _maybe_log_timing(self) -> None:
        """Emit aggregate proactive-cost stats (rank 0) every _t_log_every moves,
        then reset the windows. CPU = oracle predict + MinMove placement; MOVE =
        GPU P2P expert-weight transfer (NVLink intra-node vs Slingshot cross)."""
        if len(self._t_move_ms) < self._t_log_every:
            return
        try:
            if get_ep_group().device_group.rank() != 0:
                self._t_cpu_ms.clear(); self._t_move_ms.clear()
                return
        except Exception:
            pass

        def stats(xs):
            if not xs:
                return (0.0, 0.0, 0.0, 0)
            s = sorted(xs)
            n = len(s)
            mean = sum(s) / n
            p50 = s[n // 2]
            p99 = s[min(n - 1, int(n * 0.99))]
            return (mean, p50, p99, n)

        cm, cp50, cp99, cn = stats(self._t_cpu_ms)
        mm, mp50, mp99, mn = stats(self._t_move_ms)
        logger.info(
            "PROACTIVE TIMING (per layer-move): CPU oracle+place mean=%.3f p50=%.3f "
            "p99=%.3f ms (n=%d) | GPU move mean=%.3f p50=%.3f p99=%.3f ms (n=%d)",
            cm, cp50, cp99, cn, mm, mp50, mp99, mn,
        )
        self._t_cpu_ms.clear()
        self._t_move_ms.clear()

    def _planner_task(self, *args, **kwargs):
        _k = kwargs.get("target_layer", args[0] if args else "?")
        with torch.profiler.record_function(f"moeinf/planner_task L{_k}"):
            return self._planner_task_impl(*args, **kwargs)

    def _planner_task_impl(self, target_layer: int):
        """Plan target_layer's move from the harness's pinned prediction: event
        wait + MinMove + gain check + plan_move. Pure host work, no CUDA/NCCL
        calls -- safe to run on the planner worker thread OR inline. Returns
        None (no move) or (new_np, plan, moved_count)."""
        ent = self.predictor.harness.pred_host.get(target_layer)
        if ent is None:  # first k-1 layers of a forward: no prediction
            return None
        _t0 = perf_counter()
        buf, ev = ent
        _prof_sync(ev)  # free on the worker; ~0 inline (2 layers of slack)
        load_np = buf.numpy()  # pinned -> zero-copy view
        # Pass gate that holds under DP-aware mode too: the per-rank token gate in the hook is
        # bypassed when the load is all-reduced, so the controller also planned (and MOVED) on
        # vLLM's 1-token DP dummy forwards: 8 ranks x top-4 = 32 activations, stragglers
        # quantised to 0.25, half of all decisions in the fresh-text audit. The all-reduced
        # predicted total is identical on every rank, so this decision is collective-safe.
        _k = getattr(self.predictor.harness, "top_k", 1) or 1
        _tot = float(load_np.sum())
        if self._gate_invert and _tot < self._decode_threshold * _k:
            self._audit_append([int(self.pass_counter), int(target_layer), 0.0, 0.0, 0, 3, _tot], pred=load_np)
            return None
        old_np = self._current_np[target_layer]
        new_np = old_np.copy()
        if os.environ.get("VLLM_PROACTIVE_POLICY", "minmove") == "lpt":
            _prof_call("moeinf/plan_minmove", _lpt_layer_inplace, new_np, load_np, self._move_group.size())
        else:
            _prof_call("moeinf/plan_minmove", _rebalance_layer_inplace,
                new_np, load_np, self._move_group.size(),
                MinMoveEplbPolicy.tol, 2 * new_np.shape[0],
            )
        # Audit (VLLM_PROACTIVE_AUDIT=<npz>): predicted per-rank straggler under the old and
        # the new placement, slots changed, skip reason -- joined offline with the realized
        # per-rank loads (VLLM_LOG_EXPERT_LOAD) to separate prediction error from planner
        # timidity. Pure numpy on data already on the host.
        _nr = self._move_group.size()
        _rl_old = load_np[old_np].reshape(_nr, -1).sum(1)
        _rl_new = load_np[new_np].reshape(_nr, -1).sum(1)
        _mean = max(float(_rl_old.mean()), 1e-9)
        _changed = int((old_np != new_np).sum())
        _audit_row = [int(self.pass_counter), int(target_layer), float(_rl_old.max() / _mean), float(_rl_new.max() / _mean), _changed, 0, _tot]
        if (old_np == new_np).all():
            _audit_row[5] = 1
            self._audit_append(_audit_row, pred=load_np, old=old_np, new=new_np)
            return None
        # Movement budgeting (VLLM_PROACTIVE_MIN_GAIN=f): skip the move if the
        # predicted max-rank-load improvement is below f * mean rank load --
        # every move staggers the participating rank pair. Rank-consistent:
        # identical load_np/old_np on every rank -> identical decision.
        if self._min_gain > 0:
            nr = self._move_group.size()
            old_max = load_np[old_np].reshape(nr, -1).sum(1).max()
            new_max = load_np[new_np].reshape(nr, -1).sum(1).max()
            if (old_max - new_max) < self._min_gain * load_np.sum() / nr:
                self._fwd_skipped = getattr(self, "_fwd_skipped", 0) + 1
                _audit_row[5] = 2
                self._audit_append(_audit_row, pred=load_np, old=old_np, new=new_np)
                return None
        self._audit_append(_audit_row, pred=load_np, old=old_np, new=new_np)
        model_state = next(iter(self.model_states.values()))
        num_local = model_state.model.num_local_physical_experts
        plan = _prof_call("moeinf/plan_move", plan_move, num_local, old_np, new_np, self._move_group.rank())
        dt = (perf_counter() - _t0) * 1e3
        self._fwd_cpu_ms = getattr(self, "_fwd_cpu_ms", 0.0) + dt
        if self._timing:
            self._t_cpu_ms.append(dt)
        return new_np, plan, int((old_np != new_np).sum())

    def _audit_append(self, row, pred=None, old=None, new=None) -> None:
        path = os.environ.get("VLLM_PROACTIVE_AUDIT")
        if not path:
            return
        if not hasattr(self, "_audit_rows"):
            self._audit_rows = []
            self._audit_vec = {"pred_load": [], "old_map": [], "new_map": []}
            import atexit
            atexit.register(self._audit_dump)
        self._audit_rows.append(row)
        import numpy as _np
        E = pred.shape[0] if pred is not None else (len(self._audit_vec["pred_load"][0]) if self._audit_vec["pred_load"] else 0)
        self._audit_vec["pred_load"].append(_np.asarray(pred, dtype=_np.float32).copy() if pred is not None else _np.zeros(E, _np.float32))
        self._audit_vec["old_map"].append(_np.asarray(old, dtype=_np.int16).copy() if old is not None else _np.full(E, -1, _np.int16))
        self._audit_vec["new_map"].append(_np.asarray(new, dtype=_np.int16).copy() if new is not None else _np.full(E, -1, _np.int16))
        if len(self._audit_rows) % 256 == 0:
            self._audit_dump()

    def _audit_dump(self) -> None:
        rows = getattr(self, "_audit_rows", None)
        path = os.environ.get("VLLM_PROACTIVE_AUDIT")
        if not rows or not path:
            return
        import numpy as _np
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        r = self._move_group.rank()
        p = (path[:-4] if path.endswith(".npz") else path) + f"_r{r}.npz"
        a = _np.array(rows, dtype=_np.float64)
        vec = getattr(self, "_audit_vec", {})
        def _stack(k):
            v = vec.get(k, [])
            n = max((len(x) for x in v), default=0)
            return _np.stack([x if len(x) == n else _np.resize(x, n) for x in v]) if v and n else _np.zeros((0, 0))
        _np.savez(p, pass_id=a[:, 0].astype(_np.int64), layer=a[:, 1].astype(_np.int64), pred_strag_old=a[:, 2],
                  pred_strag_new=a[:, 3], changed=a[:, 4].astype(_np.int64), skip=a[:, 5].astype(_np.int64),
                  pred_total=a[:, 6] if a.shape[1] > 6 else _np.zeros(len(a)),
                  pred_load=_stack("pred_load"), old_map=_stack("old_map"), new_map=_stack("new_map"))

    def _planner_loop(self) -> None:
        """Planner worker (VLLM_PROACTIVE_PLANNER_THREAD=1): pulls (pass,
        target) tasks in fixed layer order, does the blocking event wait +
        numpy planning OFF the kernel-launch thread, publishes results. All
        CUDA/NCCL enqueueing stays on the main thread."""
        while True:
            key = self._plan_tasks.get()
            if key is None:
                return
            pass_id, target = key
            if pass_id != self.pass_counter:  # stale forward: discard
                evt = self._plan_evts.get(key)
                if evt is not None:
                    evt.set()
                continue
            try:
                res = self._planner_task(target)
            except Exception:
                logger.exception("planner task failed (L%d)", target)
                res = None
            self._plans_ready[key] = res
            evt = self._plan_evts.get(key)
            if evt is not None:
                evt.set()

    def _issue_move(self, *args, **kwargs):
        _k = kwargs.get("source_layer", args[0] if args else "?")
        with torch.profiler.record_function(f"moeinf/issue_move L{_k}"):
            return self._issue_move_impl(*args, **kwargs)

    def _issue_move_impl(self, source_layer: int, target_layer: int) -> None:
        """Issue target_layer's move on the side stream (overlaps with the compute
        of layers source_layer..target_layer); applied at target_layer.

        With precomputed oracle placements this does NO CPU MinMove and NO
        GPU<->CPU sync: the target map is a precomputed numpy row (for the move
        indices) plus a precomputed GPU row (for the map update)."""
        model_state = next(iter(self.model_states.values()))
        num_local = model_state.model.num_local_physical_experts
        if self._pipeline and hasattr(self.predictor, "harness"):
            # PIPELINED DV path (VLLM_PROACTIVE_PIPELINE=1): zero GPU syncs on
            # the critical path. With the PLANNER THREAD the launch thread only
            # pops a ready plan here (the worker did the event wait + numpy);
            # otherwise it plans inline.
            if self._planner is not None:
                key = (self.pass_counter, target_layer)
                evt = self._plan_evts.get(key)
                if evt is not None:
                    _prof_wait(evt)  # normally already set (2 layers of slack)
                    res = self._plans_ready.pop(key, None)
                else:
                    # not enqueued (first layers of a forward): plan inline
                    res = self._planner_task(target_layer)
            else:
                res = self._planner_task(target_layer)
            if res is None:
                self._inflight[target_layer] = None
                return
            new_np, plan, nmoved = res
            self._fwd_moved = getattr(self, "_fwd_moved", 0) + nmoved
            if getattr(self, "_debug", False):
                logger.info(
                    "PROACTIVE dbg issue L%d: moved=%d digest=%d sends=%d recvs=%d "
                    "local=%d",
                    target_layer, nmoved,
                    int((new_np.astype(np.int64) * np.arange(new_np.shape[0])).sum()),
                    len(plan.send_pairs), len(plan.recv_pairs), len(plan.local_copy_pairs),
                )
            # H2D of the tiny new map row is async; consumed by _apply_move.
            new_phy2log_gpu = torch.from_numpy(new_np).to(
                self.device, non_blocking=True
            )
        elif self._precomp_np is not None:
            p = self.pass_counter % self._precomp_np.shape[0]
            new_np = self._precomp_np[p, target_layer]
            old_np = self._current_np[target_layer]
            new_phy2log_gpu = self._precomp_gpu[p, target_layer]
            # Use the precomputed plan if the actual current map matches the old it
            # was built from (precomp[p-1], or contiguous for p=0); else re-plan.
            plan = None
            if self._precomp_plans is not None:
                expected_old = (
                    self._contig_np if p == 0 else self._precomp_np[p - 1, target_layer]
                )
                if np.array_equal(old_np, expected_old):
                    plan = self._precomp_plans[p][target_layer]
            if plan is None:
                if np.array_equal(old_np, new_np):
                    self._inflight[target_layer] = None
                    return
                plan = _prof_call("moeinf/plan_move", plan_move, num_local, old_np, new_np, self._move_group.rank())
            self._fwd_moved = getattr(self, "_fwd_moved", 0) + int(
                (old_np != new_np).sum()
            )
        else:
            new_phy2log, old_np, new_np, _pred = self._compute_placement(
                model_state, source_layer, target_layer, return_pred=True
            )
            new_phy2log_gpu = new_phy2log[0]
            # Always accumulate per-forward total moves (host-side, cheap).
            self._fwd_moved = getattr(self, "_fwd_moved", 0) + int(
                (old_np != new_np).sum()
            )
            # DBG: did the live placement actually lower this layer's predicted
            # straggler? (old_np vs new_np under the *perfect* predicted load)
            self._dbg_mv = getattr(self, "_dbg_mv", 0) + 1
            if self._dbg_mv % 500 == 0:
                pn = _pred.cpu().numpy()
                nr = self._move_group.size()
                so = pn[old_np].reshape(nr, -1).sum(1)
                sn = pn[new_np].reshape(nr, -1).sum(1)
                nmoved = int((old_np != new_np).sum())
                logger.info(
                    "PROACTIVE dbg L%d: pred_strag old=%.3f -> new=%.3f  moved=%d  "
                    "predsum=%.0f", target_layer,
                    so.max() / so.mean() if so.mean() > 0 else 0,
                    sn.max() / sn.mean() if sn.mean() > 0 else 0,
                    nmoved, pn.sum(),
                )
            if (old_np == new_np).all():
                self._inflight[target_layer] = None
                return
            plan = _prof_call("moeinf/plan_move", plan_move, num_local, old_np, new_np, self._move_group.rank())
        if plan is None:  # precomputed transition was a no-op (old == new)
            self._inflight[target_layer] = None
            return
        buf = self._move_buffers[target_layer % len(self._move_buffers)]
        expert_weights = model_state.model.expert_weights[target_layer]
        # Side stream must see the current weights before reading/sending them.
        self._move_stream.wait_stream(torch.cuda.current_stream())
        event = torch.cuda.Event()
        if self._ce_mover is not None:
            # Copy-engine peer-pull transfer: local relabels + direct DMA pulls
            # from peer weights into local staging, all on the side stream; no
            # NCCL kernels, no SM-resident copies on either side's compute.
            # The pre-move map (source slots of incoming experts) is the host
            # mirror: _current_np[target] is only advanced at apply time.
            from .rebalance_execute import plan_pulls
            _old_for_pulls = (
                self._current_np[target_layer] if self._current_np is not None
                else old_np
            )
            pulls = plan_pulls(plan.transfer_metadata, _old_for_pulls, num_local)
            with torch.cuda.stream(self._move_stream), torch.profiler.record_function("moeinf/move_enqueue"):
                for _dst, _src in plan.local_copy_pairs:
                    for _w, _b in zip(expert_weights, buf):
                        _b[_dst].copy_(_w[_src], non_blocking=True)
                self._ce_mover.execute_pulls(target_layer, pulls, buf)
            event.record(self._move_stream)
            self._inflight[target_layer] = {
                "buf": buf,
                "event": event,
                "plan": plan,
                "new_np": new_np,
                "new_phy2log_gpu": new_phy2log_gpu,
            }
            return
        if self._side_apply:
            # HIDDEN weight movement (VLLM_PROACTIVE_SIDE_APPLY=1): staging
            # copies, P2P transfer AND the buffer->weight copies all run on the
            # side stream at issue time. The critical path keeps only the
            # event wait + the (microsecond) MAP update at the target layer's
            # pre-hook -- the map flip must stay on the main stream because the
            # routing path reads the map tensors through its own references and
            # a side-stream fill_(-1)/scatter window is visible to it (learned
            # the hard way: IndexKernel OOB asserts). Weights are safe to write
            # early: layer t's weights have no reader until layer t, which is
            # ordered by the wait_event; within the side stream, FIFO orders
            # the sends (reads of old weights) before the copy-back (writes),
            # and staging-buffer reuse by a later move is same-stream ordered.
            with torch.cuda.stream(self._move_stream), torch.profiler.record_function("moeinf/move_enqueue"):
                _prof_call("moeinf/move_enqueue", execute_move_plan,
                    plan, expert_weights, buf, self._move_comm, target_layer
                )
                _prof_call("moeinf/move_from_buffer", move_from_buffer,
                    expert_weights=expert_weights,
                    expert_weights_buffers=buf,
                    transfer_metadata=plan.transfer_metadata,
                    new_indices=new_np,
                    ep_rank=self._move_group.rank(),
                )
            event.record(self._move_stream)
            self._inflight[target_layer] = {
                "event": event,
                "new_np": new_np,
                "new_phy2log_gpu": new_phy2log_gpu,
                "weights_applied": True,
            }
            return
        # Local weight->buffer copies on the main stream (as measured on
        # Perlmutter); the P2P runs on _move_comm's side stream.
        execute_move_plan(plan, expert_weights, buf, self._move_comm, target_layer)
        event.record(self._move_stream)
        self._inflight[target_layer] = {
            "buf": buf,
            "event": event,
            "plan": plan,
            "new_np": new_np,
            "new_phy2log_gpu": new_phy2log_gpu,
        }

    def _apply_move(self, *args, **kwargs):
        _k = kwargs.get("target_layer", args[0] if args else "?")
        with torch.profiler.record_function(f"moeinf/apply_move L{_k}"):
            return self._apply_move_impl(*args, **kwargs)

    def _apply_move_impl(self, target_layer: int) -> None:
        """Apply the move issued for target_layer: wait the side-stream event, copy
        buffers into the weights and update maps -- before target_layer computes."""
        st = self._inflight.pop(target_layer, None)
        if not st:
            return
        torch.cuda.current_stream().wait_event(st["event"])
        if st.get("weights_applied"):
            # Side-apply path: weights were already copied on the side stream;
            # only the (microsecond) map flip runs here on the main stream,
            # safely ordered before this layer's routing reads it.
            model_state = next(iter(self.model_states.values()))
            self._update_layer_maps_gpu(
                model_state, target_layer, st["new_phy2log_gpu"]
            )
            if self._current_np is not None:
                self._current_np[target_layer] = st["new_np"]
            return
        model_state = next(iter(self.model_states.values()))
        ep_group = get_ep_group().device_group
        plan = st["plan"]
        _prof_call("moeinf/move_from_buffer", move_from_buffer,
            expert_weights=model_state.model.expert_weights[target_layer],
            expert_weights_buffers=st["buf"],
            transfer_metadata=plan.transfer_metadata,
            new_indices=st["new_np"],
            ep_rank=ep_group.rank(),
        )
        self._update_layer_maps_gpu(model_state, target_layer, st["new_phy2log_gpu"])
        if self._current_np is not None:
            self._current_np[target_layer] = st["new_np"]

    def _rearrange_from_logical_load(
        self,
        loads: list[torch.Tensor],
        policy: type[AbstractEplbPolicy] | None = None,
    ) -> None:
        """Rebalance every model from a SUPPLIED per-logical-expert load (one
        [num_moe_layers, num_logical_experts] tensor per model) instead of the
        trailing window, with the synchronous mover, then commit the maps.
        Used by the static-balance baseline and by whole_pass proactive mode.
        Every EP rank must pass identical loads (collective)."""
        ep_group = get_ep_group().device_group
        first = next(iter(self.model_states.values())).model
        num_replicas = first.num_physical_experts
        num_groups = first.num_expert_groups
        num_nodes = get_node_count()
        num_gpus = ep_group.size()
        if num_gpus % num_nodes != 0:
            num_nodes = 1
        policy = policy or self.policy
        for eplb_model_state, load in zip(self.model_states.values(), loads):
            new_physical_to_logical_map = policy.rebalance_experts(
                load.detach().to("cpu"),
                num_replicas,
                num_groups,
                num_nodes,
                num_gpus,
                eplb_model_state.physical_to_logical_map.cpu(),
            )
            rearrange_expert_weights_inplace(
                eplb_model_state.physical_to_logical_map,
                new_physical_to_logical_map,
                eplb_model_state.model.expert_weights,
                eplb_model_state.expert_buffer,
                ep_group,
                eplb_model_state.communicator,
                False,
                None,
            )
            _commit_eplb_maps(
                eplb_model_state,
                new_physical_to_logical_map=new_physical_to_logical_map,
            )

    def _apply_static_balance_map(self, model_state: EplbModelState) -> None:
        """MoEInf static-balance baseline (measurement): install a FIXED balanced
        placement at startup from a precomputed run-average per-expert load
        (VLLM_STATIC_BALANCE_MAP=<npz with key 'load'>, recorded with
        VLLM_DUMP_FULL_LOAD), with no subsequent movement (run with a huge
        --eplb-config step_interval). balanced_packing places the per-expert
        loads onto ranks so per-rank sums are even; the router's
        logical->physical gather then delivers balanced load every forward."""
        path = os.environ.get("VLLM_STATIC_BALANCE_MAP")
        if not path:
            return
        if self.proactive_enabled:
            # Stacked arm (eplb_pipe): the static EPLB map is the STARTING placement and the
            # proactive controller moves experts from there (MinMove plans from the current
            # physical map, so nothing else needs to know).
            logger.info("Static balance map applied as the proactive controller's start placement")
        arr = np.asarray(np.load(path)["load"])
        model = model_state.model
        assert arr.shape == (model.num_moe_layers, model.num_logical_experts), (
            f"static map {arr.shape} vs model "
            f"({model.num_moe_layers}, {model.num_logical_experts})"
        )
        logger.info(
            "Static balance: avg load %s from %s -> one-time balanced packing "
            "(no movement after)",
            tuple(arr.shape),
            path,
        )
        load = torch.from_numpy(arr).to(torch.int64)
        self._rearrange_from_logical_load([load], policy=DefaultEplbPolicy)

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
    ) -> torch.Tensor | None:
        """
        Rearrange the experts according to the current load.

        Args:
            is_profile (bool): If `True`, perform a dummy rearrangement.
                This is used in `profile_run` to reserve enough memory,
                no memory movement will be performed. Default is False.
            rank_mapping (dict[int, int] | None): The rank mapping
                when scaling is done in EEP.
        """

        ep_group = get_ep_group().device_group
        ep_rank = ep_group.rank()

        start_event = None
        end_event = None
        is_main_rank = ep_rank == 0
        if is_main_rank:
            if not self.is_async or is_profile:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            logger.info(
                "Rearranging experts %s %s...",
                "(async mode)" if self.is_async else "sync mode",
                "(profile)" if is_profile else "",
            )

        # Map the physical expert load to global logical experts
        global_expert_load_windows = []
        for eplb_model_state in self.model_states.values():
            expert_load_window = eplb_model_state.expert_load_window[
                :, :, : self.num_valid_physical_experts
            ]
            logical_expert_load_window = torch.zeros(
                self.expert_load_window_size,
                eplb_model_state.model.num_moe_layers,
                eplb_model_state.model.num_logical_experts,
                dtype=eplb_model_state.expert_load_window.dtype,
                device=eplb_model_state.expert_load_window.device,
            )
            logical_expert_load_window.scatter_add_(
                dim=-1,
                index=eplb_model_state.physical_to_logical_map[
                    :, : self.num_valid_physical_experts
                ]
                .unsqueeze(0)
                .expand_as(expert_load_window)
                .long(),
                src=expert_load_window,
            )

            global_expert_load_window = logical_expert_load_window.sum(dim=0)
            global_expert_load_windows.append(global_expert_load_window)
        # Perform all-reduce to get the expert load across all ranks for each model
        global_expert_load_windows = self._allreduce_list(global_expert_load_windows)

        # TODO(bowen): Treat differently for prefill and decode nodes
        eplb_model_state = next(iter(self.model_states.values()))
        model = eplb_model_state.model
        num_replicas = model.num_physical_experts
        num_groups = model.num_expert_groups

        if rank_mapping is not None and len(rank_mapping) == ep_group.size():
            # NOTE(yongji): scale down, we need to rebalance the experts on
            # remaining GPUs, transfer the experts while we haven't shutdown
            # the GPUs to be released.
            coordinator = get_ep_group()
            assert isinstance(coordinator, StatelessGroupCoordinator)
            tcp_store_group = coordinator.tcp_store_group
            num_nodes = _node_count_with_rank_mapping(tcp_store_group, rank_mapping)
            num_gpus = sum(new_rank != -1 for new_rank in rank_mapping.values())
            num_replicas = (
                num_replicas // ep_group.size() * num_gpus
            )  # handle num replicas change
        else:
            num_nodes = get_node_count()
            num_gpus = ep_group.size()

        if num_gpus % num_nodes != 0:
            num_nodes = 1
            logger.warning_once(
                f"num_gpus % num_nodes != 0, "
                "not using hierarchical rearrangement algorithm.\n"
                f"{num_gpus=}, {num_nodes=}"
            )

        # Get new expert mappings
        for eplb_model_state, global_expert_load_window in zip(
            self.model_states.values(), global_expert_load_windows
        ):
            if not self.is_async or is_profile:
                # Get new expert mappings for the model
                new_physical_to_logical_map = self.policy.rebalance_experts(
                    global_expert_load_window.cpu(),
                    num_replicas,
                    num_groups,
                    num_nodes,
                    num_gpus,
                    eplb_model_state.physical_to_logical_map.cpu(),
                )

                skip_rearrange = False
                if (
                    current_platform.is_rocm()
                    and not is_profile
                    and rank_mapping is None
                    and bool((eplb_model_state.physical_to_logical_map >= 0).all())
                ):
                    logical_loads = global_expert_load_window.float()
                    ep_size = ep_group.size()

                    def rank_load_imbalance(
                        mapping: torch.Tensor,
                        logical_loads: torch.Tensor = logical_loads,
                        ep_size: int = ep_size,
                    ) -> float:
                        mapping = mapping.to(
                            device=logical_loads.device,
                            dtype=torch.long,
                        )
                        replica_counts = torch.zeros_like(logical_loads)
                        replica_counts.scatter_add_(
                            dim=1,
                            index=mapping,
                            src=torch.ones_like(mapping, dtype=logical_loads.dtype),
                        )
                        loads_per_replica = torch.gather(
                            logical_loads / replica_counts.clamp_min(1),
                            dim=1,
                            index=mapping,
                        )
                        loads_per_rank = loads_per_replica.reshape(
                            logical_loads.shape[0], ep_size, -1
                        ).sum(dim=(0, 2))
                        mean_load = loads_per_rank.mean()
                        if mean_load == 0:
                            return 1.0
                        return (loads_per_rank.max() / mean_load).item()

                    current_imbalance = rank_load_imbalance(
                        eplb_model_state.physical_to_logical_map
                    )
                    proposed_imbalance = rank_load_imbalance(
                        new_physical_to_logical_map
                    )
                    relative_improvement = (
                        current_imbalance - proposed_imbalance
                    ) / current_imbalance
                    skip_rearrange = relative_improvement < 0.05
                    if skip_rearrange and is_main_rank:
                        logger.info(
                            "[EPLB] Skip rearrange: imbalance %.4f -> "
                            "%.4f (no material gain)",
                            current_imbalance,
                            proposed_imbalance,
                        )

                if not skip_rearrange:
                    # Update expert weights
                    rearrange_expert_weights_inplace(
                        eplb_model_state.physical_to_logical_map,
                        new_physical_to_logical_map,
                        eplb_model_state.model.expert_weights,
                        eplb_model_state.expert_buffer,
                        ep_group,
                        eplb_model_state.communicator,
                        is_profile,
                        rank_mapping,
                    )

                    if not is_profile:
                        _commit_eplb_maps(
                            eplb_model_state,
                            new_physical_to_logical_map=new_physical_to_logical_map,
                        )

                if is_main_rank:
                    assert start_event is not None
                    assert end_event is not None
                    end_event.record()
                    end_event.synchronize()
                    gpu_elapsed = start_event.elapsed_time(end_event) / 1000.0
                    logger.info(
                        "Rearranged experts %s in %.2f s.",
                        " (profile) " if is_profile else " ",
                        gpu_elapsed,
                    )
            else:
                eplb_model_state.eplb_stats = EplbStats(
                    # We copy the tensor to snapshot the global_expert_load_window
                    # on the main thread so that async worker can access it safely
                    # while the main thread is running.
                    global_expert_load_window=global_expert_load_window.clone(),
                    num_replicas=num_replicas,
                    num_groups=num_groups,
                    num_nodes=num_nodes,
                    num_gpus=num_gpus,
                )
                eplb_model_state.rebalanced = True
        # Signal async thread to start transferring layers
        if self.is_async and (not is_profile):
            self.rearrange_event.record()
        return None

    def start_async_loop(
        self,
        rank_mapping: dict[int, int] | None = None,
        is_profile: bool = False,
    ):
        if not self.is_async:
            return
        if self.async_worker is None:
            self.async_worker = start_async_worker(
                self,
                is_profile=is_profile,
            )

    def drain_async(self) -> None:
        """Drain in-flight async EPLB by consuming all remaining layer results.

        Each pending result is acknowledged (consumed_event recorded) so the
        async worker can proceed, but the transferred weights are intentionally
        NOT applied — a full synchronous rearrange is expected to follow.

        Ranks are kept in lockstep via _all_ranks_result_ready (all_reduce
        on the EP CPU group).  The async worker's coordinated-stop collectives
        use the separate EPLB group, so the two sets of collectives do not
        interfere.

        No-op when no async cycle is in progress (rebalanced=False).
        """
        if not self.is_async:
            return
        for model_key, ms in self.model_states.items():
            needs_drain = ms.rebalanced
            if needs_drain:
                logger.info(
                    "Draining async EPLB worker for model %s",
                    model_key,
                )
            while ms.rebalanced:
                if self._all_ranks_result_ready(ms):
                    result = ms.pending_result
                    assert result is not None
                    if result.layer_idx == ms.model.num_moe_layers - 1:
                        ms.rebalanced = False
                    ms.pending_result = None
                    result.consumed_event.record()
                else:
                    time.sleep(0.001)
            if needs_drain:
                logger.info(
                    "Async EPLB worker drained for model %s",
                    model_key,
                )

    def _all_ranks_result_ready(self, model_state: EplbModelState) -> bool:
        parallel_state = get_ep_group()
        has_result = int(model_state.pending_result is not None)

        cpu_group = getattr(parallel_state, "cpu_group", None)
        if cpu_group is not None and cpu_group.size() > 1:
            flag = torch.tensor((has_result,), dtype=torch.int32, device="cpu")
            all_reduce(flag, group=cpu_group)
            return int(flag.item()) == cpu_group.size()

        device_group = parallel_state.device_group
        if device_group.size() <= 1:
            return bool(has_result)

        device = getattr(
            parallel_state, "device", model_state.physical_to_logical_map.device
        )
        flag = torch.tensor((has_result,), dtype=torch.int32, device=device)
        all_reduce(flag, group=device_group)
        return int(flag.item()) == device_group.size()

    def _allreduce_list(self, tensor_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        All-reduce a list of tensors.
        """
        ep_group = get_ep_group().device_group
        if len(tensor_list) == 1:
            all_reduce(tensor_list[0], group=ep_group)
            return tensor_list
        assert all(t.dim() == 2 for t in tensor_list), "All tensors must be 2D."
        assert all(t.shape[1] == tensor_list[0].shape[1] for t in tensor_list), (
            "All tensors must have the same shape[1]."
        )
        # Concatenate, all_reduce, then unpack to original shapes.
        # We assume all tensors are 2D and shape[1] (num_physical_experts)
        # is the same across all models.
        shapes = [t.shape for t in tensor_list]
        concat_tensor = torch.cat(tensor_list, dim=0)

        all_reduce(concat_tensor, group=ep_group)

        all_reduce_list = []
        offset = 0
        for shape in shapes:
            all_reduce_list.append(concat_tensor[offset : offset + shape[0], :])
            offset += shape[0]
        return all_reduce_list

    def _sync_load_pass(self) -> list[torch.Tensor]:
        """
        Sync the expert load pass across all ranks for log stats.
        Doesn't update the expert load pass in eplb_model_state.
        """
        load_pass_list = []
        for eplb_model_state in self.model_states.values():
            load_pass_list.append(eplb_model_state.expert_load_pass.clone())
        return self._allreduce_list(load_pass_list)

    @classmethod
    def from_mapping(
        cls,
        model: MixtureOfExperts,
        model_config: ModelConfig,
        device: torch.device,
        parallel_config: ParallelConfig,
        expanded_physical_to_logical: torch.Tensor,
        num_valid_physical_experts: int,
    ) -> "EplbState":
        eplb_state = cls(
            parallel_config=parallel_config,
            device=device,
        )
        eplb_state.add_model(
            model=model,
            model_config=model_config,
        )
        eplb_state.num_valid_physical_experts = num_valid_physical_experts
        eplb_model_state = eplb_state.model_states[model_config.compute_hash()]
        eplb_model_state.physical_to_logical_map.copy_(expanded_physical_to_logical)

        (logical_to_physical_map_cpu, logical_replica_count_cpu) = compute_logical_maps(
            expanded_physical_to_logical.cpu(), model.num_logical_experts
        )

        max_num_replicas = eplb_model_state.logical_to_physical_map.shape[-1]
        num_replicas = logical_to_physical_map_cpu.shape[-1]
        logical_to_physical_map = torch.nn.functional.pad(
            logical_to_physical_map_cpu,
            (
                0,
                max_num_replicas - num_replicas,
            ),
            value=-1,
        ).to(device)
        logical_replica_count = logical_replica_count_cpu.to(device)

        eplb_model_state.logical_to_physical_map.copy_(logical_to_physical_map)
        eplb_model_state.logical_replica_count.copy_(logical_replica_count)

        return eplb_state


@dataclass
class EplbLayerState:
    """Runtime EPLB data stored in the MoE layer."""

    expert_load_view: torch.Tensor | None = None
    logical_to_physical_map: torch.Tensor | None = None
    logical_replica_count: torch.Tensor | None = None
    should_record_tensor: torch.Tensor | None = None
    """
    Shared scalar bool tensor controlling whether to accumulate expert load
    metrics during this forward pass.  All layers reference the **same**
    tensor object, which is owned and updated by :class:`EplbState`.

    Set to ``False`` for the first ``step_interval - window_size`` steps of
    each rearrangement period: those steps would be overwritten in the
    sliding window before the next rearrangement, so recording them wastes
    GPU work.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Reference to the parent :class:`EplbModelState`'s tensor list so the
    router can read the correct per-[u]batch unpadded token count.
    """

    def set_layer_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_load_view = expert_load_view[moe_layer_idx]
        self.logical_to_physical_map = logical_to_physical_map[moe_layer_idx]
        self.logical_replica_count = logical_replica_count[moe_layer_idx]


def _node_count_with_rank_mapping(
    pg: ProcessGroup | StatelessProcessGroup,
    rank_mapping: dict[int, int],
) -> int:
    if isinstance(pg, ProcessGroup):
        world_size = torch.distributed.get_world_size(group=pg)
    else:
        world_size = pg.world_size

    if world_size == 1:
        return 1

    # Build node assignment map
    node_assignment = [0] * world_size  # rank -> node_id
    next_node_id = 0

    for current_rank in range(world_size):
        if node_assignment[current_rank] != 0:
            continue  # Already assigned to a node

        assert current_rank in rank_mapping
        if rank_mapping[current_rank] == -1:
            continue  # Pending shutdown

        # Assign current rank to a new node
        next_node_id += 1
        node_assignment[current_rank] = next_node_id

        # Find all ranks on the same node as current_rank
        same_node_flags = in_the_same_node_as(pg, current_rank)
        for other_rank, is_same_node in enumerate(same_node_flags):
            if is_same_node and node_assignment[other_rank] == 0:
                node_assignment[other_rank] = next_node_id

    return next_node_id


def compute_logical_maps(
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Derive logical_to_physical_map and logical_replica_count from
    physical_to_logical_map.

    Args:
        physical_to_logical_map: [num_layers, num_physical_experts], logical
            expert index for each physical expert slot
        num_logical_experts: total number of logical experts

    Returns:
        logical_to_physical_map: [num_layers, num_logical_experts, max_replicas],
            physical slots per logical expert; -1 where unused
        logical_replica_count: [num_layers, num_logical_experts], number of
            physical replicas per logical expert
    """
    device = physical_to_logical_map.device
    assert physical_to_logical_map.device.type == "cpu"

    dtype = physical_to_logical_map.dtype

    # If computing maps for a single layer, unsqueeze a single element layer dimension
    per_layer = physical_to_logical_map.dim() == 1
    physical_to_logical_map_view = physical_to_logical_map
    if per_layer:
        physical_to_logical_map_view = physical_to_logical_map.unsqueeze(0)
    assert len(physical_to_logical_map_view.shape) == 2
    num_layers, num_physical = physical_to_logical_map_view.shape

    valid_mask = physical_to_logical_map_view >= 0
    logical_replica_count = torch.zeros(
        num_layers,
        num_logical_experts,
        dtype=dtype,
        device=device,
    )
    logical_replica_count.scatter_add_(
        1,
        physical_to_logical_map_view.clamp(min=0),
        valid_mask.to(dtype),
    )

    max_replicas = int(logical_replica_count.max().item())
    logical_to_physical_map_out = torch.full(
        (num_layers, num_logical_experts, max_replicas),
        -1,
        dtype=dtype,
        device=device,
    )

    running_count = torch.zeros_like(logical_replica_count)
    layer_indices = torch.arange(num_layers, device=device)
    for phys_idx in range(num_physical):
        # Logical expert at physical slot phys_idx for each layer
        logical_expert_ids = physical_to_logical_map_view[:, phys_idx]  # [num_layers]

        # Scale up will set the logical expert ids to -1 for all new physical experts.
        # Only consider "valid" experts when setting up the logical_to_physical map.
        valid_expert_mask = logical_expert_ids >= 0
        if not valid_expert_mask.any():
            continue
        valid_layers = layer_indices[valid_expert_mask]
        valid_experts = logical_expert_ids[valid_expert_mask]

        # Use the current running count as the replica index, then increment it.
        replica_idx = running_count[valid_layers, valid_experts]
        logical_to_physical_map_out[valid_layers, valid_experts, replica_idx] = phys_idx
        running_count[valid_layers, valid_experts] += 1

    # If computing maps for a single layer, squeeze out the extra layer dimension
    # before returning
    if per_layer:
        return logical_to_physical_map_out.squeeze(0), logical_replica_count.squeeze(0)
    return logical_to_physical_map_out, logical_replica_count


def _pad_out_tensor(src: torch.Tensor, dst: torch.Tensor) -> None:
    src_padding = dst.shape[-1] - src.shape[-1]
    assert src_padding >= 0
    new_src = torch.nn.functional.pad(src, (0, src_padding), value=-1)
    dst.copy_(new_src)


def _commit_eplb_maps_for_layer(
    model_state: EplbModelState,
    new_physical_to_logical_map: torch.Tensor,
    layer: int,
) -> None:
    """
    Per-layer version of _commit_eplb_maps that's used by the sync portion of EPLB
    when running async EPLB. Copies all of the new_* maps into model_state. After this
    function completes, the new mappings will become the current mappings and will be
    visible to the model.
    """

    # Commit physical_to_logical_map
    src = new_physical_to_logical_map
    dst = model_state.physical_to_logical_map[layer]
    assert src.shape == dst.shape, (
        "The number of physical experts must stay the same while running Async EPLB. "
        f"Current number of physical experts: {dst.shape[0]}. New number of physical "
        f"experts {src.shape[0]}."
    )
    dst.copy_(src, non_blocking=True)

    num_logical_experts = model_state.logical_to_physical_map.shape[1]
    new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
    # Commit logical_to_physical_map
    _pad_out_tensor(
        src=new_logical,
        dst=model_state.logical_to_physical_map[layer],
    )

    # Commit logical_replica_count
    src = new_replica_count
    dst = model_state.logical_replica_count[layer]
    assert src.shape == dst.shape
    dst.copy_(src, non_blocking=True)


def _commit_eplb_maps(
    model_state: EplbModelState,
    new_physical_to_logical_map: torch.Tensor,
) -> None:
    """
    Copies all of the new_* maps into model_state. After this function completes,
    the new mappings will become the current mappings and will be visible to the
    model.
    """

    # Commit physical_to_logical_map
    src = new_physical_to_logical_map
    dst = model_state.physical_to_logical_map

    # Rare Case: When the number of physical experts has changed, discard the old
    # physical to logical expert map and use the new one. This only happens when the
    # number of GPUs available to vLLM changes while vLLM is running. Otherwise copy the
    # new map into the old one.
    if src.shape[1] != dst.shape[1]:
        model_state.physical_to_logical_map = src.to(dst.device)
    else:
        dst.copy_(src, non_blocking=True)

    num_logical_experts = model_state.logical_to_physical_map.shape[1]
    new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
    # Commit logical_to_physical_map
    _pad_out_tensor(
        src=new_logical,
        dst=model_state.logical_to_physical_map,
    )

    # Commit logical_replica_count
    src = new_replica_count
    dst = model_state.logical_replica_count
    dst.copy_(src, non_blocking=True)


def _move_to_workspace(
    model_state: EplbModelState,
    ep_rank: int,
) -> None:
    result = model_state.pending_result
    assert result is not None
    _prof_call("moeinf/move_from_buffer", move_from_buffer,
        expert_weights=model_state.model.expert_weights[result.layer_idx],
        expert_weights_buffers=model_state.expert_buffer,
        transfer_metadata=result.transfer_metadata,
        new_indices=result.new_physical_to_logical_map.numpy(),
        ep_rank=ep_rank,
    )

    _commit_eplb_maps_for_layer(
        model_state,
        new_physical_to_logical_map=result.new_physical_to_logical_map,
        layer=result.layer_idx,
    )

    if result.layer_idx == model_state.model.num_moe_layers - 1:
        model_state.rebalanced = False

    # Reset pending_result before unblocking the async worker
    model_state.pending_result = None
    result.consumed_event.record()
