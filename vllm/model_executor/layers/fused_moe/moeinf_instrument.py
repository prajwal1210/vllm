# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoEInf measurement hooks for the MoE layer (all env-gated, no-ops otherwise).

VLLM_RECORD_ROUTES=<npz>   per-(pass, layer) GLOBAL logical-expert histogram on EP
                           rank 0 -> the proactive oracle trace
                           (OracleLoadPredictor.from_dump format).
VLLM_DUMP_FULL_LOAD=<npz>  run-summed per-(layer, expert) logical load on EP rank 0
                           -> the static balanced placement (VLLM_STATIC_BALANCE_MAP).
VLLM_LOG_EXPERT_LOAD=<npz> per-rank rows (pass, layer, tokens, active, max/min load,
                           load_sum, kernel_ms, apply_ms) of THIS rank's local
                           physical experts + CUDA-event time of the fused MoE.

The first two see LOGICAL ids (the router calls ``record_routes`` before the EPLB
map); the third sees PHYSICAL ids (the runner calls ``expert_log_begin/end`` around
the modular kernel). Under contiguous placement the two coincide. Everything is
skipped during CUDA-graph capture; the instrumented runs use enforce-eager.
"""

import atexit
import os

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import modular_kernel as _mk_ctx

logger = init_logger(__name__)

_ep_rw_cache: tuple[int, int] | None = None
_layer_ordinal: dict[int, int] = {}


def _ep_rw() -> tuple[int, int]:
    """(ep_rank, ep_world_size): slice this rank's LOCAL experts, per-rank files."""
    global _ep_rw_cache
    if _ep_rw_cache is None:
        try:
            from vllm.distributed.parallel_state import get_ep_group

            g = get_ep_group().device_group
            _ep_rw_cache = (g.rank(), g.size())
        except Exception:
            _ep_rw_cache = (0, 1)
    return _ep_rw_cache


def layer_index_for(router) -> int:
    """MoE ordinal of a router: set by MoERunner.set_eplb_state (EPLB on), else
    first-seen construction order (identical on every rank)."""
    idx = getattr(router, "moeinf_layer_idx", None)
    if idx is not None:
        return int(idx)
    key = id(router)
    if key not in _layer_ordinal:
        _layer_ordinal[key] = len(_layer_ordinal)
    return _layer_ordinal[key]


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _rank_path(path: str, rank: int) -> str:
    return (path[:-4] if path.endswith(".npz") else path) + f"_r{rank}.npz"


def _savez_atomic(path: str, **arrays) -> None:
    """Write <path>.tmp then rename: a worker killed mid-write never leaves a corrupt npz."""
    tmp = f"{path}.tmp{os.getpid()}.npz"   # per-process temp name
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---- route trace + full load (logical ids, GLOBAL over the EP group, written by rank 0) --
_ROUTE_PATH = os.environ.get("VLLM_RECORD_ROUTES", "")
_FULL_LOAD_PATH = os.environ.get("VLLM_DUMP_FULL_LOAD", "")
_route_rows: dict = {"counts": [], "pass_id": [], "layer_idx": [], "num_tokens": []}
_route_last = [-1]
_route_pass: dict[int, int] = {}
_full_load_acc: dict[int, np.ndarray] = {}
_route_registered = False


def _dump_routes() -> None:
    if _ROUTE_PATH and _route_rows["counts"]:
        d = os.path.dirname(_ROUTE_PATH)
        if d:
            os.makedirs(d, exist_ok=True)
        _savez_atomic(
            _ROUTE_PATH,
            counts=np.stack(_route_rows["counts"]).astype(np.int64),
            pass_id=np.array(_route_rows["pass_id"], dtype=np.int64),
            layer_idx=np.array(_route_rows["layer_idx"], dtype=np.int64),
            num_tokens=np.array(_route_rows["num_tokens"], dtype=np.int64),
            meta=np.array(
                {"num_layers": int(max(_route_rows["layer_idx"])) + 1}, dtype=object
            ),
        )
    if _FULL_LOAD_PATH and _full_load_acc:
        d = os.path.dirname(_FULL_LOAD_PATH)
        if d:
            os.makedirs(d, exist_ok=True)
        layers = sorted(_full_load_acc)
        _savez_atomic(
            _FULL_LOAD_PATH,
            load=np.stack([_full_load_acc[L] for L in layers]).astype(np.int64),
            layers=np.array(layers),
        )


def record_routes(router, topk_ids: torch.Tensor) -> None:
    """Router hook (pre-EPLB map): global logical histogram of this layer's routing."""
    if not (_ROUTE_PATH or _FULL_LOAD_PATH) or _capturing():
        return
    global _route_registered
    rank, world = _ep_rw()
    # GLOBAL histogram: under TP1 x DP every EP rank routes its own tokens, so the count
    # is all-reduced over the EP group (sum, plus the token count) before rank 0 records
    # it. Every rank must reach this point for every MoE layer (they do: same model, same
    # layer order, eager). Recording arms are never timing arms, so the collective is fine.
    n_tok = int(topk_ids.shape[0])
    vec = torch.bincount(
        topk_ids.reshape(-1).long(), minlength=router.global_num_experts
    ).to(torch.int64)
    # vLLM's profile / dummy runs (random tokens, no attention metadata) must not enter the
    # map: they were ~1/3 of its activations. Contribute zeros but stay in the collective
    # (ranks may disagree on dummy-vs-real under DP lockstep, so no early return).
    try:
        from vllm.forward_context import get_forward_context

        if get_forward_context().attn_metadata is None:
            vec = torch.zeros_like(vec)
            n_tok = 0
    except Exception:
        pass
    if world > 1:
        from vllm.distributed.parallel_state import get_ep_group

        vec = torch.cat([vec, torch.tensor([n_tok], device=vec.device, dtype=torch.int64)])
        torch.distributed.all_reduce(vec, group=get_ep_group().device_group)
        n_tok = int(vec[-1].item())
        vec = vec[:-1]
    if rank != 0 or n_tok == 0:
        return
    if not _route_registered:
        atexit.register(_dump_routes)
        _route_registered = True
        logger.info(
            "MoEInf route recording ENABLED routes=%s full_load=%s",
            _ROUTE_PATH or "-",
            _FULL_LOAD_PATH or "-",
        )
    layer = layer_index_for(router)
    cnt = vec.to("cpu").numpy()
    if _FULL_LOAD_PATH:
        prev = _full_load_acc.get(layer)
        _full_load_acc[layer] = cnt.astype(np.int64) if prev is None else prev + cnt
    if _ROUTE_PATH:
        pid = _route_pass.get(layer, 0)
        _route_pass[layer] = pid + 1
        _route_rows["counts"].append(cnt)
        _route_rows["pass_id"].append(pid)
        _route_rows["layer_idx"].append(layer)
        _route_rows["num_tokens"].append(n_tok)
    # flush at every pass boundary (layer index wraps) and every 64 rows: atexit is unreliable
    # (workers get hard-killed), and a whole pass must never be lost
    n = len(_route_rows["counts"]) if _ROUTE_PATH else sum(_route_pass.values())
    if (n and n % 64 == 0) or layer < _route_last[0]:
        _dump_routes()
    _route_last[0] = layer


# ---- per-rank expert-load + kernel-time rows (physical ids) ------------------
_EXPERT_LOG_PATH = os.environ.get("VLLM_LOG_EXPERT_LOAD", "")
_expert_log_rows: dict = {
    "pass": [], "layer": [], "tokens": [], "active": [], "maxload": [],
    "minload": [], "load_sum": [], "kernel_ms": [], "apply_ms": [],
}
_pass_counter: dict[int, int] = {}
_log_ev0 = None
_log_ev1 = None
_log_count = 0
_log_registered = False
_log_last = [-1]


def _dump_expert_log() -> None:
    if not _expert_log_rows["pass"]:
        return
    d = os.path.dirname(_EXPERT_LOG_PATH)
    if d:
        os.makedirs(d, exist_ok=True)
    rank, _ = _ep_rw()
    _savez_atomic(_rank_path(_EXPERT_LOG_PATH, rank), **{k: np.array(v) for k, v in _expert_log_rows.items()})


def expert_log_begin(router, topk_ids: torch.Tensor):
    """Runner hook, right after select_experts (physical ids). Returns a context
    for expert_log_end, or None when VLLM_LOG_EXPERT_LOAD is off."""
    if not _EXPERT_LOG_PATH or _capturing():
        return None
    global _log_ev0, _log_ev1, _log_registered
    if not _log_registered:
        atexit.register(_dump_expert_log)
        _log_registered = True
        logger.info("MoEInf expert-load logging ENABLED -> %s", _EXPERT_LOG_PATH)
    if _log_ev0 is None:
        _log_ev0 = torch.cuda.Event(enable_timing=True)
        _log_ev1 = torch.cuda.Event(enable_timing=True)
    # LOCAL experts only: under EP each rank owns the contiguous physical slice
    # [rank*epr, (rank+1)*epr), which is exactly what the kernel computes here.
    rank, world = _ep_rw()
    E = router.global_num_experts
    P = E + int(os.environ.get("VLLM_MOEINF_REDUNDANT_TOTAL", "0"))   # physical slots (replicas included)
    epr = max(1, P // world)
    lo = rank * epr
    ld = torch.bincount(topk_ids.reshape(-1).long(), minlength=P).float()[lo : lo + epr]
    nz = ld[ld > 0]
    ctx = {
        "layer": layer_index_for(router),
        "tokens": int(topk_ids.shape[0]),
        "active": int((ld > 0).sum().item()),
        "maxload": float(ld.max().item()),
        "minload": float(nz.min().item()) if nz.numel() else 0.0,
        "load_sum": float(ld.sum().item()),
    }
    _mk_ctx.moeinf_arm()  # kernel-only timer inside the modular kernel
    _log_ev0.record()
    return ctx


def expert_log_end(ctx) -> None:
    global _log_count
    _log_ev1.record()
    _log_ev1.synchronize()
    apply_ms = _log_ev0.elapsed_time(_log_ev1)
    kern_ms = _mk_ctx.moeinf_read()
    layer = ctx["layer"]
    pid = _pass_counter.get(layer, 0)
    _pass_counter[layer] = pid + 1
    R = _expert_log_rows
    R["pass"].append(pid)
    R["layer"].append(layer)
    for k in ("tokens", "active", "maxload", "minload", "load_sum"):
        R[k].append(ctx[k])
    R["kernel_ms"].append(float(kern_ms) if kern_ms is not None else float("nan"))
    R["apply_ms"].append(apply_ms)
    # flush at pass boundaries (layer index wraps) and every 256 rows: workers are torn down by
    # signal at shutdown, atexit may never run, and a whole pass must never be lost
    if len(R["pass"]) % 256 == 0 or layer < _log_last[0]:
        _dump_expert_log()
    _log_last[0] = layer
    _log_count += 1
    if _log_count % 500 == 0:
        _dump_expert_log()


_RECORDING_ENVS = (
    "VLLM_RECORD_ROUTES", "VLLM_DUMP_FULL_LOAD", "VLLM_LOG_EXPERT_LOAD",
    "VLLM_TOKEN_RECORD", "VLLM_FORCE_BALANCE", "VLLM_DV_PREDICT",
)


def warn_monolithic_once() -> None:
    """Monolithic MoE kernels route inside the kernel: the router is never called,
    so none of the hooks above fire. Enabling EPLB forces the modular kernel."""
    if any(os.environ.get(v) for v in _RECORDING_ENVS):
        logger.warning_once(
            "MoEInf: this MoE layer uses a MONOLITHIC kernel; routing hooks "
            "(%s) will not record. Enable EPLB (or a modular --moe-backend) so the "
            "router runs.",
            ", ".join(v for v in _RECORDING_ENVS if os.environ.get(v)),
        )
