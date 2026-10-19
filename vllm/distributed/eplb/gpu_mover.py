# SPDX-License-Identifier: Apache-2.0
"""MoEInf GPU-side planner + peer-pull mover (VLLM_PROACTIVE_MODE=gpu).

No CPU in the loop: per layer the launch thread enqueues the same fixed kernels.
  predictor (GPU, existing)  -> global predicted load (all-reduce, existing)
  planner kernel (Triton)     -> new placement + per-slot source table, on GPU
  pull kernels (side stream)  -> read incoming experts straight out of the owning peer's
                                 weights (fabric-mapped memory, NVLink) into staging
  barrier (fabric-memory flags, default; or an NCCL all-reduce on the side stream with
  VLLM_PROACTIVE_GPU_SYNC=nccl) -> every rank's pulls are done before anyone
                                 overwrites a source slot
  apply kernels + map flip (compute stream, next layer's hook) -> staging -> weights
Every rank's expert parameters are re-homed at setup into ONE symmetric fabric allocation
(FlashInfer MnnvlMemory, the same path vLLM's all-to-all uses), so a peer's expert address is
base + rank * rank_stride + tensor offset + slot * row_bytes: one pointer, integer offsets.
"""
from __future__ import annotations

import collections
import os
import time
import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# ------------------------------------------------------------------ planner kernels ------
@triton.jit
def _src_table(orig, cur, slots, valid, pos_ptr, sentinel, srcok, E: tl.constexpr):
    """src[s] = the smallest OLD slot holding the expert now at slot s, or -1 where the slot is unchanged.
    O(P + E) in one CTA: scatter pos[e] = min old slot with orig == e into an [E] scratch (atomic_min), then
    gather pos[cur]. The former [P, P] comparison matrix was 262k elements at E=512 (register spills, minutes
    of compile). Loads after the barriers are volatile: the atomics bypass L1, a cached line would be stale."""
    ex = tl.arange(0, E)
    tl.store(pos_ptr + ex, tl.zeros([E], tl.int32) + sentinel)
    tl.debug_barrier()
    # srcok: the old slots allowed to serve as sources (replication: HOME slots only, see replicate_plan_kernel)
    tl.atomic_min(pos_ptr + orig, slots, mask=valid & (orig >= 0) & srcok)
    tl.debug_barrier()
    so = tl.load(pos_ptr + cur, mask=valid & (cur >= 0), other=sentinel, volatile=True)
    return tl.where(cur == orig, -1, so)


@triton.jit
def swap_plan_kernel(load_ptr, cur_ptr, out_ptr, src_ptr, pos_ptr, thr, eps, K: tl.constexpr,
                     R: tl.constexpr, P: tl.constexpr, SPR: tl.constexpr):
    """MinMove rule on GPU: up to K hottest-slot-on-busiest-rank <-> coldest-slot-on-emptiest-
    rank swaps on the predicted load; no-op when the predicted total is below thr (dummy pass)."""
    slots = tl.arange(0, P)
    ranks = tl.arange(0, R)
    orig = tl.load(cur_ptr + slots)
    cur = orig
    total = tl.sum(tl.load(load_ptr + slots), axis=0)
    active = total >= thr
    for it in range(K):
        per = tl.load(load_ptr + cur)
        rl = tl.sum(tl.reshape(per, [R, SPR]), axis=1)
        mx = tl.max(rl, axis=0); mn = tl.min(rl, axis=0)
        hi = tl.min(tl.where(rl == mx, ranks, R), axis=0)
        lo = tl.min(tl.where(rl == mn, ranks, R), axis=0)
        srank = slots // SPR
        ph = tl.where(srank == hi, per, -1.0); pl = tl.where(srank == lo, per, float("inf"))
        vh = tl.max(ph, axis=0); vl = tl.min(pl, axis=0)
        sh = tl.min(tl.where(ph == vh, slots, P), axis=0)
        sl = tl.min(tl.where(pl == vl, slots, P), axis=0)
        ok = active & (hi != lo) & (vh > vl) & (mn + vh - vl < mx) & (mx > (1.0 + eps) * (total / R))   # gain threshold: flat layers stay put
        eh = tl.sum(tl.where(slots == sh, cur, 0), axis=0)
        el = tl.sum(tl.where(slots == sl, cur, 0), axis=0)
        cur = tl.where(ok & (slots == sh), el, tl.where(ok & (slots == sl), eh, cur))
    tl.store(out_ptr + slots, cur)
    tl.store(src_ptr + slots, _src_table(orig, cur, slots, slots >= 0, pos_ptr, P, slots >= 0, E=P))
    if ZERO:    # one-shot load all-reduce: the predictor's local histogram was consumed -> reset it for the next forward
        tl.store(zero_ptr + slots, tl.zeros([P], tl.float32))


@triton.jit
def bestpair_plan_kernel(load_ptr, cur_ptr, out_ptr, src_ptr, pos_ptr, thr, eps, K: tl.constexpr,
                         R: tl.constexpr, P: tl.constexpr, SPR: tl.constexpr, zero_ptr=None, ZERO: tl.constexpr = False):
    """Bounded best-pair swaps on the predicted load: up to K times take the busiest rank hi and the
    emptiest rank lo and swap the (slot on hi, slot on lo) pair that minimizes max(new hi load,
    new lo load); stop when no pair lowers the current max. Fixes MinMove's hottest<->coldest miss
    (ranks [10,5,5] vs [9,2,1]: 10<->1 is rejected while 5<->1 balances). No-op below thr."""
    slots = tl.arange(0, P)
    ranks = tl.arange(0, R)
    idx = tl.arange(0, SPR)
    orig = tl.load(cur_ptr + slots)
    cur = orig
    total = tl.sum(tl.load(load_ptr + slots), axis=0)
    active = total >= thr
    for it in range(K):
        per = tl.load(load_ptr + cur)
        per2 = tl.reshape(per, [R, SPR])
        rl = tl.sum(per2, axis=1)
        mx = tl.max(rl, axis=0); mn = tl.min(rl, axis=0)
        hi = tl.min(tl.where(rl == mx, ranks, R), axis=0)
        lo = tl.min(tl.where(rl == mn, ranks, R), axis=0)
        ph = tl.sum(tl.where(ranks[:, None] == hi, per2, 0.0), axis=0)   # [SPR] slot loads on hi
        pl = tl.sum(tl.where(ranks[:, None] == lo, per2, 0.0), axis=0)   # [SPR] slot loads on lo
        d = ph[:, None] - pl[None, :]                                      # load moved hi -> lo per pair
        nm = tl.maximum(mx - d, mn + d)
        nm = tl.where(d > 0, nm, float("inf"))
        best = tl.min(tl.min(nm, axis=1), axis=0)
        ii = idx[:, None] + tl.zeros([SPR, SPR], tl.int32)
        jj = idx[None, :] + tl.zeros([SPR, SPR], tl.int32)
        hit = nm == best
        si = tl.min(tl.min(tl.where(hit, ii, SPR), axis=1), axis=0)
        sj = tl.min(tl.min(tl.where(hit & (ii == si), jj, SPR), axis=1), axis=0)
        sh = hi * SPR + si
        sl = lo * SPR + sj
        ok = active & (hi != lo) & (best < mx) & (mx > (1.0 + eps) * (total / R))   # gain threshold: flat layers stay put
        eh = tl.sum(tl.where(slots == sh, cur, 0), axis=0)
        el = tl.sum(tl.where(slots == sl, cur, 0), axis=0)
        cur = tl.where(ok & (slots == sh), el, tl.where(ok & (slots == sl), eh, cur))
    tl.store(out_ptr + slots, cur)
    tl.store(src_ptr + slots, _src_table(orig, cur, slots, slots >= 0, pos_ptr, P, slots >= 0, E=P))


@triton.jit
def lpt_plan_kernel(load_ptr, cur_ptr, out_ptr, src_ptr, pos_ptr, thr, eps,
                    R: tl.constexpr, P: tl.constexpr, SPR: tl.constexpr):
    """Full capacity-balanced LPT re-placement on the predicted load; stay-put experts keep
    their slot, incoming ones fill freed slots. No-op below thr."""
    slots = tl.arange(0, P)
    ranks = tl.arange(0, R)
    orig = tl.load(cur_ptr + slots)
    sl = tl.load(load_ptr + orig)
    total = tl.sum(sl, axis=0)
    target = tl.full([P], -1, tl.int32)
    rank_load = tl.zeros([R], tl.float32); rank_cnt = tl.zeros([R], tl.int32)
    remaining = sl
    for i in range(P):
        mx = tl.max(remaining, axis=0)
        s_sel = tl.min(tl.where(remaining == mx, slots, P), axis=0)
        cand = tl.where(rank_cnt < SPR, rank_load, float("inf"))
        mn = tl.min(cand, axis=0)
        r_sel = tl.min(tl.where(cand == mn, ranks, R), axis=0)
        target = tl.where(slots == s_sel, r_sel, target)
        rank_load = tl.where(ranks == r_sel, rank_load + mx, rank_load)
        rank_cnt = tl.where(ranks == r_sel, rank_cnt + 1, rank_cnt)
        remaining = tl.where(slots == s_sel, -1.0, remaining)
    old_rank = slots // SPR
    stay = target == old_rank
    new = tl.where(stay, orig, -1)
    for r in range(R):
        free_mask = (old_rank == r) & (~stay)
        in_mask = (target == r) & (~stay)
        free_rank = tl.cumsum(free_mask.to(tl.int32), axis=0) - 1
        in_rank = tl.cumsum(in_mask.to(tl.int32), axis=0) - 1
        for j in range(SPR):
            dst_slot = tl.min(tl.where(free_mask & (free_rank == j), slots, P), axis=0)
            src_slot = tl.min(tl.where(in_mask & (in_rank == j), slots, P), axis=0)
            ok = (dst_slot < P) & (src_slot < P)
            src_log = tl.sum(tl.where(slots == src_slot, orig, 0), axis=0)
            new = tl.where(ok & (slots == dst_slot), src_log, new)
    rl0 = tl.sum(tl.reshape(tl.load(load_ptr + orig), [R, SPR]), axis=1)
    cur = tl.where((total >= thr) & (tl.max(rl0, axis=0) > (1.0 + eps) * (total / R)), new, orig)   # gain threshold
    tl.store(out_ptr + slots, cur)
    tl.store(src_ptr + slots, _src_table(orig, cur, slots, slots >= 0, pos_ptr, P, slots >= 0, E=P))


# ------------------------------------------------------------------ copy kernels ---------
@triton.jit
def pull_kernel(src_ptr, view_ptr, stage_ptr, rank_stride4, off4, row4, my_rank,
                SPR: tl.constexpr, BLOCK: tl.constexpr):
    """Program (m, c): local slot m, chunk c. If src[my_rank*SPR+m] >= 0, copy that expert's
    row (int32 units) from the owning peer's segment of the symmetric view into staging[m]."""
    m = tl.program_id(0); c = tl.program_id(1)
    s = tl.load(src_ptr + my_rank * SPR + m)
    if s >= 0:
        src_rank = s // SPR; src_local = s % SPR
        base = src_rank.to(tl.int64) * rank_stride4 + off4 + src_local.to(tl.int64) * row4
        idx = c * BLOCK + tl.arange(0, BLOCK)
        mask = idx < row4
        v = tl.load(view_ptr + base + idx, mask=mask)
        tl.store(stage_ptr + m.to(tl.int64) * row4 + idx, v, mask=mask)


@triton.jit
def apply_kernel(src_ptr, stage_ptr, w_ptr, row4, my_rank, SPR: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0); c = tl.program_id(1)
    s = tl.load(src_ptr + my_rank * SPR + m)
    if s >= 0:
        idx = c * BLOCK + tl.arange(0, BLOCK)
        mask = idx < row4
        v = tl.load(stage_ptr + m.to(tl.int64) * row4 + idx, mask=mask)
        tl.store(w_ptr + m.to(tl.int64) * row4 + idx, v, mask=mask)


@triton.jit
def pull_all_kernel(src_ptr, view_ptr, stage_ptrs, off4_ptr, row4_ptr, rank_stride4, my_rank,
                    SPR: tl.constexpr, BLOCK: tl.constexpr):
    """One launch per layer: program (j, m, c) = tensor j, local slot m, chunk c. stage_ptrs[j]
    is the int64 address of staging tensor j; off4/row4 per tensor (int32 units)."""
    j = tl.program_id(0); m = tl.program_id(1); c = tl.program_id(2)
    s = tl.load(src_ptr + my_rank * SPR + m)
    row4 = tl.load(row4_ptr + j)
    idx = c * BLOCK + tl.arange(0, BLOCK)
    mask = (idx < row4) & (s >= 0)
    src_rank = tl.maximum(s, 0) // SPR; src_local = tl.maximum(s, 0) % SPR
    base = src_rank.to(tl.int64) * rank_stride4 + tl.load(off4_ptr + j) + src_local.to(tl.int64) * row4
    v = tl.load(view_ptr + base + idx, mask=mask, other=0)
    sp = tl.load(stage_ptrs + j).to(tl.pointer_type(tl.int32), bitcast=True)
    tl.store(sp + m.to(tl.int64) * row4 + idx, v, mask=mask)


@triton.jit
def copy_rebalance_experts_kernel(src_ptr, stage_ptrs, w_ptrs, row4_ptr, my_rank, SPR: tl.constexpr, BLOCK: tl.constexpr):
    """Local copy, no communication: for every slot the plan changed (src >= 0), copy the pulled expert from staging
    into the layer's weight slot. Grid (weight tensor j, slot m, BLOCK chunk c)."""
    j = tl.program_id(0); m = tl.program_id(1); c = tl.program_id(2)
    s = tl.load(src_ptr + my_rank * SPR + m)
    row4 = tl.load(row4_ptr + j)
    idx = c * BLOCK + tl.arange(0, BLOCK)
    mask = (idx < row4) & (s >= 0)
    sp = tl.load(stage_ptrs + j).to(tl.pointer_type(tl.int32), bitcast=True)
    wp = tl.load(w_ptrs + j).to(tl.pointer_type(tl.int32), bitcast=True)
    v = tl.load(sp + m.to(tl.int64) * row4 + idx, mask=mask, other=0)
    tl.store(wp + m.to(tl.int64) * row4 + idx, v, mask=mask)


apply_all_kernel = copy_rebalance_experts_kernel     # old name (tests, older scripts)


@triton.jit(do_not_specialize=["seq"])
def apply_fused_kernel(src_ptr, stage_ptrs, w_ptrs, row4_ptr, my_rank, view_ptr, rank_stride4, flag_off4, seq, err_ptr,
                       row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R: tl.constexpr, SPR: tl.constexpr, SPP: tl.constexpr,
                       E: tl.constexpr, MAXR_POW2: tl.constexpr, EB: tl.constexpr, MAX_SPIN: tl.constexpr, BLOCK: tl.constexpr,
                       WAIT: tl.constexpr):
    """Apply step in one launch: copy the staged chunks into the weights; CTA (0, 0, 0) additionally flips the
    layer's maps (replaces apply_all + map_update). WAIT=1 also polls all ranks' pulled flags in EVERY CTA first
    (one launch for wait + apply + map). Measured on Nemotron-3 Super EP16 (769086): the per-CTA polling costs
    ~+40 ms/forward (~21k CTAs x R remote acquire loads per layer), so the default is WAIT=0 behind a separate
    one-CTA wait_flags_kernel (2 launches instead of 3)."""
    if WAIT:
        _wait_flags_body(view_ptr, rank_stride4, flag_off4, seq, err_ptr, R, MAX_SPIN)
    j = tl.program_id(0); m = tl.program_id(1); c = tl.program_id(2)
    s = tl.load(src_ptr + my_rank * SPR + m)
    row4 = tl.load(row4_ptr + j)
    idx = c * BLOCK + tl.arange(0, BLOCK)
    mask = (idx < row4) & (s >= 0)
    sp = tl.load(stage_ptrs + j).to(tl.pointer_type(tl.int32), bitcast=True)
    wp = tl.load(w_ptrs + j).to(tl.pointer_type(tl.int32), bitcast=True)
    v = tl.load(sp + m.to(tl.int64) * row4 + idx, mask=mask, other=0)
    tl.store(wp + m.to(tl.int64) * row4 + idx, v, mask=mask)
    if (j == 0) & (m == 0) & (c == 0):
        _map_update_body(row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R, SPR, SPP, E, MAXR_POW2, EB)


# ------------------------------------------------------------------ fabric flags ----------
# Cross-rank synchronization without NCCL. Per (rank, layer) int32 flags and the per-layer
# predicted-load vectors live in the same symmetric fabric allocation as the weights: a rank
# publishes with a release/system-scope store and peers poll with acquire/system-scope loads
# over NVLink. A flag wait is one CTA on the waiting rank's own stream, so no collective kernel
# ever spins on a fast rank's SMs while its all-to-all runs (the side-stream NCCL barrier did),
# and the predictor's per-layer NCCL all-reduce of the load becomes a sum of R remote reads.
@triton.jit(do_not_specialize=["my_rank", "seq"])
def publish_pred_kernel(load_ptr, view_ptr, my_rank, rank_stride4, pred_off4, flag_off4, seq,
                        E: tl.constexpr, E_POW2: tl.constexpr):
    """Copy this rank's local predicted load (E floats) for one layer into its fabric slot, then
    raise the layer's 'published' flag to seq."""
    i = tl.arange(0, E_POW2)
    m = i < E
    v = tl.load(load_ptr + i, mask=m, other=0.0)
    base = my_rank.to(tl.int64) * rank_stride4
    pp = (view_ptr + base + pred_off4).to(tl.pointer_type(tl.float32), bitcast=True)
    tl.store(pp + i, v, mask=m)
    tl.store(load_ptr + i, tl.zeros([E_POW2], tl.float32), mask=m)      # ready for the next pass's fused histogram
    tl.debug_barrier()
    tl.atomic_xchg(view_ptr + base + flag_off4, seq, sem="release", scope="sys")


@triton.jit(do_not_specialize=["seq"])
def gather_pred_kernel(view_ptr, rank_stride4, pred_off4, flag_off4, seq, out_ptr, err_ptr,
                       R: tl.constexpr, E: tl.constexpr, E_POW2: tl.constexpr, MAX_SPIN: tl.constexpr):
    """Wait until every rank has published this layer's prediction for pass seq, then sum the R
    vectors into out: the global predicted load, identical on every rank."""
    i = tl.arange(0, E_POW2)
    m = i < E
    acc = tl.zeros([E_POW2], dtype=tl.float32)
    for q in range(R):
        base = q.to(tl.int64) * rank_stride4
        fp = view_ptr + base + flag_off4
        f = tl.atomic_add(fp, 0, sem="acquire", scope="sys")
        n = f * 0
        while (f != seq) & (n < MAX_SPIN):
            f = tl.atomic_add(fp, 0, sem="acquire", scope="sys")
            n += 1
        if n >= MAX_SPIN:
            tl.atomic_add(err_ptr, 1)
        tl.debug_barrier()
        pp = (view_ptr + base + pred_off4).to(tl.pointer_type(tl.float32), bitcast=True)
        acc += tl.load(pp + i, mask=m, other=0.0, volatile=True)
    tl.store(out_ptr + i, acc, mask=m)


@triton.jit(do_not_specialize=["my_rank", "seq"])
def set_flag_kernel(view_ptr, my_rank, rank_stride4, flag_off4, seq):
    tl.atomic_xchg(view_ptr + my_rank.to(tl.int64) * rank_stride4 + flag_off4, seq, sem="release", scope="sys")


@triton.jit
def _wait_flags_body(view_ptr, rank_stride4, flag_off4, seq, err_ptr, R: tl.constexpr, MAX_SPIN: tl.constexpr):
    for q in range(R):
        fp = view_ptr + q.to(tl.int64) * rank_stride4 + flag_off4
        f = tl.atomic_add(fp, 0, sem="acquire", scope="sys")
        n = f * 0
        while (f != seq) & (n < MAX_SPIN):
            f = tl.atomic_add(fp, 0, sem="acquire", scope="sys")
            n += 1
        if n >= MAX_SPIN:
            tl.atomic_add(err_ptr, 1)


@triton.jit(do_not_specialize=["seq"])
def wait_flags_kernel(view_ptr, rank_stride4, flag_off4, seq, err_ptr, R: tl.constexpr, MAX_SPIN: tl.constexpr):
    """Spin until every rank's flag for this layer reads seq (all ranks' pulls of the layer are done)."""
    _wait_flags_body(view_ptr, rank_stride4, flag_off4, seq, err_ptr, R, MAX_SPIN)


@triton.jit
def _map_update_body(row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R: tl.constexpr, SPR: tl.constexpr,
                     SPP: tl.constexpr, E: tl.constexpr, MAXR_POW2: tl.constexpr, EB: tl.constexpr):
    """p2l[:] = row; l2p[e, 0..cnt[e]) = the slots holding e in ascending slot order; cnt[e]. The replica index
    of a slot is the number of EARLIER slots holding the same expert, computed by chunked [SB, PB] comparisons
    over the padded slot space: deterministic and identical on every rank with no atomics and no sort.
    (The previous form -- one atomic_add per slot then a per-expert tl.sort over an [EB, MAXR_POW2] tile in this
    single CTA -- cost 1.2 ms/layer at E=512, EP64 with a redundant slot: 48 ms/forward on Nemotron-3 Super,
    job 772998. Kept as _map_update_body_sort.)"""
    sp = tl.arange(0, R * SPP)
    j = sp % SPP
    valid = j < SPR
    real = (sp // SPP) * SPR + j
    experts = tl.arange(0, E)
    ks = tl.arange(0, MAXR_POW2)
    kmask = ks[None, :] < L2P_STRIDE
    row = tl.load(row_ptr + real, mask=valid, other=-1)
    tl.store(p2l_ptr + real, row, mask=valid)
    tl.store(cnt_ptr + experts, tl.zeros([E], tl.int32))
    for e0 in range(0, E, EB):
        base = (e0 + tl.arange(0, EB)).to(tl.int64)[:, None] * L2P_STRIDE
        tl.store(l2p_ptr + base + ks[None, :], tl.full([EB, MAXR_POW2], -1, tl.int32), mask=kmask)
    tl.debug_barrier()
    SB: tl.constexpr = 64
    PB: tl.constexpr = 256
    for s0 in range(0, R * SPP, SB):
        sc = s0 + tl.arange(0, SB)
        vc = (sc < R * SPP) & ((sc % SPP) < SPR)
        realc = (sc // SPP) * SPR + sc % SPP
        rc = tl.load(row_ptr + realc, mask=vc, other=-1)
        k = tl.zeros([SB], tl.int32)
        for b0 in range(0, R * SPP, PB):
            sb = b0 + tl.arange(0, PB)
            vb = (sb < R * SPP) & ((sb % SPP) < SPR)
            rb = tl.load(row_ptr + ((sb // SPP) * SPR + sb % SPP), mask=vb, other=-2)
            k += tl.sum(tl.where((rb[None, :] == rc[:, None]) & (sb[None, :] < sc[:, None]), 1, 0), axis=1)
        ok = vc & (rc >= 0)
        tl.store(l2p_ptr + rc.to(tl.int64) * L2P_STRIDE + k, realc, mask=ok)
        tl.atomic_max(cnt_ptr + rc, k + 1, mask=ok)


@triton.jit
def _map_update_body_sort(row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R: tl.constexpr, SPR: tl.constexpr,
                          SPP: tl.constexpr, E: tl.constexpr, MAXR_POW2: tl.constexpr, EB: tl.constexpr):
    """Previous form (atomic_add positions + per-expert sort); superseded by _map_update_body, kept for reference."""
    sp = tl.arange(0, R * SPP)
    j = sp % SPP
    valid = j < SPR
    real = (sp // SPP) * SPR + j
    experts = tl.arange(0, E)
    ks = tl.arange(0, MAXR_POW2)
    kmask = ks[None, :] < L2P_STRIDE
    row = tl.load(row_ptr + real, mask=valid, other=-1)
    tl.store(p2l_ptr + real, row, mask=valid)
    tl.store(cnt_ptr + experts, tl.zeros([E], tl.int32))
    for e0 in range(0, E, EB):
        base = (e0 + tl.arange(0, EB)).to(tl.int64)[:, None] * L2P_STRIDE
        tl.store(l2p_ptr + base + ks[None, :], tl.full([EB, MAXR_POW2], -1, tl.int32), mask=kmask)
    tl.debug_barrier()
    ok = valid & (row >= 0)
    k = tl.atomic_add(cnt_ptr + row, 1, mask=ok)
    tl.store(l2p_ptr + row.to(tl.int64) * L2P_STRIDE + k, real, mask=ok)
    tl.debug_barrier()
    for e0 in range(0, E, EB):
        base = (e0 + tl.arange(0, EB)).to(tl.int64)[:, None] * L2P_STRIDE
        t = tl.load(l2p_ptr + base + ks[None, :], mask=kmask, other=2147483647, volatile=True)
        t = tl.where(t < 0, 2147483647, t)
        t = tl.sort(t, dim=1)
        t = tl.where(t == 2147483647, -1, t)
        tl.store(l2p_ptr + base + ks[None, :], t, mask=kmask)


@triton.jit
def map_update_kernel(row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R: tl.constexpr, SPR: tl.constexpr,
                      SPP: tl.constexpr, E: tl.constexpr, MAXR_POW2: tl.constexpr, EB: tl.constexpr):
    """Fused per-layer map flip with replicas: p2l[:] = row; l2p[e, 0..cnt[e]) = the slots holding e in
    ascending order (identical on every rank), the rest -1; cnt[e]. O(P + E x MAXR): counts and positions
    come from one atomic_add per slot, then each expert's <= MAXR slots are sorted. The [E, MAXR_POW2] work
    runs in chunks of EB experts so the sort tile stays small (512 experts x 128 slots exceeded shared memory).
    Slots run over a padded R x SPP space; pads are masked and never stored."""
    _map_update_body(row_ptr, p2l_ptr, l2p_ptr, cnt_ptr, L2P_STRIDE, R, SPR, SPP, E, MAXR_POW2, EB)


@triton.jit
def replicate_plan_kernel(load_ptr, cur_ptr, out_ptr, src_ptr, pos_ptr, thr, eps, K: tl.constexpr, RR: tl.constexpr,
                          R: tl.constexpr, SPR: tl.constexpr, SPP: tl.constexpr, E: tl.constexpr,
                          zero_ptr=None, ZERO: tl.constexpr = False):
    """Replication + swaps on the predicted load. Slot layout: on every rank the first SPR-RR slots
    are HOME slots (every expert has exactly one home) and the last RR slots are REDUNDANT slots.
    Phase A re-fills the RR*R redundant slots from scratch: repeatedly give one more copy to the
    expert with the largest per-replica load, on the least-loaded rank that has a free redundant slot
    and does not already hold that expert. Phase B: best-pair swaps between home slots of the
    busiest and emptiest rank on the effective (per-replica) loads. No-op below thr.
    Slots live in a padded space of R x SPP (SPP = next power of two >= SPR); pad entries carry
    cur = -2, per = 0 and are never selected or stored."""
    sp = tl.arange(0, R * SPP)
    j = sp % SPP
    valid = j < SPR
    real = (sp // SPP) * SPR + j
    ranks = tl.arange(0, R)
    experts = tl.arange(0, E)
    idx = tl.arange(0, SPP)
    orig = tl.load(cur_ptr + real, mask=valid, other=-1)
    load = tl.load(load_ptr + experts)
    total = tl.sum(load, axis=0)
    active = total >= thr
    srank = sp // SPP
    home = valid & (j < (SPR - RR))
    cur = tl.where(home, orig, tl.where(valid, -1, -2))
    per = tl.where(home, tl.load(load_ptr + tl.maximum(orig, 0)), 0.0)
    reps = tl.full([E], 1, tl.int32)
    sat = tl.zeros([E], tl.int32)
    filled = 0
    for it in range(RR * R + 8):
        prl = tl.where(sat > 0, -1.0, load / reps.to(tl.float32))
        mx = tl.max(prl, axis=0)
        e_sel = tl.min(tl.where(prl == mx, experts, E), axis=0)
        le = tl.sum(tl.where(experts == e_sel, load, 0.0), axis=0)
        re = tl.sum(tl.where(experts == e_sel, reps, 0), axis=0)
        # per-rank reductions on the [R, SPP] view (the [R, R*SPP] one-hot form cost 0.29 ms/layer at EP64, E=512)
        cur2 = tl.reshape(cur, [R, SPP])
        per2 = tl.reshape(per, [R, SPP])
        holds = tl.sum(tl.where(cur2 == e_sel, 1, 0), axis=1)                            # [R]
        free = tl.sum(tl.where(cur2 == -1, 1, 0), axis=1)                                # [R]
        rl = tl.sum(per2, axis=1)                                                        # [R]
        cand = tl.where((holds == 0) & (free > 0), rl, float("inf"))
        mn = tl.min(cand, axis=0)
        nocand = mn == float("inf")
        ok = active & (filled < RR * R) & (mx > 0) & (nocand == 0) & (tl.max(rl, axis=0) > (1.0 + eps) * (total / R))   # copies only while a rank exceeds the mean by eps
        r_sel = tl.min(tl.where(cand == mn, ranks, R), axis=0)
        s_sel = tl.min(tl.where((cur == -1) & (srank == r_sel), sp, R * SPP), axis=0)
        new_per = le / (re + 1).to(tl.float32)
        cur = tl.where(ok & (sp == s_sel), e_sel, cur)
        per = tl.where(ok & (cur == e_sel), new_per, per)
        reps = tl.where(ok & (experts == e_sel), reps + 1, reps)
        sat = tl.where(nocand & (mx > 0) & (experts == e_sel), 1, sat)
        filled = filled + tl.where(ok, 1, 0)
    # any redundant slot still free keeps what it held (always a valid expert); pads stay negative
    cur = tl.where(cur == -1, orig, cur)
    # ---- phase B: best-pair swaps among HOME slots on effective loads
    homeidx = idx < (SPR - RR)
    for it in range(K):
        per2 = tl.reshape(per, [R, SPP])
        rl = tl.sum(per2, axis=1)
        mx = tl.max(rl, axis=0)
        mn = tl.min(rl, axis=0)
        hi = tl.min(tl.where(rl == mx, ranks, R), axis=0)
        lo = tl.min(tl.where(rl == mn, ranks, R), axis=0)
        ph = tl.sum(tl.where(ranks[:, None] == hi, per2, 0.0), axis=0)
        pl = tl.sum(tl.where(ranks[:, None] == lo, per2, 0.0), axis=0)
        d = ph[:, None] - pl[None, :]
        nm = tl.maximum(mx - d, mn + d)
        nm = tl.where((d > 0) & homeidx[:, None] & homeidx[None, :], nm, float("inf"))
        best = tl.min(tl.min(nm, axis=1), axis=0)
        ii = idx[:, None] + tl.zeros([SPP, SPP], tl.int32)
        jj = idx[None, :] + tl.zeros([SPP, SPP], tl.int32)
        hit = nm == best
        si = tl.min(tl.min(tl.where(hit, ii, SPP), axis=1), axis=0)
        sj = tl.min(tl.min(tl.where(hit & (ii == si), jj, SPP), axis=1), axis=0)
        sh = hi * SPP + si
        sl = lo * SPP + sj
        ok = active & (hi != lo) & (best < mx) & (mx > (1.0 + eps) * (total / R))
        eh = tl.sum(tl.where(sp == sh, cur, 0), axis=0)
        el = tl.sum(tl.where(sp == sl, cur, 0), axis=0)
        vh = tl.sum(tl.where(sp == sh, per, 0.0), axis=0)
        vl = tl.sum(tl.where(sp == sl, per, 0.0), axis=0)
        cur = tl.where(ok & (sp == sh), el, tl.where(ok & (sp == sl), eh, cur))
        per = tl.where(ok & (sp == sh), vl, tl.where(ok & (sp == sl), vh, per))
    tl.store(out_ptr + real, cur, mask=valid)
    # source table over real slot indices (pads masked out); every expert has a home, so the sentinel never lands
    # sources are always HOME slots (every expert has exactly one): a replica slot is never read by a peer's pull
    tl.store(src_ptr + real, _src_table(orig, cur, real, valid, pos_ptr, R * SPR, j < (SPR - RR), E=E), mask=valid)
    if ZERO:    # one-shot load all-reduce: the predictor's local histogram was consumed -> reset it for the next forward
        tl.store(zero_ptr + experts, tl.zeros([E], tl.float32))


class GpuMover:
    BLOCK = 4096

    MAX_SPIN = 1 << 28     # flag polls before a wait gives up and counts an error (minutes; a hang detector)

    def __init__(self, model, model_state, move_stream, move_group, nbuf: int, device,
                 policy: str, swaps: int, thr_activations: float, seq_fn=None):
        import torch.distributed as dist
        from flashinfer.comm.mapping import Mapping
        from flashinfer.comm.mnnvl import MnnvlConfig, MnnvlMemory
        from vllm.distributed.device_communicators.mnnvl_compat import CustomCommunicator
        from vllm.distributed.parallel_state import get_ep_group

        self.model, self.model_state = model, model_state
        self.stream, self.group, self.device = move_stream, move_group, device
        self.policy, self.swaps, self.thr = policy, int(swaps), float(thr_activations)
        ep = get_ep_group()
        self.world, self.rank = ep.world_size, ep.rank_in_group
        self.L = model.num_moe_layers
        self.P = int(model.num_physical_experts)
        self.spr = int(model.num_local_physical_experts)
        assert self.P == self.spr * self.world, (self.P, self.spr, self.world)
        self.E = int(getattr(model, "num_logical_experts", self.P))
        self.RR = (self.P - self.E) // self.world                     # redundant slots per rank
        self.maxr_pow2 = 1
        while self.maxr_pow2 < self.P - self.E + 1:
            self.maxr_pow2 *= 2
        self.spr_pow2 = 1
        while self.spr_pow2 < self.spr:
            self.spr_pow2 *= 2
        self.e_pow2 = 1
        while self.e_pow2 < self.E:
            self.e_pow2 *= 2
        # cross-rank sync: "fabric" (flags + predicted-load exchange in symmetric memory, no NCCL in the
        # per-layer path) or "nccl" (side-stream all-reduce barrier; the load arrives pre-reduced)
        self.sync = os.environ.get("VLLM_PROACTIVE_GPU_SYNC", "fabric")
        assert self.sync in ("fabric", "nccl"), self.sync
        # How the per-layer predicted load is summed over the EP group (fabric sync only):
        #   flags   -- publish_pred_kernel (own slot + flag) and gather_pred_kernel (spin on R flags, R unicast reads)
        #   oneshot -- FlashInfer MNNVL one-shot all-reduce: multicast push into every peer's Lamport buffer, local
        #              sum; no flags. The planner zeroes the predictor's local buffer after the sum.
        self.load_ar = os.environ.get("VLLM_PROACTIVE_LOAD_AR", "flags")
        assert self.load_ar in ("flags", "oneshot"), self.load_ar
        self._last_local = {}
        # VLLM_PROACTIVE_SIDE_PLAN=1 (folded ordering only): all-reduce + plan + map flip on the mover stream.
        self.side_plan = os.environ.get("VLLM_PROACTIVE_SIDE_PLAN", "0") == "1"
        self.fold = False     # set by the EPLB state when VLLM_PROACTIVE_FOLD=1 (no pulled flags needed)
        # pass sequence number for the flags: the predictor's pass counter (+2: warm-up uses 1, flags start
        # at 0). The predictor steps before this layer's pre-hook, so publish and issue agree within a pass.
        self.seq_fn = seq_fn if seq_fn is not None else (lambda: 1)
        if self.RR > 0:
            # the replication planner needs the canonical layout: every expert has exactly one home
            # among the first SPR-RR slots of each rank (VLLM_PROACTIVE_REDUNDANT_LAYOUT=1 at model build)
            p2l0 = model_state.physical_to_logical_map[0].view(self.world, self.spr)[:, : self.spr - self.RR].reshape(-1)
            homes = torch.bincount(p2l0.long(), minlength=self.E)
            assert bool((homes == 1).all()), "replication planner needs the canonical home/redundant layout"
        # ---- layout of the unique base parameters per layer (all layers identical shapes)
        self.bases = []
        for Li in range(self.L):
            seen, bs = set(), []
            for w in model.expert_weights[Li]:
                b = w if w._base is None else w._base
                if id(b) not in seen:
                    seen.add(id(b)); bs.append(b)
            for b in bs:
                assert b.is_contiguous() and b.shape[0] == self.spr, (b.shape, b.stride())
            self.bases.append(bs)
        nb = [b.numel() * b.element_size() for b in self.bases[0]]
        for Li in range(1, self.L):
            assert [b.numel() * b.element_size() for b in self.bases[Li]] == nb, "layer shapes differ"
        self.row_bytes = [n // self.spr for n in nb]
        assert all(r % 16 == 0 for r in self.row_bytes), self.row_bytes
        per_layer = 0; self.off_j = []
        for n in nb:
            per_layer = _align(per_layer, 4096); self.off_j.append(per_layer); per_layer += n
        self.layer_bytes = _align(per_layer, 4096)
        # control region after the weights: [L, E_POW2] float32 predicted loads, then [L] published
        # flags and [L] pulled flags (int32)
        self.ctl_off = _align(self.layer_bytes * self.L, 4096)
        ctl_bytes = _align(self.L * self.e_pow2 * 4 + 2 * self.L * 4, 4096)
        total = _align(self.ctl_off + ctl_bytes, 2 << 20)
        # ---- one symmetric fabric allocation per rank, same construction as the a2a
        gpn = int(os.environ.get("SLURM_NTASKS_PER_NODE", "4") or 4)
        mapping = Mapping(self.world, self.rank, gpn, tp_size=self.world)
        if getattr(MnnvlMemory, "comm", None) is None:
            MnnvlMemory.set_comm_from_config(mapping, MnnvlConfig(comm_backend=CustomCommunicator(ep.cpu_group)))
        MnnvlMemory.initialize()
        self.mem = MnnvlMemory(mapping, total)
        self.view8 = self.mem.as_torch_strided_tensor(torch.uint8)       # [world, total]
        assert self.view8.stride(0) % 4 == 0
        self.view32 = self.view8.view(torch.int32)                        # [world, total // 4]
        self.rank_stride4 = self.view8.stride(0) // 4
        # ---- copy weights in and rebind the parameters; rebuild the model's expert views
        verify = os.environ.get("VLLM_PROACTIVE_GPU_VERIFY", "1") == "1"
        for Li in range(self.L):
            for j, b in enumerate(self.bases[Li]):
                off = Li * self.layer_bytes + self.off_j[j]
                seg = self.view8[self.rank, off:off + nb[j]]
                new = seg.view(b.dtype).view(b.shape)
                # byte-level copy/check: e8m0 scales hold 0xFF codes that compare as NaN
                seg.copy_(b.data.reshape(-1).view(torch.uint8))
                if verify and Li == 0:
                    assert torch.equal(seg, b.data.reshape(-1).view(torch.uint8)), f"re-home mismatch layer {Li} tensor {j}"
                b.data = new
            model.expert_weights[Li] = list(model.moe_layers[Li].get_expert_weights())
        self.view8[self.rank, self.ctl_off:self.ctl_off + ctl_bytes].zero_()
        self.pred_off4 = [(self.ctl_off + t * self.e_pow2 * 4) // 4 for t in range(self.L)]
        fl = (self.ctl_off + self.L * self.e_pow2 * 4) // 4
        self.pflag_off4 = [fl + t for t in range(self.L)]
        self.dflag_off4 = [fl + self.L + t for t in range(self.L)]
        self.load_glob = torch.zeros(self.L, self.E, device=device)           # gathered global load per layer
        if self.load_ar == "oneshot":
            assert self.sync == "fabric", "VLLM_PROACTIVE_LOAD_AR=oneshot needs the fabric sync"
            assert self.E % 4 == 0, "one-shot all-reduce packs 4 fp32 per thread"
            from flashinfer.comm.trtllm_mnnvl_ar import (MNNVLAllReduceFusionWorkspace, MNNVLAllreduceFusionStrategy,
                                                          trtllm_mnnvl_allreduce)
            # one row of E fp32 per rank per call; the workspace holds 3 Lamport buffers of R * E fp32
            need = MNNVLAllReduceFusionWorkspace.get_required_buffer_size_bytes(
                self.world, 1, self.E, torch.float32, MNNVLAllreduceFusionStrategy.ONESHOT)
            self.ar_ws = MNNVLAllReduceFusionWorkspace(mapping, buffer_size_in_bytes=max(need, 1 << 16),
                                                       comm_backend=CustomCommunicator(ep.cpu_group))
            self._ar_fn, self._ar_one = trtllm_mnnvl_allreduce, MNNVLAllreduceFusionStrategy.ONESHOT
        self.scratch = torch.empty(max(self.P, self.e_pow2), dtype=torch.int32, device=device)   # planner source-table scratch [E]
        self.map_eb = max(1, min(self.E, 16384 // self.maxr_pow2))          # experts per chunk in map_update (tile <= 16k)
        # relative gain threshold: planners stop once the busiest rank is within eps of the mean rank load (no churn on
        # flat layers; Nemotron-3 Super moved 16 slots per layer to fix 1.03 -> 1.00)
        self.eps = float(os.environ.get("VLLM_PROACTIVE_GPU_EPS", "0.02"))
        self.err = torch.zeros(1, dtype=torch.int32, device=device)          # flag waits that hit MAX_SPIN
        self.issued_seq = [0] * self.L
        self._err_check = 0
        self._dbg = os.environ.get("VLLM_PROACTIVE_DEBUG", "0") != "0"; self._dbg_n = 0
        # VLLM_PROACTIVE_GPU_TIMING=1: CUDA-event timing of the controller's compute-stream pieces per layer
        # (gather wait, planner, apply wait, apply+map) and host time of issue/apply, summed per forward and
        # logged every 16 forwards. Diagnostics: ~4 event records per layer.
        self.timing = os.environ.get("VLLM_PROACTIVE_GPU_TIMING", "0") == "1"
        self.timing_every = max(1, int(os.environ.get("VLLM_PROACTIVE_GPU_TIMING_EVERY", "16")))
        self._tev = []          # (kind, start_event, end_event) of the current forward
        self._tsum = collections.Counter(); self._tn = 0; self._thost = collections.Counter()
        torch.cuda.synchronize()
        # ---- staging (nbuf sets), tables, events, barrier flag
        self.nbuf = max(2, int(nbuf))
        self.stage = [[torch.empty_like(b) for b in self.bases[0]] for _ in range(self.nbuf)]
        self.new_map = torch.empty(self.L, self.P, dtype=torch.int32, device=device)
        self.src = torch.full((self.L, self.P), -1, dtype=torch.int32, device=device)
        self.done = [torch.cuda.Event() for _ in range(self.L)]
        self.issued = [False] * self.L
        self.map_applied = [False] * self.L
        self.map_on_side = [False] * self.L
        self.flag = torch.zeros(1, device=device)
        self.dist = dist
        import atexit; atexit.register(self.dump)
        self.fused = os.environ.get("VLLM_PROACTIVE_GPU_FUSED", "1") == "1"
        self.fused_apply = int(os.environ.get("VLLM_PROACTIVE_FUSED_APPLY", "2"))     # 0 off; 1 wait+apply+map in one launch (wait in every CTA);
                                                                                # 2 one-CTA wait launch + fused apply+map (default)
        nt = len(self.bases[0])
        self.row4_t = torch.tensor([r // 4 for r in self.row_bytes], dtype=torch.int32, device=device)
        self.off4_t = [torch.tensor([(Li * self.layer_bytes + self.off_j[j]) // 4 for j in range(nt)], dtype=torch.int64, device=device) for Li in range(self.L)]
        self.stage_ptrs = [torch.tensor([st[j].data_ptr() for j in range(nt)], dtype=torch.int64, device=device) for st in self.stage]
        self.w_ptrs = [torch.tensor([b.data.data_ptr() for b in self.bases[Li]], dtype=torch.int64, device=device) for Li in range(self.L)]
        self.max_chunks = max(triton.cdiv(r // 4, self.BLOCK) for r in self.row_bytes)
        # per-forward GPU-side stats (no syncs until report()): changed slots, predicted
        # straggler before/after the plan, layers planned
        # diagnostics only: ~8 extra launches per layer on the launch thread (matters at <=4k tokens)
        self.stats = os.environ.get("VLLM_PROACTIVE_GPU_STATS", "0") == "1"
        self.st_changed = torch.zeros((), dtype=torch.int64, device=device)
        self.st_old = torch.zeros((), device=device); self.st_new = torch.zeros((), device=device)
        self.st_n = 0; self._first_check = True
        # per-layer dump (VLLM_PROACTIVE_GPU_DUMP=<npz>, needs stats): predicted straggler before/after
        # the plan, slots changed and the predicted load vector per (real forward, layer); rank 0 writes.
        self.dump_path = os.environ.get("VLLM_PROACTIVE_GPU_DUMP")
        self._dump_pass = []
        self._cur_old = torch.zeros(self.L, device=device); self._cur_new = torch.zeros(self.L, device=device)
        self._cur_chg = torch.zeros(self.L, dtype=torch.int64, device=device); self._cur_pred = torch.zeros(self.L, self.E, device=device)   # predicted load is per LOGICAL expert
        self._cur_map = torch.zeros(self.L, self.P, dtype=torch.int32, device=device)  # planned map (physical -> logical) per layer
        self._cur_any = False
        logger.info("GPU mover: %d layers x %d tensors re-homed into %.1f GB fabric memory per rank "
                    "(row bytes %s), policy=%s swaps=%d gate=%.0f activations eps=%.3f, staging x%d, sync=%s",
                    self.L, len(nb), total / 2**30, self.row_bytes, policy, self.swaps, self.thr, self.eps, self.nbuf, self.sync)
        self.warmup()

    def warmup(self) -> None:
        """Compile every Triton kernel the controller launches (planner for this policy, pull, apply, map
        update) with a no-op plan on layer 0 -- identical map, empty source table -- so the first real
        forward under serving does not stall for tens of seconds of JIT (seen: 43 s at EP16)."""
        import time as _t
        t0 = _t.time(); t = 0
        cur = self.model_state.physical_to_logical_map[t]
        out = torch.empty_like(self.new_map[t]); src = torch.empty_like(self.src[t])
        zero = torch.zeros(self.E, device=cur.device)
        if self.policy == "replicate" and self.RR > 0:
            replicate_plan_kernel[(1,)](zero, cur, out, src, self.scratch, 1.0, self.eps, K=self.swaps, RR=self.RR, R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E)
        elif self.policy == "lpt":
            lpt_plan_kernel[(1,)](zero, cur, out, src, self.scratch, 1.0, self.eps, R=self.world, P=self.P, SPR=self.spr)
        elif self.policy in ("bestpair", "replicate"):
            bestpair_plan_kernel[(1,)](zero, cur, out, src, self.scratch, 1.0, self.eps, K=self.swaps, R=self.world, P=self.P, SPR=self.spr)
        else:
            swap_plan_kernel[(1,)](zero, cur, out, src, self.scratch, 1.0, self.eps, K=self.swaps, R=self.world, P=self.P, SPR=self.spr)
        src.fill_(-1); out.copy_(cur)                       # thr=1 > total 0 -> no-op plan; make it explicit
        st = self.stage[0]
        if self.sync == "fabric":
            # every rank publishes a zero prediction and a pulled flag for layer 0 with seq 1, then waits for
            # all peers: compiles the four flag kernels and proves the release/acquire path over the fabric
            self._publish_fabric(t, zero, seq=1)
            gather_pred_kernel[(1,)](self.view32, self.rank_stride4, self.pred_off4[t], self.pflag_off4[t], 1,
                                     self.load_glob[t], self.err, R=self.world, E=self.E, E_POW2=self.e_pow2, MAX_SPIN=self.MAX_SPIN)
            set_flag_kernel[(1,)](self.view32, self.rank, self.rank_stride4, self.dflag_off4[t], 1)
            wait_flags_kernel[(1,)](self.view32, self.rank_stride4, self.dflag_off4[t], 1, self.err, R=self.world, MAX_SPIN=self.MAX_SPIN)
            torch.cuda.synchronize()
            assert float(self.load_glob[t].abs().sum()) == 0.0, "fabric gather of zero predictions is non-zero"
            if int(self.err) != 0:
                logger.warning("GPU mover warm-up: %d flag waits timed out", int(self.err)); self.err.zero_()
        if self.load_ar == "oneshot":
            # one-shot all-reduce of a known vector (rank+1 everywhere -> R(R+1)/2) proves the multicast path, then
            # compile the planner variant that zeroes the local buffer (no-op plan: thr=1 > total of a zero load)
            probe = torch.full((1, self.E), float(self.rank + 1), device=cur.device)
            self._ar_fn(probe, self.ar_ws, False, self.load_glob[t].view(1, self.E), self._ar_one)
            torch.cuda.synchronize()
            want = self.world * (self.world + 1) / 2
            assert bool((self.load_glob[t] == want).all()), f"one-shot all-reduce probe: got {self.load_glob[t][:4].tolist()} want {want}"
            self.load_glob[t].zero_(); probe.fill_(1.0)
            o2 = torch.empty_like(out); s2 = torch.empty_like(src)
            if self.policy == "replicate" and self.RR > 0:
                replicate_plan_kernel[(1,)](zero, cur, o2, s2, self.scratch, 1.0, self.eps, K=self.swaps, RR=self.RR, R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E,
                                            zero_ptr=probe, ZERO=True)
            elif self.policy in ("bestpair", "replicate"):
                bestpair_plan_kernel[(1,)](zero, cur, o2, s2, self.scratch, 1.0, self.eps, K=self.swaps, R=self.world, P=self.P, SPR=self.spr,
                                           zero_ptr=probe, ZERO=True)
            else:
                probe.zero_()
            torch.cuda.synchronize()
            assert float(probe.abs().sum()) == 0.0, "planner did not zero the local load"
            logger.info("GPU mover: one-shot load all-reduce ON (FlashInfer MNNVL multicast, R=%d, E=%d); probe sum OK", self.world, self.E)
        if self.fused:
            pull_all_kernel[(len(st), self.spr, self.max_chunks)](
                src, self.view32, self.stage_ptrs[0], self.off4_t[t], self.row4_t, self.rank_stride4, self.rank, SPR=self.spr, BLOCK=self.BLOCK)
            copy_rebalance_experts_kernel[(len(st), self.spr, self.max_chunks)](
                src, self.stage_ptrs[0], self.w_ptrs[t], self.row4_t, self.rank, SPR=self.spr, BLOCK=self.BLOCK)
            ms = self.model_state; l2p = ms.logical_to_physical_map[t]
            map_update_kernel[(1,)](out, ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t],
                                    l2p.stride(0), R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb)
            if self.sync == "fabric":
                # fused apply (waits on the pulled flags = seq 1, set above in warm-up)
                apply_fused_kernel[(len(st), self.spr, self.max_chunks)](
                    src, self.stage_ptrs[0], self.w_ptrs[t], self.row4_t, self.rank, self.view32, self.rank_stride4, self.dflag_off4[t], 1, self.err,
                    out, ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t], l2p.stride(0),
                    R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb, MAX_SPIN=self.MAX_SPIN, BLOCK=self.BLOCK,
                    WAIT=self.fused_apply == 1)
        torch.cuda.synchronize()
        logger.info("GPU mover: kernels compiled/warm in %.1f s", _t.time() - t0)

    def _rank_loads(self, load_gpu: torch.Tensor, p2l: torch.Tensor) -> torch.Tensor:
        """Per-rank effective load under map p2l: each replica of an expert carries load/replicas."""
        idx = p2l.long()
        reps = torch.bincount(idx, minlength=self.E).clamp_min(1)
        return (load_gpu[idx] / reps[idx]).view(self.world, self.spr).sum(1)

    # ---------------------------------------------------------------- per-layer API ------
    def publish(self, t: int, load: torch.Tensor, seq: int | None = None) -> None:
        """Called by the predictor after predict_next_layer_load(t - 1). flags: copy the local load to this rank's
        fabric slot + raise the published flag (and zero the local buffer). oneshot: nothing -- issue(t) all-reduces
        the local buffer directly."""
        if self.load_ar == "oneshot":
            return
        self._publish_fabric(t, load, seq)
        load._moeinf_dirty = False          # publish_pred_kernel zeroed it

    def _publish_fabric(self, t: int, load: torch.Tensor, seq: int | None = None) -> None:
        """Compute stream: write this rank's LOCAL predicted load for layer t into its fabric slot and raise
        the layer's published flag. Called by the predictor in place of the per-layer NCCL all-reduce."""
        if load.dtype != torch.float32 or not load.is_contiguous():
            load = load.float().contiguous()
        sq = self.seq_fn() if seq is None else seq
        if self._dbg and self.rank == 0 and t == 5 and self._dbg_n < 24:
            torch.cuda.synchronize(); ar = torch.arange(self.E, device=load.device, dtype=torch.float32)
            _dbg_sum, _dbg_chk = float(load.sum()), float((load * ar).sum())
        publish_pred_kernel[(1,)](load, self.view32, self.rank, self.rank_stride4, self.pred_off4[t], self.pflag_off4[t],
                                  sq, E=self.E, E_POW2=self.e_pow2)
        if self._dbg and self.rank == 0 and t == 5 and self._dbg_n < 24:
            torch.cuda.synchronize()
            ar = torch.arange(self.E, device=load.device, dtype=torch.float32)
            mine = self.view32[self.rank, self.pred_off4[t]:self.pred_off4[t] + self.E].view(torch.float32)
            logger.info("DBG publish L%d seq=%d local sum=%.0f chk=%.0f slot chk=%.0f flag=%d", t, sq, _dbg_sum,
                        _dbg_chk, float((mine * ar).sum()), int(self.view32[self.rank, self.pflag_off4[t]]))

    def issue(self, t: int, load_gpu: torch.Tensor) -> None:
        """Plan layer t on the GPU from the global predicted load and pull its incoming
        experts on the side stream; nothing here touches the host. With fabric sync the global
        load is gathered here (waits for every rank's published flag, sums R vectors); with nccl
        sync load_gpu arrives already all-reduced by the predictor."""
        cur = self.model_state.physical_to_logical_map[t]
        out, src = self.new_map[t], self.src[t]
        seq = self.seq_fn()
        th0 = time.perf_counter() if self.timing else 0.0
        if self.side_plan and self.fold:
            # all-reduce, plan and map flip of layer t run on the mover stream after this layer's dispatch: they
            # overlap the GEMM/combine/attention instead of sitting between dispatch and GEMM. Layer t's maps are first
            # read by layer t's router, which runs after wait_for_expert_moves(t) waits on done[t].
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self._sum_and_plan(t, load_gpu, cur, out, src, seq)
                ms = self.model_state; l2p = ms.logical_to_physical_map[t]
                map_update_kernel[(1,)](out, ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t],
                                        l2p.stride(0), R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb)
                self.map_on_side[t] = True
        else:
            self._sum_and_plan(t, load_gpu, cur, out, src, seq)
        st = self.stage[t % self.nbuf]
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.fused:
                pull_all_kernel[(len(st), self.spr, self.max_chunks)](
                    src, self.view32, self.stage_ptrs[t % self.nbuf], self.off4_t[t], self.row4_t,
                    self.rank_stride4, self.rank, SPR=self.spr, BLOCK=self.BLOCK)
            else:
                for j, sbuf in enumerate(st):
                    row4 = self.row_bytes[j] // 4
                    off4 = (t * self.layer_bytes + self.off_j[j]) // 4
                    grid = (self.spr, triton.cdiv(row4, self.BLOCK))
                    pull_kernel[grid](src, self.view32, sbuf.reshape(-1).view(torch.int32), self.rank_stride4, off4, row4,
                                      self.rank, SPR=self.spr, BLOCK=self.BLOCK)
            if self.sync == "fabric" and self.fold:
                pass        # folded: the next layer's dispatch is the barrier, nobody waits on the pulled flag
            elif self.sync == "fabric":
                set_flag_kernel[(1,)](self.view32, self.rank, self.rank_stride4, self.dflag_off4[t], seq)   # my pulls of t are done
            else:
                self.dist.all_reduce(self.flag, group=self.group)      # all pulls done everywhere
            self.done[t].record(self.stream)
        self.issued[t] = True
        self.issued_seq[t] = seq
        if self.timing: self._thost["issue"] += time.perf_counter() - th0

    def _sum_and_plan(self, t: int, load_gpu: torch.Tensor, cur: torch.Tensor, out: torch.Tensor, src: torch.Tensor,
                      seq: int) -> None:
        """Global load of layer t (one-shot all-reduce or flag gather) and the plan (new map + source table), on
        the current stream."""
        zero_local = None
        self._last_local[t] = load_gpu
        if self.load_ar == "oneshot":
            e0 = self._tick("gather")
            self._ar_fn(load_gpu.view(1, self.E), self.ar_ws, False, self.load_glob[t].view(1, self.E), self._ar_one)
            self._tock(e0)
            zero_local, load_gpu = load_gpu, self.load_glob[t]
        elif self.sync == "fabric":
            e0 = self._tick("gather")
            gather_pred_kernel[(1,)](self.view32, self.rank_stride4, self.pred_off4[t], self.pflag_off4[t], seq,
                                     self.load_glob[t], self.err, R=self.world, E=self.E, E_POW2=self.e_pow2, MAX_SPIN=self.MAX_SPIN)
            self._tock(e0)
            load_gpu = self.load_glob[t]
            if self._dbg and self.rank == 0 and t == 5 and self._dbg_n < 24:
                self._dbg_n += 1
                torch.cuda.synchronize()
                ar = torch.arange(self.E, device=load_gpu.device, dtype=torch.float32)
                flags = [int(self.view32[q, self.pflag_off4[t]]) for q in range(self.world)]
                remote = [float((self.view32[q, self.pred_off4[t]:self.pred_off4[t] + self.E].view(torch.float32) * ar).sum()) for q in range(self.world)]
                logger.info("DBG gather L%d seq=%d sum=%.0f chk=%.0f flags=%s slot chks=%s err=%d", t, seq, float(load_gpu.sum()),
                            float((load_gpu * ar).sum()), flags, [round(r) for r in remote], int(self.err))
        e1 = self._tick("plan")
        if self.policy == "replicate" and self.RR > 0:
            replicate_plan_kernel[(1,)](load_gpu, cur, out, src, self.scratch, self.thr, self.eps, K=self.swaps, RR=self.RR, R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E,
                                        zero_ptr=zero_local, ZERO=zero_local is not None)
            zero_local = None
        elif self.policy == "lpt":
            lpt_plan_kernel[(1,)](load_gpu, cur, out, src, self.scratch, self.thr, self.eps, R=self.world, P=self.P, SPR=self.spr)
        elif self.policy in ("bestpair", "replicate"):
            bestpair_plan_kernel[(1,)](load_gpu, cur, out, src, self.scratch, self.thr, self.eps, K=self.swaps, R=self.world, P=self.P, SPR=self.spr,
                                       zero_ptr=zero_local, ZERO=zero_local is not None)
            zero_local = None
        else:
            swap_plan_kernel[(1,)](load_gpu, cur, out, src, self.scratch, self.thr, self.eps, K=self.swaps, R=self.world, P=self.P, SPR=self.spr)
        if zero_local is not None:          # planners without the fused reset
            zero_local.zero_()
        if self.load_ar == "oneshot":
            self._last_local[t]._moeinf_dirty = False
        self._tock(e1)
        if self.stats:
            self.st_changed += (src >= 0).sum()
            rl_old = self._rank_loads(load_gpu, cur)
            rl_new = self._rank_loads(load_gpu, out)
            so = rl_old.max() / rl_old.mean().clamp_min(1e-9); sn = rl_new.max() / rl_new.mean().clamp_min(1e-9)
            self.st_old += so; self.st_new += sn
            self.st_n += 1
            if self.dump_path:
                self._cur_old[t] = so; self._cur_new[t] = sn; self._cur_chg[t] = (src >= 0).sum()
                self._cur_pred[t].copy_(load_gpu); self._cur_map[t].copy_(out); self._cur_any = True
            if self._first_check:
                self._first_check = False
                logger.info("GPU planner first call: layer %d, predicted total %.0f (gate %.0f), slots changed %d, "
                            "pred straggler %.2f -> %.2f", t, float(load_gpu.sum()), self.thr, int((src >= 0).sum()),
                            float(rl_old.max() / rl_old.mean()), float(rl_new.max() / rl_new.mean()))

    def wait_for_expert_moves(self, t: int, update_maps) -> None:
        """Folded ordering, pre-router half of apply(t): wait for MY OWN pulls of layer t (local event, no cross-rank
        flag) and flip layer t's maps so the router/dispatch use the planned placement. The weights are copied later,
        after the dispatch (copy_rebalance_experts), when every rank has passed this layer's all-to-all and therefore finished
        its own pulls -- nobody still reads my old rows."""
        if not self.issued[t]:
            return
        torch.cuda.current_stream().wait_event(self.done[t])
        ms = self.model_state; l2p = ms.logical_to_physical_map[t]
        if self.map_on_side[t]:
            self.map_on_side[t] = False         # flipped by issue() on the mover stream, before done[t]
        elif self.fused:
            map_update_kernel[(1,)](self.new_map[t], ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t],
                                    l2p.stride(0), R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb)
        else:
            update_maps(t, self.new_map[t])
        self.map_applied[t] = True

    def copy_rebalance_experts(self, t: int) -> None:
        """Folded ordering, post-dispatch half of apply(t): copy the staged experts into layer t's weights."""
        if not self.issued[t] or not self.map_applied[t]:
            return
        st = self.stage[t % self.nbuf]; src = self.src[t]
        if self.fused:
            copy_rebalance_experts_kernel[(len(st), self.spr, self.max_chunks)](
                src, self.stage_ptrs[t % self.nbuf], self.w_ptrs[t], self.row4_t, self.rank, SPR=self.spr, BLOCK=self.BLOCK)
        else:
            for j, b in enumerate(self.bases[t]):
                row4 = self.row_bytes[j] // 4
                grid = (self.spr, triton.cdiv(row4, self.BLOCK))
                apply_kernel[grid](src, st[j].reshape(-1).view(torch.int32), b.data.reshape(-1).view(torch.int32), row4, self.rank,
                                   SPR=self.spr, BLOCK=self.BLOCK)
        self.issued[t] = False; self.map_applied[t] = False

    apply_map = wait_for_expert_moves            # old names
    apply_weights = copy_rebalance_experts

    def apply(self, t: int, update_maps) -> None:
        """At layer t's hook: wait for the pulls, write staging into the weights where the
        source table says so, and flip layer t's map to the planned one."""
        if not self.issued[t]:
            return
        th0 = time.perf_counter() if self.timing else 0.0
        e0 = self._tick("wait")
        torch.cuda.current_stream().wait_event(self.done[t])
        if self.sync == "fabric" and self.fused and self.fused_apply:
            self._tock(e0); e1 = self._tick("apply")
            st = self.stage[t % self.nbuf]; ms = self.model_state; l2p = ms.logical_to_physical_map[t]
            if self.fused_apply != 1:
                wait_flags_kernel[(1,)](self.view32, self.rank_stride4, self.dflag_off4[t], self.issued_seq[t], self.err,
                                        R=self.world, MAX_SPIN=self.MAX_SPIN)
            apply_fused_kernel[(len(st), self.spr, self.max_chunks)](
                self.src[t], self.stage_ptrs[t % self.nbuf], self.w_ptrs[t], self.row4_t, self.rank,
                self.view32, self.rank_stride4, self.dflag_off4[t], self.issued_seq[t], self.err,
                self.new_map[t], ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t], l2p.stride(0),
                R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb,
                MAX_SPIN=self.MAX_SPIN, BLOCK=self.BLOCK, WAIT=self.fused_apply == 1)
            self._tock(e1)
            self.issued[t] = False
            if self.timing: self._thost["apply"] += time.perf_counter() - th0
            return
        if self.sync == "fabric":
            # every rank has pulled layer t (nobody still reads my old rows) before I overwrite them
            wait_flags_kernel[(1,)](self.view32, self.rank_stride4, self.dflag_off4[t], self.issued_seq[t], self.err,
                                    R=self.world, MAX_SPIN=self.MAX_SPIN)
        self._tock(e0)
        e1 = self._tick("apply")
        st = self.stage[t % self.nbuf]; src = self.src[t]
        if self.fused:
            copy_rebalance_experts_kernel[(len(st), self.spr, self.max_chunks)](
                src, self.stage_ptrs[t % self.nbuf], self.w_ptrs[t], self.row4_t, self.rank, SPR=self.spr, BLOCK=self.BLOCK)
            ms = self.model_state
            l2p = ms.logical_to_physical_map[t]
            map_update_kernel[(1,)](self.new_map[t], ms.physical_to_logical_map[t], l2p, ms.logical_replica_count[t],
                                    l2p.stride(0), R=self.world, SPR=self.spr, SPP=self.spr_pow2, E=self.E, MAXR_POW2=self.maxr_pow2, EB=self.map_eb)
        else:
            for j, b in enumerate(self.bases[t]):
                row4 = self.row_bytes[j] // 4
                grid = (self.spr, triton.cdiv(row4, self.BLOCK))
                apply_kernel[grid](src, st[j].reshape(-1).view(torch.int32), b.data.reshape(-1).view(torch.int32), row4, self.rank,
                                   SPR=self.spr, BLOCK=self.BLOCK)
            update_maps(t, self.new_map[t])
        self._tock(e1)
        self.issued[t] = False
        if self.timing: self._thost["apply"] += time.perf_counter() - th0

    def _tick(self, kind: str):
        if not self.timing:
            return None
        e = torch.cuda.Event(enable_timing=True); e.record()
        return (kind, e)

    def _tock(self, tk) -> None:
        if tk is None:
            return
        e = torch.cuda.Event(enable_timing=True); e.record()
        self._tev.append((tk[0], tk[1], e))

    def _timing_rollup(self, pass_id: int) -> None:
        """Pass boundary: the previous forward's events are complete (the sampler synced), so elapsed_time is
        free of syncs. Accumulate per-kind GPU ms and host ms; log every 16 forwards with the controller active."""
        if not self.timing:
            return
        if self._tev:
            for kind, a, b in self._tev:
                self._tsum[kind] += a.elapsed_time(b)
            self._tev.clear(); self._tn += 1
            if self._tn % self.timing_every == 0:
                n = self._tn
                logger.info("GPU TIMING fwd %d (mean of %d controller forwards): compute-stream ms gather %.1f plan %.1f "
                            "wait %.1f apply %.1f | host ms issue %.1f apply %.1f",
                            pass_id, n, self._tsum["gather"] / n, self._tsum["plan"] / n, self._tsum["wait"] / n,
                            self._tsum["apply"] / n, self._thost["issue"] * 1e3 / n, self._thost["apply"] * 1e3 / n)
                self._tsum.clear(); self._thost.clear(); self._tn = 0

    def verify_replicas(self, pass_id: int) -> None:
        """VLLM_PROACTIVE_GPU_VERIFY=2: every replica slot must hold the same bytes as its home slot.
        Reads the home copy from the owning rank's fabric memory. Diagnostics only (host syncs)."""
        if os.environ.get("VLLM_PROACTIVE_GPU_VERIFY", "1") != "2" or self.RR <= 0:
            return
        ms = self.model_state; bad = 0; checked = 0
        for t in range(self.L):
            p2l = ms.physical_to_logical_map[t].cpu().tolist()
            homes = {}
            for s, e in enumerate(p2l):
                if (s % self.spr) < (self.spr - self.RR): homes[e] = s
            for j in range(self.spr - self.RR, self.spr):
                s = self.rank * self.spr + j; e = p2l[s]; h = homes.get(e)
                if h is None: continue
                hr, hj = h // self.spr, h % self.spr
                for k in range(len(self.bases[t])):
                    rb = self.row_bytes[k]; off = t * self.layer_bytes + self.off_j[k]
                    mine = self.view8[self.rank, off + j * rb: off + (j + 1) * rb]
                    home = self.view8[hr, off + hj * rb: off + (hj + 1) * rb]
                    checked += 1
                    if not torch.equal(mine, home): bad += 1
        logger.info("REPLICA VERIFY fwd %d: %d replica tensors checked, %d mismatches", pass_id, checked, bad)

    def report(self, pass_id: int) -> None:
        """One sync per forward (pass boundary): log the GPU-side stats and reset."""
        self._timing_rollup(pass_id)
        self.verify_replicas(pass_id)
        self._err_check += 1
        if self.sync == "fabric" and self._err_check % 16 == 0 and int(self.err) != 0:
            logger.error("GPU mover: %d fabric flag waits timed out (MAX_SPIN) up to fwd %d -- plans may have diverged",
                         int(self.err), pass_id)
            self.err.zero_()
        if self.dump_path and self._cur_any:
            self._dump_pass.append((pass_id, self._cur_old.clone(), self._cur_new.clone(), self._cur_chg.clone(), self._cur_pred.clone(), self._cur_map.clone()))
            self._cur_old.zero_(); self._cur_new.zero_(); self._cur_chg.zero_(); self._cur_pred.zero_(); self._cur_map.zero_(); self._cur_any = False
            self.dump()   # every pass: workers are hard-killed at teardown, atexit may never run
        if not self.stats or self.st_n == 0:
            return
        n = self.st_n
        logger.info("GPU PROACTIVE fwd %d: layers planned %d, slots changed %d, predicted straggler %.2f -> %.2f",
                    pass_id, n, int(self.st_changed), float(self.st_old) / n, float(self.st_new) / n)
        self.st_changed.zero_(); self.st_old.zero_(); self.st_new.zero_(); self.st_n = 0

    def dump(self) -> None:
        if not self.dump_path or not self._dump_pass or self.rank != 0:
            return
        import numpy as _np
        d = os.path.dirname(self.dump_path)
        if d:
            os.makedirs(d, exist_ok=True)
        ps = self._dump_pass; tmp = f"{self.dump_path}.tmp{os.getpid()}.npz"
        _np.savez(tmp, pass_id=_np.array([p[0] for p in ps]),
                  pred_strag_old=torch.stack([p[1] for p in ps]).cpu().numpy(), pred_strag_new=torch.stack([p[2] for p in ps]).cpu().numpy(),
                  changed=torch.stack([p[3] for p in ps]).cpu().numpy(), pred_load=torch.stack([p[4] for p in ps]).cpu().numpy(),
                  new_map=torch.stack([p[5] for p in ps]).cpu().numpy())
        os.replace(tmp, self.dump_path)

    def flush(self, update_maps) -> None:
        for t in range(self.L):
            if self.issued[t]:
                self.apply(t, update_maps)
