# Plan: `WAITING_FOR_TOOL` — park a request until its tool result arrives

**Status (2026-09-02, rev 2):** revised after an adversarial Codex review (7 findings, all
accepted — see "Review findings folded in"; the three cited code locations were re-verified
against the tree before folding). Submitted for re-approval. A synced copy lives at
`spec-vllm-v2/docs/tool-parking-plan.md`. Do not start the checklist until re-approved.

## Context

The `toolproposer-eliz` branch of the old `../spec-vllm` fork (worktree at
`../spec-vllm-eliz-wt`, `1bf222d4a`) added engine-side **pause/resume on a tool call**:
when the model emits a tool call whose result the client has pre-registered as
*in flight*, the engine holds the request instead of returning `tool_calls`, and
resumes it when the client POSTs the result. This composes with the client-side
speculative tool execution in `spec-tools`.

We are **not porting that diff**. It welded pause/resume onto the spec-decode proposer,
parked requests inside `running` (abort corrupted them), polled the idle loop at 50 ms,
used client-clock deadlines, and reported timeouts as a plain `stop`. The redesign reuses
v2's **preemption** machinery so parking is a first-class request state with no worker
changes.

Prerequisite (done, verified on 120b): the same-step token-drop fix in
`Scheduler._update_request_with_output` (`new_token_ids[:num_new] + tool_output_tokens`).

Decisions made with the user:
- `park_on_miss` **defaults to False** — plain misses keep today's `finish_reason=tool_calls`.
- `max_tokens` accounting after resume is **configurable** (`decrement` | `reset`).
- Timeout is signalled by `stop_reason="tool_timeout"` (free-form field carried end-to-end).
- Parked requests have their **KV freed** (preemption reuse); prefix cache recovers the prompt.

## Review findings folded in (Codex adversarial review)

| # | Finding | Resolution in this plan |
|---|---|---|
| P1 | Excluding parked requests from "unfinished" breaks graceful shutdown (`core.py:1276/1284` aborts/drains by that count) and DP wave coordination (`core.py:1778`). | Parked requests **stay in** `get_num_unfinished_requests()`. New `has_runnable_requests()` drives only the idle-wait and the 1 ms poll loop. Shutdown abort reaches parked requests via the parked index. |
| P1 | Deadline compared client `started_at_s` to server wall clock; `max_tool_wait_s=None` unbounded; `x or default` treats 0.0 as missing. | Drop `started_at_s`. Client sends `elapsed_s` (a duration). Deadline = server-monotonic registration time + `max(0, estimate − elapsed)`, capped by a **finite** `max_tool_wait_s` (default 120 s). Pydantic validates finite, ≥ 0; `is None` checks only. |
| P1 | Synthetic tool-output tokens have no logprobs; non-streaming chat indexes `top_logprobs[i]` per token (`serving.py:1695`) → misalignment / IndexError. **Pre-existing in the current hit path too.** | Reject `logprobs`/`top_logprobs` on chat requests when `tool_speculator_config` is set (HTTP 400 at validation), for injection and parking alike. Placeholder logprobs are a follow-up. Tests: streaming + non-streaming rejection. |
| P1 | Resume can grow the prompt past `max_model_len`; the waiting path schedules `num_tokens − num_computed` with no model-length cap (`scheduler.py:687-691`). `max(1, remaining)` is not strict decrement. | At resume: if `len(prompt)+len(injection)+1 > max_model_len` → **do not requeue**; finish `FINISHED_STOPPED`, `stop_reason="tool_context_overflow"`, original tool call intact (client falls back). Strict decrement: `remaining = max_tokens − generated_at_park`; if `≤ 0` → finish `FINISHED_LENGTH_CAPPED` at resume. Test: EOM on the final allowed token. |
| P2 | Parking in `skipped_waiting` costs O(parked) per scheduling pass (`scheduler.py:592-613`). | Parked requests are **not in any queue** — held only in the parked index. Resume does `waiting.prepend_request`. No `_is_blocked_waiting_status`/`_try_promote` changes needed. |
| P2 | `Scheduler.update_tool_cache` is not on `SchedulerInterface`; `self.scheduler` is typed as the interface. | Add default `update_tool_cache()` (raises `NotImplementedError`) and `has_runnable_requests()`/`next_tool_deadline()`/`expire_tool_waits()` defaults to `SchedulerInterface`. `EngineCore` catches `NotImplementedError` → worker-only upsert + one warning that parking is unsupported with this scheduler. |
| P2 | `finish_reason` after timeout is `tool_calls` only under auto tool choice; named tool choice keeps `stop`. | Contract: **`stop_reason="tool_timeout"` is the signal**; `finish_reason` is whatever the serving layer derives (`tool_calls` auto, `stop` named). Add a named-tool-choice test. |

## Verified facts that shape the design

1. A request re-admitted with `status=WAITING` is emitted as `NewRequestData`, which carries **only `prompt_token_ids`** (`vllm/v1/core/sched/output.py:54`). The worker routes a known id through `_update_streaming_request` (`gpu_model_runner.py:1128-1132`, `1506-1539`), which replaces prompt/blocks/`num_computed_tokens` and **clears `output_token_ids`**. ⇒ The canonical `[tool_call + tool_output]` suffix **must be folded into `prompt_token_ids`** on resume (as `_update_request_as_session` does, `scheduler.py:1040-1082`). Zero worker changes.
2. `update_from_output` captures `finish_reason = request.get_finished_reason()` **before** `_handle_stopped_request` (`scheduler.py:1447-1448`) and removes from `running` keyed on `status_before_stop == RUNNING` (`1451-1454`, `1511-1513`). With `WAITING_FOR_TOOL` **absent** from `_FINISHED_REASON_MAP`, the park-step output has `finish_reason=None` → not finished on the frontend. No frontend change.
3. `_handle_stopped_request` begins with `if not request.resumable: return True` (`1617-1618`). The park branch **must precede** it.
4. `update_tool_cache` runs on the engine thread (UTILITY → `_handle_client_request` `core.py:1315-1327` → `EngineCore.collective_rpc` `769-798`), serialized with `schedule()`/`update_from_output()`; the HTTP 200 returns after it.
5. Idle loop blocks on `input_queue.get()` with no timeout (`core.py:1223-1225`); a 1 ms poll loop runs when `not model_executed and has_unfinished_requests()` (`core.py:1255`). `has_requests()` = unfinished ∨ `finished_req_ids` non-empty; anything through `_free_request` forces one flush step.
6. `kv_cache_manager.free` on an already-freed request is a no-op (`single_type_kv_cache_manager.py:283-284`).
7. `finish_requests` (`1949-2012`) handles explicit ids and `None` (= all). Parked requests must be reachable in both paths via the index.
8. Chat serving derives `finish_reason` itself (`chat_completion/serving.py:1548-1560`, stream `1155-1168`); `stop_reason` passes through untouched.
9. `Request.client_id` is never set by any serving path. Out of scope.
10. Async scheduling is auto-disabled with `tool_speculator_config` (`vllm/config/vllm.py`).

## State machine

| Transition | Trigger | Where |
|---|---|---|
| RUNNING → WAITING_FOR_TOOL | EOM sampled; lookup returns `inflight` (or `miss` with `park_on_miss`) | `_update_request_with_output` sets status; `_handle_stopped_request` → `_park_for_tool` |
| WAITING_FOR_TOOL → WAITING | `update_tool_cache` with `tool_executed=True` for the parked key, and the resumed prompt fits `max_model_len`, and `max_tokens` budget remains | `Scheduler.update_tool_cache` → `_resume_tool_waiter` → `waiting.prepend_request` |
| WAITING_FOR_TOOL → FINISHED_STOPPED (`stop_reason="tool_context_overflow"`) | resumed prompt would exceed `max_model_len` | `_resume_tool_waiter` |
| WAITING_FOR_TOOL → FINISHED_LENGTH_CAPPED | `decrement` mode and no `max_tokens` budget left | `_resume_tool_waiter` |
| WAITING → RUNNING | normal waiting drain; emitted as `NewRequestData` | `schedule()` |
| WAITING_FOR_TOOL → FINISHED_STOPPED (`stop_reason="tool_timeout"`) | deadline heap expiry | `expire_tool_waits()` at top of `schedule()` and from the idle loop |
| WAITING_FOR_TOOL → FINISHED_ABORTED | client disconnect / shutdown (`finish_requests(ids)` or `finish_requests(None)`) | `finish_requests` via parked index + `_unpark` |
| RUNNING → RUNNING | EOM + executed-entry hit | unchanged rollback/append injection |

Invariant: a `WAITING_FOR_TOOL` request is in **no queue**; it is in `self.requests` and the parked index only, holds no KV blocks, `num_computed_tokens == 0`, `spec_token_ids == []`, `stop_reason is None`. It **counts as unfinished**.

## Changes by file

### `vllm/v1/request.py`
- Insert `WAITING_FOR_TOOL = enum.auto()` after `WAITING_FOR_STREAMING_REQ`, before `RUNNING` (`301-305`).
- Do **not** add it to `_FINISHED_REASON_MAP` (`332-340`).

### `vllm/config/tool_speculator.py` + `vllm/engine/arg_utils.py:1538-1553`
```python
park_on_miss: bool = False
default_tool_timeout_s: float = 30.0
max_tool_wait_s: float = 120.0                       # finite; caps every wait
resume_max_tokens: Literal["decrement", "reset"] = "decrement"
```
Validate in `__post_init__`: all finite and ≥ 0; `default_tool_timeout_s ≤ max_tool_wait_s`. Plumb via `create_tool_speculator_config`; pass to `Scheduler(...)` from `EngineCore.__init__` (`core.py:179-191`).

### `vllm/tool_cache.py`
- `ToolCacheEntry` (`170-181`): `tool_executed: bool = True`, `estimated_duration_s: float | None`, `elapsed_at_register_s: float`, `registered_monotonic: float`.
- `upsert(...)` (`224-249`): kwargs `tool_executed=True, estimated_duration_s=None, elapsed_s=0.0`; in-flight entries skip `_tokenize` and **do not** set `_name_entries[name]` (`246`); stamp `registered_monotonic = time.monotonic()`; **return the cache key**. Latest write wins.
- `make_key(name, params)`, `register_inflight(name, params, estimated_duration_s)`.
- `get()` (`263-280`): return the entry whether or not executed; count in-flight returns separately.
- `get_by_name()` (`282-295`): filter out in-flight entries.
- Pure `deadline_monotonic(entry, default_s, cap_s) -> float`: `est = default_s if entry.estimated_duration_s is None else entry.estimated_duration_s`; `remaining = min(cap_s, max(0.0, est - entry.elapsed_at_register_s))`; return `entry.registered_monotonic + remaining`. **No wall clocks.**

### `vllm/entrypoints/openai/engine/protocol.py:69-84` — `CachedToolOutputPayload`
`output: Any | None = None`, `tool_executed: bool = True`, `estimated_duration_s: float | None = None`, `elapsed_s: float = 0.0`. Validators: `output` required when `tool_executed`; `estimated_duration_s` and `elapsed_s` finite and ≥ 0 (`math.isfinite`).

### `vllm/entrypoints/openai/chat_completion/serving.py` — logprobs guard
Where request validation happens for chat: if `self.engine_client.vllm_config.tool_speculator_config is not None` and (`request.logprobs` or `request.top_logprobs`) → return a 400 error response ("logprobs are not supported with engine-side tool speculation"). Covers both streaming and non-streaming, and the pre-existing injection path.

### `vllm/v1/spec_decode/tool_proposer.py:79-88`
`update_tool_cache`: `continue` on entries with `tool_executed` False.

### `vllm/v1/core/sched/interface.py`
Non-abstract defaults:
```python
def update_tool_cache(self, entries: list[dict]) -> None: raise NotImplementedError
def has_runnable_requests(self) -> bool: return self.has_requests()
def next_tool_deadline(self) -> float | None: return None
def expire_tool_waits(self, now: float | None = None) -> list[str]: return []
```

### `vllm/v1/engine/core.py`
- `EngineCore.__init__`: pass the new config kwargs to `Scheduler`.
- `collective_rpc` (`776-790`): `try: self.scheduler.update_tool_cache(args[0]) except NotImplementedError: <existing scheduler.tool_cache upsert loop if present>; logger.warning_once("tool parking unsupported with %s", type(self.scheduler))`; then forward to workers as today.
- `EngineCoreProc._process_input_queue` (`1209-1238`): wait condition becomes `not self.has_runnable_work()` where `has_runnable_work = engines_running or scheduler.has_runnable_requests() or batch_queue`. When `scheduler.next_tool_deadline()` is not None, `input_queue.get(block=True, timeout=max(0, deadline - monotonic()))`; on `queue.Empty` call `scheduler.expire_tool_waits()`; `break` if it finished anything (→ `finished_req_ids` → flush step). `WAKEUP` stays a no-op.
- `core.py:1255` poll loop: `if not model_executed and self.scheduler.has_runnable_requests(): time.sleep(0.001)` — so parked-only engines block on the queue instead of spinning.
- `step()` (`430-431`), shutdown (`1276/1284`), DP (`603/631/1724/1778`): **unchanged** — they keep using unfinished counts, which now include parked requests. Shutdown's `finish_requests(None, ABORTED)` reaches parked requests (see scheduler `finish_requests`).

### `vllm/v1/core/sched/scheduler.py` — the core

**State** (in `__init__`, after `91-92`):
```python
self.num_waiting_for_tool = 0
self._parked_by_key: dict[str, set[str]] = {}
self._parked_tool_waits: dict[str, ParkedToolWait] = {}   # req_id -> (cache_key, deadline, generated_at_park)
self._parked_deadlines: list[tuple[float, str]] = []     # min-heap, lazy deletion
self._pending_park: dict[str, ToolLookup] = {}
self._deferred_outputs: list[tuple[int, EngineCoreOutput]] = []
```

**a. `_release_for_requeue(request)`** — factored from `_preempt_request` (`984-1004`): `kv_cache_manager.free`, `encoder_cache_manager.free`, `num_computed_tokens = 0`, `spec_token_ids = []`.

**b. `_lookup_tool_call(request) -> ToolLookup`** — replaces `_try_inject_tool_output` (`1771-1837`); parse verbatim; classify `hit | inflight | miss | none`.

**c. `_apply_tool_injection(request, injected, tool_output_tokens)`** — existing rollback/append branch (`1691-1764`) extracted unchanged.

**d. `_update_request_with_output` EOM branch** (`1681-1764`): `hit` → existing path (`new_token_ids[:num_new] + tool_output_tokens`). `inflight`, or `miss` with `park_on_miss` (→ `register_inflight` first) → `request.status = WAITING_FOR_TOOL; request.stop_reason = None; self._pending_park[req_id] = lk` — `stopped` stays True so tokens are trimmed to the EOM and the request leaves `running`.

**e. `_handle_stopped_request`** (`1615-1631`) — **before** the `resumable` guard: `if status == WAITING_FOR_TOOL: self._park_for_tool(request, self._pending_park.pop(req_id)); return False`.

**f. `_park_for_tool(request, lk)`**: `_release_for_requeue`; `deadline = ToolCache.deadline_monotonic(lk.entry, default_tool_timeout_s, max_tool_wait_s)`; record `ParkedToolWait(key, deadline, generated_at_park=len(request._output_token_ids))`; index + heap push; `num_waiting_for_tool += 1`; **no queue insertion**; log. Do not touch `finished_req_ids` (worker keeps its `CachedRequestState`).

**g. `update_tool_cache(entries)`**: upsert each (get key); if `tool_executed`, pop `_parked_by_key[key]` and `_resume_tool_waiter` each; else log late/unsolicited.

**`_resume_tool_waiter(request, entry)`**:
1. Guards: `entry.injection_tokens` non-None (else leave parked → times out); `prompt_token_ids is not None`.
2. **Context check:** `if request.num_prompt_tokens + len(entry.injection_tokens) + 1 > self.max_model_len` → `_finish_parked(request, FINISHED_STOPPED, stop_reason="tool_context_overflow")`; return. Output tokens are untouched, so the original tool call reaches the client.
3. **Budget check** (`resume_max_tokens == "decrement"`): `remaining = request.max_tokens - generated_at_park`; if `remaining <= 0` → `_finish_parked(request, FINISHED_LENGTH_CAPPED)`; return; else `request.max_tokens = remaining`. (`"reset"`: leave it.)
4. `del _all_token_ids[num_prompt_tokens:]`; `_output_token_ids.clear()`.
5. **New list, not `extend`**: `request.prompt_token_ids = request.prompt_token_ids + list(entry.injection_tokens)`; `_all_token_ids.extend(...)`; `num_prompt_tokens = len(prompt_token_ids)`.
6. `block_hashes.clear(); update_block_hashes()`.
7. `_unpark(request)`; `status = WAITING`; `stop_reason = None`; `_req_output_tokens[req_id] = []`; `self.waiting.prepend_request(request)`; `record_event(QUEUED)` if logging.
8. Deferred client output (parity with the hit path): `EngineCoreOutput(request_id, new_token_ids=tool_output_tokens, finish_reason=None)`.

**`_finish_parked(request, status, stop_reason=None)`**: `_unpark`; `request.stop_reason = stop_reason`; `self.finish_requests(req_id, status)` (frees, `finished_req_ids`); append deferred `EngineCoreOutput(new_token_ids=[], finish_reason=<derived>, stop_reason=stop_reason, events=take_events())`.

**h.** Drain `_deferred_outputs` at the top of `update_from_output` (after `outputs = defaultdict(list)`).

**i. `expire_tool_waits(now=None)`**: pop heap while head ≤ now, skipping stale entries; each expired → `_finish_parked(request, FINISHED_STOPPED, "tool_timeout")`. **`next_tool_deadline()`** peeks after discarding stale heads. Called first in `schedule()` (`364`).

**j. `finish_requests`** (`1949-2012`): the id-resolution step must include parked requests — they are in `self.requests` (so explicit ids resolve) and, for `request_ids=None`, iterate `self.requests.values()` (or union in `_parked_tool_waits`). Branch: `elif status == WAITING_FOR_TOOL: self._unpark(request)` and skip queue removal for it. `_free_request` (`2014-2030`): pop `_req_output_tokens` and `_pending_park` (fixes the accumulator leak).

**k. Counts:** `get_num_unfinished_requests` (`2044-2054`) = `len(waiting) + len(skipped_waiting) - num_waiting_for_streaming_input + len(running) + num_waiting_for_tool`. `has_runnable_requests()` = `get_num_unfinished_requests() - num_waiting_for_tool > 0 or has_finished_requests()`. `get_request_counts` (`1918-1920`) includes parked in the waiting count. `make_stats`: add `num_waiting_for_tool`.

**l.** `__init__`: warn/raise if `tool_cache is not None and self.connector is not None` (parking frees blocks without connector notification).

## Risks

- **Logprobs rejection is a behavior change** for the existing hit path (it silently misaligned before). Documented; placeholder logprobs are the follow-up.
- **List aliasing** of `prompt_token_ids` under `UniProcExecutor` — build a new list on resume.
- **Heap staleness** — lazy deletion; `next_tool_deadline` discards stale heads or the idle loop spins.
- **`clear_tool_cache` while parked** — keys vanish; requests time out normally; log it.
- **KV connector / disaggregated prefill** — unsupported; guard at init.
- **Custom schedulers** — parking degrades to worker-only cache with one warning.
- **Second tool call after resume** — works: accumulator reset; a later hit truncates to the new `num_prompt_tokens`.
- The existing hit path and `ToolProposer` are otherwise untouched.

## Ordered checklist

1. `request.py` — enum member.
2. `tool_cache.py` — entry fields, `upsert` kwargs/return, `make_key`, `register_inflight`, `get`/`get_by_name` contracts, `deadline_monotonic`.
3. `tool_speculator.py` + `arg_utils.py` — four config fields + validation.
4. `protocol.py` — payload fields + finite/≥0 validators.
5. `chat_completion/serving.py` — logprobs rejection when tool speculation is on.
6. `tool_proposer.py` — skip in-flight.
7. `interface.py` — the four default methods.
8. `scheduler.py` — items a–l.
9. `core.py` — ctor kwargs, `collective_rpc` via interface, `has_runnable_work`, timed idle wait, poll-loop condition.
10. Tests (below); full `pytest tests/v1/core/test_scheduler.py` for regressions.

## Verification

### GPU-free scheduler unit tests — `tests/v1/core/test_tool_parking.py`
Model on `test_stop_via_update_from_output` (`tests/v1/core/test_scheduler.py:334-425`), `test_abort_request_waiting_for_remote_kvs` (`3739-3765`). Extend `create_scheduler` (`tests/v1/core/utils.py:42-170`) with `**scheduler_kwargs`. Fakes: `FakeTokenizer`, `FakeToolParser` returning one `ToolCall`, `FakeToolCache(ToolCache)` with fixed `_tokenize` output. Requests with `stop_token_ids=[EOM]`, scheduler `eom_token_id=EOM`.

Cases: park on in-flight (status, **in no queue**, in `self.requests`, `num_waiting_for_tool==1`, **`get_num_unfinished_requests()==1`**, `has_runnable_requests()==False`, KV freed, output `finish_reason is None`); resume (prompt == orig + injection, `num_computed_tokens==0`, block hashes consistent, at **front** of `waiting`, deferred `tool_output_tokens` output, next `schedule()` emits it in `scheduled_new_reqs`); **context overflow at resume** → finished `stop_reason=="tool_context_overflow"`, output tokens intact; **`decrement` with EOM on the final allowed token** → `FINISHED_LENGTH_CAPPED` at resume; `reset` leaves `max_tokens`; timeout via `expire_tool_waits(now=deadline+1)` → `stop_reason=="tool_timeout"`, in `finished_req_ids`; deadline = registration monotonic + `max(0, est − elapsed)` capped by `max_tool_wait_s`, `estimated_duration_s=0.0` honored as zero; abort while parked by id **and** by `finish_requests(None)` (shutdown path) → indices clean, abort output emitted; late result after timeout → plain upsert; resume-then-expire no double-finish; two waiters on one key; executed-entry hit unchanged; `park_on_miss=True`; `get_by_name` ignores in-flight; `has_runnable_requests` False when only parked, True once a runnable request exists; a scheduler subclass without `update_tool_cache` → `EngineCore` warns and continues.

### End-to-end on gpt-oss-20b — extend `tests/test_tool_cache_match.py` (via `tests/run-match-test.bash`)
- **Phase 4 (park + resume):** POST `{tool_executed:false, estimated_duration_s:30, elapsed_s:0}`; start `run_prompt` as a task; after ~3 s assert `not task.done()`; POST the executed entry; `await asyncio.wait_for(task, 60)`; assert `rounds == 0` and `check_grounded`.
- **Phase 5 (timeout):** in-flight with `estimated_duration_s: 3`; assert completion in ~3–8 s and `choices[0].stop_reason == "tool_timeout"`; run once with `tool_choice="auto"` (expect `finish_reason=="tool_calls"`) and once with a **named** tool choice (expect `"stop"`); tool call present in both.
- **Phase 6 (logprobs):** a chat request with `logprobs=True` → HTTP 400, both streaming and non-streaming.
- Server logs: `num_waiting_for_tool` returns to 0; no `HarmonyError`; engine idles (no 1 kHz poll) while a request is parked.
