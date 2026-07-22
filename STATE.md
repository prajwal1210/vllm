# Speculative Tool Calling — Implementation State

## Status: Working (with sync scheduling)

Prefill injection works correctly with sync scheduling (auto-disabled when
`tool_speculator_config` is set). The model receives cached tool output tokens,
prefills them, and continues generating a text response in a single request
without client round-trips.

Verified: 3/3 runs pass deterministically at temperature=0.

## How It Works

1. Client POSTs tool outputs to `/v1/cache-tool-output` → `ToolCache` stores
   pre-tokenized `(tool_name, params) → output` mappings.
2. Model generates a tool call ending with the EOM token (`<|call|>`, 200012).
3. Scheduler detects EOM in `_update_request_with_output()`, parses the tool
   call, looks up `ToolCache`.
4. On cache hit: 44 cached tool-output tokens are appended to the request,
   stop is suppressed, `_pending_injections` is set.
5. Next `schedule()` sees a 44-token gap (`num_tokens - num_computed = 44`)
   and plans a prefill chunk.
6. Worker writes `all_token_ids` to `token_ids_cpu` for the prefill positions.
7. Model prefills the 44 tokens and resumes decoding — generates the final
   text answer (e.g. "45 °F in Dallas").

## Architecture: Prefill Injection (Option D from prior analysis)

We chose to bypass the spec decode infrastructure entirely. The ToolCache is
not a "drafter" — it's a post-processing step that injects known-good tokens
directly into the request's token stream. No `_draft_token_ids`, no rejection
sampler, no scheduler trimming. `speculative_config` stays `None`; a separate
`ToolSpeculatorConfig` carries the tool-speculation-specific settings.

This avoids all the issues documented in the prior analysis (empty draft
acceptance, GPU scatter timing, batch queue shape assertions, etc.).

## Key Files

| File | Role |
|------|------|
| `vllm/config/tool_speculator.py` | `ToolSpeculatorConfig` — separate from `SpeculativeConfig` |
| `vllm/tool_cache.py` | In-memory cache with blake2s keys, eager tokenization |
| `vllm/v1/core/sched/scheduler.py` | EOM detection, `_try_inject_tool_output()`, `_pending_injections` |
| `vllm/v1/core/sched/async_scheduler.py` | Unmodified — async scheduling auto-disabled |
| `vllm/v1/core/sched/output.py` | `injected_token_ids` field on `SchedulerOutput` |
| `vllm/v1/worker/gpu_model_runner.py` | Writes injected tokens to `token_ids_cpu` |
| `vllm/v1/engine/core.py` | `ToolCache` init, tool tokenizer setup |
| `vllm/engine/arg_utils.py` | Parses `--speculative-config` JSON → `ToolSpeculatorConfig` |
| `vllm/entrypoints/openai/api_server.py` | `/v1/cache-tool-output` endpoint |
| `vllm/config/vllm.py` | Auto-disables async scheduling for tool speculation |

## Server Command

```bash
vllm serve openai/gpt-oss-20b \
  --enable-auto-tool-choice --tool-call-parser openai \
  --speculative-config '{"method": "tool_speculator", "tool_call_parser": "openai", "tool_stop_token_id": 200012}'
```

Cache population:
```bash
HOST="http://localhost:8000" bash /pscratch/sd/p/prajwal/SpecDec/spec-vllm/spec-api-test.bash
```

Test:
```bash
python examples/online_serving/openai_chat_completion_client_with_tools.py
```

## Async Scheduling Incompatibility

### Root Cause

With async scheduling and `batch_queue_size=2`, the engine pipeline is:

```
schedule(N)   → submit(N)           [returns immediately, queue not full]
schedule(N+1) → submit(N+1)         [queue full, now block and wait]
                wait(N) → update_from_output(N)   ← EOM detected HERE
```

Two steps are always in flight. When the EOM token is generated in step N, the
result is processed in `update_from_output(N)`. By that time, step N+1 has
**already been scheduled, submitted, and executed** on the GPU.

Step N+1 executed a decode with whatever token the model sampled after the EOM
(garbage — the model doesn't know about the tool output yet). This wrote KV
cache at position N+1 with wrong key/value vectors.

### Debugging Timeline

**Symptom**: With `temperature=0`, the model consistently generates a second
tool call after injection instead of text content. With `temperature=1`, it
sometimes works (randomness pushes past the corrupted KV).

**Key diagnostic**: Adding `Prefill input_ids` logging revealed the off-by-one:
```
Prefill input_ids (45 tokens), first 10: [200012, 200006, 44580, ...]
```
45 tokens instead of 44 — the EOM token (200012) was being re-prefilled.

**Cause traced**: In `async_scheduler.py`, the rewind logic
`request.num_computed_tokens -= num_stale_async_tokens` over-corrected,
reducing `num_computed` from 274 to 273 and including the already-computed EOM
in the prefill range.

**After fixing the rewind**: Prefill was correct (44 tokens, starting with
200006), but the model still generated a second tool call. The stale step N+1
had already written bad KV at position 274. Even though the prefill should
overwrite it, the KV cache block management (commit/hash) prevented clean
overwrite.

### Approaches Tried and Results

| Approach | Result |
|----------|--------|
| **Rewind `num_computed`** | Off-by-one: 45 tokens prefilled instead of 44, EOM re-processed with wrong attention |
| **Discard stale output only** (no rewind) | Prefill correct (44 tokens) but stale KV at position 274 persists — model still generates second tool call |
| **Dummy slot redirect** (`slot_mapping = -1`) | Redirect fires too late — step N+1 is submitted before step N's sampling runs. Redirect only affects step N+2 |
| **Auto-disable async scheduling** | Works perfectly — 3/3 at temp=0 |

### Why It Cannot Be Easily Resolved

The fundamental conflict: async scheduling's `batch_queue_size=2` submits GPU
work **ahead** of the scheduler's decision-making. Step N+1 is submitted to the
GPU executor before step N's sampling even runs. There is no hook between
"submit to executor" and "execute on GPU" where we could intercept.

```
Timeline:
  submit(N) ────── execute(N) ── sample(N) ── EOM detected!
  submit(N+1) ──── execute(N+1) ── [stale KV written, too late]
```

### Possible Future Paths

1. **Detect EOM inside the attention kernel** — modify reshape-and-cache to
   check for the EOM token and skip KV write. Very invasive, changes hot path.
2. **Use the original ToolProposer/spec-decode approach** — tokens proposed
   one-at-a-time through normal decode pipeline with `accept_all=True`. No
   prefill injection, no async conflict. But requires rejection sampler
   integration.
3. **KV cache rollback** — invalidate specific KV positions after the fact.
   Requires cache manager changes.
4. **`batch_queue_size=1`** when tool speculation active. Eliminates stale step
   but also eliminates async throughput benefit.
5. **Model-runner-side EOM detection** with execution barrier — after sampling,
   check for EOM and insert a sync point before the next execute_model.
   Possible but defeats the async pipelining benefit.

### Current Solution

Auto-disable async scheduling when `tool_speculator_config` is set
(`vllm/config/vllm.py`). This is correct and incurs minimal performance cost
for the tool-calling use case (latency-bound, not throughput-bound).

## Remaining Work

- [ ] Clean up debug logging throughout the codebase
- [ ] Handle `finish_reason` — currently reports `tool_calls` even when
      injection resolved the call and the response has content
- [ ] Streaming support — injected tokens contain special format tokens
      (`<|start|>assistant<|channel|>commentary`) that cause
      "Unknown role: assistantcommentary" error when streamed with
      `skip_special_tokens=True`
- [ ] Test with multiple concurrent requests
- [ ] Test with tools that have no cache hit (should fall through normally)
- [ ] Generalize beyond gpt-oss (token IDs and chat template handling)
- [x] Remove dead code: EOM detection + dummy slot redirect in model runner
- [x] Revert async_scheduler.py and request.py to upstream (no async workarounds)
