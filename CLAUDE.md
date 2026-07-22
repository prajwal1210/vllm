# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This is a clone of the [vLLM](https://github.com/vllm-project/vllm) project used to implement **engine-side speculative tool calling**. The reference implementation lives in `../spec-vllm` (older vLLM fork).

## Development Workflow

See [AGENTS.md](AGENTS.md) for full environment setup, dependency installation, testing, and linting instructions. Key reminders:

- **Always use `uv` and `.venv/bin/python`** — never bare `pip` or system Python.
- Build (Python-only): `VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto`
- Run a test: `.venv/bin/python -m pytest tests/path/to/test.py -v`
- Lint: `pre-commit run --all-files`
- Type check: `pre-commit run mypy-3.10 --all-files --hook-stage manual`

## Architecture Overview (V1 Engine)

vLLM V1 is the current default engine. The legacy V0 engine exists in `vllm/engine/` but is not the focus of this work.

### Two-Process Architecture

The V1 engine runs as two processes communicating via ZMQ/msgpack:

1. **API Server Process** — FastAPI app (`vllm/entrypoints/openai/api_server.py`) owns:
   - `AsyncLLM` (`vllm/v1/engine/async_llm.py`) — the asyncio engine client
   - `InputProcessor` (`vllm/v1/engine/input_processor.py`) — tokenization, multimodal preprocessing → `EngineCoreRequest`
   - `OutputProcessor` (`vllm/v1/engine/output_processor.py`) — detokenization, stop conditions → `RequestOutput`
   - Tool/reasoning parsers run here as text post-processing

2. **EngineCore Process** (`vllm/v1/engine/core.py`) — the hot loop:
   ```
   Scheduler.schedule() → Executor.execute_model() → Scheduler.update_from_outputs()
   ```
   Owns the `Scheduler`, `Executor`, `StructuredOutputManager`, and `KVCacheManager`.

Communication: `EngineCoreClient` (`core_client.py`) has `InprocClient`, `SyncMPClient`, and `AsyncMPClient` variants.

### Scheduler (`vllm/v1/core/sched/`)

- `scheduler.py` — Main scheduler: manages `waiting`/`running` queues, KV block allocation, chunked prefill, spec decode lookahead. Returns `SchedulerOutput`.
- `async_scheduler.py` — Subclass for async scheduling (runs one step ahead of worker).
- `utils.py` — `check_stop()` and helper logic.
- `output.py` — `SchedulerOutput`, `NewRequestData`, `CachedRequestData` dataclasses.

### Executor → Worker → ModelRunner

- **Executor** (`vllm/v1/executor/abstract.py`) — ABC with `MultiprocExecutor` (multi-GPU), `UniProcExecutor` (single GPU), `RayDistributedExecutor`. Calls `execute_model(scheduler_output)`.
- **GPUWorker** (`vllm/v1/worker/gpu_worker.py`) — One per GPU. Owns `GPUModelRunner`. Handles distributed init, memory profiling, KV cache setup.
- **GPUModelRunner** (`vllm/v1/worker/gpu_model_runner.py`) — The central execution unit. Builds attention metadata, runs model forward pass, manages CUDA graphs, instantiates spec decode proposers, runs sampler/rejection sampler.
- **InputBatch** (`vllm/v1/worker/gpu_input_batch.py`) — GPU-resident batch state, updated incrementally.

### Speculative Decoding (`vllm/v1/spec_decode/`)

All proposers are instantiated in `GPUModelRunner._init_spec_decode()` when `speculative_config` is set.

- **`eagle.py`** — `SpecDecodeBaseProposer` (base for all neural proposers) + `EagleProposer` (EAGLE/EAGLE3/MTP tree attention).
- **`draft_model.py`** — `DraftModelProposer` for independent draft models.
- **`medusa.py`** — `MedusaProposer` (parallel greedy heads on target hidden states).
- **`ngram_proposer.py`** — CPU n-gram prompt lookup (Numba JIT).
- **`ngram_proposer_gpu.py`** — GPU n-gram lookup (vectorized PyTorch).
- **`suffix_decoding.py`** — Snowflake Arctic suffix tree proposer.
- **`metadata.py`** — `SpecDecodeMetadata` (draft token IDs, indices, cumulative counts).
- **`metrics.py`** — Spec decode acceptance stats + Prometheus counters.

Verification: `RejectionSampler` (`vllm/v1/sample/rejection_sampler.py`) — Triton kernel comparing draft vs target probabilities.

**Execution flow**: proposer generates drafts → target model forward pass over all tokens → `SpecDecodeMetadata` selects logit positions → `RejectionSampler` accepts/rejects → scheduler updates with accepted tokens.

To add a new spec decode method: register in `SpeculativeConfig.SpeculativeMethod` (`vllm/config/speculative.py`), subclass a proposer in `vllm/v1/spec_decode/`, instantiate in `GPUModelRunner._init_spec_decode()`.

### Tool Calling (`vllm/tool_parsers/`)

Tool parsing is **streaming text post-processing** in the API server process, not constrained decoding:

- `abstract_tool_parser.py` — `ToolParser` base class. `adjust_request()` can inject JSON schema for forced tool choice. `extract_tool_calls_streaming()` parses model output → `ToolCall`/`DeltaToolCall`.
- ~35 model-specific parsers (Llama, Hermes, Mistral, DeepSeek, Qwen, etc.) because tool-call token formatting varies per model.
- `ToolParserManager` — registry mapping model names to parser classes.
- Invoked in `OpenAIServingChat` (`vllm/entrypoints/openai/chat_completion/serving.py`).

### Structured Outputs (`vllm/v1/structured_output/`)

- `StructuredOutputManager` — Engine-level. Produces grammar bitmasks to constrain sampling.
- Backends: xgrammar (default), outlines, lm-format-enforcer, guidance.
- Bitmasks applied in `GPUModelRunner.apply_grammar_bitmask()` before sampling.

### Configuration (`vllm/config/`)

Top-level: `VllmConfig` (`vllm.py`) aggregates all config objects. Key ones:
- `ModelConfig` — HF model, dtype, quantization, max_model_len
- `SchedulerConfig` — max_num_seqs, chunked_prefill, async_scheduling
- `SpeculativeConfig` (`speculative.py`) — method, num_speculative_tokens, draft model, rejection sampling
- `ParallelConfig` — TP, PP, DP sizes

### Request Lifecycle

```
HTTP Request → FastAPI → OpenAIServingChat
  → InputProcessor (tokenize) → EngineCoreRequest
  → ZMQ → EngineCoreProc:
      Scheduler.schedule() → SchedulerOutput
      Executor.execute_model() → ModelRunnerOutput
      Scheduler.update_from_outputs() → EngineCoreOutputs
  → ZMQ → OutputProcessor (detokenize) → RequestOutput
  → ToolParser (parse tool calls) → SSE stream
```

## Speculative Tool Calling (Our Feature)

Reference implementation in `../spec-vllm`. Core concept: a **ToolProposer** that uses a pre-populated in-memory cache of `(tool_name, params) → output` to speculatively inject tokens during decoding.

### Design (from reference impl)

- **ToolCache** (`tool_cache.py`) — Two-tier lookup: name-only (fast, fires when tool name ends) and full-key exact match (fires at end-of-message when params are known). Eagerly pre-tokenizes at upsert time.
- **ToolProposer** (`v1/spec_decode/tool_proposer.py`) — Proposes cached tool call/output tokens. Two-phase: (1) tool call tokens verified normally by rejection sampler, (2) tool output tokens bulk-accepted (`accept_all=True` bypass).
- **Chunked delivery** — Long tool outputs delivered across multiple decode steps.
- **Cache population** — Client POSTs to `/v1/cache-tool-output` → `collective_rpc` broadcasts to all workers.
- **Stop bypass** — Scheduler skips stop checks for cache-hit requests (otherwise EOM token would terminate generation before tool output injection).

### Key Integration Points to Port

1. `SpeculativeConfig` — new `"tool_speculator"` method + token ID config fields
2. `GPUModelRunner` — wire ToolProposer, plumb `accept_all` and `cache_hit_req_ids`
3. `SpecDecodeMetadata` — add `accept_all` tensor field
4. `RejectionSampler` Triton kernel — add `accept_all` bypass
5. `ModelRunnerOutput` — add `tool_cache_hit_req_ids`
6. `Scheduler.update_from_outputs()` / `check_stop()` — stop bypass for cache hits
7. API server — `/v1/cache-tool-output` endpoint
8. `GPUWorker` — `update_tool_cache()` RPC handler

### Known Issues in Reference Impl

- `core_client.py` uses undefined variable `entries_data` (bug)
- Token IDs hardcoded for `gpt-oss` model (44580, 200003, 200005) — needs generalization
- `propose()` signature differs from current vLLM (dropped `req_ids`, `num_prompt_tokens`)
- `propose_draft_token_ids()` return type changed (v2 returns just tokens, not tuple with cache_hit_req_ids)
