# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal

from vllm.config.utils import config

ToolInjectionMode = Literal["rollback", "append"]


@config
class ToolSpeculatorConfig:
    """Configuration for engine-side speculative tool calling.

    This is completely separate from SpeculativeConfig (spec decode).
    Tool speculation injects cached tool outputs at the scheduler level
    via prefill token injection -- no drafter or rejection sampler is used.
    """

    tool_call_parser: str | None = None
    """The name of the tool call parser to use for extracting tool calls
    from model output during tool speculation."""

    tool_stop_token_id: int | None = None
    """Token ID that marks the end of a tool call (EOM token). When this
    token is generated, the tool speculator checks the cache for a matching
    tool output."""

    num_speculative_tokens: int = 256
    """Maximum number of cached tokens to inject per scheduler step."""

    injection_mode: ToolInjectionMode = "rollback"
    """How cached tool output is injected into the request on a cache hit:

    - "rollback" (default): KV rollback. The model's decoded reasoning +
      tool call are discarded, the request is rolled back to the prompt,
      and the canonical ``[tool_call + tool_output]`` suffix (from the
      chat template) is re-prefilled. Aims to match the token distribution
      of a normal second request, at the cost of re-prefilling the suffix.
    - "append": no rollback. The model's decoded reasoning + tool call +
      EOM are kept and the cached tool-output tokens are appended after
      them, creating a prefill gap that the worker fills. Cheaper, but the
      KV state diverges from a clean second request."""
