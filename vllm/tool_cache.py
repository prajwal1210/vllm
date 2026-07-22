# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-memory cache for speculative tool output injection."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterable

from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    import orjson
except ImportError:
    orjson = None


def _json_default(value: Any) -> str:
    """Fallback serializer for otherwise unsupported parameter values."""
    return repr(value)


def _normalize_params(params: dict[str, Any]) -> str:
    """Get a consistent JSON representation of the params dict."""
    if orjson is not None:
        return orjson.dumps(
            params,
            option=orjson.OPT_SORT_KEYS,
            default=_json_default,
        ).decode("utf-8")
    return json.dumps(
        params, sort_keys=True, separators=(",", ":"), default=_json_default
    )


def _weather_tool_key(name: str, params: dict[str, Any]) -> str:
    """Key function matching GetWeatherTool.key() from tools.py.

    Normalizes location by stripping state/country suffix so that
    "Livermore, CA" and "Livermore" match the same cache entry.
    """
    params = dict(params)
    if "location" in params and "," in str(params["location"]):
        params["location"] = str(params["location"]).split(",")[0]
    args_items = sorted(params.items())
    args_str = ",".join(f"{k}={v}" for k, v in args_items)
    return f"{name}({args_str})"


_TOOL_KEY_FUNCTIONS: dict[str, Any] = {
    "get_current_conditions": _weather_tool_key,
}


def _build_cache_key(name: str, params: dict[str, Any]) -> str:
    key_fn = _TOOL_KEY_FUNCTIONS.get(name)
    digest = hashlib.blake2s()
    if key_fn:
        digest.update(key_fn(name, params).encode("utf-8"))
    else:
        digest.update(name.encode("utf-8"))
        digest.update(b":")
        digest.update(_normalize_params(params).encode("utf-8"))
    return digest.hexdigest()


def _get_system_prompt_prefix_length(
    tokens: list[int], stop_token_id: int
) -> int:
    """Find the prefix length up to and including the stop token."""
    for i, token_id in enumerate(tokens):
        if token_id == stop_token_id:
            return i + 1
    logger.warning(
        "Stop token %d not found in tokens during prefix stripping.",
        stop_token_id,
    )
    return 0


def _tokenize_tool_output_gpt_oss(
    name: str,
    params: dict[str, Any],
    output: Any,
    tokenizer: Any,
    tool_stop_token_id: int | None,
) -> tuple[list[int], list[int], list[int]] | None:
    """Tokenize tool output for gpt-oss models using apply_chat_template.

    Returns (post_eom_tokens, injection_tokens, tool_call_tokens) where:
    - post_eom_tokens: tokens after EOM/stop token only.
    - injection_tokens: full [tool_call + tool_output] suffix matching
      baseline's second call format (system prefix stripped).
    - tool_call_tokens: args portion of the tool call (after tool name
      end token, before EOM). Used by ToolProposer for name-only hits.
    """
    assistant_message = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "0",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": params,
                },
            }
        ],
    }
    tool_message = {
        "role": "tool",
        "content": output,
        "tool_call_id": "0",
        "name": name,
    }

    full_tokens = tokenizer.apply_chat_template(
        [assistant_message, tool_message],
        tokenize=True,
        add_generation_prompt=True,
    )

    # Strip system prefix to get injection_tokens matching baseline.
    # System prefix ends at first <|end|>(200007), then skip
    # <|start|>(200006) + assistant(173781).
    end_token_id = 200007
    start_token_id = 200006
    asst_token_id = 173781
    injection_tokens = full_tokens  # fallback
    for i, tid in enumerate(full_tokens):
        if tid == end_token_id:
            skip = i + 1
            if (skip < len(full_tokens)
                    and full_tokens[skip] == start_token_id):
                skip += 1
            if (skip < len(full_tokens)
                    and full_tokens[skip] == asst_token_id):
                skip += 1
            injection_tokens = full_tokens[skip:]
            break

    # Post-EOM tokens (everything after the stop/call token).
    stop_id = tool_stop_token_id if tool_stop_token_id is not None else 200012
    prefix_len = _get_system_prompt_prefix_length(full_tokens, stop_id)
    post_eom_tokens = full_tokens[prefix_len:]

    # Build tool_call_tokens matching the model's autoregressive format.
    # The model generates pretty-printed JSON with 2-space indent:
    #   json <|message|> {\n  "key": "value",\n  "key2": "value2"\n}
    # We tokenize: "json" + <|message|> + json.dumps(indent=2)
    json_msg_token = 4108   # "json"
    message_token = 200008  # <|message|>
    args_text = json.dumps(params, indent=2)
    args_tokens = tokenizer.encode(args_text)
    tool_call_tokens = [json_msg_token, message_token] + args_tokens

    logger.debug("injection_tokens (%d), post_eom (%d), "
                 "tool_call (%d): %s",
                 len(injection_tokens), len(post_eom_tokens),
                 len(tool_call_tokens),
                 tokenizer.decode(injection_tokens,
                                  skip_special_tokens=False))
    return post_eom_tokens, injection_tokens, tool_call_tokens


@dataclass(slots=True)
class ToolCacheEntry:
    name: str
    params: dict[str, Any]
    output: Any
    tool_output_tokens: list[int] | None = None
    # Full [tool_call + tool_output] suffix matching baseline's
    # second call (after stripping system prefix from template).
    injection_tokens: list[int] | None = None
    # Args portion of the tool call (after tool name end token,
    # before EOM). Used by ToolProposer for name-only cache hits.
    tool_call_tokens: list[int] | None = None


class ToolCache:
    """In-memory cache for tool call outputs with eager tokenization.

    Entries are keyed by blake2s(name + ":" + sorted_json(params)) for exact
    matching. Tokenization happens at upsert time to avoid latency during
    inference.
    """

    def __init__(
        self,
        tokenizer: Any | None = None,
        model_name: str | None = None,
        tool_stop_token_id: int | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._model_name = model_name or ""
        self._tool_stop_token_id = tool_stop_token_id
        self._entries: dict[str, ToolCacheEntry] = {}
        self._name_entries: dict[str, ToolCacheEntry] = {}
        self._client_keys: dict[str, set[str]] = {}
        self._lock = Lock()

        # Cache hit/miss counters
        self.name_hits = 0
        self.name_misses = 0
        self.full_hits = 0
        self.full_misses = 0

    def _tokenize(
        self, name: str, params: dict[str, Any], output: Any
    ) -> tuple[list[int] | None, list[int] | None, list[int] | None]:
        if self._tokenizer is None:
            return None, None, None
        result = _tokenize_tool_output_gpt_oss(
            name, params, output, self._tokenizer, self._tool_stop_token_id
        )
        if result is None:
            return None, None, None
        return result  # (post_eom_tokens, injection_tokens, tool_call_tokens)

    def upsert(
        self,
        *,
        name: str,
        params: dict[str, Any] | None = None,
        output: Any,
        client_id: str | None = None,
    ) -> None:
        params_dict = dict(params or {})
        post_eom, injection, tool_call = self._tokenize(
            name, params_dict, output)
        entry = ToolCacheEntry(
            name=name,
            params=params_dict,
            output=output,
            tool_output_tokens=post_eom,
            injection_tokens=injection,
            tool_call_tokens=tool_call,
        )
        cache_key = _build_cache_key(name, params_dict)
        with self._lock:
            self._entries[cache_key] = entry
            self._name_entries[name] = entry
            if client_id:
                self._client_keys.setdefault(client_id, set()).add(
                    cache_key)

    def bulk_upsert(self, entries: Iterable[ToolCacheEntry]) -> None:
        with self._lock:
            for entry in entries:
                params_dict = dict(entry.params or {})
                cache_key = _build_cache_key(entry.name, params_dict)
                self._entries[cache_key] = ToolCacheEntry(
                    name=entry.name,
                    params=params_dict,
                    output=entry.output,
                    tool_output_tokens=entry.tool_output_tokens,
                )

    def get(
        self, name: str, params: dict[str, Any] | None = None,
        client_id: str | None = None,
    ) -> ToolCacheEntry | None:
        params_dict = dict(params or {})
        cache_key = _build_cache_key(name, params_dict)
        with self._lock:
            entry = self._entries.get(cache_key)
        if entry is not None:
            self.full_hits += 1
        else:
            self.full_misses += 1
        total = self.full_hits + self.full_misses
        if total > 0 and total % 10 == 0:
            logger.info("ToolCache full-key stats: hits=%d misses=%d "
                        "rate=%.1f%%", self.full_hits, self.full_misses,
                        100.0 * self.full_hits / total)
        return entry

    def get_by_name(self, name: str) -> ToolCacheEntry | None:
        """Name-only lookup for ToolProposer speculation."""
        with self._lock:
            entry = self._name_entries.get(name)
        if entry is not None:
            self.name_hits += 1
        else:
            self.name_misses += 1
        total = self.name_hits + self.name_misses
        if total > 0 and total % 10 == 0:
            logger.info("ToolCache name-key stats: hits=%d misses=%d "
                        "rate=%.1f%%", self.name_hits, self.name_misses,
                        100.0 * self.name_hits / total)
        return entry

    def clear(self, client_id: str | None = None) -> None:
        with self._lock:
            if client_id is None:
                self._entries.clear()
                self._name_entries.clear()
                self._client_keys.clear()
            elif client_id in self._client_keys:
                for key in self._client_keys[client_id]:
                    self._entries.pop(key, None)
                del self._client_keys[client_id]
        # Don't reset counters on clear — accumulate across full run.

    def delete(
        self, name: str, params: dict[str, Any] | None = None,
    ) -> None:
        params_dict = dict(params or {})
        cache_key = _build_cache_key(name, params_dict)
        with self._lock:
            self._entries.pop(cache_key, None)
