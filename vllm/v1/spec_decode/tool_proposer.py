# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ToolProposer: spec-dec proposer for tool name hit speculation.

When the model generates a tool name that matches a cached entry,
proposes the remaining tool call tokens (args portion) as draft tokens.
These go through normal rejection sampling — no accept_all bypass.

If accepted, the model fast-forwards through the tool call args + EOM,
which then triggers the scheduler's full-key cache lookup and prefill
injection of tool output tokens.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.tool_cache import ToolCache

logger = init_logger(__name__)


class ToolProposer:

    def __init__(self, vllm_config: VllmConfig):
        spec_cfg = vllm_config.speculative_config
        assert spec_cfg is not None

        # Tokenizer for decoding tool names from token IDs.
        from vllm.transformers_utils.tokenizer import get_tokenizer
        self.tokenizer = get_tokenizer(
            vllm_config.model_config.tokenizer,
            tokenizer_mode=vllm_config.model_config.tokenizer_mode,
            trust_remote_code=vllm_config.model_config.trust_remote_code,
        )

        # Own ToolCache for name-only lookup.
        self.tool_cache = ToolCache(
            tokenizer=self.tokenizer,
            model_name=vllm_config.model_config.model,
            tool_stop_token_id=spec_cfg.tool_stop_token_id,
        )

        # Token IDs for detecting tool call boundaries.
        self.tool_start_token_id: int = (
            spec_cfg.tool_start_token_id
            if spec_cfg.tool_start_token_id is not None
            else 44580  # gpt-oss default
        )
        self.tool_name_end_token_ids: list[int] = (
            spec_cfg.tool_name_end_token_ids
            if spec_cfg.tool_name_end_token_ids is not None
            else [200003, 200005]  # gpt-oss defaults
        )
        if spec_cfg.tool_start_token_id is None:
            logger.warning(
                "tool_start_token_id not set; defaulting to 44580 (gpt-oss).")
        if spec_cfg.tool_name_end_token_ids is None:
            logger.warning(
                "tool_name_end_token_ids not set; "
                "defaulting to [200003, 200005] (gpt-oss).")

        self._trigger_token_ids: set[int] = set(self.tool_name_end_token_ids)

        logger.info("ToolProposer initialized: "
                     "start_token=%d, name_end_tokens=%s",
                     self.tool_start_token_id,
                     self.tool_name_end_token_ids)

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        """No model to load — proposals come from cache."""
        pass

    # ---- Cache management (called via collective_rpc) ----

    def update_tool_cache(
        self, entries: list[dict[str, Any]]
    ) -> None:
        for entry in entries:
            self.tool_cache.upsert(
                name=entry["name"],
                params=entry.get("params"),
                output=entry["output"],
                client_id=entry.get("client_id"),
            )

    def clear_tool_cache(self) -> None:
        self.tool_cache.clear()

    # ---- Proposal logic ----

    def _propose_tool_call_speculation(
        self, req_id: str, current_seq: list[int],
    ) -> list[int] | None:
        """Speculate tool call args based on tool name match.

        Scans backwards in the current sequence for the tool_start_token,
        extracts the tool name, looks up the cache by name. On hit,
        returns tool_call_tokens (capped at max_proposal_len).
        """
        lookback_window = 20
        search_seq = current_seq[-lookback_window:]

        start_pos = -1
        for i in range(len(search_seq) - 1, -1, -1):
            if search_seq[i] == self.tool_start_token_id:
                start_pos = i
                break
        if start_pos == -1:
            return None

        # Tool name tokens are between start and the last token
        # (which is the name_end_token that triggered this call).
        tool_name_tokens = search_seq[start_pos + 1:-1]
        if not tool_name_tokens:
            return None

        tool_name_str = self.tokenizer.decode(
            tool_name_tokens).strip().replace(".", "").replace(" ", "")

        cached_entry = self.tool_cache.get_by_name(tool_name_str)
        if cached_entry and cached_entry.tool_call_tokens:
            proposal = list(cached_entry.tool_call_tokens)
            logger.debug(
                "PROPOSE tool_call req=%s tool=%s num_tokens=%d",
                req_id, tool_name_str, len(proposal))
            return proposal

        logger.debug("Cache miss for tool name: %s", tool_name_str)
        return None

    def propose(
        self,
        sampled_token_ids: list[list[int]],
        req_ids: list[str],
        num_tokens_no_spec: np.ndarray,
        token_ids_cpu: np.ndarray,
        num_prompt_tokens: np.ndarray,
        spec_decode_unsupported_reqs: set[str],
    ) -> list[list[int]]:
        """Propose draft tokens for each request in the batch.

        Only proposes when the last sampled token is a tool_name_end_token.
        Returns a list of draft token lists (empty list = no proposal).
        """
        # Fast path: check if any trigger tokens are in the batch.
        has_trigger = False
        for sampled_ids in sampled_token_ids:
            if sampled_ids and sampled_ids[-1] in self._trigger_token_ids:
                has_trigger = True
                break
        if not has_trigger:
            return [[] for _ in sampled_token_ids]

        draft_token_ids: list[list[int]] = []

        for i, sampled_ids in enumerate(sampled_token_ids):
            if not sampled_ids:
                draft_token_ids.append([])
                continue

            req_id = req_ids[i]
            if req_id in spec_decode_unsupported_reqs:
                draft_token_ids.append([])
                continue

            last_token_id = sampled_ids[-1]

            if last_token_id in self._trigger_token_ids:
                # Build the current sequence from token_ids_cpu.
                req_num_prompt = int(num_prompt_tokens[i])
                seq_len = int(num_tokens_no_spec[i])
                current_seq = token_ids_cpu[
                    i, req_num_prompt:seq_len].tolist()

                proposal = self._propose_tool_call_speculation(
                    req_id, current_seq)
                if proposal:
                    draft_token_ids.append(proposal)
                    continue

            draft_token_ids.append([])

        return draft_token_ids
