# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import get_args

from vllm.config.parallel import EPLBPolicyOption

from .abstract import AbstractEplbPolicy
from .default import DefaultEplbPolicy
from .min_move import MinMoveEplbPolicy

EPLB_POLICIES = {"default": DefaultEplbPolicy}

# Ensure that the EPLB_POLICIES keys match the EPLBPolicyOption values.
# NOTE: MinMoveEplbPolicy is intentionally NOT registered here -- it is the
# proactive controller's placement policy (imported directly), not a reactive
# EPLB config option, so it stays out of the EPLBPolicyOption-bound registry.
assert set(EPLB_POLICIES.keys()) == set(get_args(EPLBPolicyOption))

__all__ = [
    "AbstractEplbPolicy",
    "DefaultEplbPolicy",
    "EPLB_POLICIES",
    "MinMoveEplbPolicy",
]
