"""torch.compile-safe entry point of the DV predictor step.

The step is a custom op, so Dynamo never traces its Python (pass counters, prediction
dicts) into the graph: it runs on every forward that is not replayed from a CUDA graph,
and is a no-op while a graph is being captured.
"""

import torch

from vllm.distributed.eplb import dv_predictor
from vllm.utils.torch_utils import direct_register_custom_op


def _moeinf_dv_step(
    h_resid: torch.Tensor, moe_input: torch.Tensor, layer_idx: int
) -> None:
    harness = dv_predictor.get_dv_harness()
    if harness is not None and not torch.cuda.is_current_stream_capturing():
        harness.step(layer_idx, h_resid, moe_input)


def _moeinf_dv_step_fake(
    h_resid: torch.Tensor, moe_input: torch.Tensor, layer_idx: int
) -> None:
    return None


# moe_input is declared mutated (it is never written) so the op is not dead-code
# eliminated and stays ordered before the MoE layer that consumes moe_input.
direct_register_custom_op(
    op_name="moeinf_dv_step",
    op_func=_moeinf_dv_step,
    mutates_args=["moe_input"],
    fake_impl=_moeinf_dv_step_fake,
)


def dv_step(
    layer: torch.nn.Module, h_resid: torch.Tensor, moe_input: torch.Tensor
) -> None:
    """Run the DV predictor for ``layer`` (no-op unless VLLM_DV_PREDICT=1)."""
    if dv_predictor.get_dv_harness() is not None and (
        getattr(layer, "dv_key", None) is not None
    ):
        torch.ops.vllm.moeinf_dv_step(h_resid, moe_input, layer.dv_key)
