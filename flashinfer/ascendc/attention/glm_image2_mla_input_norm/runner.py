"""Standalone native-package acceptance entry."""

from flashinfer.operators.attention.glm_image2_mla_input_norm.operator import KERNEL_ID_PREFIX
from flashinfer.runtime import current_hardware, get_global_registry


def run(hidden, residual, gamma, *, epsilon=1e-5, out=None, backend=None, kernel_id=None):
    target = KERNEL_ID_PREFIX + current_hardware().soc_model
    if backend not in (None, "ascendc") or kernel_id not in (None, target):
        raise ValueError("input normalization requires the matching Ascend C target")
    normalized = hidden.new_empty(hidden.shape) if out is None else out
    get_global_registry().get(target).runner.resolve()(hidden, residual, gamma, normalized, epsilon=epsilon)
    return normalized
