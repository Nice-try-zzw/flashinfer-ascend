"""Resolve the private stage by target. The prolog supplies its own Q/K/V buffers."""

from flashinfer.operators.attention.glm_image2_mla_postprocess.operator import KERNEL_ID_PREFIX
from flashinfer.runtime import current_hardware, get_global_registry


def get_runner(target_soc):
    return get_global_registry().get(KERNEL_ID_PREFIX + target_soc).runner


def run(q_projection, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, *,
        out=None, backend=None, kernel_id=None):
    """Standalone entry used by native package acceptance."""
    target = current_hardware().soc_model
    if backend not in (None, "ascendc") or kernel_id not in (None, KERNEL_ID_PREFIX + target):
        raise ValueError("postprocess requires the matching Ascend C target")
    postprocess = get_runner(target).resolve()
    if out is None:
        kv_shape = (q_projection.shape[0] + (0 if prefix_k is None else prefix_k.shape[0]), 20, 256)
        out = (q_projection.new_empty(q_projection.shape),
               q_projection.new_empty(kv_shape), q_projection.new_empty(kv_shape))
    q, k, v = out
    q.copy_(q_projection)
    postprocess(q, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, q, k, v)
    return out
