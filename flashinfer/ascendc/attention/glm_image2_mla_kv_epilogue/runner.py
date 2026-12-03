"""Standalone acceptance entry for the private KV-B epilogue."""

from flashinfer.operators.attention.glm_image2_mla_kv_epilogue.operator import KERNEL_ID_PREFIX
from flashinfer.runtime import current_hardware, get_global_registry


def run(kv_latent, weight_kv_b, q_projection, packed_a, cos, sin, prefix_k, prefix_v, *,
        out=None, backend=None, kernel_id=None):
    """Compute KV-B and complete the supplied Q/K/V buffers."""
    target = current_hardware().soc_model
    selected = KERNEL_ID_PREFIX + target
    if backend not in (None, "ascendc") or kernel_id not in (None, selected):
        raise ValueError("KV epilogue requires the matching Ascend C target")
    epilogue = get_global_registry().get(selected).runner.resolve()
    if out is None:
        prefix = 0 if prefix_k is None else prefix_k.shape[0]
        kv_shape = (q_projection.shape[0] + prefix, 20, 256)
        out = (q_projection.new_empty(q_projection.shape),
               q_projection.new_empty(kv_shape), q_projection.new_empty(kv_shape))
    q, k, v = out
    q.copy_(q_projection)
    epilogue(kv_latent, weight_kv_b, q, packed_a, cos, sin, prefix_k, prefix_v, q, k, v)
    return out
