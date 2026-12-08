"""Resolve the private stage by target. The prolog supplies its own Q/K/V buffers."""

from flashinfer.operators.attention.glm_image2_mla_postprocess.operator import (
    KERNEL_ID_PREFIX, PACKED_KV_HEAD,
)
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import SUPPORTED_HEADS
from flashinfer.runtime import current_hardware, get_global_registry


def get_runner(target_soc):
    return get_global_registry().get(KERNEL_ID_PREFIX + target_soc).runner


def run(q_projection, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, *,
        out=None, backend=None, kernel_id=None):
    """Standalone entry used by native package acceptance."""
    target = current_hardware().soc_model
    if backend not in (None, "ascendc") or kernel_id not in (None, KERNEL_ID_PREFIX + target):
        raise ValueError("postprocess requires the matching Ascend C target")
    if (q_projection.ndim != 3 or q_projection.shape[1] not in SUPPORTED_HEADS
            or q_projection.shape[2] != 256):
        raise ValueError("q_projection must have shape (T, H, 256) for a supported head count")
    tokens, heads, width = q_projection.shape
    if packed_kv.shape != (tokens, heads * PACKED_KV_HEAD):
        raise ValueError("packed_kv must have shape (T, H * 448)")
    if (prefix_k is None) != (prefix_v is None):
        raise ValueError("prefix_k and prefix_v must be supplied together")
    if prefix_k is not None and (prefix_k.shape[1:] != (heads, width) or prefix_v.shape != prefix_k.shape):
        raise ValueError("prefix_k and prefix_v must have matching shape (P, H, 256)")
    prefix = 0 if prefix_k is None else prefix_k.shape[0]
    kv_shape = (tokens + prefix, heads, width)
    if out is None:
        out = (q_projection.new_empty(q_projection.shape),
               q_projection.new_empty(kv_shape), q_projection.new_empty(kv_shape))
    q, k, v = out
    if q.shape != q_projection.shape or k.shape != kv_shape or v.shape != kv_shape:
        raise ValueError("out must match the Q, K and V shapes")
    postprocess = get_runner(target).resolve()
    q.copy_(q_projection)
    postprocess(q, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, q, k, v)
    return out
