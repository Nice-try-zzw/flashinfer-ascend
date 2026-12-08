"""Standalone acceptance entry for the private KV-B epilogue."""

from flashinfer.ascendc._runtime import native_admission
from flashinfer.operators.attention.glm_image2_mla_kv_epilogue.operator import KERNEL_ID_PREFIX, shape_contract
from flashinfer.runtime import current_hardware, get_global_registry


def admission(recipe, signature):
    reasons = native_admission(recipe, signature)
    if reasons:
        return reasons
    _, weight, q_projection, _, _, _, prefix_k, prefix_v, _, k, _ = signature.shapes
    problem = shape_contract(q_projection, weight, prefix_k or None, prefix_v or None)
    if problem:
        return (problem,)
    if k[0] != q_projection[0] + (prefix_k[0] if prefix_k else 0):
        return ("k and v must have T + P rows",)
    return ()


def run(kv_latent, weight_kv_b, q_projection, packed_a, cos, sin, prefix_k, prefix_v, *,
        out=None, backend=None, kernel_id=None):
    """Compute KV-B and complete the supplied Q/K/V buffers."""
    target = current_hardware().soc_model
    selected = KERNEL_ID_PREFIX + target
    if backend not in (None, "ascendc") or kernel_id not in (None, selected):
        raise ValueError("KV epilogue requires the matching Ascend C target")
    problem = shape_contract(
        q_projection.shape, weight_kv_b.shape,
        prefix_k.shape if prefix_k is not None else None,
        prefix_v.shape if prefix_v is not None else None,
    )
    if problem:
        raise ValueError(problem)
    tokens, heads, width = q_projection.shape
    prefix = 0 if prefix_k is None else prefix_k.shape[0]
    kv_shape = (tokens + prefix, heads, width)
    if out is None:
        out = (q_projection.new_empty(q_projection.shape),
               q_projection.new_empty(kv_shape), q_projection.new_empty(kv_shape))
    q, k, v = out
    if q.shape != q_projection.shape or k.shape != kv_shape or v.shape != kv_shape:
        raise ValueError("out must match the Q, K and V shapes")
    epilogue = get_global_registry().get(selected).runner.resolve()
    q.copy_(q_projection)
    epilogue(kv_latent, weight_kv_b, q, packed_a, cos, sin, prefix_k, prefix_v, q, k, v)
    return out
