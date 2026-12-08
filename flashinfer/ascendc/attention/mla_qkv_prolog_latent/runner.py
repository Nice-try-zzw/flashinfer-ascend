"""Standalone acceptance entry for the private fused latent stage."""

from flashinfer.operators.attention.mla_qkv_prolog_latent.operator import KERNEL_ID_PREFIX
from flashinfer.runtime import current_hardware, get_global_registry


def run(hidden, weight_a, gamma_q, gamma_kv, *, eps_q=1e-6, eps_kv=1e-6,
        out=None, backend=None, kernel_id=None):
    target = current_hardware().soc_model
    target_kernel_id = KERNEL_ID_PREFIX + target
    if backend not in (None, "ascendc") or kernel_id not in (None, target_kernel_id):
        raise ValueError("latent stage requires the matching Ascend C target")
    if out is None:
        tokens = hidden.shape[0]
        out = tuple(hidden.new_empty((tokens, width)) for width in (1344, 768, 512))
    get_global_registry().get(target_kernel_id).runner(
        hidden, weight_a, gamma_q, gamma_kv, *out, eps_q=eps_q, eps_kv=eps_kv,
    )
    return out
