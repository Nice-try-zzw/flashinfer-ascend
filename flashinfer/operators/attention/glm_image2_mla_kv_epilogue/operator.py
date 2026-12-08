"""Private combined KV-B, rotary and cache stage of the GLM-Image-2 prolog."""

from flashinfer.operators import OperatorDefinition
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import MAX_TOKENS, SUPPORTED_HEADS

OP = "attention.glm_image2_mla_kv_epilogue"
KERNEL_ID_PREFIX = "ascendc/attention/glm_image2_mla_kv_epilogue/catlass/"
PACKED_KV_HEAD = 448
_CORE_DTYPES = ("bfloat16",) * 4 + ("float32",) * 2
DTYPE_SIGNATURES = tuple(
    _CORE_DTYPES + prefix + ("bfloat16",) * 3
    for prefix in (("none",) * 2, ("bfloat16",) * 2)
)


def shape_contract(q_projection, weight_kv_b, prefix_k, prefix_v):
    if len(q_projection) != 3 or q_projection[1] not in SUPPORTED_HEADS or q_projection[2] != 256:
        return f"q_projection must have shape [T, H, 256] with H in {SUPPORTED_HEADS}"
    heads = q_projection[1]
    if weight_kv_b != (heads * PACKED_KV_HEAD, 512):
        return "weight_kv_b must have shape [H*448, 512]"
    if (prefix_k is None) != (prefix_v is None):
        return "prefix_k and prefix_v must be supplied together"
    if prefix_k is not None and (
        prefix_k[1:] != (heads, 256) or prefix_v != prefix_k or not 1 <= prefix_k[0] <= MAX_TOKENS
    ):
        return f"prefix_k and prefix_v must match [P, H, 256] with P in [1, {MAX_TOKENS}]"
    return None


OPERATOR = OperatorDefinition(
    name="glm_image2_mla_kv_epilogue",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.glm_image2_mla_kv_epilogue.runner:run",
    description="Private GLM-Image-2 stage for fused KV-B projection, RoPE and cache writes.",
)
