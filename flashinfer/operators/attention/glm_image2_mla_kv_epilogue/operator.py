"""Private combined KV-B, rotary and cache stage of the GLM-Image-2 prolog."""

from flashinfer.operators import OperatorDefinition

OP = "attention.glm_image2_mla_kv_epilogue"
KERNEL_ID_PREFIX = "ascendc/attention/glm_image2_mla_kv_epilogue/catlass/"
_CORE_DTYPES = ("bfloat16",) * 4 + ("float32",) * 2
DTYPE_SIGNATURES = tuple(
    _CORE_DTYPES + prefix + ("bfloat16",) * 3
    for prefix in (("none",) * 2, ("bfloat16",) * 2)
)

OPERATOR = OperatorDefinition(
    name="glm_image2_mla_kv_epilogue",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.glm_image2_mla_kv_epilogue.runner:run",
    description="Private GLM-Image-2 stage for fused KV-B projection, RoPE and cache writes.",
)
