"""Private vector stage of the GLM-Image-2 attention prolog."""

from flashinfer.operators import OperatorDefinition

OP = "attention.glm_image2_mla_postprocess"
KERNEL_ID_PREFIX = "ascendc/attention/glm_image2_mla_postprocess/native/"
PACKED_KV_HEAD = 448
_CORE_DTYPES = ("bfloat16",) * 3 + ("float32",) * 2
DTYPE_SIGNATURES = tuple(
    _CORE_DTYPES + prefix + ("bfloat16",) * 3
    for prefix in (("none",) * 2, ("bfloat16",) * 2)
)

OPERATOR = OperatorDefinition(
    name="glm_image2_mla_postprocess",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.glm_image2_mla_postprocess.runner:run",
    description="Private GLM-Image-2 prolog stage for RoPE and expanded K/V cache writes.",
)
