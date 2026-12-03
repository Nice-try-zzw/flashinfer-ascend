"""Private residual and input RMS normalization for the GLM-Image-2 AR prolog."""

from flashinfer.operators import OperatorDefinition

OP = "attention.glm_image2_mla_input_norm"
KERNEL_ID_PREFIX = "ascendc/attention/glm_image2_mla_input_norm/native/"

OPERATOR = OperatorDefinition(
    name="glm_image2_mla_input_norm",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.glm_image2_mla_input_norm.runner:run",
    description="Normalize the FP32 residual sum and apply gamma after BF16 rounding.",
)
