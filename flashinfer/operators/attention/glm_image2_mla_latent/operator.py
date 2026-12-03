"""Private fused stage for the GLM-Image-2 A projection and latent RMSNorm."""

from flashinfer.operators import OperatorDefinition
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import MAX_TOKENS

OP = "attention.glm_image2_mla_latent"
KERNEL_ID_PREFIX = "ascendc/attention/glm_image2_mla_latent/catlass/"
MAX_FUSED_TOKENS = MAX_TOKENS

OPERATOR = OperatorDefinition(
    name="glm_image2_mla_latent",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.glm_image2_mla_latent.runner:run",
    description="Private CATLASS A projection and two latent RMSNorm outputs for GLM-Image-2.",
)
