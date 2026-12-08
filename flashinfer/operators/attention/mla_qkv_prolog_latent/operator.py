"""Private fused stage for the MLA QKV Prolog A projection and latent RMSNorm."""

from flashinfer.operators import OperatorDefinition
from flashinfer.operators.attention.mla_qkv_prolog.operator import MAX_TOKENS

OP = "attention.mla_qkv_prolog_latent"
KERNEL_ID_PREFIX = "ascendc/attention/mla_qkv_prolog_latent/catlass/"
MAX_FUSED_TOKENS = MAX_TOKENS

OPERATOR = OperatorDefinition(
    name="mla_qkv_prolog_latent",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.mla_qkv_prolog_latent.runner:run",
    description="Private CATLASS A projection and two latent RMSNorm outputs for MLA QKV Prolog.",
)
