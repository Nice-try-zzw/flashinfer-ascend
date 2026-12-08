"""Private residual and input RMS normalization for the MLA QKV prolog."""

from flashinfer.operators import OperatorDefinition

OP = "attention.mla_qkv_prolog_input_norm"
KERNEL_ID_PREFIX = "ascendc/attention/mla_qkv_prolog_input_norm/native/"

OPERATOR = OperatorDefinition(
    name="mla_qkv_prolog_input_norm",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.mla_qkv_prolog_input_norm.runner:run",
    description="Normalize the FP32 residual sum and apply gamma after BF16 rounding.",
)
