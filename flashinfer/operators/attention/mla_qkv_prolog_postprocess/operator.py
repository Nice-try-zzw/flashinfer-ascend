"""Private vector stage of the MLA QKV prolog."""

from flashinfer.operators import OperatorDefinition

OP = "attention.mla_qkv_prolog_postprocess"
KERNEL_ID_PREFIX = "ascendc/attention/mla_qkv_prolog_postprocess/native/"
PACKED_KV_HEAD = 448
_CORE_DTYPES = ("bfloat16",) * 3 + ("float32",) * 2
DTYPE_SIGNATURES = tuple(
    _CORE_DTYPES + prefix + ("bfloat16",) * 3
    for prefix in (("none",) * 2, ("bfloat16",) * 2)
)

OPERATOR = OperatorDefinition(
    name="mla_qkv_prolog_postprocess",
    domain="attention",
    op=OP,
    public_entry="flashinfer.ascendc.attention.mla_qkv_prolog_postprocess.runner:run",
    description="Private MLA QKV prolog stage for RoPE and expanded K/V cache writes.",
)
