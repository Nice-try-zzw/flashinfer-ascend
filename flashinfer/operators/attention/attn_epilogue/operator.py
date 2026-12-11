"""Logical contract for the BF16 and MXFP8 attention epilogue."""

from flashinfer.operators.definition import OperatorDefinition


OPERATOR = OperatorDefinition(
    name="attn_epilogue",
    domain="attention",
    op="attention.attn_epilogue",
    description=(
        "Attention epilogue for grouped attention outputs. Runs a grouped BF16 "
        "GEMM from the (T, NG * 8, 512) activation against BF16 WoA into NG * "
        "1024 columns, rounds to BF16 and quantizes that result to MXFP8, then "
        "runs the MXFP8 GEMM against WoB into 5120 columns. Returns the (T, "
        "5120) BF16 output."
    ),
)
