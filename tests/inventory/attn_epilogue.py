"""Reviewed catalog entry for the Ascend950 BF16/MXFP8 attention epilogue."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/attn_epilogue/Ascend950",
        CapabilitySpec(
            op="attention.attn_epilogue",
            dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu"),
            soc_models=("Ascend950",),
            physical_layouts=("ND",),
            specializations=(("tensor_contract", ("supported",)),),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "attention.attn_epilogue",
            dtypes=(
                "bfloat16", "bfloat16", "float8_e4m3fn", "float8_e8m0fnu",
            ),
            shapes=((96, 64, 512), (8192, 4096), (5120, 8192), (5120, 256)),
            physical_layouts=("ND",) * 4,
            specializations=(("tensor_contract", "supported"),),
        ),
    ),
)
