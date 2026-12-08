"""Reviewed A3 MLA decode epilogue capability and native target."""

from flashinfer.operators.attention.mla_epilogue.operator import OP
from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "ascendc/attention/mla_epilogue/native/Ascend910C",
        CapabilitySpec(
            op=OP,
            soc_models=("Ascend910C",),
            dtypes=("bfloat16", "float32"),
            cases=(CapabilityCase(
                name="a3_mla_epilogue",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
            ),),
        ),
        backend="ascendc", native_recipe=("mla_epilogue", "catlass"),
    ),
)
