"""Review records for the optional AR input normalization package."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel

_OP = "attention.mla_qkv_prolog_input_norm"
_SIG = ("bfloat16",) * 4
KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mla_qkv_prolog_input_norm/native/" + soc,
        CapabilitySpec(op=_OP, soc_models=(soc,), dtypes=("bfloat16",), dtype_signatures=(_SIG,)),
        backend="ascendc", native_recipe=("mla_qkv_prolog_input_norm", "native"),
        smoke_signature=InputSignature(_OP, dtypes=_SIG, shapes=((1, 2048), (1, 2048), (2048,), (1, 2048)),
                                       physical_layouts=("ND",) * 4),
    ) for soc in ("Ascend910B", "Ascend910C")
)
