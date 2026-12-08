"""Reviewed A2/A3 CATLASS/Ascend C private latent kernels."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel

_OP = "attention.mla_qkv_prolog_latent"
_DTYPES = ("bfloat16",) * 7

KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mla_qkv_prolog_latent/catlass/" + soc,
        CapabilitySpec(op=_OP, soc_models=(soc,), dtypes=("bfloat16",)),
        backend="ascendc",
        native_recipe=("mla_qkv_prolog_latent", "catlass"),
        smoke_signature=InputSignature(
            _OP, dtypes=_DTYPES,
            shapes=((1, 2048), (1344, 2048), (768,), (512,), (1, 1344), (1, 768), (1, 512)),
            physical_layouts=("ND",) * len(_DTYPES),
        ),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
