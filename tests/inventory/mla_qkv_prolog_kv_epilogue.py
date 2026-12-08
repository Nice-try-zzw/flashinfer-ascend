"""A2/A3 review records for the private MLA QKV Prolog mixed KV stage."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel

_OP = "attention.mla_qkv_prolog_kv_epilogue"
_REAL = ("bfloat16",) * 4 + ("float32",) * 2
_NO_CACHE = _REAL + ("none",) * 2 + ("bfloat16",) * 3
_CACHE = _REAL + ("bfloat16",) * 5

KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mla_qkv_prolog_kv_epilogue/catlass/" + soc,
        CapabilitySpec(
            op=_OP, soc_models=(soc,), dtypes=("bfloat16", "float32", "none"),
            dtype_signatures=(_NO_CACHE, _CACHE),
        ),
        backend="ascendc",
        native_recipe=("mla_qkv_prolog_kv_epilogue", "catlass"),
        smoke_signature=InputSignature(
            _OP, dtypes=_CACHE,
            shapes=((1, 512), (8960, 512), (1, 20, 256), (1, 1344), (1, 64), (1, 64),
                    (91, 20, 256), (91, 20, 256), (1, 20, 256), (92, 20, 256), (92, 20, 256)),
            physical_layouts=("ND",) * 11,
        ),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
