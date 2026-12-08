"""A2/A3 input normalization for the single-card MLA QKV prolog."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import AttributeParameter, ShapeConstraint, TensorParameter
from flashinfer.operators.attention.mla_qkv_prolog_input_norm.operator import OPERATOR
from flashinfer.operators.attention.mla_qkv_prolog.operator import (
    MAX_TOKENS, _FLOAT32_MAX, _FLOAT32_MIN_NORMAL,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR, name="native", default_target="Ascend910B",
    support=Support(soc_models=ARCH22_SOCS, dtypes=("bfloat16",),
                    dtype_signatures=(("bfloat16",) * 4,)),
    build=BuildConfig(
        device="op_kernel/input_norm.cpp", host=("op_host/input_norm.cpp",),
        op_type="FiMlaQkvPrologInputNorm", tiling="FiMlaQkvPrologInputNormTiling",
        includes=("include",), compile_options=("-O2",),
        device_entry="fi_mla_qkv_prolog_input_norm", task_type="aiv_only",
        sync_policy="compiler_default", workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(TensorParameter("hidden", "input", "bfloat16", ("T", 2048)),
                 TensorParameter("residual", "input", "bfloat16", ("T", 2048)),
                 TensorParameter("gamma", "input", "bfloat16", (2048,)),
                 TensorParameter("normalized", "output", "bfloat16", ("T", 2048))),
        dimensions=(ShapeConstraint("T", 1, MAX_TOKENS),),
        attributes=(AttributeParameter("epsilon", "float64", 1e-5, _FLOAT32_MIN_NORMAL, _FLOAT32_MAX),),
    ),
)
