"""A2/A3 CATLASS A projection fused with two Ascend C vector normalizations."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.attention.glm_image2_mla_latent.operator import MAX_FUSED_TOKENS, OPERATOR
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import (
    _FLOAT32_MAX, _FLOAT32_MIN_NORMAL,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="catlass",
    default_target="Ascend910B",
    support=Support(soc_models=ARCH22_SOCS, dtypes=("bfloat16",)),
    build=BuildConfig(
        device="op_kernel/latent.cpp",
        host=("op_host/latent.cpp",),
        op_type="FiGlmImage2MlaLatent",
        tiling="FiGlmImage2MlaLatentTiling",
        includes=("include", "op_kernel"),
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        device_entry="fi_glm_image2_mla_latent",
        task_type="aic_aiv",
        sync_policy="cross_core_flags",
        workspace_bytes="dynamic",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("hidden", "input", "bfloat16", ("T", 2048)),
            TensorParameter("weight_a", "input", "bfloat16", (1344, 2048)),
            TensorParameter("gamma_q", "input", "bfloat16", (768,)),
            TensorParameter("gamma_kv", "input", "bfloat16", (512,)),
            TensorParameter("packed_a", "output", "bfloat16", ("T", 1344)),
            TensorParameter("q_norm", "output", "bfloat16", ("T", 768)),
            TensorParameter("kv_norm", "output", "bfloat16", ("T", 512)),
        ),
        dimensions=(ShapeConstraint("T", 1, MAX_FUSED_TOKENS),),
        attributes=tuple(
            AttributeParameter(name, "float64", 1e-6, _FLOAT32_MIN_NORMAL, _FLOAT32_MAX)
            for name in ("eps_q", "eps_kv")
        ),
    ),
    workspace_bound=32 * 1024 * 1024,
)
