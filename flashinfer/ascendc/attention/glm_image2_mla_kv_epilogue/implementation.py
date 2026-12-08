"""A2/A3 mixed CATLASS and Ascend C KV epilogue for GLM-Image-2."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.attention.glm_image2_mla_kv_epilogue.operator import DTYPE_SIGNATURES, OPERATOR, PACKED_KV_HEAD
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import MAX_TOKENS, SUPPORTED_HEADS
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import admission


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="catlass",
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float32", "none"),
        dtype_signatures=DTYPE_SIGNATURES,
    ),
    build=BuildConfig(
        device="op_kernel/kv_epilogue.cpp",
        host=("op_host/kv_epilogue.cpp",),
        op_type="FiGlmImage2MlaKvEpilogue",
        tiling="FiGlmImage2MlaKvEpilogueTiling",
        includes=("include", "op_kernel"),
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        device_entry="fi_glm_image2_mla_kv_epilogue",
        task_type="aic_aiv",
        sync_policy="cross_core_flags",
        workspace_bytes="dynamic",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("kv_latent", "input", "bfloat16", ("T", 512)),
            TensorParameter("weight_kv_b", "input", "bfloat16", ("NKv", 512)),
            TensorParameter("q_projection", "input", "bfloat16", ("T", "H", 256)),
            TensorParameter("packed_a", "input", "bfloat16", ("T", 1344)),
            TensorParameter("cos", "input", "float32", ("T", "C")),
            TensorParameter("sin", "input", "float32", ("T", "C")),
            TensorParameter("prefix_k", "input", "bfloat16", ("P", "H", 256), optional=True),
            TensorParameter("prefix_v", "input", "bfloat16", ("P", "H", 256), optional=True),
            TensorParameter("q", "output", "bfloat16", ("T", "H", 256), alias_of="q_projection"),
            TensorParameter("k", "output", "bfloat16", ("S", "H", 256)),
            TensorParameter("v", "output", "bfloat16", ("S", "H", 256)),
        ),
        dimensions=(
            ShapeConstraint("T", 1, MAX_TOKENS),
            ShapeConstraint("C", 32, 64, 32),
            ShapeConstraint("P", 1, MAX_TOKENS),
            ShapeConstraint("S", 1, 2 * MAX_TOKENS),
            ShapeConstraint("H", 1, SUPPORTED_HEADS[-1]),
            ShapeConstraint("NKv", PACKED_KV_HEAD, SUPPORTED_HEADS[-1] * PACKED_KV_HEAD, PACKED_KV_HEAD),
        ),
    ),
    admission=admission,
    # The generated CANN mixed prologue initializes the SDK workspace.
    workspace_bound=32 * 1024 * 1024,
)
