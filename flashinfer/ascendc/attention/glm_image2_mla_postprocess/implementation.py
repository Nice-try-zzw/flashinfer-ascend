"""A2/A3 Ascend C vector stage for GLM-Image-2."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.glm_image2_mla_postprocess.operator import (
    DTYPE_SIGNATURES, OPERATOR,
)
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import MAX_TOKENS
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="native",
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float32", "none"),
        dtype_signatures=DTYPE_SIGNATURES,
    ),
    build=BuildConfig(
        device="op_kernel/postprocess.cpp",
        host=("op_host/postprocess.cpp",),
        op_type="FiGlmImage2MlaPrologPostprocess",
        tiling="FiGlmImage2MlaPrologPostprocessTiling",
        includes=("include", "op_kernel"),
        compile_options=("-O2",),
        device_entry="fi_glm_image2_mla_prolog_postprocess",
        task_type="aiv_only",
        sync_policy="compiler_default",
        workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("q_projection", "input", "bfloat16", ("T", 20, 256)),
            TensorParameter("packed_a", "input", "bfloat16", ("T", 1344)),
            TensorParameter("packed_kv", "input", "bfloat16", ("T", 8960)),
            TensorParameter("cos", "input", "float32", ("T", "C")),
            TensorParameter("sin", "input", "float32", ("T", "C")),
            TensorParameter("prefix_k", "input", "bfloat16", ("P", 20, 256), optional=True),
            TensorParameter("prefix_v", "input", "bfloat16", ("P", 20, 256), optional=True),
            TensorParameter("q", "output", "bfloat16", ("T", 20, 256), alias_of="q_projection"),
            TensorParameter("k", "output", "bfloat16", ("S", 20, 256)),
            TensorParameter("v", "output", "bfloat16", ("S", 20, 256)),
        ),
        dimensions=(
            ShapeConstraint("T", 1, MAX_TOKENS),
            ShapeConstraint("C", 32, 64, 32),
            ShapeConstraint("P", 1, MAX_TOKENS),
            ShapeConstraint("S", 1, 2 * MAX_TOKENS),
        ),
    ),
)
