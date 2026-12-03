"""A2 and A3 CATLASS projections for the GLM-Image-2 MLA prolog."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.attention.glm_image2_mla_prolog.operator import (
    DTYPE_SIGNATURES, MAX_TOKENS, OPERATOR, shape_contract,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import ShapeRange
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import make_runner


def _admit(_recipe, signature):
    # Public routing sees the whole prolog. Its runner launches the private
    # three-Tensor projection ABI through the verified package adapter.
    if len(signature.shapes) != 15:
        return ("GLM-Image-2 MLA Prolog requires its complete Tensor signature",)
    reason = shape_contract(signature.shapes, signature.dtypes)
    if reason:
        return (reason,)
    if (len(signature.physical_layouts) != len(signature.dtypes)
            or "0" in dict(signature.specializations).get("tensor_contiguity", "")
            or any(dtype != "none" and layout != "ND"
                   for dtype, layout in zip(signature.dtypes, signature.physical_layouts))):
        return ("GLM-Image-2 MLA Prolog requires contiguous ND Tensors",)
    return ()


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="catlass",
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float32", "none"),
        dtype_signatures=DTYPE_SIGNATURES,
        specializations=(("tensor_contract", ("supported",)),),
        shape_ranges=tuple(ShapeRange("T", index, 0, 1, MAX_TOKENS) for index in (0, 6, 7, 12)),
    ),
    build=BuildConfig(
        device="op_kernel/project.cpp",
        host=("op_host/project.cpp",),
        op_type="FiGlmImage2MlaPrologProject",
        tiling="FiGlmImage2MlaPrologProjectTiling",
        includes=("include",),
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        device_entry="fi_glm_image2_mla_prolog_project",
        task_type="aic_only",
        sync_policy="compiler_default",
        workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(name="activations", role="input", dtype="bfloat16", shape=("T", "K")),
            TensorParameter(name="weight", role="input", dtype="bfloat16", shape=("N", "K")),
            TensorParameter(name="projection", role="output", dtype="bfloat16", shape=("T", "N")),
        ),
        dimensions=(ShapeConstraint("T", 1, MAX_TOKENS),
                    ShapeConstraint("K", 512, 2048, 256),
                    ShapeConstraint("N", 1344, 8960, 64)),
    ),
    admission=_admit,
    runner_factory=make_runner,
)

IMPLEMENTATION = IMPLEMENTATIONS[0]
