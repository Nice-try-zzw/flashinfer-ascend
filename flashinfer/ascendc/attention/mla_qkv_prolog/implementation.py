"""A2 and A3 CATLASS projections for the MLA QKV prolog."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.attention.mla_qkv_prolog.operator import (
    DTYPE_SIGNATURES, MAX_TOKENS, OPERATOR, shape_contract,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability, ShapeRange
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import make_runner


def _admit(_recipe, signature):
    # Public routing sees the whole prolog. Its runner launches the private
    # three-Tensor projection ABI through the verified package adapter.
    if len(signature.shapes) != 15:
        return ("MLA QKV Prolog requires its complete Tensor signature",)
    reason = shape_contract(signature.shapes, signature.dtypes)
    if reason:
        return (reason,)
    if (len(signature.physical_layouts) != len(signature.dtypes)
            or "0" in dict(signature.specializations).get("tensor_contiguity", "")
            or any(dtype != "none" and layout != "ND"
                   for dtype, layout in zip(signature.dtypes, signature.physical_layouts))):
        return ("MLA QKV Prolog requires contiguous ND Tensors",)
    return ()


_IMPLEMENTATION_OPTIONS = dict(
    operator=OPERATOR,
    name="catlass",
    build=BuildConfig(
        device="op_kernel/project.cpp",
        host=("op_host/project.cpp",),
        op_type="FiMlaQkvPrologProject",
        tiling="FiMlaQkvPrologProjectTiling",
        includes=("include",),
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        device_entry="fi_mla_qkv_prolog_project",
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
                    ShapeConstraint("N", 256, 8960, 64)),
    ),
    admission=_admit,
    runner_factory=make_runner,
)


def _implementation(target):
    implementation, = AscendCImplementation.for_targets(
        default_target="Ascend910B" if target == "Ascend910B" else None,
        support=Support(
            soc_models=(target,),
            dtypes=("bfloat16", "float32", "none"),
            dtype_signatures=DTYPE_SIGNATURES,
            specializations=(("tensor_contract", ("supported",)),),
            shape_ranges=tuple(ShapeRange("T", index, 0, 1, MAX_TOKENS) for index in (0, 6, 7, 12)),
        ),
        graph_capability=GraphCapability.CAPTURE_SAFE,
        graph_replay=GraphReplaySpec(
            validated_kernel_id=f"ascendc/attention/mla_qkv_prolog/catlass/{target}",
            validation_tests=(
                "tests/operators/test_mla_qkv_prolog.py::test_public_fixed_shape_graph_replay",
            ),
            validated_environment=(
                "Shared arch22 capture path. Device replay tested on Ascend910B3 "
                "with CANN 9.3.0 and TorchNPU 2.10.0. Ascend910C builds verified."
            ),
            strategy="none",
        ),
        **_IMPLEMENTATION_OPTIONS,
    )
    return implementation


IMPLEMENTATIONS = tuple(_implementation(target) for target in ARCH22_SOCS)
IMPLEMENTATION = IMPLEMENTATIONS[0]
