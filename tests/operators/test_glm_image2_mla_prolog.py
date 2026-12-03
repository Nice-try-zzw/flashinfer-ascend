"""Host routing, optional input RMSNorm, and active cache layout checks."""

from dataclasses import replace

import pytest

import flashinfer
from flashinfer.operators.attention.glm_image2_mla_prolog.cases import cpu_inputs, golden, verify_effect
from flashinfer.runtime import DispatchError, GraphCapability, HardwareSignature, dispatch, get_global_registry
from tests.inventory.glm_image2_mla_prolog import KERNELS


@pytest.mark.parametrize("reviewed", KERNELS, ids=lambda kernel: kernel.kernel_id.rsplit("/", 1)[1])
def test_arch22_routes_match_reviewed_contract(reviewed):
    signature = reviewed.smoke_signature
    soc, = reviewed.capability.soc_models
    hardware = HardwareSignature(soc, 20)
    assert dispatch(signature, hardware, backend="ascendc").kernel_id == reviewed.kernel_id
    assert get_global_registry().get(reviewed.kernel_id).graph_capability == GraphCapability.NOT_CAPTURABLE

    shapes = (*signature.shapes[:3], (5120, 512), *signature.shapes[4:])
    with pytest.raises(DispatchError, match="weight_kv_b"):
        dispatch(replace(signature, shapes=shapes), hardware, backend="ascendc")
    for rejected in (
        replace(signature, dtypes=("float32", *signature.dtypes[1:])),
        replace(signature, physical_layouts=("NZ", *signature.physical_layouts[1:])),
        replace(signature, physical_layouts=()),
    ):
        with pytest.raises(DispatchError):
            dispatch(rejected, hardware, backend="ascendc")
    with pytest.raises(DispatchError):
        dispatch(signature, HardwareSignature("Ascend950", 32), backend="ascendc")


@pytest.mark.parametrize("raw,prefix,rope_cols", [(False, 0, 32), (True, 91, 64)])
def test_fake_handles_prenorm_and_ar_decode(raw, prefix, rope_cols):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    tensors, options = cpu_inputs(torch, tokens=1, prefix=prefix, raw=raw, rope_cols=rope_cols)
    call = flashinfer.attention.glm_image2_mla_prolog
    with FakeTensorMode(allow_fallback_kernels=False) as mode:
        inputs = tuple(mode.from_tensor(tensor) for tensor in tensors)
        options = {name: mode.from_tensor(tensor) for name, tensor in options.items()}
        outputs = call(*inputs, backend="ascendc", **options)
        assert [tuple(t.shape) for t in outputs] == [(1, 20, 256), (prefix + 1, 20, 256), (prefix + 1, 20, 256)]
        assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in outputs)
        returned = call(*inputs, backend="ascendc", out=outputs, **options)
        assert all(got is out for got, out in zip(returned, outputs))
        with pytest.raises(ValueError, match="residual and gamma_input"):
            call(*inputs, gamma_input=torch.empty((2048,), dtype=torch.bfloat16))
        bad_sin = torch.empty((1, 64 if rope_cols == 32 else 32), dtype=torch.float32)
        with pytest.raises(ValueError, match="sin must have shape"):
            call(*inputs[:7], bad_sin, *inputs[8:], **options)


def test_reference_uses_even_rope_columns_and_exact_prefix():
    import torch

    inputs, options = cpu_inputs(torch, tokens=1, prefix=3, raw=True, rope_cols=64)
    cos, sin = inputs[6:8]
    qkv = golden(*inputs, **options)
    cos[:, 1::2] = 17
    sin[:, 1::2] = -19
    expected = golden(*inputs, **options)
    for a, b in zip(qkv, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    verify_effect(torch, None, inputs, options, qkv)
