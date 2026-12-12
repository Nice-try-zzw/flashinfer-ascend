"""Route and execute the Ascend950 BF16/MXFP8 attention epilogue."""

import os
from dataclasses import replace

import pytest

from flashinfer.runtime import (
    Backend, CompileMode, DispatchError, GraphCapability, HardwareSignature,
    InputSignature, dispatch, get_global_registry,
)
from flashinfer.npu import graph_requirements
from tests.inventory.attn_epilogue import KERNELS as ATTN_EPILOGUE_KERNELS


KERNEL = ATTN_EPILOGUE_KERNELS[0]


def test_attn_epilogue_catalog(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    assert (
        descriptor.source.locator
        == "catlass_dsl/attention/attn_epilogue/attn_epilogue.py"
    )
    assert dispatch(
        KERNEL.smoke_signature, HardwareSignature("Ascend950", 28), kernel_id=KERNEL.kernel_id
    ).kernel_id == KERNEL.kernel_id
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(
            replace(KERNEL.smoke_signature, physical_layouts=("NZ",) * 4),
            HardwareSignature("Ascend910B", 24), kernel_id=KERNEL.kernel_id,
        )
    with pytest.raises(DispatchError):
        dispatch(
            replace(KERNEL.smoke_signature, physical_layouts=("NZ",) * 4),
            HardwareSignature("Ascend950", 28), kernel_id=KERNEL.kernel_id,
        )
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        descriptor.runner(*((None,) * 4))


def _make_inputs(device, t, ng):
    import torch

    # Zeroed inputs keep both GEMMs and the intermediate MX quantization exact.
    x = torch.zeros((t, ng * 8, 512), dtype=torch.bfloat16, device=device)
    woa = torch.zeros((ng * 1024, 4096), dtype=torch.bfloat16, device=device)
    wob = torch.zeros((5120, ng * 1024), dtype=torch.float8_e4m3fn, device=device)
    descale_wob = torch.full(
        (5120, ng * 32), 127, dtype=torch.uint8, device=device,
    ).view(torch.float8_e8m0fnu)
    return (x, woa, wob, descale_wob)


def _quantize_mxfp8_reference(y):
    import torch

    groups = y.float().reshape(*y.shape[:-1], y.shape[-1] // 32, 32)
    maximum = groups.abs().amax(dim=-1)
    exponent = torch.frexp(maximum).exponent - 1
    scale = torch.exp2((exponent - 8).float())
    scale = torch.where(maximum == 0, torch.ones_like(scale), scale)
    # OCP MX scales by 2**(floor(log2(amax)) - 8), so the largest element of a
    # group can reach 512 and must saturate at the E4M3 max (448). The device
    # cast uses SatMode.SAT; torch's CPU cast would emit NaN on overflow.
    payload = (groups / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return payload.float() * scale.unsqueeze(-1)


def _make_sparse_inputs_and_expected(t, ng):
    """Nonzero inputs with an exact, inexpensive grouped-GEMM reference."""
    import torch

    k1, k2, n2 = 4096, ng * 1024, 5120
    x = ((torch.arange(t * ng * k1, dtype=torch.int32) % 257 - 128) / 256)
    x = x.to(torch.bfloat16).reshape(t, ng, k1)
    woa = torch.zeros((k2, k1), dtype=torch.bfloat16)
    woa_indices = (torch.arange(k2) * 37) % k1
    woa[torch.arange(k2), woa_indices] = 1
    wob = torch.zeros((n2, k2), dtype=torch.float8_e4m3fn)
    wob_indices = (torch.arange(n2) * 13) % k2
    wob[torch.arange(n2), wob_indices] = 1
    descale_wob = torch.full(
        (n2, k2 // 32), 127, dtype=torch.uint8,
    ).view(torch.float8_e8m0fnu)

    # Each weight group reads only its corresponding activation group.
    y = torch.stack(
        [
            x[:, group, woa_indices[group * 1024:(group + 1) * 1024]]
            for group in range(ng)
        ],
        dim=1,
    ).reshape(t, k2)
    y_dequantized = _quantize_mxfp8_reference(y).reshape(t, k2)
    expected = y_dequantized[:, wob_indices].to(torch.bfloat16)
    inputs = tuple(
        tensor.npu()
        for tensor in (x.reshape(t, ng * 8, 512), woa, wob, descale_wob)
    )
    return inputs, expected


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(96, 8), (32, 1), (128, 2)])
def test_attention_epilogue_on_nondefault_stream(monkeypatch, t, ng):
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    stream = torch.npu.Stream(device=device)

    with torch.npu.stream(stream):
        out = descriptor.runner(*_make_inputs(device, t, ng))
        first = out[0, 0] + 1
    stream.synchronize()

    assert out.shape == (t, 5120)
    assert out.dtype == torch.bfloat16
    assert first.item() == 1
    assert torch.equal(out.cpu(), torch.zeros((t, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(256, 8), (384, 8), (512, 8)])
def test_attention_epilogue_uses_full_cube_grid(monkeypatch, t, ng):
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)

    out = descriptor.runner(*_make_inputs(device, t, ng))
    torch.npu.synchronize()

    assert out.shape == (t, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((t, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(8, 1), (16, 2), (1, 1), (32, 2), (64, 8)])
def test_generic_pipeline_on_device(monkeypatch, t, ng):
    """Exercise grouped schedules, boundary rows and single-row input."""
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)

    out = descriptor.runner(*_make_inputs(device, t, ng))
    torch.npu.synchronize()

    assert out.shape == (t, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((t, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(96, 8), (8, 1), (32, 2)])
def test_graph_capture_replay_matches_eager(monkeypatch, t, ng):
    import torch

    from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import run

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device(
        "npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0"))
    )
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    args = _make_inputs(device, t, ng)
    args[1].view(torch.uint8).fill_(0x20)
    args[2].view(torch.uint8).fill_(0x20)

    prepared = descriptor.runner.prepare(*args)
    assert all(left is right for left, right in zip(prepared.inputs, args))
    prepared.output.zero_()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    capture_stream = torch.npu.Stream(device=device)
    with torch.npu.graph(
        graph, stream=capture_stream, auto_dispatch_capture=False
    ):
        captured = descriptor.runner(*args)
    torch.npu.synchronize()
    assert captured is prepared.output
    assert torch.count_nonzero(captured).item() == 0

    ramp = torch.linspace(
        -0.5, 0.5, steps=args[0].numel(), dtype=torch.float32
    ).to(torch.bfloat16).reshape_as(args[0])
    args[0].copy_(ramp)
    torch.npu.synchronize()
    expected = run(*args)
    torch.npu.synchronize()
    assert torch.count_nonzero(expected).item() > 0

    captured.zero_()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(captured, expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "t, ng",
    [(1536, 1), (768, 2), (1023, 1), (1024, 1), (1025, 1), (2048, 1), (96, 8), (16, 2)],
)
def test_sparse_nonzero_accuracy_and_repeated_execution(monkeypatch, t, ng):
    """Check exact grouped accuracy before and after repeated slot reuse."""
    import torch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    descriptor = get_global_registry().get(KERNEL.kernel_id)
    inputs, expected = _make_sparse_inputs_and_expected(t, ng)
    prepared = descriptor.runner.prepare(*inputs)

    actual = prepared.run()
    torch.npu.synchronize()
    actual_cpu = actual.cpu()
    assert actual_cpu.shape == (t, 5120)
    assert actual_cpu.dtype == torch.bfloat16
    difference = (actual_cpu.float() - expected.float()).abs()
    assert torch.equal(actual_cpu, expected), (
        f"T{t} NG{ng} first result mismatches reference: "
        f"max_abs_error={difference.max().item()}, "
        f"mismatches={torch.count_nonzero(difference).item()}"
    )

    for _ in range(9):
        actual = prepared.run()
    torch.npu.synchronize()
    actual_cpu = actual.cpu()
    difference = (actual_cpu.float() - expected.float()).abs()
    assert torch.equal(actual_cpu, expected), (
        f"T{t} NG{ng} repeated result mismatches reference: "
        f"max_abs_error={difference.max().item()}, "
        f"mismatches={torch.count_nonzero(difference).item()}"
    )
