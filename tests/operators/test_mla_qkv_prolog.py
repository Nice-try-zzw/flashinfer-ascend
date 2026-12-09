"""Host routing, optional input RMSNorm, and active cache layout checks."""

from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from flashinfer.ascendc.attention.mla_qkv_prolog.runner import MlaQkvPrologRunner
from flashinfer.npu import graph_requirements

import flashinfer
from flashinfer.operators.attention.mla_qkv_prolog.cases import TOLERANCES, cpu_inputs, golden, verify_effect
from flashinfer.runtime import (
    DispatchError, GraphCapability, HardwareSignature, SchemaError, current_hardware, dispatch, get_global_registry,
)
from tests.inventory.mla_qkv_prolog import KERNELS


FULL_HEAD_COUNT = 20
LOCAL_HEAD_COUNTS = (1, 2, 4, 5, 10, FULL_HEAD_COUNT)
TP_CASES = ((1, 91, True, 64), (257, 0, False, 32))


@pytest.mark.parametrize("reviewed", KERNELS, ids=lambda kernel: kernel.kernel_id.rsplit("/", 1)[1])
def test_arch22_routes_match_reviewed_contract(reviewed):
    signature = reviewed.smoke_signature
    soc, = reviewed.capability.soc_models
    hardware = HardwareSignature(soc, 20)
    assert dispatch(signature, hardware, backend="ascendc").kernel_id == reviewed.kernel_id
    assert graph_requirements(reviewed.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())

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


def _fake_inputs(torch, heads, prefix, rope_cols):
    bf16 = torch.bfloat16
    shapes = ((1, 2048), (1344, 2048), (heads * 256, 768), (heads * 448, 512),
              (768,), (512,), (1, rope_cols), (1, rope_cols),
              (prefix, heads, 256), (prefix, heads, 256))
    return tuple(torch.empty(shape, dtype=torch.float32 if i in (6, 7) else bf16)
                 for i, shape in enumerate(shapes))


@pytest.mark.parametrize("heads", LOCAL_HEAD_COUNTS)
@pytest.mark.parametrize("raw,prefix,rope_cols", [(False, 0, 32), (True, 91, 64)])
def test_fake_handles_prenorm_and_ar_decode(raw, prefix, rope_cols, heads):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    call = flashinfer.attention.mla_qkv_prolog
    with FakeTensorMode(allow_fallback_kernels=False):
        inputs = _fake_inputs(torch, heads, prefix, rope_cols)
        options = {}
        if raw:
            options = dict(residual=torch.empty_like(inputs[0]), gamma_input=torch.empty_like(inputs[0][0]))
        outputs = call(*inputs, backend="ascendc", **options)
        cache_shape = (prefix + 1, heads, 256)
        assert tuple(tuple(t.shape) for t in outputs) == ((1, heads, 256), cache_shape, cache_shape)
        assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in outputs)
        returned = call(*inputs, backend="ascendc", out=outputs, **options)
        assert all(got is out for got, out in zip(returned, outputs))
        with pytest.raises(ValueError, match="residual and gamma_input"):
            call(*inputs, gamma_input=torch.empty((2048,), dtype=torch.bfloat16))
        bad_sin = torch.empty((1, 64 if rope_cols == 32 else 32), dtype=torch.float32)
        with pytest.raises(ValueError, match="sin must have shape"):
            call(*inputs[:7], bad_sin, *inputs[8:], **options)


@pytest.mark.parametrize("q_rows", [0, 255, 257, 3 * 256, 6 * 256, 21 * 256])
def test_fake_rejects_invalid_tp_head_count(q_rows):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(allow_fallback_kernels=False):
        inputs = list(_fake_inputs(torch, 4, 3, 32))
        inputs[2] = torch.empty((q_rows, 768), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="weight_q_b|head"):
            flashinfer.attention.mla_qkv_prolog(*inputs, backend="ascendc")


@pytest.mark.parametrize("index,shape,argument", [
    (3, (5 * 448, 512), "weight_kv_b"),
    (3, (4 * 448 - 1, 512), "weight_kv_b"),
    (8, (3, 5, 256), "prefix_k"),
    (8, (0, 5, 256), "prefix_k"),
    (9, (3, 5, 256), "prefix_v"),
    (9, (2, 4, 256), "prefix_v"),
])
def test_fake_rejects_mismatched_tp_input_shape(index, shape, argument):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(allow_fallback_kernels=False):
        inputs = list(_fake_inputs(torch, 4, shape[0] if index == 8 else 3, 32))
        inputs[index] = torch.empty(shape, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=argument):
            flashinfer.attention.mla_qkv_prolog(*inputs, backend="ascendc")


@pytest.mark.parametrize("index", [0, 1, 2], ids=["q", "k", "v"])
def test_fake_rejects_mismatched_tp_output_shape(index):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    call = flashinfer.attention.mla_qkv_prolog
    with FakeTensorMode(allow_fallback_kernels=False):
        inputs = _fake_inputs(torch, 4, 3, 32)
        out = list(call(*inputs, backend="ascendc"))
        out[index] = torch.empty((out[index].size(0), 5, 256), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="out shape"):
            call(*inputs, out=out, backend="ascendc")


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


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B")
@pytest.mark.parametrize("tokens", [83, 89, 91, 94, 97])
def test_kv_a_follows_native_reduction_order(npu_runtime, aot_runtime, tokens):
    from flashinfer.ascendc.attention.mla_qkv_prolog_latent.runner import run

    torch, torch_npu = npu_runtime
    device = torch.npu.current_device()
    hidden = torch.ones((tokens, 2048), dtype=torch.bfloat16, device=f"npu:{device}")
    weight = torch.zeros((1344, 2048), dtype=torch.bfloat16)
    # Cancellation across K512 groups exposes the effect of the traversal order.
    for row in range(576):
        for group, value in zip((0, 1, 3), (1.0, 2**-25, -1.0)):
            weight[768 + row, ((group + row) % 4) * 512] = value
    weight = torch_npu.npu_format_cast(weight.to(hidden.device), 2)
    gamma_q = hidden.new_ones((768,))
    gamma_kv = hidden.new_ones((512,))
    packed, _, normalized = run(hidden, weight, gamma_q, gamma_kv)
    native = torch.nn.functional.linear(hidden, weight[768:].clone())
    output = packed[:, 768:].cpu().contiguous()
    reference = native.cpu().contiguous()
    if torch.npu.get_device_name(device) == "Ascend910B3":
        torch.testing.assert_close(output.view(torch.int16), reference.view(torch.int16))
    else:
        torch.testing.assert_close(output, reference, atol=0.015625, rtol=0.015625)
    reference, _ = torch_npu.npu_rms_norm(packed[:, 768:1280].contiguous(), gamma_kv, epsilon=1e-6)
    torch.testing.assert_close(normalized.cpu().view(torch.int16), reference.cpu().view(torch.int16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("tokens", [1, 129], ids=["short", "batched"])
def test_latent_rmsnorm_matches_native_at_bf16_midpoint(npu_runtime, aot_runtime, tokens):
    from flashinfer.ascendc.attention.mla_qkv_prolog_latent.runner import run

    torch, torch_npu = npu_runtime
    device = f"npu:{torch.npu.current_device()}"
    hidden = torch.zeros((tokens, 2048), dtype=torch.bfloat16)
    hidden[:, 0] = 1
    weight = torch.zeros((1344, 2048), dtype=torch.bfloat16)
    boundary = torch.tensor(
        [-8.3125, -6.6875, -13.4375, -6.28125, 0.032470703125, 1.8125, -7.75, -15.5625],
        dtype=torch.bfloat16,
    )
    weight[768:1280:64, 0] = boundary
    weight[:768:64, 0] = torch.cat((boundary, boundary[:4]))
    hidden, weight = (torch_npu.npu_format_cast(x.to(device), 2) for x in (hidden, weight))
    gamma_q = hidden.new_ones((768,))
    gamma_kv = hidden.new_ones((512,))
    packed, q_norm, kv_norm = run(hidden, weight, gamma_q, gamma_kv)
    for latent_slice, gamma, normalized in (
        (slice(0, 768), gamma_q, q_norm),
        (slice(768, 1280), gamma_kv, kv_norm),
    ):
        reference, _ = torch_npu.npu_rms_norm(packed[:, latent_slice].contiguous(), gamma, epsilon=1e-6)
        torch.testing.assert_close(normalized.cpu().view(torch.int16), reference.cpu().view(torch.int16))


def exercise_tp_ranks(torch, torch_npu, rank_devices, *, tokens, prefix, raw, rope_cols):
    """Validate TP ranks against a CPU golden and count differences from the unsharded call."""
    call = flashinfer.attention.mla_qkv_prolog
    inputs, options = cpu_inputs(torch, tokens=tokens, prefix=prefix, raw=raw, rope_cols=rope_cols)
    expected = golden(*inputs, **options)

    def run_rank(arguments, device, *, preallocate):
        torch.npu.set_device(device)

        def to_nd(tensor):
            return torch_npu.npu_format_cast(tensor.contiguous().to(f"npu:{device}"), 2)

        heads = arguments[8].shape[1]
        cache_shape = (prefix + tokens, heads, 256)
        shapes = ((tokens, heads, 256), cache_shape, cache_shape)
        buffers = None
        if preallocate:
            buffers = tuple(to_nd(torch.full(shape, float("nan"), dtype=torch.bfloat16)) for shape in shapes)
        with torch.inference_mode():
            outputs = call(*(to_nd(t) for t in arguments), out=buffers, backend="ascendc",
                           **{name: to_nd(value) for name, value in options.items()})
        if buffers is not None:
            assert all(actual is buffer for actual, buffer in zip(outputs, buffers))
        assert tuple(tuple(t.shape) for t in outputs) == shapes
        assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in outputs)
        host_outputs = tuple(output.cpu() for output in outputs)
        verify_effect(torch, call, arguments, options, host_outputs)
        return host_outputs

    heads = FULL_HEAD_COUNT // len(rank_devices)
    full = run_rank(inputs, rank_devices[0], preallocate=False)
    soc = current_hardware().soc_model
    reviewed = next(kernel for kernel in KERNELS if soc in kernel.capability.soc_models)
    runner = get_global_registry().get(reviewed.kernel_id).runner.resolve()
    assert runner.kv_epilogue is not None, "TP head checks require the fused KV-B companion AOT"

    ranks = []
    q_weights = inputs[2].reshape(FULL_HEAD_COUNT, 256, 768)
    kv_weights = inputs[3].reshape(FULL_HEAD_COUNT, 448, 512)
    for rank, device in enumerate(rank_devices):
        shard = slice(rank * heads, (rank + 1) * heads)
        arguments = (
            *inputs[:2],
            q_weights[shard].reshape(heads * 256, 768),
            kv_weights[shard].reshape(heads * 448, 512),
            *inputs[4:8],
            inputs[8][:, shard].contiguous(),
            inputs[9][:, shard].contiguous(),
        )
        ranks.append(run_rank(arguments, device, preallocate=raw))

    concatenated = tuple(torch.cat(shards, dim=1) for shards in zip(*ranks))
    bitwise_differences = []
    for output, unsharded, reference, (atol, rtol) in zip(concatenated, full, expected, TOLERANCES):
        torch.testing.assert_close(output, unsharded, atol=atol, rtol=rtol)
        torch.testing.assert_close(output, reference, atol=atol, rtol=rtol)
        bitwise_differences.append(torch.count_nonzero(output.view(torch.int16) != unsharded.view(torch.int16)).item())
    return tuple(bitwise_differences)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("heads", LOCAL_HEAD_COUNTS)
@pytest.mark.parametrize("tokens,prefix,raw,rope_cols", TP_CASES, ids=["decode", "prefill"])
def test_tp_head_shards_match_full_and_cpu_reference(npu_runtime, aot_runtime, heads, tokens, prefix, raw, rope_cols):
    torch, torch_npu = npu_runtime
    rank_devices = (torch.npu.current_device(),) * (FULL_HEAD_COUNT // heads)
    exercise_tp_ranks(torch, torch_npu, rank_devices, tokens=tokens, prefix=prefix, raw=raw, rope_cols=rope_cols)


@pytest.mark.parametrize("missing", ("input_norm", "latent", "kv_epilogue"))
def test_capture_rejects_missing_fused_stage_before_launch(monkeypatch, missing):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu=SimpleNamespace(is_current_stream_capturing=lambda: True),
    ))

    def launch(*_args, **_kwargs):
        pytest.fail("an unverified capture must not launch any stage")

    runner = MlaQkvPrologRunner(project=launch, input_norm=launch, latent=launch, kv_epilogue=launch)
    runner = replace(runner, **{missing: None})
    with pytest.raises(SchemaError, match="capture requires the Latent and KV-B MIX AOT packages"):
        runner(*(object() for _ in range(15)), eps_input=1e-5, eps_q=1e-6, eps_kv=1e-6)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("heads,tokens,prefix,raw,rope_cols", [
    pytest.param(heads, tokens, prefix, raw, rope_cols, id=f"h{heads}-{'decode' if raw else 'prefill'}")
    for heads in LOCAL_HEAD_COUNTS
    for tokens, prefix, raw, rope_cols in TP_CASES
] + [pytest.param(5, 1025, 17, False, 32, id="h5-long-prefill")])
@pytest.mark.parametrize("preallocate", (False, True), ids=("functional", "out"))
def test_public_fixed_shape_graph_replay(npu_runtime, aot_runtime, heads, tokens, prefix, raw, rope_cols, preallocate):
    torch, torch_npu = npu_runtime
    device = f"npu:{torch.npu.current_device()}"
    inputs, options = cpu_inputs(torch, tokens=tokens, prefix=prefix, raw=raw, rope_cols=rope_cols, heads=heads)

    def to_nd(tensor):
        return torch_npu.npu_format_cast(tensor.contiguous().to(device), 2)

    device_inputs = tuple(to_nd(tensor) for tensor in inputs)
    device_options = {name: to_nd(tensor) for name, tensor in options.items()}
    mutable_indices = (0, 6, 7, 8, 9)
    alternate = (-inputs[0], *inputs[1:6], -inputs[7], inputs[6], -inputs[8], -inputs[9])
    alternate_options = {**options, "residual": -options["residual"]} if raw else options
    payloads = ((inputs, options), (alternate, alternate_options))
    mutable_inputs = [device_inputs[index] for index in mutable_indices]
    if raw:
        mutable_inputs.append(device_options["residual"])

    device_payloads = []
    for arguments, attrs in payloads:
        values = [to_nd(arguments[index]) for index in mutable_indices]
        if raw:
            values.append(to_nd(attrs["residual"]))
        device_payloads.append(values)

    def update(index):
        for tensor, value in zip(mutable_inputs, device_payloads[index]):
            tensor.copy_(value)

    expected = [golden(*arguments, **attrs) for arguments, attrs in payloads]

    soc = current_hardware().soc_model
    reviewed = next(kernel for kernel in KERNELS if soc in kernel.capability.soc_models)
    descriptor = get_global_registry().get(reviewed.kernel_id)
    runner = descriptor.runner.resolve()
    stages = (runner.project, runner.input_norm, runner.latent, runner.kv_epilogue, runner.postprocess)
    assert all(stage is not None for stage in stages), "graph replay needs the full AOT package"
    assert graph_requirements(descriptor.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())

    call = flashinfer.attention.mla_qkv_prolog
    out = tuple(to_nd(torch.empty_like(tensor)) for tensor in expected[0]) if preallocate else None

    def run(buffer):
        return call(*device_inputs, out=buffer, backend="ascendc", kernel_id=descriptor.kernel_id, **device_options)

    eager = []
    with torch.inference_mode():
        for index, reference in enumerate(expected):
            update(index)
            snapshot = tuple(tensor.cpu() for tensor in run(out))
            eager.append(snapshot)
            for actual, result, (atol, rtol) in zip(snapshot, reference, TOLERANCES):
                torch.testing.assert_close(actual, result, atol=atol, rtol=rtol)
        assert all(not torch.equal(first, second) for first, second in zip(*eager))

        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                captured = run(out)
            if preallocate:
                assert all(actual is buffer for actual, buffer in zip(captured, out))
            for index in (0, 1, 0, 1):
                update(index)
                for tensor in captured:
                    tensor.fill_(float("nan"))
                graph.replay()
                torch.npu.synchronize()
                replayed = tuple(tensor.cpu() for tensor in captured)
                for actual, reference in zip(replayed, eager[index]):
                    assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
                arguments, attrs = payloads[index]
                verify_effect(torch, call, arguments, attrs, replayed)
        finally:
            graph.reset()
