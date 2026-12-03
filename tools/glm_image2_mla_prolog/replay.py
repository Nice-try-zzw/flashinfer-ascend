"""Replay the GLM-Image-2 AR capture on an A2/A3 device."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import zipfile

import torch


CAPTURE = "glm-image2-ar-mla-prolog-case1"
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[3] / (CAPTURE + "-samples.zip")
WEIGHT_SHAPES = {
    "input_layernorm": (2048,),
    "q_a_proj": (768, 2048),
    "q_a_layernorm": (768,),
    "q_b_proj": (5120, 768),
    "kv_a_proj_with_mqa": (576, 2048),
    "kv_a_layernorm": (512,),
    "kv_b_proj": (8960, 512),
}


def read_capture(archive, stage, *, with_oracle=False):
    """Read only known entries and check bytes against the capture inventory."""
    with zipfile.ZipFile(archive) as data:
        manifest = data.getinfo(f"{CAPTURE}/inventory.json")
        if manifest.file_size > 2**16:
            raise ValueError("Capture inventory is too large")
        inventory = json.loads(data.read(manifest))

        def read_tensor(filename):
            name = f"cp1-case1/case1/{stage}/rank0/{filename}"
            info = data.getinfo(f"{CAPTURE}/{name}")
            record = inventory[name]
            if not 0 < info.file_size <= 3_000_000 or info.file_size != record["bytes"]:
                raise ValueError(f"Invalid capture entry size for {name}")
            payload = data.read(info)
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError(f"Invalid capture digest for {name}")
            return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)

        sample = read_tensor("input.pt")
        oracle = read_tensor("fa0.pt") if with_oracle else None

    expected = 91 if stage == "prefill" else 1
    for field in ("hidden", "residual"):
        value = sample[field]
        if tuple(value.shape) != (expected, 2048) or value.dtype != torch.bfloat16:
            raise ValueError(f"Invalid {stage} {field} Tensor")
    width = 32 if stage == "prefill" else 64
    for field in ("cos", "sin"):
        value = sample[field]
        if tuple(value.shape) != (expected, width) or value.dtype != torch.float32:
            raise ValueError(f"Invalid {stage} {field} Tensor")
    if stage == "prefill":
        if sample["cache"] is not None or sample["position"] is not None:
            raise ValueError("Prefill sample must start with empty K/V")
    else:
        cache = sample["cache"]
        position = sample["position"]
        if tuple(position.shape) != (1,) or position.dtype != torch.int64 or position.item() != 91:
            raise ValueError("Invalid first decode position")
        for field in ("key", "value"):
            if tuple(cache[field].shape) != (91, 20, 256) or cache[field].dtype != torch.bfloat16:
                raise ValueError(f"Invalid first decode cache {field} Tensor")
    return sample, oracle


def load_weights(path):
    if path is not None:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    else:
        # Match the capture's golden.py RNG order, seed, scaling and rounding.
        generator = torch.Generator(device="cpu").manual_seed(317)
        weights = {}
        for name, shape in WEIGHT_SHAPES.items():
            sample = torch.randn(shape, generator=generator, dtype=torch.float32)
            value = 1 + sample * 0.02 if len(shape) == 1 else sample / shape[1]**0.5
            weights[name] = value.bfloat16()
    for name, shape in WEIGHT_SHAPES.items():
        value = weights[name]
        if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
            raise ValueError(f"Weights require BF16 {name} with shape {shape}")
    return weights


def _rms(values, gamma):
    values = values.float()
    value = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (value * gamma.float()).bfloat16()


def golden(sample, weights):
    """Independent CPU expression of the capture's ungrouped, unfused oracle."""
    from torch.nn.functional import linear

    summed = sample["hidden"].float() + sample["residual"].float()
    normalized = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + sample["eps"])
    hidden = normalized.bfloat16() * weights["input_layernorm"]
    stride = sample["cos"].shape[-1] // 32
    cos = sample["cos"][:, None, ::stride]
    sin = sample["sin"][:, None, ::stride]

    def rotary(values):
        a, b = values.float()[..., 0::2], values.float()[..., 1::2]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2).bfloat16()

    q_latent = _rms(linear(hidden, weights["q_a_proj"]), weights["q_a_layernorm"])
    q = linear(q_latent, weights["q_b_proj"]).view(-1, 20, 256)
    q = torch.cat((q[..., :192], rotary(q[..., 192:])), dim=-1)
    latent, k_pe = linear(hidden, weights["kv_a_proj_with_mqa"]).split((512, 64), dim=-1)
    latent = _rms(latent, weights["kv_a_layernorm"])
    k_content, v = linear(latent, weights["kv_b_proj"]).view(-1, 20, 448).split((192, 256), dim=-1)
    k = torch.cat((k_content, rotary(k_pe[:, None]).expand(-1, 20, -1)), dim=-1)
    cache = sample["cache"]
    if cache is not None:
        k = torch.cat((cache["key"], k))
        v = torch.cat((cache["value"], v))
    return q, k, v.contiguous()


def _compare(candidate, reference):
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        raise ValueError("Candidate and reference Tensor metadata differ")
    a, b = (value.reshape(-1).double() for value in (candidate, reference))
    invalid = int((~torch.isfinite(a) | ~torch.isfinite(b)).sum())
    if invalid:
        return {"shape": list(reference.shape), "nonfinite": invalid, "passed": False}
    diff = a - b
    aa, bb = a.dot(a).item(), b.dot(b).item()
    rel_l2 = (diff.dot(diff).item() / max(bb, 1e-24)) ** 0.5
    cosine = max(-1.0, min(1.0, a.dot(b).item() / (aa * bb)**0.5)) if aa and bb else float(aa == bb)
    max_abs, peak = diff.abs().max().item(), b.abs().max().item()
    return {
        "shape": list(reference.shape), "relative_l2": rel_l2, "cosine": cosine,
        "max_abs": max_abs, "peak": peak, "exact_fraction": (a == b).double().mean().item(),
        "passed": rel_l2 <= 0.01 and cosine >= 0.9999 and max_abs <= max(0.03 * peak, 1e-5),
    }


def validate(outputs, reference, cache):
    if len(outputs) != 3 or len(reference) != 3:
        raise ValueError("Expected all three Q/K/V tensors")
    result = {name: _compare(value, expected) for name, value, expected in zip("QKV", outputs, reference)}
    if cache is not None:
        for name, field, value, expected in zip("KV", ("key", "value"), outputs[1:], reference[1:]):
            prefix = cache[field]
            result[f"{name}_new_row"] = _compare(value[-1:], expected[-1:])
            unchanged = torch.equal(value[:len(prefix)].view(torch.int16), prefix.view(torch.int16))
            result[f"{name}_prefix"] = {"passed": unchanged}
    return result


def _npu_tensor(value, device):
    import torch_npu

    return torch_npu.npu_format_cast(value.contiguous().to(device), 2)


def _npu_weights(weights, device):
    result = {name: _npu_tensor(value, device) for name, value in weights.items()}
    result["packed_a"] = _npu_tensor(
        torch.cat((weights["q_a_proj"], weights["kv_a_proj_with_mqa"])), device,
    )
    return result


def _npu_inputs(sample, weights, device):
    cache = sample["cache"]
    if cache is None:
        empty = torch.empty((0, 20, 256), dtype=torch.bfloat16)
        key, value = empty, empty
    else:
        key, value = cache["key"], cache["value"]
    hidden, cos, sin, prefix_k, prefix_v, residual = (
        _npu_tensor(value, device) for value in (
            sample["hidden"], sample["cos"], sample["sin"], key, value, sample["residual"],
        )
    )
    return (
        hidden, weights["packed_a"], weights["q_b_proj"], weights["kv_b_proj"],
        weights["q_a_layernorm"], weights["kv_a_layernorm"], cos, sin,
        prefix_k, prefix_v, residual, weights["input_layernorm"],
    )


def _summarize(samples):
    stream_ms, wall_ms = zip(*samples)
    return {
        "stream_p50_us": statistics.median(stream_ms) * 1000,
        "wall_p50_us": statistics.median(wall_ms) * 1000,
        "stream_samples_ms": stream_ms, "wall_samples_ms": wall_ms,
    }


def _native_runner(runner):
    from flashinfer.ascendc.attention.glm_image2_mla_prolog.runner import GlmImage2MlaPrologRunner

    def native_gemm(activations, weight, out):
        torch.mm(activations, weight.t(), out=out)

    return GlmImage2MlaPrologRunner(
        project=native_gemm, postprocess=runner.postprocess, input_norm=runner.input_norm,
    )


def benchmark(runner, args, outputs, attrs, device, case, warmup, trials):
    calls = {"catlass": runner, "cann": _native_runner(runner)}
    buffers = {name: tuple(torch.empty_like(value) for value in outputs) for name in calls}
    for _ in range(warmup):
        for name, call in calls.items():
            call(*args, *buffers[name], **attrs)
    torch.npu.synchronize(device)
    reference, cache = case
    baseline_accuracy = validate(tuple(value.cpu() for value in buffers["cann"]), reference, cache)
    if not all(value["passed"] for value in baseline_accuracy.values()):
        raise ValueError("Native CANN baseline failed the capture's precision contract")

    events = {name: tuple(torch.npu.Event(enable_timing=True) for _ in range(2)) for name in calls}
    # NPU events are initialized when first recorded. Prime them before timing.
    for starts_ends in events.values():
        for event in starts_ends:
            event.record()
    torch.npu.synchronize(device)
    samples = {name: [] for name in calls}
    for index in range(trials):
        order = tuple(calls) if index % 2 == 0 else tuple(reversed(calls))
        for name in order:
            start, end = events[name]
            wall_start = time.perf_counter_ns()
            start.record()
            calls[name](*args, *buffers[name], **attrs)
            end.record()
            torch.npu.synchronize(device)
            wall_ms = (time.perf_counter_ns() - wall_start) / 1_000_000
            samples[name].append((start.elapsed_time(end), wall_ms))
    return {
        "scope": "Resolved runners with identical inputs and preallocated Q/K/V; CANN uses separate latent RMSNorm and postprocess",
        "baseline": "TorchNPU BF16 torch.mm(out=...) for all three projections with separate latent RMSNorm and postprocess",
        "baseline_precision": baseline_accuracy,
        "paired_trials": trials,
        "warmup": warmup,
        **{name: _summarize(values) for name, values in samples.items()},
    }


def profile(runner, args, outputs, attrs, device, directory):
    import torch_npu.profiler as profiler

    traces = {}
    for name, call in (("catlass", runner), ("cann", _native_runner(runner))):
        output_dir = directory / name
        before = set(output_dir.rglob("kernel_details.csv"))
        call(*args, *outputs, **attrs)
        torch.npu.synchronize(device)
        with profiler.profile(
            activities=(profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU),
            schedule=profiler.schedule(wait=0, warmup=5, active=5, repeat=1),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=profiler.AiCMetrics.PipeUtilization,
            ),
            on_trace_ready=profiler.tensorboard_trace_handler(str(output_dir)),
        ) as trace:
            for _ in range(10):
                call(*args, *outputs, **attrs)
                torch.npu.synchronize(device)
                trace.step()
        paths = sorted(set(output_dir.rglob("kernel_details.csv")) - before)
        if not paths:
            raise RuntimeError(f"No kernel_details.csv was exported for {name}")
        kernels = defaultdict(float)
        count = 0
        for path in paths:
            with path.open(newline="") as details:
                for row in csv.DictReader(details):
                    kernels[row["Type"]] += float(row["Duration(us)"])
                    count += 1
        if not count:
            raise RuntimeError(f"No kernels were recorded for {name}")
        traces[name] = {
            "active_calls": 5,
            "kernel_details": [str(path) for path in paths],
            "kernel_count_per_call": count / 5,
            "summed_device_us_per_call": sum(kernels.values()) / 5,
            "device_us_per_call_by_type": {key: value / 5 for key, value in sorted(kernels.items())},
        }
    return traces


def _descriptor(hardware, kernel_id):
    from flashinfer.runtime import get_global_registry

    choices = tuple(
        descriptor for descriptor in get_global_registry().descriptors()
        if descriptor.op == "attention.glm_image2_mla_prolog"
        and descriptor.backend.value == "ascendc"
        and hardware in descriptor.capability.soc_models
        and (kernel_id is None or kernel_id == descriptor.kernel_id)
    )
    if len(choices) != 1:
        raise ValueError(f"Expected one CATLASS prolog implementation for {hardware}, found {len(choices)}")
    return choices[0]


def _run(options):
    weights = load_weights(options.model_weights)
    checksum = hashlib.sha256()
    with options.archive.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            checksum.update(chunk)
    result = {
        "archive": str(options.archive), "weights": str(options.model_weights or "capture-seed-317"),
        "archive_sha256": checksum.hexdigest(),
        "torch": torch.__version__, "stages": {},
    }
    if not options.reference_only:
        import torch_npu
        from flashinfer.attention import glm_image2_mla_prolog
        from flashinfer.runtime.targets import ARCH22_SOCS, canonical_soc_model

        device = torch.device(options.device)
        torch.npu.set_device(device)
        device_name = torch.npu.get_device_name(device)
        hardware = canonical_soc_model(device_name)
        if hardware not in ARCH22_SOCS:
            raise ValueError(f"Replay requires an A2/A3 device, detected {device_name}")
        descriptor = _descriptor(hardware, options.kernel_id)
        result.update(device=device_name, torch_npu=torch_npu.__version__, kernel_id=descriptor.kernel_id)
        npu_weights = _npu_weights(weights, device)

    stages = ("prefill", "decode") if options.stage == "both" else (options.stage,)
    for stage in stages:
        sample, captured = read_capture(options.archive, stage, with_oracle=options.model_weights is not None)
        reference = golden(sample, weights)
        record = {"shape": [list(value.shape) for value in reference]}
        if options.reference_only:
            if captured is not None:
                record["captured_fa"] = validate(reference, captured, sample["cache"])
        else:
            args = _npu_inputs(sample, npu_weights, device)
            attrs = {"eps_input": sample["eps"], "eps_q": 1e-6, "eps_kv": 1e-6}
            outputs = glm_image2_mla_prolog(
                *args[:10], residual=args[10], gamma_input=args[11],
                backend="ascendc", kernel_id=descriptor.kernel_id, **attrs,
            )
            actual = tuple(value.cpu() for value in outputs)
            record["precision"] = validate(actual, reference, sample["cache"])
            if captured is not None:
                record["captured_fa"] = validate(actual, captured, sample["cache"])
            valid = all(value["passed"] for value in record["precision"].values())
            if (options.benchmark or options.profile_dir) and valid:
                resolved = descriptor.runner.resolve()
                if options.benchmark:
                    record["timing"] = benchmark(
                        resolved, args, outputs, attrs, device, (reference, sample["cache"]),
                        options.warmup, options.trials,
                    )
                if options.profile_dir:
                    record["profile"] = profile(
                        resolved, args, outputs, attrs, device, options.profile_dir / stage,
                    )
            provenance = descriptor.runner.provenance
            if provenance is not None:
                result["artifact"] = {
                    "source": provenance.source, "spec": provenance.spec_fingerprint,
                    "directory": str(provenance.directory),
                }
        result["stages"][stage] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--stage", choices=("both", "prefill", "decode"), default="both")
    parser.add_argument("--model-weights", type=Path, help="Seven matching BF16 layer-1 weights")
    parser.add_argument("--kernel-id", help="Select a specific arch22 CATLASS implementation")
    parser.add_argument("--reference-only", action="store_true", help="Run the CPU golden without an NPU")
    parser.add_argument("--benchmark", action="store_true", help="Also collect paired runner timings")
    parser.add_argument("--profile-dir", type=Path, help="Export separate Level1 traces for CATLASS and CANN")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=21)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.warmup < 1 or options.trials < 1 or (options.reference_only and (options.benchmark or options.profile_dir)):
        parser.error("Timing requires an NPU and positive warmup/trial counts")
    with torch.inference_mode():
        result = _run(options)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if options.output is not None:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(rendered + "\n")
    ok = all(
        entry["passed"]
        for stage in result["stages"].values()
        for key in ("precision", "captured_fa")
        for entry in stage.get(key, {}).values()
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
