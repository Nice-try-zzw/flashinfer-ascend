"""Profile the public prolog against the original GLM-Image-2 case1 ZIP golden."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from types import ModuleType
from zipfile import ZipFile

import torch

from tools.glm_image2_mla_prolog.replay import (
    CAPTURE, DEFAULT_ARCHIVE, _descriptor, _npu_inputs, _npu_weights, read_capture, validate,
)


def original_golden(archive):
    name = f"{CAPTURE}/golden.py"
    with ZipFile(archive) as capture:
        entry = capture.getinfo(name)
        if entry.file_size > 2**16:
            raise ValueError("Case1 golden.py is too large")
        source = capture.read(entry)
    digest = hashlib.sha256(source).hexdigest()
    if digest != "e9d5b7053d311002e78efa5da96457bc513789a78a240c3ae5c78f92f8865e37":
        raise ValueError("Unrecognized case1 golden.py")
    golden = ModuleType("glm_image2_case1_golden")
    exec(compile(source, name, "exec"), golden.__dict__)
    return golden, digest


def benchmark(calls, trials):
    events = {name: (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for name in calls}
    for _ in range(8):
        for call in calls.values():
            call()
    for start, end in events.values():
        start.record()
        end.record()
    torch.npu.synchronize()
    samples = {name: [] for name in calls}
    for index in range(trials):
        for name in (calls if index % 2 == 0 else reversed(calls)):
            start, end = events[name]
            start.record()
            calls[name]()
            end.record()
            torch.npu.synchronize()
            samples[name].append(1000 * start.elapsed_time(end))
    return {name: {"p50_us": median(times), "samples_us": times} for name, times in samples.items()}


def profile(call, directory):
    import torch_npu.profiler as profiler

    directory.mkdir(parents=True, exist_ok=False)
    with profiler.profile(
        activities=(profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU),
        schedule=profiler.schedule(wait=0, warmup=5, active=5, repeat=1),
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1, aic_metrics=profiler.AiCMetrics.PipeUtilization),
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
    ) as trace:
        for _ in range(10):
            call()
            torch.npu.synchronize()
            trace.step()
    path, = directory.rglob("kernel_details.csv")
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: Decimal(row["Start Time(us)"]))
    # A synchronized eager call submits the same ordered set on one stream each step.
    # Some CANN releases leave Step Id blank on MIX tasks at the step boundary.
    width, remainder = divmod(len(rows), 5)
    if remainder or width == 0:
        raise RuntimeError(f"Incomplete trace at {path}")
    sequence = [(row["Type"], row["Accelerator Core"]) for row in rows[:width]]
    times, spans = [], []
    for step in range(5):
        group = rows[step * width:(step + 1) * width]
        if [(r["Type"], r["Accelerator Core"]) for r in group] != sequence:
            raise RuntimeError(f"Inconsistent kernel sequence at {path}")
        times.append([float(r["Duration(us)"]) for r in group])
        start = Decimal(group[0]["Start Time(us)"])
        end = max(Decimal(r["Start Time(us)"]) + Decimal(r["Duration(us)"]) for r in group)
        spans.append(float(end - start))
    per_kernel = [dict(op=op, engine=engine, mean_us=mean(samples))
                  for (op, engine), samples in zip(sequence, zip(*times))]
    engines = Counter()
    for entry in per_kernel:
        engines[entry["engine"]] += entry["mean_us"]
    return dict(csv=str(path), task_count=width, kernels=per_kernel, engine_us=dict(engines),
                task_sum_us=mean(map(sum, times)), span_p50_us=median(spans))


def main():
    from flashinfer.attention import glm_image2_mla_prolog
    from flashinfer.runtime import current_hardware

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", default=41, type=int)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch_npu

    torch.set_num_threads(2)
    torch.npu.set_device(0)
    golden, digest = original_golden(args.archive)
    cpu_weights = golden.random_weights()
    device = torch.device("npu:0")
    weights = _npu_weights(cpu_weights, device)
    descriptor = _descriptor(current_hardware().soc_model, None)
    result = dict(archive=str(args.archive), golden_sha256=digest, seed=317, torch=torch.__version__,
                  torch_npu=torch_npu.__version__, device=torch.npu.get_device_name(0),
                  kernel_id=descriptor.kernel_id, cases={})
    with torch.inference_mode():
        for stage in ("prefill", "decode"):
            sample, _ = read_capture(args.archive, stage)
            expected, = golden.prolog(sample, cpu_weights)
            operands = _npu_inputs(sample, weights, device)
            hidden, cos, sin, pk, pv, residual = (operands[i] for i in (0, 6, 7, 8, 9, 10))
            data = dict(sample, hidden=hidden, residual=residual, cos=cos, sin=sin,
                        cache=dict(key=pk, value=pv) if sample["cache"] is not None else None)
            calls = dict(golden=lambda: golden.prolog(data, weights)[0],
                         fused=lambda: glm_image2_mla_prolog(*operands[:10], residual=residual,
                                                            gamma_input=operands[11], eps_input=sample["eps"],
                                                            backend="ascendc", kernel_id=descriptor.kernel_id))
            accuracy = {name: validate(tuple(t.cpu() for t in call()), expected, sample["cache"])
                        for name, call in calls.items()}
            if not all(m["passed"] for values in accuracy.values() for m in values.values()):
                raise RuntimeError(f"{stage} precision failed: {accuracy}")
            provenance = descriptor.runner.provenance
            result["artifact"] = dict(source=provenance.source, spec=provenance.spec_fingerprint)
            timing = benchmark(calls, args.trials)
            traces = {name: profile(call, args.output / stage / name) for name, call in calls.items()}
            engines = traces["golden"]["engine_us"]
            cube = engines.get("AI_CORE", 0) + engines.get("MIX_AIC", 0)
            vector = engines.get("AI_VECTOR_CORE", 0) + engines.get("MIX_AIV", 0)
            if not cube or not vector:
                raise RuntimeError(f"{stage} benchmark did not record both Cube and Vector kernels")
            target = cube + vector / 2
            result["cases"][stage] = dict(accuracy=accuracy, timing=timing, profile=traces, target_us=target)
            (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
            print(stage, "device_us", traces["fused"]["task_sum_us"], "target_us", target,
                  "public_stream_p50_us", timing["fused"]["p50_us"], flush=True)


if __name__ == "__main__":
    main()
