"""Paired candidate/reference benchmark for attention.attn_epilogue.

Measurement contract:
  * `mean_ms`  = end2end per call (host enqueue + device), the optimize metric.
  * `device_ms`= per-call NPU kernel duration from device events.
  * `host_gap_ms` = mean_ms - device_ms, host-side cost inside `run`.

Usage:
    python3 tools/bench.py --workload workload_dev.jsonl --output evidence/round-000/result.json
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reference import reference  # noqa: E402

K1 = 4096
N1 = 1024
N2 = 5120
MX = 32


def kernel_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def build_inputs(t, ng, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.rand((t, ng, K1), generator=generator, dtype=torch.float32) - 0.5)
    x = (x * 0.5).to(torch.bfloat16).npu()
    woa = (torch.randn((ng, N1, K1), generator=generator, dtype=torch.float32) * 0.05)
    woa = woa.to(torch.bfloat16).npu()
    wob = (torch.randn((N2, ng * N1), generator=generator, dtype=torch.float32) * 0.05)
    wob = wob.to(torch.float8_e4m3fn).npu()
    descale = torch.full((N2, ng * N1 // MX), 127, dtype=torch.uint8).npu()
    descale = descale.view(torch.float8_e8m0fnu)
    return (x.view(t, ng * 8, 512), woa.view(ng * N1, K1), wob, descale)


def measure(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    host_start = time.perf_counter()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    host_ms = (time.perf_counter() - host_start) * 1e3 / iters
    device_ms = start.elapsed_time(end) / iters

    return {
        "device_ms": device_ms,
        "mean_ms": host_ms,
        "host_gap_ms": host_ms - device_ms,
    }


def compare(actual, expected, atol, rtol):
    diff = (actual.float() - expected.float()).abs()
    bound = atol + rtol * expected.float().abs()
    exceed = (diff > bound)
    mismatches = int(exceed.sum().item())
    elements = int(diff.numel())
    finite = bool(torch.isfinite(actual.float()).all().item())
    # MX quantization is a step function: a BF16-ULP change in the intermediate
    # can flip one payload and move a single output element by one BF16 step.
    # Accept a per-mille-of-a-percent budget of such boundary flips.
    tolerance = max(1, elements // 1000000)
    return {
        "max_abs_error": diff.max().item(),
        "mismatch_count": mismatches,
        "elements": elements,
        "mismatch_budget": tolerance,
        "finite": finite,
        "ok": bool(finite and mismatches <= tolerance),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", default="workload_dev.jsonl")
    parser.add_argument("--kernel",
                        default="flashinfer/catlass_dsl/attention/attn_epilogue/attn_epilogue.py")
    parser.add_argument("--output", default="evidence/round-000/result.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--ref-iters", type=int, default=5)
    parser.add_argument("--cores", type=int, default=0)
    parser.add_argument("--tiles-override", default="", help="python kwargs for Tiles fields")
    parser.add_argument("--only", default="", help="comma separated uuids")
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    from flashinfer.catlass_dsl.attention.attn_epilogue import attn_epilogue as ae

    hw_cores = ae._cores(args.device)
    if args.cores:
        ae._cores = lambda device: args.cores
    cores = args.cores or hw_cores

    overrides = {}
    if args.tiles_override:
        for item in args.tiles_override.split(","):
            key, _, value = item.partition("=")
            overrides[key.strip()] = eval(value.strip())
        from dataclasses import replace

        base_tiles = ae._tiles

        def patched(t, groups, cores, _base=base_tiles, _ov=dict(overrides)):
            return replace(_base(t, groups, cores), **_ov)

        ae._tiles = patched

    only = set(filter(None, (u.strip() for u in args.only.split(","))))
    cases = []
    with open(args.workload, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if only and row["uuid"] not in only:
                continue
            cases.append(row)

    results = []
    for index, row in enumerate(cases):
        t = row["inputs"]["T"]
        ng = row["inputs"]["NG"]
        inputs = build_inputs(t, ng, torch.device("npu", args.device), seed=index)

        expected = reference(*inputs)

        prepared = ae.prepare_attn_epilogue(*inputs)
        actual = prepared.run()
        torch.npu.synchronize()
        accuracy = compare(actual, expected, 0.02, 0.02)

        cand = measure(lambda: prepared.run(), args.warmup, args.iters)
        ref = None
        if not args.skip_reference:
            with torch.npu.device(args.device):
                ref = measure(lambda: reference(*inputs), 1, args.ref_iters)

        entry = {
            "uuid": row["uuid"],
            "T": t,
            "NG": ng,
            "candidate": cand,
            "reference": ref,
            "accuracy": accuracy,
        }
        results.append(entry)
        print(
            "case %-18s T=%-5d NG=%d device_ms=%8.3f end2end_ms=%8.3f "
            "ref_ms=%s acc_ok=%s max_abs=%.4f"
            % (
                row["uuid"], t, ng, cand["device_ms"], cand["mean_ms"],
                ("%8.3f" % ref["device_ms"]) if ref else "     n/a",
                accuracy["ok"], accuracy["max_abs_error"],
            ),
            flush=True,
        )
        del inputs, expected, actual, prepared
        torch.npu.empty_cache()

    payload = {
        "kernel": args.kernel,
        "kernel_sha256": kernel_sha256(args.kernel),
        "device": args.device,
        "hw_cores": hw_cores,
        "cores": cores,
        "tiles_override": overrides,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "warmup": args.warmup,
        "iters": args.iters,
        "cases": results,
    }
    cand_dev = [case["candidate"]["device_ms"] for case in results]
    cand_e2e = [case["candidate"]["mean_ms"] for case in results]
    payload["performance"] = {
        "candidate": {
            "mean_ms": statistics.mean(cand_e2e),
            "median_ms": statistics.median(cand_e2e),
            "sum_device_ms": sum(cand_dev),
            "all_ms": cand_e2e,
        }
    }
    if not args.skip_reference:
        ref_dev = [case["reference"]["device_ms"] for case in results]
        payload["performance"]["reference"] = {
            "mean_ms": statistics.mean([case["reference"]["mean_ms"] for case in results]),
            "sum_device_ms": sum(ref_dev),
        }
    payload["accuracy_ok"] = all(case["accuracy"]["ok"] for case in results)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print("result_json=" + args.output)
    print("candidate_sum_device_ms=%.3f mean_end2end_ms=%.3f accuracy_ok=%s"
          % (payload["performance"]["candidate"]["sum_device_ms"],
             payload["performance"]["candidate"]["mean_ms"], payload["accuracy_ok"]))


if __name__ == "__main__":
    main()
