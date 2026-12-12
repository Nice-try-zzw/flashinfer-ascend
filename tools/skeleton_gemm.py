"""Skeleton evaluation: time each bare GEMM stage with torch_npu matmul.

The fused operator is compared against the same two projections executed as
plain NPU matmuls (no quantization epilogue, no fusion). Results give the
`skeleton_ms` reference used by the optimize ledger.

Usage:
    python3 tools/skeleton_gemm.py --cases 1536x1,768x2 --output evidence/design/skeleton.json
"""

import argparse
import json
import time

import torch
import torch_npu

K1 = 4096
N1 = 1024
N2 = 5120


def time_matmul(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / iters


def run_case(t, ng, device):
    k2 = ng * N1
    x = torch.randn((t, ng, K1), dtype=torch.bfloat16, device=device) * 0.05
    woa = torch.randn((ng, N1, K1), dtype=torch.bfloat16, device=device) * 0.05
    y = torch.randn((t, k2), dtype=torch.bfloat16, device=device) * 0.1
    wob = torch.randn((N2, k2), dtype=torch.bfloat16, device=device) * 0.05

    def stage1():
        return [torch.matmul(x[:, g, :], woa[g].t()) for g in range(ng)]

    def stage2():
        return torch.matmul(y, wob.t())

    w1_ms = time_matmul(stage1)
    w2_bf16_ms = time_matmul(stage2)
    flops1 = 2 * t * ng * N1 * K1
    flops2 = 2 * t * N2 * k2
    return {
        "T": t,
        "NG": ng,
        "skeleton_W1_ms": w1_ms,
        "skeleton_W2_bf16_ms": w2_bf16_ms,
        "skeleton_W2_mxfp8_est_ms": w2_bf16_ms / 2.0,
        "skeleton_total_ms": w1_ms + w2_bf16_ms / 2.0,
        "skeleton_tflops_W1": flops1 / w1_ms / 1e9,
        "skeleton_tflops_W2_bf16": flops2 / w2_bf16_ms / 1e9,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="1536x1,768x2")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", default="evidence/design/skeleton.json")
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    results = []
    for token in args.cases.split(","):
        t, ng = (int(v) for v in token.strip().split("x"))
        result = run_case(t, ng, torch.device("npu", args.device))
        print(json.dumps(result, ensure_ascii=False), flush=True)
        results.append(result)

    payload = {
        "stage": "skeleton",
        "tool": "torch_npu matmul",
        "device": args.device,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cases": results,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print("skeleton_json=" + args.output)


if __name__ == "__main__":
    main()
