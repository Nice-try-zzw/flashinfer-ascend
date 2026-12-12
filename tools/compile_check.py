"""Compile-only validation: build the kernel artifact for a given core count.

`tla.compile` evaluates every L1/L0C/L0/UB capacity and layout constant, so a
successful compile proves the tiling is legal for that core count. No launch is
performed (a 36-block launch cannot be executed on a 32-cube part).
"""

import argparse
import os
import sys

import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flashinfer.catlass_dsl.attention.attn_epilogue import attn_epilogue as ae  # noqa: E402

K1 = 4096
N1 = 1024
N2 = 5120
MX = 32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="768x2,1536x1")
    parser.add_argument("--cores", default="36")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    ok = True
    for cores_token in args.cores.split(","):
        cores = int(cores_token)
        hw = ae._cores(args.device)
        ae._cores = lambda dev, _c=cores: _c
        ae._ARTIFACTS.clear()
        for token in args.cases.split(","):
            t, ng = (int(v) for v in token.strip().split("x"))
            tiles = ae._tiles(t, ng, cores)
            x = torch.zeros((t, ng * 8, 512), dtype=torch.bfloat16, device=device)
            woa = torch.zeros((ng * N1, K1), dtype=torch.bfloat16, device=device)
            wob = torch.zeros((N2, ng * N1), dtype=torch.float8_e4m3fn, device=device)
            descale = torch.full((N2, ng * N1 // MX), 127, dtype=torch.uint8,
                                 device=device).view(torch.float8_e8m0fnu)
            try:
                prepared = ae.prepare_attn_epilogue(x, woa, wob, descale)
                compiled = prepared._artifact is not None
                status = "compiled" if compiled else "skipped"
            except Exception as exc:  # noqa: BLE001
                ok = False
                status = "FAILED: %s" % str(exc).splitlines()[0]
            print("cores=%d T=%d NG=%d m=%d m_tiles=%d n1=%d n2=%d l0k=%d l0k2=%d "
                  "l1_slots=(%d,%d) pipe_ep=%s -> %s"
                  % (cores, t, ng, tiles.m, tiles.m_tiles, tiles.n1, tiles.n2,
                     tiles.l0k, tiles.l0k2, tiles.l1_slots1, tiles.l1_slots2,
                     tiles.pipeline_epilogue, status), flush=True)
            del x, woa, wob, descale, prepared
            torch.npu.empty_cache()
        ae._cores = lambda dev, _c=hw: _c
    print("compile_check_ok=%s" % ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
