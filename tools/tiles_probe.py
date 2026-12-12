"""Print the tiling the kernel will pick for the dev workload (host side only)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch_npu  # noqa: E402

from flashinfer.catlass_dsl.attention.attn_epilogue import attn_epilogue as ae  # noqa: E402

torch.npu.set_device(int(os.environ.get("PROBE_DEVICE", "0")))
hw = ae._cores(0)
for cores in (int(v) for v in os.environ.get("PROBE_CORES", str(hw)).split(",")):
    print("=== cores", cores)
    for path in sys.argv[1:]:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            t = row["inputs"]["T"]
            ng = row["inputs"]["NG"]
            tiles = ae._tiles(t, ng, cores)
            print("  %-18s T=%-5d NG=%d m=%-3d m_tiles=%d n1=%-3d n2=%-3d k1=%-4d k2=%-4d "
                  "l0k=%-3d l0k2=%-3d slots=(%d,%d) pipe_ep=%s"
                  % (row["uuid"], t, ng, tiles.m, tiles.m_tiles, tiles.n1, tiles.n2,
                     tiles.k1, tiles.k2, tiles.l0k, tiles.l0k2,
                     tiles.l1_slots1, tiles.l1_slots2, tiles.pipeline_epilogue))
