"""Exercise MLA prolog rank-local heads on distinct NPUs without collectives."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, required=True,
                        help="distinct logical NPU indices, one per TP rank")
    options = parser.parse_args()
    devices = options.devices

    from tests.operators.test_glm_image2_mla_prolog import (
        FULL_HEAD_COUNT, LOCAL_HEAD_COUNTS, TP_CASES, exercise_tp_ranks,
    )

    tp_sizes = tuple(sorted(FULL_HEAD_COUNT // heads for heads in LOCAL_HEAD_COUNTS))
    if len(devices) not in tp_sizes or len(set(devices)) != len(devices):
        parser.error(f"--devices requires distinct NPU indices and a TP size in {tp_sizes}")

    import torch
    import torch_npu

    if not torch.npu.is_available() or any(not 0 <= index < torch.npu.device_count() for index in devices):
        parser.error("--devices includes an unavailable NPU")
    device_names = [torch.npu.get_device_name(index) for index in devices]
    if len(set(device_names)) != 1:
        parser.error("all selected NPUs must use the same SoC model")

    torch.set_num_threads(min(torch.get_num_threads(), 6))
    for tokens, prefix, raw, rope_cols in TP_CASES:
        differences = exercise_tp_ranks(
            torch, torch_npu, devices, tokens=tokens, prefix=prefix, raw=raw, rope_cols=rope_cols,
        )
        print(json.dumps({
            "status": "passed",
            "tp_size": len(devices),
            "local_heads": FULL_HEAD_COUNT // len(devices),
            "logical_devices": devices,
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "device_names": device_names,
            "tokens": tokens,
            "prefix": prefix,
            "bitwise_differences": dict(zip(("q", "k", "v"), differences)),
        }), flush=True)


if __name__ == "__main__":
    main()
