"""Refresh solution.json so its kernel digest matches the on-disk implementation."""

import hashlib
import json
import os
import sys

KERNEL = "flashinfer/catlass_dsl/attention/attn_epilogue/attn_epilogue.py"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    path = os.path.join(ROOT, KERNEL)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    solution = {
        "op": "attention.attn_epilogue",
        "spec": {"entry_point": KERNEL + "::run", "language": "catlass_dsl"},
        "kernel_sha256": digest,
        "sources": [{"path": KERNEL}],
    }
    out = os.path.join(ROOT, "solution.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(solution, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print("kernel_sha256=" + digest)
    print("solution_json=" + out)


if __name__ == "__main__":
    sys.exit(main())
