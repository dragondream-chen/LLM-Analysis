"""Drive fixed-shape plateaus for the optional, independent device-wide HBM pass.

Run inside the same isolated single-device container as bench_dsv41_mxfp8.py.
msprof --sys-hardware-mem=on --sys-hardware-mem-freq=100 --task-time=on \\
    --output=/tmp/hbm_scan --application="python3 hbm_dsv41_mxfp8.py"
"""
import time

import torch
import torch_npu

from bench_dsv41_mxfp8 import SHAPES, invoke, packed_fp8, scale


def main():
    torch.manual_seed(20261127)
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    if torch.npu.mem_get_info(dev)[0] < 4 * 1024 ** 3:
        raise RuntimeError("At least 4 GiB of free device memory is required")
    for m, k, n in SHAPES:
        x = packed_fp8((m, k), dev)
        w = packed_fp8((n, k), dev).t()
        xs = scale((m, k // 64, 2), dev)
        ws = scale((n, k // 64, 2), dev).transpose(0, 1)
        torch.npu.synchronize()
        start = time.monotonic()
        while time.monotonic() - start < .45:
            for _ in range(64):
                invoke(x, w, ws, xs)
            torch.npu.synchronize()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
