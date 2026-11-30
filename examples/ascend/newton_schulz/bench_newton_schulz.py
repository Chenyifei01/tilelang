"""Latency of the Newton-Schulz pair on Ascend.

Timing note: ``tilelang.profiler.do_bench`` cannot use its event/msprof backends
here (its L2 flush calls ``aclrtDeviceL2CacheFlush``, which returns 207000 on
this device), and its ``wall`` backend synchronizes per call, so a 10us kernel
shows up as ~50us of launch + Python overhead. This script instead queues
``--reps`` calls of the already-compiled kernel and divides, which measures
steady-state device time per call.

Reports the normalize pass, the iteration (``steps`` Newton-Schulz steps), the
resulting FLOP rate for the iteration (``steps * (4*m^2*n + 2*m^3)`` per the
operator spec) and the GM bandwidth of the normalize pass.

    python bench_newton_schulz.py [--steps 5] [--reps 100]
"""

import argparse
import time

import torch

from kernel import build_kernels, newton_schulz

SHAPES = [(32, 256), (64, 256), (128, 256), (128, 512), (128, 1024), (128, 2048), (128, 4096)]


def time_call(fn, reps):
    fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / reps * 1e6  # us


def bench_shape(m, n, steps, reps):
    x = torch.randn(m, n, device="npu").bfloat16()
    ws = torch.empty((m, n), dtype=torch.float32, device="npu")
    norm_fn, it_fn, coef = build_kernels(m, n, steps=steps, device=x.device)

    norm_us = time_call(lambda: norm_fn(x, ws), reps)
    it_us = time_call(lambda: it_fn(ws, coef), reps) if it_fn is not None else 0.0
    total_us = time_call(lambda: newton_schulz(x, steps=steps, ws=ws), reps)

    tflops = steps * (4.0 * m * m * n + 2.0 * m**3) / (it_us * 1e-6) / 1e12 if it_us else 0.0
    # normalize reads X twice (bf16) and writes the FP32 workspace once
    gbps = m * n * 8 / (norm_us * 1e-6) / 1e9
    print(
        f"{m:4d}x{n:<5d} steps={steps:<2d} | normalize {norm_us:7.2f} us ({gbps:6.1f} GB/s) | "
        f"iterate {it_us:8.2f} us ({tflops:6.2f} TFLOPS) | wrapper {total_us:8.2f} us"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--reps", type=int, default=100)
    args = parser.parse_args()
    torch.npu.set_device(0)
    for m, n in SHAPES:
        bench_shape(m, n, args.steps, args.reps)
