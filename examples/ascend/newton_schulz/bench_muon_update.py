"""Latency of ``muon_update`` on Ascend, stage by stage.

Same timing approach as ``bench_newton_schulz.py``: ``do_bench`` is unusable
here (its L2 flush fails with 207002 / land 207000 on this device), so the
already-compiled kernels are queued ``--reps`` times behind one synchronization.

Stages: ``prep`` (momentum + Nesterov + Frobenius norm), ``iterate`` (NS steps
on the FP32 workspace) and ``apply`` (decoupled decay + scaled update).

    python bench_muon_update.py [--steps 5] [--reps 100]
"""

import argparse
import time

import torch

from kernel import ns_iterate
from muon_update import _build, muon_update, update_scale

SHAPES = [(32, 256), (64, 256), (128, 256), (128, 512), (128, 1024), (128, 2048), (128, 4096)]


def time_call(fn, reps):
    fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / reps * 1e6  # us


def bench_shape(m, n, steps, reps, dtype="bfloat16"):
    t = getattr(torch, dtype)
    g = torch.randn(m, n, device="npu").to(t)
    v = (torch.randn(m, n, device="npu") * 0.1).to(t)
    mo = (torch.randn(m, n, device="npu") * 0.1).to(t)
    ws = torch.empty((m, n), dtype=torch.float32, device="npu")
    dummy = torch.empty(1, dtype=torch.float32, device="npu")
    prep_fn, it_fn, apply_fn, coef = _build(
        m, n, dtype, 0.95, True, steps, 1e-7, None, 0.1, update_scale((m, n), 2), g.device
    )

    prep_us = time_call(lambda: prep_fn(g, mo, mo, ws), reps)
    it_us = time_call(lambda: it_fn(ws, coef, dummy), reps) if it_fn is not None else 0.0
    app_us = time_call(lambda: apply_fn(v, ws, 0.02), reps)
    total_us = time_call(lambda: muon_update(g, v, mo, 0.02, scale_mode=2, ws=ws), reps)
    flops = steps * (4.0 * m * m * n + 2.0 * m**3) / (it_us * 1e-6) / 1e12 if it_us else 0.0
    gbps = m * n * (2 * 4 + 4 * 2 + 4) / (total_us * 1e-6) / 1e9  # rough GM traffic, bytes/elem
    print(
        f"{m:4d}x{n:<5d} | prep {prep_us:7.2f} us | iterate {it_us:8.2f} us ({flops:5.2f} TFLOPS) | "
        f"apply {app_us:7.2f} us | total {total_us:8.2f} us ({gbps:6.1f} GB/s)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    torch.npu.set_device(0)
    for m, n in SHAPES:
        bench_shape(m, n, args.steps, args.reps, args.dtype)
