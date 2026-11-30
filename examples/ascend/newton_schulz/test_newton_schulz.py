"""Validate the Newton-Schulz polar iteration against an FP64 CPU reference.

The reference below mirrors ``golden_muon.newton_schulz(transpose=0)`` from the
Muon operator spec so the test stays self-contained: FP64 math, Frobenius
normalization, then ``X <- (a*I + b*A + c*A^2) @ X`` per step with the schedule
repeating its last triple.
"""

import pytest
import torch
import tilelang
import tilelang.testing
from kernel import _pick_chunk, newton_schulz

KELLER = [(3.4445, -4.7750, 2.0315)]
YOU = [
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
]
PRESETS = {"keller": KELLER, "you": YOU}
SCHEDULES = {"keller": KELLER, "you": YOU, "keller6": KELLER + [(1.0, 2.0, -1.0)]}

# bf16 keeps ~8 mantissa bits through 5 Cube GEMM steps, so the fp64-vs-bf16
# gap is dominated by the output rounding, not the recurrence.
TOL = {"bfloat16": 2e-2, "float16": 5e-3, "float32": 1e-5}


def ref_newton_schulz(x, steps=5, eps=1e-7, coefficients=None):
    schedule = list(coefficients or KELLER)
    y = x.to(torch.float64)
    if y.shape[-2] > y.shape[-1]:
        y = y.transpose(-2, -1).contiguous()
    y = y / (y.norm() + eps)
    for k in range(steps):
        a, b, c = schedule[min(k, len(schedule) - 1)]
        gram = y @ y.transpose(-2, -1)
        y = a * y + (b * gram + c * (gram @ gram)) @ y
    if x.shape[-2] > x.shape[-1]:
        y = y.transpose(-2, -1).contiguous()
    return y


def _rel(out, ref):
    return (out.float() - ref).norm().item() / ref.norm().item()


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("shape", [(32, 256), (64, 64), (96, 224), (128, 256), (128, 512), (128, 1024)])
@pytest.mark.parametrize("steps", [0, 1, 3, 5])
def test_newton_schulz_shapes(shape, steps):
    m, n = shape
    torch.manual_seed(0)
    x = torch.randn(m, n).bfloat16()
    out = newton_schulz(x.npu(), steps=steps).cpu()
    rel = _rel(out, ref_newton_schulz(x, steps=steps))
    assert rel <= TOL["bfloat16"], f"{shape} steps={steps}: rel={rel:.3e}"


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_newton_schulz_dtypes(dtype):
    torch.manual_seed(0)
    x = torch.randn(128, 256).to(getattr(torch, dtype))
    out = newton_schulz(x.npu(), steps=5).cpu()
    rel = _rel(out, ref_newton_schulz(x, steps=5))
    assert rel <= TOL[dtype], f"{dtype}: rel={rel:.3e}"


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_newton_schulz_schedules(name):
    # The kernel takes a flat (a, b, c, ...) list; the reference takes triples.
    flat = [v for triple in SCHEDULES[name] for v in triple]
    torch.manual_seed(0)
    x = torch.randn(128, 256).bfloat16()
    out = newton_schulz(x.npu(), steps=4, coefficients=flat).cpu()
    rel = _rel(out, ref_newton_schulz(x, steps=4, coefficients=SCHEDULES[name]))
    assert rel <= TOL["bfloat16"], f"{name}: rel={rel:.3e}"


@tilelang.testing.requires_ascend
def test_newton_schulz_wide_first_side_transposes():
    """m > n follows the golden's auto-transpose rule, not the (m, n) tiling."""
    torch.manual_seed(0)
    x = torch.randn(512, 64).bfloat16()
    out = newton_schulz(x.npu(), steps=5).cpu()
    assert out.shape == x.shape
    rel = _rel(out, ref_newton_schulz(x, steps=5))
    assert rel <= TOL["bfloat16"], f"rel={rel:.3e}"


@tilelang.testing.requires_ascend
def test_newton_schulz_zero_and_eps():
    zeros = torch.zeros(64, 128).bfloat16()
    out = newton_schulz(zeros.npu(), steps=5)
    assert torch.isfinite(out).all() and out.abs().max().item() == 0.0

    # A tiny norm must still normalize to a unit direction. (1e-15 keeps the
    # squared values in the FP32 normal range; 1e-20 would land in subnormals.)
    x = (torch.randn(64, 128) * 1e-15).bfloat16()
    out = newton_schulz(x.npu(), steps=0).float()
    ref = ref_newton_schulz(x.float(), steps=0).float()
    assert _rel(out.cpu(), ref) <= 1e-2


@tilelang.testing.requires_ascend
def test_newton_schulz_rejects_untiled_shapes():
    x = torch.randn(256, 256).bfloat16().npu()  # min side exceeds the v1 tile
    with pytest.raises(ValueError):
        newton_schulz(x)
    x = torch.randn(128, 100).bfloat16().npu()  # not a multiple of 32
    with pytest.raises(ValueError):
        newton_schulz(x)


def test_pick_chunk():
    assert _pick_chunk(256) == 128
    assert _pick_chunk(256, cap=256) == 256
    assert _pick_chunk(96) == 32  # not a power of two
    assert _pick_chunk(160) == 32
    assert _pick_chunk(224) == 32
    assert _pick_chunk(4096) == 128
    assert _pick_chunk(4096, cap=256) == 256
    with pytest.raises(ValueError):
        _pick_chunk(100)
