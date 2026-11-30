"""Validate ``muon_update`` against an FP64 CPU reference (``golden_muon``).

The reference mirrors ``golden_muon.muon_update``: EMA momentum, optional
Nesterov direction, Newton-Schulz (``ref_newton_schulz`` from the NS test),
shape scaling from ``golden_muon.update_scale`` and decoupled weight decay.
"""

import math

import pytest
import torch
import tilelang.testing
from muon_update import muon_update, update_scale
from test_newton_schulz import KELLER, ref_newton_schulz

# bf16 state/params are the floor for these tolerances (see the spec's §7.2).
TOL_VAR = {"bfloat16": 2e-2, "float16": 5e-3, "float32": 1e-5}
TOL_ACC = {"bfloat16": 1e-2, "float16": 2e-3, "float32": 1e-6}


def ref_muon_update(
    grad,
    var,
    accum,
    lr,
    momentum=0.95,
    nesterov=True,
    weight_decay=0.1,
    scale_mode=1,
    scale_const=0.2,
    scale_shape=None,
    ns_steps=5,
    ns_eps=1e-7,
    coefficients=None,
):
    g, w, m = (t.to(torch.float64) for t in (grad, var, accum))
    m_new = momentum * m + (1.0 - momentum) * g
    d = momentum * m_new + (1.0 - momentum) * g if nesterov else m_new
    o = ref_newton_schulz(d, steps=ns_steps, eps=ns_eps, coefficients=coefficients)
    s = update_scale(tuple(scale_shape) if scale_shape else w.shape, scale_mode, scale_const)
    w_new = w * (1.0 - lr * weight_decay) - (lr * s) * o
    return w_new.to(var.dtype), m_new.to(accum.dtype)


def _rel(out, ref):
    return (out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-12)


def _case(shape, dtype="bfloat16", seed=0, **kw):
    torch.manual_seed(seed)
    g = torch.randn(*shape)
    v = torch.randn(*shape) * 0.1
    mc = torch.randn(*shape) * 0.1
    w_ref, m_ref = ref_muon_update(g, v, mc, **kw)
    cast = lambda t: t.to(getattr(torch, dtype))  # noqa: E731
    gn, vn, mn = cast(g).npu(), cast(v).npu(), cast(mc).npu()
    out_v, out_m = muon_update(gn, vn, mn, **kw)
    assert out_v is vn and out_m is mn, "var/accum must be updated in place"
    return vn, mn, w_ref, m_ref


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("shape", [(32, 256), (64, 64), (96, 128), (128, 256), (128, 512), (128, 1024)])
def test_muon_update_shapes(shape):
    vn, mn, w_ref, m_ref = _case(shape, lr=0.02, scale_mode=2)
    assert _rel(vn.cpu(), w_ref) <= TOL_VAR["bfloat16"]
    assert _rel(mn.cpu(), m_ref) <= TOL_ACC["bfloat16"]


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_muon_update_dtypes(dtype):
    vn, mn, w_ref, m_ref = _case((128, 256), dtype=dtype, lr=0.02, scale_mode=2)
    assert _rel(vn.cpu(), w_ref) <= TOL_VAR[dtype]
    assert _rel(mn.cpu(), m_ref) <= TOL_ACC[dtype]


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "kw",
    [
        dict(nesterov=False),
        dict(momentum=0.0),
        dict(momentum=0.9),
        dict(weight_decay=0.0),
        dict(weight_decay=0.5),
        dict(ns_steps=0),
        dict(ns_steps=1),
        dict(scale_mode=0),
        dict(scale_mode=1, scale_const=0.2),
        dict(scale_mode=1, scale_const=1.0),
    ],
)
def test_muon_update_options(kw):
    args = dict(lr=0.02, scale_mode=2)
    args.update(kw)
    vn, mn, w_ref, m_ref = _case((128, 256), **args)
    assert _rel(vn.cpu(), w_ref) <= TOL_VAR["bfloat16"], kw
    assert _rel(mn.cpu(), m_ref) <= TOL_ACC["bfloat16"], kw


@tilelang.testing.requires_ascend
def test_muon_update_wide_first_side_transposes():
    """m > n is transposed internally and restored; matches the golden exactly."""
    vn, mn, w_ref, m_ref = _case((256, 128), lr=0.02, scale_mode=2)
    assert vn.shape == (256, 128)
    assert _rel(vn.cpu(), w_ref) <= TOL_VAR["bfloat16"]
    assert _rel(mn.cpu(), m_ref) <= TOL_ACC["bfloat16"]


@tilelang.testing.requires_ascend
def test_muon_update_scale_shape_overrides():
    """Sharded state: the scale must follow the global shape, not the tile."""
    torch.manual_seed(0)
    g = torch.randn(128, 256)
    v = torch.randn(128, 256) * 0.1
    mc = torch.randn(128, 256) * 0.1
    w_ref, _ = ref_muon_update(g, v, mc, lr=0.02, scale_mode=1, scale_const=0.2,
                               scale_shape=(256, 1024))
    cast = lambda t: t.bfloat16().npu()  # noqa: E731
    vn = cast(v)
    muon_update(cast(g), vn, cast(mc), 0.02, scale_mode=1, scale_const=0.2,
                scale_shape=(256, 1024))
    assert _rel(vn.cpu(), w_ref) <= TOL_VAR["bfloat16"]


@tilelang.testing.requires_ascend
def test_muon_update_lr_tensor_and_float_match():
    torch.manual_seed(0)
    g = torch.randn(64, 128).bfloat16().npu()
    v = (torch.randn(64, 128) * 0.1).bfloat16()
    mc = (torch.randn(64, 128) * 0.1).bfloat16()
    v_float, m_float = v.npu(), mc.npu()
    v_tens, m_tens = v.npu(), mc.npu()
    muon_update(g, v_float, m_float, 0.02, scale_mode=2)
    lr = torch.tensor([0.02], dtype=torch.float32, device="npu")
    muon_update(g, v_tens, m_tens, lr, scale_mode=2)
    assert torch.equal(v_float, v_tens) and torch.equal(m_float, m_tens)


@tilelang.testing.requires_ascend
def test_muon_update_lr_zero_keeps_var():
    torch.manual_seed(0)
    g = torch.randn(64, 128).bfloat16().npu()
    v = torch.randn(64, 128).bfloat16().npu()
    mc = torch.zeros(64, 128, dtype=torch.bfloat16, device="npu")
    v0 = v.clone()
    muon_update(g, v, mc, 0.0, scale_mode=2)
    assert torch.equal(v, v0), "lr=0 must leave the parameters untouched"
    assert mc.abs().max().item() > 0, "the momentum still updates"


@tilelang.testing.requires_ascend
def test_muon_update_rejects_bad_input():
    g = torch.randn(64, 128).bfloat16().npu()
    v = torch.randn(64, 128).bfloat16().npu()
    mc = torch.zeros(64, 128, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError):
        muon_update(g, v, torch.zeros(64, 64, dtype=torch.bfloat16, device="npu"), 0.02)
    with pytest.raises(ValueError):
        muon_update(g, v.float(), mc, 0.02)  # dtype mismatch
    with pytest.raises(ValueError):
        muon_update(g.unsqueeze(0), v.unsqueeze(0), mc.unsqueeze(0), 0.02)  # 3-D not in v1
    with pytest.raises(ValueError):
        muon_update(g, v, mc, 0.02, momentum=1.0)
    with pytest.raises(ValueError):
        muon_update(g, v, mc, 0.02, weight_decay=-1.0)
    with pytest.raises(ValueError):
        muon_update(torch.randn(256, 256).bfloat16().npu(),
                    torch.randn(256, 256).bfloat16().npu(),
                    torch.zeros(256, 256, dtype=torch.bfloat16, device="npu"), 0.02)


def test_update_scale_matches_golden():
    assert update_scale((128, 256), 0) == 1.0
    assert update_scale((128, 256), 1, 0.2) == pytest.approx(0.2 * math.sqrt(256))
    assert update_scale((128, 256), 2) == pytest.approx(math.sqrt(1.0))
    assert update_scale((256, 128), 2) == pytest.approx(math.sqrt(2.0))
    assert update_scale((64, 64), 2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        update_scale((128, 256), 3)
