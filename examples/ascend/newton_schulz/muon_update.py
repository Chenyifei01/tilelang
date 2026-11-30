"""Muon parameter update on Ascend (TileLang).

One optimizer step, mirroring ``golden_muon.muon_update``:

    M' = beta*M + (1-beta)*G
    D  = beta*M' + (1-beta)*G          (nesterov)  == beta^2*M + (1-beta^2)*G
       = M'                            (otherwise)
    O  = NS(D / (||D||_F + eps))
    W' = W*(1 - lr*wd) - (lr*s)*O

Three kernels, all with the ``min(m, n)`` side first and column-chunked so
neither L1 nor UB scales with the long side:

1. ``muon_prep`` -- pass 1 walks the column chunks, writes ``M'`` to ``ACCUM``
   and the un-normalized ``D`` to the FP32 workspace ``WS`` while reducing
   ``sum(D^2)``; a tiny in-VF reduction combines the per-chunk sums into
   ``1/(sqrt(sum) + eps)``; pass 2 rescales ``WS`` in place. ``D`` is therefore
   stored once and never recomputed (``D = beta^2 M + (1-beta^2) G`` is the
   Nesterov identity that removes the need for the updated ``M'``).
2. ``ns_iterate`` (``kernel.py``, ``emit_output=False``) -- the NS steps,
   leaving the near-orthogonal ``O`` in ``WS`` as FP32.
3. ``muon_apply`` -- ``V = V*retain - coef*WS`` with ``retain = 1 - lr*wd`` and
   ``coef = lr*s`` read from a small FP32 GM tensor, so ``lr`` stays dynamic
   without recompiling.

The m>n auto transpose (same rule as the golden) happens in the wrapper.
"""

import math

import torch
import tilelang
import tilelang.ascend.language as T
from kernel import _check_shape, _pick_chunk, ns_iterate, resolve_schedule

# The prep/apply kernels keep whole rows of the input inside the VF (plain,
# non-dual copies) because the norm reduction has to see every row: with a
# dual_copy row split each AI vector core would only sum its own half, which
# shrinks ``||D||_F`` by sqrt(2). Plain copies stage identical data in both
# cores, so both compute the full sum. The chunk length is bounded by the
# resulting UB footprint instead.
_UB_BUDGET = 200_000


def _chunk_cap(m, dtype, per_element):
    elsize = 4 if dtype == "float32" else 2
    cap = (_UB_BUDGET // (m * per_element * elsize)) // 32 * 32
    return max(32, min(128, cap))


def muon_prep(m, n, dtype="bfloat16", momentum=0.95, nesterov=True, eps=1e-7, threads=512, cb=None):
    """G, M -> ACCUM = M', WS = D / (||D||_F + eps) (FP32).

    ``momentum``/``nesterov`` are baked in as FP32 constants (they are
    optimizer hyper-parameters, not per-step inputs), so the kernel is compiled
    per (beta, nesterov) pair.
    """
    if cb is None:
        # g_ub + m_ub (dtype), w_ub + df (fp32)
        cb = _pick_chunk(n, cap=_chunk_cap(m, dtype, 2 + 4))
    if n % cb:
        raise ValueError(f"n={n} must be a multiple of the prep chunk {cb}")
    n_chunks = n // cb
    threads = min(threads, max(64, m * cb // 32))
    b = float(momentum)
    m1 = 1.0 - b
    # D as a combination of the *old* momentum and the gradient.
    d_m = b * b if nesterov else b
    d_g = 1.0 - b * b if nesterov else 1.0 - b

    @T.prim_func
    def main(G: T.Tensor((m, n), dtype), M: T.Tensor((m, n), dtype),
             ACC: T.Tensor((m, n), dtype), WS: T.Tensor((m, n), "float32")):
        with T.Kernel(1):
            g_ub = T.alloc_shared((m, cb), dtype)
            m_ub = T.alloc_shared((m, cb), dtype)
            w_ub = T.alloc_shared((m, cb), "float32")
            part = T.alloc_shared((n_chunks,), "float32")
            inv_ub = T.alloc_shared((1,), "float32")
            # Pass 1: momentum, direction, per-chunk sum of squares.
            for ch in range(n_chunks):
                c0 = ch * cb
                T.copy(G[:, c0 : c0 + cb], g_ub)
                T.copy(M[:, c0 : c0 + cb], m_ub)
                with T.SimtVF(threads=threads):
                    df = T.alloc_fragment((m, cb), "float32")
                    sum_sq = T.alloc_reducer((1,), "float32", op="sum")
                    total = T.alloc_fragment((1,), "float32")
                    for i, j in T.Parallel(m, cb):
                        df[i, j] = T.float32(d_g) * g_ub[i, j] + T.float32(d_m) * m_ub[i, j]
                    T.reducer_init(sum_sq)
                    for i, j in T.Parallel(m, cb):
                        T.reducer_update(sum_sq[0], df[i, j] * df[i, j])
                    T.finalize_reducer(sum_sq, total)
                    # D lands in the FP32 workspace, M' reuses g_ub.
                    for i, j in T.Parallel(m, cb):
                        w_ub[i, j] = df[i, j]
                    for i, j in T.Parallel(m, cb):
                        g_ub[i, j] = T.float32(m1) * g_ub[i, j] + T.float32(b) * m_ub[i, j]
                    part[ch] = total[0]
                T.copy(g_ub, ACC[:, c0 : c0 + cb])
                T.copy(w_ub, WS[:, c0 : c0 + cb])
            # Combine the partial sums and invert the Frobenius norm.
            with T.SimtVF(threads=threads):
                pf = T.alloc_fragment((n_chunks,), "float32")
                sum_sq2 = T.alloc_reducer((1,), "float32", op="sum")
                total2 = T.alloc_fragment((1,), "float32")
                inv = T.alloc_fragment((1,), "float32")
                for k in T.Parallel(n_chunks):
                    pf[k] = part[k]
                T.reducer_init(sum_sq2)
                for k in T.Parallel(n_chunks):
                    T.reducer_update(sum_sq2[0], pf[k])
                T.finalize_reducer(sum_sq2, total2)
                inv[0] = T.float32(1.0) / (T.sqrt(total2[0]) + T.float32(eps))
                inv_ub[0] = inv[0]
            # Pass 2: normalize in place (D is already in the workspace).
            for ch in range(n_chunks):
                c0 = ch * cb
                T.copy(WS[:, c0 : c0 + cb], w_ub)
                with T.SimtVF(threads=threads):
                    df = T.alloc_fragment((m, cb), "float32")
                    for i, j in T.Parallel(m, cb):
                        df[i, j] = w_ub[i, j] * inv_ub[0]
                    for i, j in T.Parallel(m, cb):
                        w_ub[i, j] = df[i, j]
                T.copy(w_ub, WS[:, c0 : c0 + cb])

    return main


def muon_apply(m, n, dtype="bfloat16", weight_decay=0.1, scale=1.0, threads=512, cb=None):
    """V = V*(1 - lr*wd) - (lr*s)*WS, with ``lr`` a runtime scalar argument.

    ``weight_decay`` and ``scale`` are compile-time constants (part of the
    kernel cache key); ``lr`` arrives as a host scalar, so a step costs no
    host-side tensor construction at all.
    """
    if cb is None:
        # v_ub (dtype), o_ub + of (fp32)
        cb = _pick_chunk(n, cap=_chunk_cap(m, dtype, 1 + 4))
    if n % cb:
        raise ValueError(f"n={n} must be a multiple of the apply chunk {cb}")
    n_chunks = n // cb
    threads = min(threads, max(64, m * cb // 32))

    wd = float(weight_decay)
    sc = float(scale)

    @T.prim_func
    def main(V: T.Tensor((m, n), dtype), WS: T.Tensor((m, n), "float32"), lr: T.float32):
        with T.Kernel(1):
            v_ub = T.alloc_shared((m, cb), dtype)
            o_ub = T.alloc_shared((m, cb), "float32")
            # Both coefficients are linear in lr; lr is loop invariant.
            retain = T.float32(1.0) - lr * T.float32(wd)
            step = lr * T.float32(sc)
            for ch in T.serial(n_chunks):
                c0 = ch * cb
                T.copy(V[:, c0 : c0 + cb], v_ub)
                T.copy(WS[:, c0 : c0 + cb], o_ub)
                with T.SimtVF(threads=threads):
                    of = T.alloc_fragment((m, cb), "float32")
                    for i, j in T.Parallel(m, cb):
                        of[i, j] = retain * v_ub[i, j] - step * o_ub[i, j]
                    for i, j in T.Parallel(m, cb):
                        v_ub[i, j] = of[i, j]
                T.copy(v_ub, V[:, c0 : c0 + cb])

    return main


def update_scale(shape, scale_mode=1, scale_const=0.2):
    """Same rule as ``golden_muon.update_scale`` (host-side scalar)."""
    m, n = int(shape[-2]), int(shape[-1])
    if scale_mode == 0:
        return 1.0
    if scale_mode == 1:
        return float(scale_const) * math.sqrt(max(m, n))
    if scale_mode == 2:
        return math.sqrt(max(1.0, m / n))
    raise ValueError(f"scale_mode must be 0/1/2, got {scale_mode}")


_cache: dict = {}
_dummies: dict = {}


def _build(m, n, dtype, momentum, nesterov, steps, eps, coefficients, weight_decay, scale, device):
    """Compile (or fetch) ``(prep, iterate, apply, coef)`` for one config."""
    schedule = tuple(resolve_schedule(coefficients, steps))
    key = (m, n, dtype, float(momentum), bool(nesterov), steps, float(eps), schedule,
           float(weight_decay), float(scale))
    parts = _cache.get(key)
    if parts is None:
        prep = tilelang.compile(
            muon_prep(m, n, dtype=dtype, momentum=momentum, nesterov=nesterov, eps=eps),
            target="ascend",
            out_idx=None,
        )
        apply_fn = tilelang.compile(
            muon_apply(m, n, dtype=dtype, weight_decay=weight_decay, scale=scale),
            target="ascend",
            out_idx=None,
        )
        if steps > 0:
            it_fn = tilelang.compile(
                ns_iterate(m, n, steps, dtype=dtype, emit_output=False),
                target="ascend",
                out_idx=None,
            )
            coef = torch.zeros((steps, 8), dtype=torch.float32, device=device)
            coef[:, :3] = torch.tensor(schedule, dtype=torch.float32, device=device)
        else:
            it_fn, coef = None, None
        parts = (prep, it_fn, apply_fn, coef)
        _cache[key] = parts
    return parts


def _lr_value(lr):
    """Host float for ``lr``; a device tensor costs one (synchronizing) readback."""
    return float(lr) if not isinstance(lr, torch.Tensor) else float(lr.reshape(-1)[0].item())


def muon_update(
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
    ws=None,
):
    """One Muon step, in place on ``var`` (W) and ``accum`` (M).

    Mirrors ``golden_muon.muon_update`` for 2-D inputs: when ``m > n`` all three
    tensors are transposed so the Gram matrix is the ``min(m, n)`` one, and the
    updated tensors are transposed back (``var``/``accum`` keep their shape by
    construction).

    Args:
        grad: G, ``[m, n]`` read-only.
        var: W, ``[m, n]``; overwritten with the new parameters.
        accum: M, ``[m, n]``; overwritten with the new momentum.
        lr: float or tensor (any shape, cast here); stays dynamic.
        momentum / nesterov / weight_decay: optimizer hyper-parameters
            (momentum and nesterov are compile-time, the rest are per call).
        scale_mode / scale_const / scale_shape: see ``update_scale``;
            ``scale_shape`` is the *global* (m, n) for sharded state.
        ns_steps / ns_eps / coefficients: forwarded to the Newton-Schulz pass.
        ws: optional FP32 workspace ``[min(m, n), max(m, n)]``.

    Returns:
        ``(var, accum)`` -- the same tensors, updated in place.
    """
    if grad.dim() != 2:
        raise ValueError("only 2-D input supported by the v1 kernel")
    if grad.shape != var.shape or grad.shape != accum.shape:
        raise ValueError(f"shape mismatch: grad {tuple(grad.shape)}, var {tuple(var.shape)}, "
                         f"accum {tuple(accum.shape)}")
    if var.dtype != grad.dtype or accum.dtype != grad.dtype:
        raise ValueError("v1 requires var/accum/grad to share one dtype")
    if not 0.0 <= momentum < 1.0:
        raise ValueError(f"momentum must be in [0, 1), got {momentum}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    if scale_mode == 1 and scale_const <= 0:
        raise ValueError(f"scale_const must be > 0, got {scale_const}")
    if scale_shape is not None and len(tuple(scale_shape)) != 2:
        raise ValueError(f"scale_shape must be (m, n), got {tuple(scale_shape)}")

    dtype = str(grad.dtype).replace("torch.", "")
    dev = grad.device
    m_in, n_in = var.shape
    transposed = m_in > n_in
    if transposed:
        g = grad.t().contiguous()
        v = var.t().contiguous()
        mo = accum.t().contiguous()
    else:
        g, v, mo = grad, var, accum
    m, n = g.shape
    _check_shape(m, n, dtype)

    shape_for_scale = (m_in, n_in) if scale_shape is None else tuple(scale_shape)
    s = update_scale(shape_for_scale, scale_mode, scale_const)
    prep_fn, it_fn, apply_fn, coef = _build(
        m, n, dtype, momentum, nesterov, ns_steps, ns_eps, coefficients, weight_decay, s, dev
    )
    if ws is None:
        ws = torch.empty((m, n), dtype=torch.float32, device=dev)
    prep_fn(g, mo, mo, ws)  # ACC aliases M: each chunk is fully staged before the store
    if it_fn is not None:
        dummy = _dummies.get(dev)
        if dummy is None:
            dummy = _dummies[dev] = torch.empty(1, dtype=torch.float32, device=dev)
        it_fn(ws, coef, dummy)
    apply_fn(v, ws, _lr_value(lr))

    if transposed:
        var.copy_(v.t())
        accum.copy_(mo.t())
    return var, accum
