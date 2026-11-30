"""Newton-Schulz orthogonalization for the Muon optimizer (Ascend TileLang).

Two kernels per call:

1. ``normalize`` -- computes ``X0 = X / (||X||_F + eps)`` in FP32 and stores it
   into an FP32 workspace (GM). Works on column chunks: one pass accumulates
   per-chunk sums of squares with an in-VF reducer, a tiny reduction combines
   them, and a second pass rescales. Chunking keeps the UB footprint at
   ``m*cb*(sizeof(dtype) + 4)`` instead of the whole matrix.
2. ``iterate`` -- runs ``steps`` Newton-Schulz iterations

       A = X @ X^T
       X = a*X + (b*A + c*A^2) @ X

   entirely on chip: the Gram matrix and ``A^2`` are Cube GEMMs, the polynomial
   combination runs on the vector units, and the transposed copy of ``X`` the
   output GEMM needs as its B operand comes from a transposed GM->L1 load.

The "min(m,n) first" convention is enforced by the wrapper: it transposes when
``m > n`` so the Gram matrix is always the small one.

Layout of one iteration (m x n matrix, m even; two AIVs split rows in half,
``cn`` is the column chunk of the output):

    WS --nd2nz--> x_l1                      (A operand of the Gram GEMM)
    gemm(x_l1, x_l1) -> acc_mm              (Gram, m x m)
    acc_mm --dual_copy--> ub_g              (M-split, FP32)
    ub_g  --dual_copy--> a_l1               (full m x m in L1)
    gemm(a_l1, a_l1) -> acc_mm              (A^2)
    acc_mm --dual_copy--> ub_s
    VF: ub_s = b*ub_g + c*ub_s
    ub_s  --dual_copy--> s_l1
    for each column chunk:
        WS --dn2nz--> xtc                   (transposed B operand)
        gemm(s_l1, xtc) -> acc_y            (m x cn)
        acc_y --dual_copy--> ub_y
        WS    --dual_copy--> ub_x           (GM->UB, current X)
        VF: ub_y = a*ub_x + ub_y
        ub_y  --dual_copy--> WS             (next iteration's input)
    (a final pass casts the FP32 workspace to the output dtype)

Both loops are real (``T.serial``) loops so the auto-scheduler allocates one
reusable cross-core flag set; unrolling ``steps`` exhausts flag slots.
"""

# NOTE: no ``from __future__ import annotations`` here -- TileLang resolves
# kernel annotations lazily through the closure, so string annotations break
# for shapes that the prim_func body does not otherwise reference.

import torch
import tilelang
import tilelang.ascend.language as T

_DEFAULT_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def resolve_schedule(coefficients=None, steps=5):
    """Tuple-of-triples schedule, repeating the last triple beyond the list."""
    if coefficients is None:
        triples = (_DEFAULT_COEFFICIENTS,)
    elif isinstance(coefficients, str):
        from golden_muon import NS_COEFFICIENT_PRESETS

        triples = NS_COEFFICIENT_PRESETS[coefficients]
    else:
        coeffs = tuple(float(v) for v in coefficients)
        if len(coeffs) == 0 or len(coeffs) % 3:
            raise ValueError(f"coefficients must be a non-empty multiple of 3, got {len(coeffs)}")
        triples = tuple(coeffs[3 * i : 3 * i + 3] for i in range(len(coeffs) // 3))
    return [triples[min(i, len(triples) - 1)] for i in range(steps)]


# v1 tiling: the whole Newton-Schulz state stays on one AI core. The Gram and
# A^2 matrices are (m, m) FP32 in L1 (64KB each at m=128) and the dual-copied
# row halves are (m/2, m) in UB, so the supported side is 32 <= m <= 128 with
# m % 32 == 0 (the UB ND->NZ scatter needs 16-row alignment of the halves).
# n is unbounded: it is processed in cn-column chunks.
_MIN_M, _MAX_M = 32, 128


def _check_shape(m, n, dtype):
    if m < _MIN_M or m > _MAX_M or m % 32:
        raise ValueError(
            f"newton_schulz v1 kernel requires a multiple of 32 in [{_MIN_M}, {_MAX_M}] "
            f"for the min(m, n) side, got m={m} (shape {m}x{n}); transpose or "
            f"re-tile for other sizes"
        )
    if n < 1:
        raise ValueError(f"n must be >= 1, got n={n}")
    if n % 32:
        raise ValueError(f"n={n} must be a multiple of 32 (column-chunk alignment)")


# UB is 248KB on this device (src/ascend/target_utils.h); the auto-scheduler
# first subtracts buffers it cannot multi-buffer, then picks versions for the
# rest, so keep the logical footprint comfortably below the limit. Measured
# high-water marks at the largest chunk (128x4096, bf16): normalize 98KB,
# prepare 130KB, iterate 161KB, apply 64KB.
_UB_BUDGET = 200_000


def _ub_chunk_cap(m, bytes_per_element):
    """Largest column chunk (multiple of 32) whose staged rows fit the budget.

    ``bytes_per_element`` is the summed size of every buffer that holds one
    element of a row at the same time (dtype-sized staging plus FP32 scratch).
    Multiples of 32 keep every GM slice at least 32B aligned - 64B for bf16
    and 128B for fp32 rows, well past the NZ C0 requirement of 16 elements.
    """
    cap = (_UB_BUDGET // (m * bytes_per_element)) // 32 * 32
    return max(32, min(256, cap))


def _elsize(dtype):
    return 4 if dtype == "float32" else 2


def _pick_chunk(n, cap=128):
    """Largest power-of-two multiple of 32 that divides ``n`` and is <= ``cap``.

    Non-power-of-two chunks (96, 160, 224, ...) can leave the vectorizer with a
    layout whose index map is not bijective for some ``m`` (seen at 96x224 with
    a 224-column chunk), so the automatic choice stays on 32/64/128/256.
    """
    for chunk in (256, 128, 64, 32):
        if chunk <= cap and n % chunk == 0:
            return chunk
    raise ValueError(f"n={n} must be a multiple of 32")


def ns_normalize(m, n, dtype="bfloat16", eps=1e-7, threads=512, cb=None):
    """X -> WS = X / (||X||_F + eps), FP32.

    Works on column chunks of ``cb`` columns so the UB footprint stays
    ``m*cb*(sizeof(dtype)+4)`` instead of ``m*n*(sizeof(dtype)+4)``: a 128x512
    bf16 matrix would otherwise need 384KB of UB for the staged X plus its
    FP32 copy. Two passes over GM: one accumulates the sum of squares, the
    other rescales.
    """
    if cb is None:
        cb = _pick_chunk(n, cap=_ub_chunk_cap(m, _elsize(dtype) + 4))
    if n % cb:
        raise ValueError(f"n={n} must be a multiple of the normalize chunk {cb}")
    n_chunks = n // cb
    threads = min(threads, max(64, m * cb // 32))

    @T.prim_func
    def main(X: T.Tensor((m, n), dtype), WS: T.Tensor((m, n), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((m, cb), dtype)
            ws_ub = T.alloc_shared((m, cb), "float32")
            part = T.alloc_shared((n_chunks,), "float32")
            inv_ub = T.alloc_shared((1,), "float32")
            # Pass 1: per-chunk sum of squares -> part[ch].
            for ch in range(n_chunks):
                c0 = ch * cb
                T.copy(X[:, c0 : c0 + cb], x_ub)
                with T.SimtVF(threads=threads):
                    xf = T.alloc_fragment((m, cb), "float32")
                    sum_sq = T.alloc_reducer((1,), "float32", op="sum")
                    total_sq = T.alloc_fragment((1,), "float32")
                    for i, j in T.Parallel(m, cb):
                        xf[i, j] = x_ub[i, j]
                    T.reducer_init(sum_sq)
                    for i, j in T.Parallel(m, cb):
                        T.reducer_update(sum_sq[0], xf[i, j] * xf[i, j])
                    T.finalize_reducer(sum_sq, total_sq)
                    part[ch] = total_sq[0]
            # Combine the partial sums and invert the norm.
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
            # Pass 2: rescale each chunk into the FP32 workspace.
            for ch in range(n_chunks):
                c0 = ch * cb
                T.copy(X[:, c0 : c0 + cb], x_ub)
                with T.SimtVF(threads=threads):
                    xf = T.alloc_fragment((m, cb), "float32")
                    for i, j in T.Parallel(m, cb):
                        xf[i, j] = x_ub[i, j]
                    for i, j in T.Parallel(m, cb):
                        ws_ub[i, j] = xf[i, j] * inv_ub[0]
                T.copy(ws_ub, WS[:, c0 : c0 + cb])

    return main


def ns_iterate(m, n, steps=5, dtype="bfloat16", threads=512, cn=None, emit_output=True):
    """In-place Newton-Schulz over the FP32 workspace WS, then cast to Y.

    ``COEF`` is a ``(steps, 8)`` FP32 GM tensor holding one ``(a, b, c)`` triple
    per row (rows padded to 32 bytes). The iteration is a serial loop so the
    auto-scheduler allocates a single reusable cross-core flag set.

    ``emit_output=False`` drops the trailing cast pass, for callers that keep
    consuming the FP32 workspace (``MuonUpdate``). The ``Y`` argument stays in
    the signature but is never touched, so it can alias ``WS``.
    """
    _check_shape(m, n, None)
    if cn is None:
        cn = _pick_chunk(n)
    if n % cn:
        raise ValueError(f"n={n} must be a multiple of the epilogue chunk {cn}")
    assert steps >= 1, "ns_iterate is only emitted for steps >= 1"
    mh = m // 2
    n_chunks = n // cn
    # When the cast pass is dropped, Y degrades to a 1-element dummy so callers
    # do not have to allocate an m x n output buffer they would never read.
    y_shape = (m, n) if emit_output else (1,)
    y_dtype = dtype if emit_output else "float32"

    @T.prim_func
    def main(WS: T.Tensor((m, n), "float32"), COEF: T.Tensor((steps, 8), "float32"),
             Y: T.Tensor(y_shape, y_dtype)):
        with T.Kernel(1):
            # Column chunks in both orientations: the Gram GEMM consumes
            # (m, cn) and the output GEMM needs the transposed (cn, m). Only
            # one chunk is resident, so L1 does not scale with n.
            xc = T.alloc_l1((m, cn), "float32")
            xtc = T.alloc_l1((cn, m), "float32")
            a_l1 = T.alloc_l1((m, m), "float32")
            s_l1 = T.alloc_l1((m, m), "float32")
            acc_mm = T.alloc_l0c((m, m), "float32")
            acc_y = T.alloc_l0c((m, cn), "float32")
            ub_g = T.alloc_shared((mh, m), "float32")
            ub_s = T.alloc_shared((mh, m), "float32")
            ub_y = T.alloc_shared((mh, cn), "float32")
            ub_x = T.alloc_shared((mh, cn), "float32")
            ub_coef = T.alloc_shared((steps, 8), "float32")
            ub_out = T.alloc_shared((mh, cn), dtype)

            T.copy(COEF, ub_coef)
            for step in T.serial(steps):
                # Gram: A = X X^T, accumulated over column chunks. The first
                # chunk is peeled so the accumulator is cleared once.
                T.copy(WS[:, 0:cn], xc)
                T.gemm(xc, xc, acc_mm, transpose_B=True, clear_accum=True)
                if n_chunks > 1:
                    for ch in T.serial(n_chunks - 1):
                        c0 = (ch + 1) * cn
                        T.copy(WS[:, c0 : c0 + cn], xc)
                        T.gemm(xc, xc, acc_mm, transpose_B=True, clear_accum=False)
                T.dual_copy(acc_mm, ub_g)
                T.dual_copy(ub_g, a_l1)
                # A^2 (A is symmetric).
                T.gemm(a_l1, a_l1, acc_mm, transpose_B=True, clear_accum=True)
                T.dual_copy(acc_mm, ub_s)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(mh, m):
                        ub_s[i, j] = ub_coef[step, 1] * ub_g[i, j] + ub_coef[step, 2] * ub_s[i, j]
                T.dual_copy(ub_s, s_l1)
                # Y = a*X + S @ X, computed in column chunks of the output.
                for ch in T.serial(n_chunks):
                    c0 = ch * cn
                    T.copy(WS[:, c0 : c0 + cn], xtc, transpose=True)
                    T.gemm(s_l1, xtc, acc_y, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_y, ub_y)
                    T.dual_copy(WS[:, c0 : c0 + cn], ub_x)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(mh, cn):
                            ub_y[i, j] = ub_coef[step, 0] * ub_x[i, j] + ub_y[i, j]
                    T.dual_copy(ub_y, WS[:, c0 : c0 + cn])

            # Final dtype conversion pass: Y = cast(WS).
            if emit_output:
                for ch in T.serial(n_chunks):
                    c0 = ch * cn
                    T.dual_copy(WS[:, c0 : c0 + cn], ub_x)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(mh, cn):
                            ub_out[i, j] = ub_x[i, j]
                    T.dual_copy(ub_out, Y[:, c0 : c0 + cn])

    return main


_cache: dict = {}


def build_kernels(m, n, dtype="bfloat16", steps=5, eps=1e-7, coefficients=None, device=None):
    """Compile (or fetch from cache) the ``(normalize, iterate, coef)`` triple.

    ``m`` is the min-first side: the caller must have applied the auto
    transpose already. ``steps=0`` yields ``(norm_fn, None, None)``. ``coef`` is
    the ``(steps, 8)`` FP32 schedule tensor the iterate kernel reads.
    """
    _check_shape(m, n, dtype)
    schedule = tuple(resolve_schedule(coefficients, steps))
    key = (m, n, dtype, steps, float(eps), schedule)
    kernels = _cache.get(key)
    if kernels is None:
        norm_blk = ns_normalize(m, n, dtype=dtype, eps=eps)
        norm_fn = tilelang.compile(norm_blk, target="ascend", out_idx=None)
        if steps > 0:
            it_blk = ns_iterate(m, n, steps, dtype=dtype)
            it_fn = tilelang.compile(it_blk, target="ascend", out_idx=-1)
            coef = torch.zeros((steps, 8), dtype=torch.float32, device=device)
            coef[:, :3] = torch.tensor(schedule, dtype=torch.float32, device=device)
        else:
            it_fn = coef = None
        kernels = (norm_fn, it_fn, coef)
        _cache[key] = kernels
    return kernels


def newton_schulz(x, steps=5, eps=1e-7, coefficients=None, ws=None):
    """Newton-Schulz orthogonalization on NPU (2-D input).

    Matches ``golden_muon.newton_schulz(transpose=0)``: when ``m > n`` the input
    is transposed so the Gram matrix is the ``min(m, n)`` one, and the result is
    transposed back. The workspace always holds the ``m' x n'`` (min-first)
    orientation.

    Args:
        x: [m, n] bf16/fp16/fp32 tensor with an even min(m, n).
        steps: iteration count (>= 0); 0 means "normalize only".
        eps: normalization epsilon.
        coefficients: schedule (list of floats, multiple of 3) or None=Keller.
        ws: optional fp32 workspace ``[min(m, n), max(m, n)]`` (reused across
            calls; avoids one allocation per call).

    Returns:
        Tensor with the input's shape and dtype.
    """
    if x.dim() != 2:
        raise ValueError("only 2-D input supported by the v1 kernel")
    m, n = x.shape
    dtype = str(x.dtype).replace("torch.", "")
    transposed = m > n
    if transposed:
        x = x.t().contiguous()
        m, n = n, m
    norm_fn, it_fn, coef = build_kernels(
        m, n, dtype=dtype, steps=steps, eps=eps, coefficients=coefficients, device=x.device
    )
    if ws is None:
        ws = torch.empty((m, n), dtype=torch.float32, device=x.device)
    norm_fn(x, ws)
    y = ws.to(x.dtype) if steps == 0 else it_fn(ws, coef)
    return y.t().contiguous() if transposed else y


if __name__ == "__main__":
    import sys

    sys.path.insert(0, "/home/y00936642/vllm_learning/muon_optimizer")
    import golden_muon as G

    torch.npu.set_device(0)
    torch.manual_seed(0)
    for (m, n) in [(128, 256), (64, 64)]:
        x = torch.randn(m, n, device="npu").bfloat16()
        for steps in (0, 1, 5):
            y = newton_schulz(x, steps=steps)
            ref = G.newton_schulz(x.cpu(), steps=steps).float()
            rel = (y.float().cpu() - ref).norm().item() / ref.norm().item()
            print(f"m={m} n={n} steps={steps}: rel_err={rel:.3e}")
