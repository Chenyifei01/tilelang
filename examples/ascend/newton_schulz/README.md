# Muon operators on Ascend (TileLang)

TileLang implementations of the two operators specified in
`muon_operator_spec.md`:

| Operator | File | Entry point |
|---|---|---|
| `NewtonSchulz` | `kernel.py` | `newton_schulz(x, steps=5, eps=1e-7, coefficients=None)` |
| `MuonUpdate` | `muon_update.py` | `muon_update(grad, var, accum, lr, ...)` |

Both follow `golden_muon.py` (fp64 CPU reference) as the single source of
truth; the tests compare against a self-contained fp64 re-implementation of
the same math so the example does not depend on the design repo.

```bash
python3 -m pytest test_newton_schulz.py test_muon_update.py   # 34 + 25 tests
python3 bench_newton_schulz.py
python3 bench_muon_update.py
```

`OPTIMIZATION.md` has the measured bandwidth/TFLOPS/utilization analysis, the
per-kernel dispatch floor, and the multi-block plan. `CANN_BASELINE.md` compares
with CANN's own ops (no Muon/NS op exists; `aclnnPolar` is the complex polar
form, SVD/QR are 70-80 ms) and with `torch.optim.Muon` on NPU (300-620 us eager,
110 us in an NPU graph).

## NewtonSchulz

`X0 = X/(||X||_F + eps)` (chunked two-pass normalization), then ``steps``
iterations of

```
A = X X^T;   X <- (a I + b A + c A^2) X
```

The Gram matrix, `A^2` and the `(bA + cA^2)X` product are Cube GEMMs; the
polynomial combination runs on the vector units. The transposed `X` that the
output GEMM needs as its B operand comes from a transposed GM->L1 load, so no
explicit transpose buffering is required.

## MuonUpdate

```
M' = b M + (1-b) G
D  = b M' + (1-b) G   ==  b^2 M + (1-b^2) G     (nesterov)
O  = NS(D / (||D||_F + eps))
W' = W (1 - lr*wd) - (lr*s) O
```

Three kernels: `muon_prep` (momentum + direction + norm), the Newton-Schulz
iteration reused from `kernel.py` with `emit_output=False`, and `muon_apply`
(decayed update). `lr` is a runtime host scalar; `weight_decay` and the
shape scale `s` are compile-time constants, so a step needs no host-side
tensor construction.

## Measured (Ascend950DT_9574, 5 steps, bf16)

```
  32x256  | prep  15.0 us | iterate   20.1 us | apply 13.2 us | total   54.8 us
  64x256  | prep  13.9 us | iterate   45.7 us | apply 13.8 us | total   59.9 us
 128x256  | prep  18.9 us | iterate  155.8 us | apply 12.9 us | total  180.7 us
 128x512  | prep  36.9 us | iterate  257.6 us | apply 12.6 us | total  306.0 us
 128x1024 | prep  73.1 us | iterate  461.2 us | apply 23.0 us | total  556.4 us
 128x2048 | prep 145.0 us | iterate  868.6 us | apply 45.1 us | total 1057.4 us
 128x4096 | prep 287.1 us | iterate 1683.4 us | apply 88.6 us | total 2058.0 us
```

## v1 limits

- The `min(m, n)` side must be a multiple of 32 in `[32, 128]`; larger matrices
  need multi-block tiling (the Gram and `A^2` currently live in L1 on one AI
  core). `m > n` is handled by the wrapper (transpose, update, transpose back).
- Only 2-D tensors; 3-D batching is a wrapper-level loop.
- The whole Newton-Schulz state runs on **one** AI core, so the iteration is
  compute-bound at ~0.8 TFLOPS on a device with 28 cube cores. Spreading the
  column chunks over blocks needs either a redundant Gram per block or a
  cross-block reduction; that is the main follow-up.

## UB budget and alignment

On-chip capacities (`src/ascend/target_utils.h`): UB 248 KB per vector core,
L1 512 KB, L0A/L0B 64 KB each, L0C 256 KB; UB allocations are 32B-granular.

- Chunk lengths come from `_ub_chunk_cap(m, bytes_per_element)` with a 200 KB
  logical budget, and are restricted to 32/64/128/256: a non-power-of-two
  chunk (224 at `m=96`) produced a vector layout whose index map is not
  bijective.
- Alignment: every GM slice starts at a multiple of 32 columns, i.e. >=64 B
  (bf16) / >=128 B (fp32) into the row, and a row chunk is a whole number of
  32B units, which also satisfies the NZ `C0=16` requirement. The
  `(steps, 8)` FP32 coefficient tensor keeps its rows 32 B, so the GM read is
  a single 160 B DMA at `steps=5`.
- `part` (`n_chunks`) and `inv_ub` (1 element) are UB-local, no DMA, so their
  odd sizes only cost allocation granularity. If `part` ever moves to GM (a
  cross-block reduction) it has to be padded to a multiple of 8 floats.
- Measured UB high-water marks at 128x4096 bf16: normalize 196 KB (cb=256),
  prepare 130 KB, iterate 161 KB, apply 64 KB - 26 % to 79 % of 248 KB. The
  scheduler rejects anything larger at compile time (`prep` at cb=256 fails
  with "capacity 221120 is insufficient for minimum buffer usage 262144"), so
  overflow surfaces as a build error rather than a runtime fault.
- Chunk sweep at 128x4096 bf16 (us): prepare 432/311/287 for cb 32/64/128
  (256 does not compile); apply 179/107/88/194; normalize 233/145/113/102.
  128 is the sweet spot except for the 16-bit normalization, which gains
  ~10 % at 256 (that is why the cap is dtype-aware).

## Numerical notes

- FP32 workspace, FP32 GEMM accumulation, FP32 coefficients.
- Kernel error with the *same rounded inputs* fed to the fp64 reference
  (worst over 64x64 / 128x256 / 128x512 / 128x1024, 3 seeds):
  `var` 6.0e-5 / 6.9e-6 / 5.1e-8 and `accum` 4.1e-4 / 5.6e-5 / 4.1e-8 for
  bf16 / fp16 / fp32. The test tolerances (2e-2 / 5e-3 / 1e-5) additionally
  absorb the rounding of the inputs themselves.
- `muon_prep`/`muon_apply` use plain (non-dual) UB copies: a `dual_copy` row
  split would leave each AI vector core summing only its own half, making
  `||D||_F` `sqrt(2)` too small.
- The Newton-Schulz steps are scale-invariant enough to hide such a norm
  error, which is why the fp32 checks are the ones that catch it — keep them.

## Timing note

`tilelang.profiler.do_bench` is unusable on this box (its L2 flush calls
`aclrtDeviceL2CacheFlush`, which fails with 207000), so the benchmark scripts
queue `--reps` calls of an already-compiled kernel behind one synchronize.
