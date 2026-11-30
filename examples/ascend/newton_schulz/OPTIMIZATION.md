# Muon 算子在 Ascend 上的性能分析与优化方案

> 基准：HBM 4 TB/s（Ascend950DT_9574，28 cube / 56 vector core）
> 测量日期：2026-11-30，TileLang Ascend 后端，单卡
> 实测数字来自 `bench_*.py` 与本文的微基准脚本；标注"估算"的是由实测外推

## 0 结论先行

1. **当前带宽利用率 0.67%**（128×4096，55.5 MB / 2059 µs = 27 GB/s）。
2. 但这个算子**不可能吃满 4 TB/s**：m=128 时每元素 512 FLOP、最小流量 8 B/元素，
   算术强度 64 FLOP/B。整机 fp32 Cube 峰值约 28 × 0.84 ≈ 23.5 TFLOPS，
   对应带宽 23.5 / 64 ≈ **0.37 TB/s = 4 TB/s 的 9%**（16-bit Cube 翻倍到 18%）。
   **它是算力受限算子，后续不该拿带宽利用率当主指标**，应看 TFLOPS 与 launch 延迟。
3. 真正的第一瓶颈是**单核执行**：单核拷贝上限 143.5 GB/s、单核 fp32 GEMM 0.84 TFLOPS，
   只占整机的 3.6% / 3.6%。
4. 第二瓶颈是**每次 kernel 调用 11.9 µs 的调度底噪**（host 侧，与 block 数无关）。
   多块改造会把 iterate 从 1 次调用拆成 10~15 次，**仅 launch 就要 120~180 µs**，
   所以"拆几个 kernel"与"用几个核"同等重要。
5. 可行的近期目标（128×4096 bf16）：**2059 µs → ~370 µs（无图）/ ~230 µs（调用方用 NPU Graph）**，
   极限 ~150 µs；纯算力下界 ~58 µs（fp32）/ ~29 µs（16-bit）。

## 1 可达带宽与算力基线

纯 GM→UB→GM 拷贝（4096×4096 bf16，67 MB 流量/次），按 block 数扫描：

| blocks | 时间 | 有效带宽 | 占 4 TB/s |
|---|---|---|---|
| 1 | 467.5 us | 143.5 GB/s | 3.6% |
| 2 | 235.3 us | 285.2 GB/s | 7.1% |
| 4 | 120.7 us | 555.9 GB/s | 13.9% |
| 8 | 63.9 us | 1050.5 GB/s | 26.3% |
| 16 | 37.8 us | 1775.9 GB/s | 44.4% |
| 32 | 27.6 us | 2429.8 GB/s | 60.7% |

**单核只能拿到 3.6% 的 HBM 带宽，16~32 block 才接近饱和。**

Column-split Partial-Gram GEMM（X 为 128×4096 fp32，每 block 负责 n/nb 列，5 步）：

| blocks | 时间 | 算力 | 每步 |
|---|---|---|---|
| 1 | 802.3 us | 0.84 TFLOPS | 160.5 us |
| 2 | 405.1 us | 1.66 TFLOPS | 81.0 us |
| 4 | 206.5 us | 3.25 TFLOPS | 41.3 us |
| 8 | 107.2 us | 6.26 TFLOPS | 21.4 us |
| 16 | 57.0 us | 11.78 TFLOPS | 11.4 us |
| 32 | 60.4 us | 11.11 TFLOPS | 12.1 us |

**16 block 达到 11.8 TFLOPS 后饱和**；单核 0.84 TFLOPS 与当前单核 iterate 实测
0.81 TFLOPS 吻合，即单核时 Cube 已跑满——瓶颈是"只用了一个核"。

### 1.1 调度底噪（本次新增，决定架构选择）

一个 32×256 的最小 kernel（1 次 GM→UB→GM），block 数 1 vs 16 无差别：

| 连续调用次数 | 1 | 2 | 5 | 15 |
|---|---|---|---|---|
| 总时间 us | 12.85 | 30.80 | 60.36 | 179.15 |
| 边际每次 | — | — | 11.9 | **11.9** |

host 侧仅入队、不等 device：11.60 µs/call；入队 + device 排空：11.70 µs/call。
**二者相等 → 这 11.9 µs 是 host 侧派发耗时**（Python + tvm ffi + aclrt），
device 工作在它下面被完全掩盖。它对 block 数、kernel 大小都不敏感。

NPU Graph 捕获后（`torch.npu.NPUGraph`）：

| 图内 kernel 数 | 1 | 5 | 15 |
|---|---|---|---|
| 单次 replay us | 29.3 | 25.5 | 28.3 |

**图内 kernel 数几乎免费**（15 个仅比 1 个多 3 µs），但 replay 本身有 ~25 µs 固定成本。
结论：kernel 数 ≥3 时图捕获明显更优，且必须由调用方把整个 optimizer step 一起捕获。

## 2 当前实现的带宽利用率

`muon_update`（bf16，5 步，`scale_mode=2`），按每元素实际 GM 流量计算：

| 阶段 | 每元素流量 | 128×4096 时间 | GB/s | 占 4 TB/s | 占单核拷贝上限 |
|---|---|---|---|---|---|
| normalize | 8 B（读 X×2 + 写 WS） | 101.8 us | 41.2 | 1.03% | 28.7% |
| prep | 18 B（读 G,M + 写 ACC,WS；再读 WS + 写 WS） | 287.1 us | 32.9 | 0.82% | 22.9% |
| iterate（5 步） | 80 B（每步 3 读 + 1 写，各 4 B） | 1683.4 us | 24.9 | 0.62% | 17.3% |
| apply | 8 B（读 V,WS + 写 V） | 88.6 us | 47.3 | 1.18% | 33.0% |
| **合计** | **106 B**（55.6 MB/次） | **2058.0 us** | **27.0** | **0.67%** | — |

小形状（128×256，3.5 MB）总计 180.7 µs → 19.2 GB/s，**0.48%**：
此时 launch 底噪占比更大（三次调用就有 36 µs）。

**归因**：
1. 所有 kernel 都是 `T.Kernel(1)`：1 / 28 cube，2 / 56 vector core。单核天花板
   （143 GB/s、0.84 TFLOPS）直接决定了整机利用率只有 ~3.6%。
2. prep/apply/normalize 只达到单核拷贝上限的 23~33%：小块 DMA 与 Cube/AIV 同步开销，
   与 chunk 扫描的结论一致（chunk 放大不再变快）。
3. iterate 0.81 TFLOPS ≈ 单核 fp32 GEMM 上限，且 Gram 占其中约 48%（802/1685）→ 纯算力受限。
4. iterate 每步对同一块 X 读了 3 次（Gram 的 A 操作数、输出 GEMM 的转置 B、`a*X` 的向量读），
   即使打满带宽，流量也是理论最小值的 2 倍。

## 3 多块方案的每步成本模型（实测）

把一步 NS 拆成"求 Gram"与"求 S 并输出"两段，分别实测（128×4096 fp32，5 步，含冗余计算）：

| 组件 | 结构 | nb=4 | nb=8 | nb=16 |
|---|---|---|---|---|
| K1 行切 Gram（每块算 A 的 m/nb 行，读完整 X） | 无需归约 | 41.5/步 | 24.9/步 | 不可行 |
| K2 冗余 A²+S + 列切输出 GEMM | 每块各算一遍 S | 51.4/步 | 29.7/步 | **19.2/步** |
| K1 列切 Gram（每块算部分 Gram，需归约） | 见 §1 | 41.3/步 | 21.4/步 | **11.4/步** |

行切 Gram 在 nb=16 不可行：`m/nb = 8 < 16`，Cube GEMM 要求 M ≥ 16。

**每步总成本**（含 launch）：

| 方案 | kernel/步 | 每步 | 5 步 iterate | 相对 v1(1685) |
|---|---|---|---|---|
| v1 单核单 kernel | 1 | 336.7 | 1683.4 | 1.0× |
| 行切 Gram + K2，无图 | 2 | 24.9 + 19.2 + 23.8 = 67.9 | ~340 | 5.0× |
| 列切 Gram（归约并进 K2）+ K2，无图 | 2 | 11.4 + ~27 + 23.8 = 62.2 | ~311 | 5.4× |
| 列切 + 独立归约 + 输出，图中 | 3 | 11.4 + 10 + 15 + 0.6 = 37.0 | ~185 + 25 replay | 8.0× |
| 同上 + 16-bit GEMM（图中） | 3 | ~25 | ~125 + 25 | 11× |

## 4 优化方案

### P1 元素级 kernel 多块（低风险，先做）

`normalize` / `prep` / `apply` 按行切分给 nb 个 block。唯一的全局量是 Frobenius 范数：

1. `prep_partial`（nb blocks）：算本块的 `M'` 写 `ACC`、未归一化 `D` 写 `WS`，
   本块行平方和写 `part[bx]`（GM，补到 8 个 float = 32 B）；
2. `norm_reduce`（1 block）：`inv = 1/(sqrt(Σpart)+eps)` 写 `inv[0]`；
3. `prep_scale`（nb blocks）：本块 `WS *= inv`。

- 预期：prep 287 → ~45 µs（流量 9.4 MB @ ~1 TB/s ≈ 9 µs + 3 次 launch 36 µs）；
  apply 88 → ~18 µs；normalize 102 → ~30 µs。图内则分别 ~10/~5/~8 µs。
- 要点：块切片为 32 列倍数；nb 取能整除 `n/cb` 的最大二次幂且 ≤ 16。
- 风险：低。归约顺序变化，fp32 容差不变。

### P2 NS 迭代多块（主要收益，中风险）

推荐**列切**（nb=16）+ 2 kernel/步：

1. `ns_gram_partial`（nb blocks）：每块负责 `n/nb` 列，按 128 列累加
   `gemm(xc, xc, transpose_B=True)`，写 `partial[bx]`（`nb × m × m` fp32，m=128 时 1 MB）；
2. `ns_step`（nb blocks）：每块**冗余**读全部 partial 求和得 A（16 × 64 KB = 1 MB/块，
   与 A² 的 5 µs 一样便宜），算 `S = bA + cA² + aI`，再做本块的输出 GEMM 写回 `WS`。

冗余求和/冗余 A² 用 ~8 µs 换掉一次 launch（11.9 µs），划算。

若调用方把 whole step 放进 NPU Graph，则改用 3 kernel/步（Gram / 归约+S / 输出），
每块不再冗余，每步降至 ~37 µs。

- 按形状切换：`n ≥ 1024` 走多块；`n < 1024` 保留 v1 单 kernel（多块的 10 次 launch
  就要 120 µs，比 v1 整步还慢）。
- 要点：`partial` 用 `(nb, m, m)` fp32，行对齐 32 B；每块 L1 预算不变。
- 风险：中。归约顺序变了 → 加 `nb ∈ {1,4,16}` 参数化，断言相互差 ≤ 1e-5（fp32）。

### P3 去掉迭代里多余的 X 读取（低风险）

`S = bA + cA²` 改为 `S' = bA + cA² + aI`，则 `Y = S'X`，不再需要 `a*X`：
每步每元素少读 4 B（16 → 12 B），并省掉 GEMM 之间的一次向量读改写。

P2 之后几乎没有实现成本：对角线 `+a` 在"求 S"的那一步做（单核 plain 循环，
`i==j` 明确）；v1 单核实现做不到是因为 dual VF 的行索引是 per-AIV 局部的。

顺手：把归一化的 `inv` 折进第一步（`A ← inv²A`、输出 `Y ← inv·(S'X)`），
省掉 normalize 的写回与 prep 的 rescale pass。

- 预期：每步 −3 µs（估算）；prep 45 → ~30 µs。
- 风险：低，数值等价。

### P4 16-bit GEMM 快路径（先测量再决定）

Gram / A² / 输出 GEMM 用 bf16/fp16 操作数、fp32 L0C 累加。L1 操作数转 16-bit 后
Cube 吞吐上限翻倍，操作数流量减半。

- 实测警告：CANN 自己的 matmul 在这个形状上 **bf16 并不比 fp32 快**
  （Gram 20.2 vs 18.8 µs，输出 13.0 vs 13.4 µs，见 `CANN_BASELINE.md` §2），
  说明 skinny GEMM 是 tiling/延迟受限而非 Cube 吞吐受限。因此 P4 的 ~2× 只在
  确认吞吐瓶颈后才成立，应作为实验项而非既定计划；若做，要像 PyTorch 的 Muon 那样
  整条链路 bf16，避免多出转换 kernel。
- 预期（乐观）：图中方案 185 → ~125 µs。
- 风险：中（数值）。做成 `gemm_dtype` 开关，默认 fp32；bf16 路径的验收容差按
  spec §3.6 放宽到 2e-2，与 fp32 路径分别建测试。

### P5 融合与图捕获（最后做）

- `muon_apply` 融进最后一步的输出：`W ← W·retain − coef·Y_chunk`，省一次 WS 读 + 一次 V 读写。
- prep 的 rescale 融进第一步 Gram 的加载。
- 由调用方（训练循环）把整个 step 捕获进 NPU Graph：15 个 kernel 的 179 µs 派发
  变成 28 µs replay。
- 融合后每元素流量 ~106 B → ~40 B，内存时间 23 µs → 9 µs，纯算力受限。

## 5 目标汇总（128×4096，bf16，5 步）

| 阶段 | 现状 | P1 | P2（无图） | P2（图） | P3+P4 | 算力下界 |
|---|---|---|---|---|---|---|
| normalize | 102 | ~30 | ~30 | ~8 | 折叠 | 0 |
| prep | 287 | ~45 | ~45 | ~10 | ~30 | ~5 |
| iterate | 1683 | 1683 | ~311 | ~185(+25) | ~125 | 58(fp32)/29(bf16) |
| apply | 89 | ~18 | ~18 | ~5 | 融合 | ~3 |
| **合计** | **2058** | ~1776 | **~404** | **~233** | ~160 | ~66 |

带宽利用率相应从 0.67% 升到 ~3.4%（P2 无图），而 roofline 上限约 9%（fp32 Cube）。
**继续堆带宽没有意义，后续主指标应为有效 TFLOPS 与 kernel 数。**

## 6 实测到的实现约束（写码前必读）

- `T.sync_grid()` 在 Ascend 后端**未实现**（`Unresolved call tl.sync_grid`），
  所以没有 grid barrier，跨 block 同步只能靠 kernel 边界。
  `T.atomic_add` 可用（生成 `asc_atomic_add`），理论上可手写"计数 + 自旋"屏障
  （nb ≤ 28 且全部常驻），但属于高风险项，未验证。
- **dual_copy 与 plain copy 混用**会报
  `Ascend AutoSchedule does not support synchronization between AIV0 and AIV1:
  uncovered AIV0.MTE3 -> AIV1.MTE3 dependency`。多块 kernel 里统一用 dual_copy
  （L0C→UB、GM→UB、UB→L1、UB→GM 四类），且
  `UB->GM` 必须写"完整 tile"，列切片写回要用 `(m/2, cn)` 的 dual 布局。
- Cube GEMM 要求 **M ≥ 16**：行切 Gram 的 `m/nb ≥ 16`，m=128 时 nb ≤ 8。
- 混合 AIC/AIV 的 kernel 里调度器报告的 UB 容量是 **155648 B（152 KB）**，
  比标称 248 KB 紧，S/A 各 64 KB + 输出 64 KB 就会溢出（实测
  `capacity 155648 is insufficient for minimum buffer usage 197120`），
  必须用 `(m/2, m)` 的 dual 缓冲区。

## 7 验证与回归

保持 `golden_muon` 对拍（现有 59 例），新增：

- 多块参数化：`nb ∈ {1, 4, 8, 16}`，同输入下与 `nb=1` 互相差 ≤ 1e-5（fp32）。
- 形状边界：`n/cb` 不能整除 nb 时回退单块；`m < 16·nb` 时禁用行切。
- 性能回归：把 §1 的拷贝/GEMM/launch 三个微基准固化成 `bench_bandwidth.py`，
  每次改动对比"有效带宽 / 4 TB/s"、"有效 TFLOPS"、"每步 kernel 数"三项。

## 8 里程碑

| 步骤 | 内容 | 预期（128×4096） | 风险 |
|---|---|---|---|
| M1 | P1 元素级多块 | ~1776 µs | 低 |
| M2 | P2 列切 2-kernel/步，n ≥ 1024 启用 | ~404 µs | 中 |
| M3 | P3 折叠 a·I 与 inv | ~360 µs | 低 |
| M4 | P4 16-bit 快路径 | ~260 µs | 中 |
| M5 | P5 融合 + NPU Graph（调用方侧） | ~160 µs | 中/高 |
| M6 | 手写 atomic 屏障（可选，1 kernel/步） | ~120 µs | 高 |

## 附：为什么不能"每 block 冗余算 Gram"

单步 FLOPs 中 Gram 与输出 GEMM 各占一半（`2m²n` vs `2m²n`）。冗余 Gram 后每块
都要做 `2m²n` 的全量计算，块数再多也不加速：128×4096 下每块 134 MFLOP ≈ 160 µs
（单核 0.84 TFLOPS），与 v1 相当。§3 的"行切 Gram"之所以可行，是因为它只冗余了
**输入读取**（每块读完整 X，nb=8 时冗余 8 倍读、计算不冗余），实测 24.9 µs/步；
而"列切 + 归约"计算与读取都不冗余，11.4 µs/步，代价是每个 partial 要多写一次
`m×m×4 B`。
