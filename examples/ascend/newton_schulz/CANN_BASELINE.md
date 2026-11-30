# 与 CANN 原生算子/实现的对比（Muon 正交化）

> 机器：Ascend950DT_9574，CANN 9.3.0，torch_npu 2.10.0，2026-11-30 实测
> 目的：回答"有没有同类算子、CANN 怎么实现、性能如何"，并据此校正本仓库的优化计划

## 1 CANN 里到底有什么

### 1.1 直接对应 Muon 的算子：没有

- 全量 1969 个 aclnn 头文件中**没有** Muon / Newton-Schulz / 正交化算子。
- `aclnn_polar.h` 是个陷阱：它的签名是 `polar(abs, angle, y)`，即**复数的极坐标形式**
  `|z|e^{iθ}`，实现见
  `opp/built-in/op_impl/ai_core/tbe/impl/ops_math/ascendc/polar/polar_apt.cpp`
  （`PolarSimt<float>`，逐元素求模与幅角），**不是矩阵极分解**。

### 1.2 数学上等价的"精确"路径：有，但不能用

| 算子 | 等价关系 | 4096×128 实测 |
|---|---|---|
| `aclnn_svd` | 极因子 = `U Vᵀ` | **72.8 ms** |
| `aclnn_qr` / `aclnn_linalg_qr` | 极因子 = `Q`（满秩时） | **81.7 ms** |
| `aclnn_inverse` | `(DᵀD)^{-1/2} Dᵀ` 路线 | 3.13 ms（128×128） |
| `aclnn_linalg_cholesky` | 同上 | 有 AscendC 源码，未测 |

结论：**精确分解比 5 步 NS 慢 4~5 个数量级**（NS 约 0.1~0.6 ms），且这些算子的
实现是单核/朴素迭代（CANN 只提供编译好的 kernel，没有可读 tiling 配置）。
Muon 选择 NS 的原因在这里被实测确认了。

### 1.3 真正可复用的积木

`aclnnMatmul` / `aclnnAddmm` / `aclnnL2Norm`（norm） / `aclnnForeach*` /
`aclnnApplyAdamW`（优化器更新的同类） / `aclnnAddRmsNorm`（融合范式的同类）。

## 2 这些积木的性能（128×4096 与 128×128）

| 算子（torch 调用） | fp32 | bf16 | 说明 |
|---|---|---|---|
| `x @ x.T`（Gram，2·128²·4096） | 18.8–22.6 us | 20.2 us | 7.1 TFLOPS |
| `g @ x`（输出 GEMM） | 13.4–14.3 us | 13.0 us | 10.0–10.3 TFLOPS |
| `addmm(g,g,g)`（bA+cA²，128³） | 16.2 us | 16.5 us | 小 GEMM，纯延迟 |
| `addmm(x,g,x)`（aX+SX） | 18.2 us | 13.7 us | 9.8 TFLOPS |
| `x.norm()`（512K 元素） | 18.8–25.9 us | — | 多核归约 |
| `x.mul_(0.5)`（原地） | — | 11.9 us | **基本就是派发底噪** |

几点值得注意：

1. **bf16 并不比 fp32 快**（Gram 甚至更慢）。说明这些 skinny GEMM 是 tiling/延迟受限，
   不是 Cube 吞吐受限 —— 本仓库 OPTIMIZATION.md 里"16-bit 换 2× 算力"的假设（P4）
   在这个形状上不成立，P4 应先测量再决定。
2. CANN 的 matmul 在我们这个形状只有 7–10 TFLOPS，而本仓库列切多块微基准
   （16 block）达到 **11.8 TFLOPS、11.4 µs/步** —— **我们自己写的多块 Gram 已经快过
   aclnnMatmul**。差距不在单算子，在于我们目前单核串了 5 步。
3. 元素级算子的 11.9 µs 与 TileLang 的最小 kernel 11.9 µs 完全一致 →
   **这个底噪是设备/驱动属性，不是 TileLang 的开销**。

## 3 PyTorch 2.10 自带的 Muon（最接近的"同类实现"）

`/opt/venv/lib/python3.12/site-packages/torch/optim/_muon.py`
（`torch.optim.Muon`，Keller Jordan 系数，与我们的 `golden_muon.py` 同源）：

```python
ortho_grad = grad.bfloat16()          # 全程 bf16
ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
for _ in range(ns_steps):
    gram = ortho_grad @ ortho_grad.T
    gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)   # bA+cA² 一次成型
    ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)  # aX+SX
```

实现要点：**每步 1 次 matmul + 2 次 addmm，共 3 个 kernel**；`beta=a` 把 `a·X` 融进
GEMM 的 epilogue（相当于我们的 P3，但它是"读一次 X"而不是"零次"）；
`A²` 不落中间 buffer，直接作为 addmm 的 mat1/mat2。工作区 **bf16**（我们的是 fp32）。

实测（同一台机器，同一形状）：

| 路径 | 时间 |
|---|---|
| 5 步 NS（bf16，预热后，eager） | 300–620 us（多次运行波动） |
| 5 步 NS（fp32，eager） | 760 us |
| 5 步 NS（bf16，**NPU Graph 捕获后 replay**） | **110 us** |
| `torch.optim.Muon.step()`（bf16，含 lerp/mul_/add_） | 616 us |

fp32 的图捕获测到 176 µs，与 eager 760 µs 不自洽（怀疑捕获期间有 host 侧冻结），未采信。
另：torch_npu 首次调用每个算子有数百 ms 的 kernel 加载开销，基准至少要预热 3 次。

## 4 与我们的实现对比

| 实现 | 每步 kernel 数 | 5 步 iterate | TFLOPS | 精度 |
|---|---|---|---|---|
| 本仓库 v1（TileLang，单核单 kernel，fp32） | 1 | **1683 us** | 0.81 | fp32 |
| CANN 组合（torch，bf16，eager） | 3 | 300–620 us | 2.2–4.5 | bf16 |
| CANN 组合（torch，bf16，图捕获） | 3 | **110 us** | 12.4 | bf16 |
| 本仓库列切 Gram 微基准（16 block，仅 Gram） | 1 | 57 us | 11.8 | fp32 |
| OPTIMIZATION.md 计划：列切 2-kernel/步 | 2 | ~311 us | — | fp32 |
| OPTIMIZATION.md 计划：3-kernel/步 + 图 | 3 | ~185 us | — | fp32 |

### 由此校正的三条结论

1. **目标线要改**：不是 1683 → 311，而是"eager 下 CANN 组合已经做到 300–620 us"。
   我们 2-kernel/步的 311 us 只是追平，**要赢必须靠融合**（1 kernel/步，去掉 2 次
   12 µs 派发 + 减少 X 的重复读），目标是 ~150–200 us eager。
2. **P4（16-bit）降级**：CANN 的实测表明 bf16 在这个形状不加速；只在确认 Cube
   吞吐而非 tiling 是瓶颈后才做。若做，应该跟 CANN 一样整条链路 bf16，而不是只换
   GEMM 操作数（否则多出转换 kernel）。
3. **P2（多块）依然必要**：它是把 0.81 TFLOPS 抬到 11.8 TFLOPS 的唯一手段，
   而且我们的实现已经比 aclnnMatmul 快；但**必须和图捕获或融合配套**，
   否则 10~15 次派发的 120–180 µs 会把收益吃掉。

## 5 可供借鉴的 CANN 做法

- **小 GEMM 用 addmm 的 beta/alpha epilogue 融合**（`bA+cA²`、`aX+SX` 各一次成型），
  我们 P3 的"把 a 折进 S 的对角线"更进一步（epilogue 不必再读 X）。
- **`foreach_*` 批处理**：把多个参数的同类更新合成一次调用，摊薄 12 µs 派发；
  Muon 若要跑多个权重，这比逐参数调用划算得多。
- **融合大算子**（`add_rms_norm`、`matmul_all_reduce_add_rms_norm` 一类）说明 CANN 的
  性能路线是"减少 kernel 数 + 多核切分"，与本文结论一致。
- CANN 的 tiling 是 host 侧按形状自动选的（ND→NZ 转换也在算子内部做）；
  TileLang 侧我们手动切列，换来的是可以把 Gram/输出/S 组合进一个 kernel ——
  这正是能超过 CANN 组合路径的空间。

## 6 复现

脚本在 `/tmp/latprobe/{cann,cann2,fp32ops,fp32chain,chain2,fp32ns}.py`（未入库），
关键是 `torch.npu.NPUGraph` + 预热 3 次 + 队列计时。
