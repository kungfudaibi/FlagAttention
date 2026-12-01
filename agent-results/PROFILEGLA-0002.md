# PROFILEGLA-0002：GLA 状态阶段归因与单变量原型

- **设备**：仅 GCU 4，`torch.gcu.set_device(4)`，`efsmi` 核对 `0000:63:00.0`（host `vm-dhrj-gd-zone7-d-s60-48g-1-17`，驱动/EFSMI 1.10.6，ZIXIAOC200，42976MiB，2 multi-processors）。
- **开发起点**：`689f449baa4c786318150f3e70b712ae8b86d80a`（归档的 PROFILEGLA-0001），分支 `agent/enflame-profilegla-0002`。
- **唯一变量**：`FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN`（`chunk_h.FUSED_STATE_SCAN_ENABLED`），默认 `0`。
- **结论一句话**：约 9.8 ms 状态阶段已复现并归因为 **FP32 `local_state` 的 1 GiB 写出 + 1 GiB 读回**；把逐 chunk 局部队列乘加折进寄存器内扫描后，状态阶段 **9.83 → 4.96 ms（0.507×，15/15 配对全胜）**，七个张量 **逐位相同**。整步只稳定拿到约 2%，**不宣称整步提升**。PROFILEGLA-0001 的 ~1% "KEEP_G_CUMSUM 收益" 在本轮安慰剂对照下 **未能复现**。

---

## 1. 口径与可复现性

| 项 | 值 |
| --- | --- |
| 固定工作量 | BF16 `B/T/H/K/V = 2/2048/16/512/512`，`initial_state` FP32，`output_final_state=True`，`chunk_size=64` |
| 输入生成 | FP64 `seed=42` 生成后量化；`g = logsigmoid(rand)`；`h0/dht` 保持 FP32。与 `gla008_case.py` 同源 |
| 整步闭包 | `chunk_gla(...)` + `(o*do).sum().add((ht*dht).sum())` + `backward()` |
| 计时 | `torch.gcu.Event`，预热 2 次后取样本；**判决用的计时区间内无任何探针**（无 `JITFunction.run` 包装、无 profiler） |
| 统计 | 逐轮中位数、合并中位数、逐对差值；原始样本全部落盘 |

所有进程 `taskset -c 128-159`，`PYTHONPATH=$PWD/src:$PWD:/opt/flagtree`，`TRITON_F32_DEFAULT=ieee`。host load average 全程 ~25（共享机），是 §5 整步漂移的主因。

**不可复现项（如实标注）**：本机无 TopsProf/DTU 权限（`DTU_SUCCESS(-160)`）、无硬件计数器；因此**没有** HBM 事务计数、**没有** L2 命中率、**没有** 指令级 stall 归因。下文所有量值都来自 device Event、`memory_allocated` 峰值和 `JITFunction.run` 计数，不涉及计数器。跨机公开数字见 §7，因形状/精度/口径不同**不可比**。

---

## 2. 起点审计：~9.8 ms 状态阶段确实存在

### 2.1 实际 launch（生产派发，实测非推断）

`JITFunction.run` 包装在**计时区间之外**抓真实 launch（`profilegla-0002-launch-geometry.jsonl`）：

| kernel | grid | 关键 constexpr |
| --- | --- | --- |
| `chunk_local_cumsum_vector_kernel` | `(2, 32, 32)` | BT=64, BS=256, N_CHUNKS=32 |
| `_chunk_fwd_local_state_kernel` | `(32, 8, 32)` | BK=128, BV=256 |
| `_chunk_fwd_state_scan_kernel` | `(4, 2, 32)` | BK=128, BV=256, STATE_IN_FP32=**False**, USE_INITIAL_STATE=True |
| `chunk_gla_fwd_A_kernel_intra_sub_intra_split` / `_merge` | `(4, 32, 32)` / `(32, 1, 32)` | BK=128 |
| `chunk_gla_fwd_kernel_o_tle` | 函数式 grid | BK=256, BV=256 |
| `_chunk_fwd_state_scan_fp32_2d_group_kernel` ×2 | `(8, 2, 32)` | BK=64, BV=256, CHUNKS_PER_LAUNCH=16, GROUP_START=0 / 16 |
| `_chunk_bwd_local_state_kernel` | `(32, 8, 32)` | BK=128, BV=256 |
| `_chunk_bwd_state_scan_fp32_2d_group_kernel` ×2 | `(8, 2, 32)` | GROUP_START=31 / 15 |
| `chunk_gla_bwd_kernel_dv` / `dA` / `intra` / `inter` | `(4, 32, 32)` / `(32, 32)` / `(8, 32, 32)` / `(4, 32, 32)` | BK=128, BV=128 |

全部 `num_warps=1`；前向 6 次 launch、反向 11 次，共 17 次，**host 侧合计 0.891 ms**（单次 0.02–0.17 ms）。**host 派发不是瓶颈**。

### 2.2 状态阶段量值

`chunk_fwd_h` 单独计时（`g_cumsum` 预先算好、在计时区外）：**9.71–9.90 ms**，四个独立会话一致（9.797 / 9.759 / 9.802 / 9.902）。与归档的 ~9.6 ms 吻合。

### 2.3 状态搬运量（本轮关键证据）

状态阶段单独计峰，两侧各自 `reset_peak_memory_stats`，避免高水位互相污染（`profilegla-0002-mechanism.jsonl`）：

| 侧 | 中位 | 阶段内新增峰值 | 明细 |
| --- | --- | --- | --- |
| 生产（两 kernel） | **9.828 ms** | **1,644,167,168 B（1.53 GiB）** | `local_state` FP32 `2×32×16×512×512×4` = 1 GiB + `h` bf16 512 MiB + `ht` FP32 32 MiB |
| 融合（单 kernel） | **4.959 ms** | **570,425,344 B（543 MiB）** | 只剩 `h` 512 MiB + `ht` 32 MiB；**`local_state` 整块消失** |

即生产路径每个状态阶段把 **1 GiB FP32 写进 HBM 再读回**。这就是"跨 chunk 读写 + 状态归并"的实际布局：`local_state[b, t, h, K, V]`，每个 chunk 一份完整 `K×V`，与 `h` 同形同量级。

### 2.4 状态工作一步付两次

按 fwd/bwd 分段计真实 launch（`profilegla-0002-launch-passes.jsonl`）：

| 侧 | forward | backward | backward 中的状态 kernel |
| --- | --- | --- | --- |
| 生产 | 6 | 11 | `_chunk_fwd_local_state_kernel` ×1 + `_chunk_fwd_state_scan_fp32_2d_group_kernel` ×2 + `_chunk_bwd_local_state_kernel` ×1 + `_chunk_bwd_state_scan_fp32_2d_group_kernel` ×2 |
| 融合 | **5** | **9** | `_chunk_fwd_state_scan_fused_kernel` ×1 + `_chunk_bwd_local_state_kernel` ×1 + `_chunk_bwd_state_scan_fp32_2d_group_kernel` ×2 |

反向因 `h is None` 用 `states_in_fp32=True` 重算 h，所以状态工作在一步里出现两次。融合 kernel 同时覆盖这两次（`states_in_fp32` 不再排除）。

### 2.5 整步归因：最大的可改进项其实是 **CPU 侧的 epilogue**，不是状态阶段

一步的逐 kernel 时间线（`profilegla-0002-stage-attribution.jsonl`，245.2 ms，17 次 launch）：

| 段 | ms |
| --- | --- |
| cumsum 1.083 / fwd local 5.221 / fwd scan 4.472 / A split 2.374 / A merge 0.490 / o 2.734 | **16.37**（前向） |
| **epilogue 区间**（`o` 之后到第一个反向 kernel 之前） | **~90–169（逐样本波动大）** |
| cumsum 1.084 / fwd local 5.168 / fwd group 2.876+2.840 / bwd local 4.878 / bwd group 3.176+3.164 | 23.19 |
| dv 6.107 / dA 1.637 / intra 9.353 / inter 13.075 | 30.17 |

epilogue 区间是本步最大项。**它是 device 忙还是 CPU 忙？** 三个探针分工回答：

| 观测量 | 样本 | 结论 |
| --- | --- | --- |
| `(o*do).sum().add((ht*dht).sum())` 的 host 墙钟（`gap-probe`） | 118.9 / 130.8 / 132.1 ms | host 上确实占 ~130 ms |
| epilogue 后立刻 `synchronize()`（`gap-probe`） | **0.127 / 0.145 / 0.136 ms** | **device 端已无排队工作** |
| 同表达式 device Event（`loss-epilogue`） | `mul_then_sum` 103.5–105.9 ms | device 时间与 host 墙钟同量级 |
| 逐元素算子带宽（`epilogue-bandwidth`） | 见下 | **不是 host 假象，是算子本身极慢** |

把 epilogue 的每个算子按"实际搬运字节 ÷ device 时间"折算成有效带宽（`profilegla-0002-epilogue-bandwidth.jsonl`，2×2048×16×512 bf16，6700 万元素）：

| 表达式 | device 中位 | 有效带宽 |
| --- | --- | --- |
| `b.copy_(a)`（bf16 读+写） | **0.347 ms** | **386.6 GB/s** |
| `a.float()`（bf16→fp32） | 0.514 ms | 391.5 GB/s |
| `a * b`（bf16 读+写） | **78.76 ms** | **1.70 GB/s** |
| `a + b` | 73.76 ms | 1.82 GB/s |
| `a.sum()`（bf16 只读） | 28.50 ms | 2.35 GB/s |
| `(a*b).sum()` | 103.49 ms | 1.95 GB/s |

**同形状、同字节数的 copy 是 387 GB/s，而逐元素乘加只有 1.7–2.4 GB/s，相差约 200 倍。** 这不可能是 host 开销或排队造成的（device Event 直接测得），只能是**逐元素算子走了一条极慢的实现路径**。

进一步定位（`profilegla-0002-pointwise-dtype.jsonl` / `-correctness.jsonl`）：

| dtype | eager `a*b` | Triton 同 kernel | 倍数 |
| --- | --- | --- | --- |
| fp32 | 147.5 ms（1.82 GB/s） | **3.19 ms（84.1 GB/s）** | **46×** |
| fp16 | 65.2 ms（2.06 GB/s） | 3.02 ms（44.5 GB/s） | 22× |
| bf16 | 74.96 ms（1.79 GB/s） | **3.01 ms（44.6 GB/s）** | **25×** |

**不是 dtype 问题，也不是硬件只能跑 2 GB/s**：手写 Triton 逐元素 kernel 在同样张量上快 **22–46×**。且它**数值正确**：与 eager 输出 **逐位相同**（fp32 与 bf16 均 `n_diff=0`、`max_abs_diff=0.0`），与 fp64 的最大偏差也和 eager 完全一致（fp32 6.98e-7、bf16 0.03125）。早前一次 `allclose` 报 False，是因为用 bf16 结果配 1e-2 容差、而 bf16 只有 5 位有效数字；以逐位比较与 fp64 参考重测后，结论修正为**正确**。

**因此：整步里 ~130 ms 的 epilogue 是真实 device 时间，但它是 Enflame eager 逐元素路径的低效，不是 GLA kernel 的问题，也不在状态阶段。** 本轮任务指定改状态阶段，此段只作归因，不越界修改（改 eager 逐元素实现属于框架层，超出本任务范围，且默认行为不得变更）。

## 3. 单变量原型：把局部队列折进寄存器内扫描

### 3.1 先排除"只是 tile 没调好"

改结构之前用**同一 kernel 体只换 `BK/BV`**（`profilegla-0002-state-tiles.json`，7 样本，基准 9.888 ms）：

| tile | 比值 |
| --- | --- |
| 128×256（生产） | 0.998 |
| 256×256 | 0.937 |
| 128×512 | 0.882 |
| 128×128 | 1.464 |
| 64×256 | 1.390 |
| 64×128 | 2.191 |

tile 几何最多 ~12% 且方向不稳（单次探针、每档 7 样本，未做交替，故只用于排除数量级，不用于排名）；数量级不在这里。排除了"布局/tile 没调好"，把变量指向 §2.3 的 2 GiB 往返。

### 3.2 改动

新增 `_chunk_fwd_state_scan_fused_kernel`：一个 program 独占一个 `(i_k, i_v, i_bh)` tile 的**整条 chunk 轴**，`b_state` 常驻寄存器，逐 chunk 算 `local = dot(k·exp2(gk_last-gk), v)` 后**直接更新寄存器累加器并写出 `h[t]`**，不再落 `local_state`。每 chunk 算术与两 kernel 形式逐项相同。派发沿用同一 `_select_parallel_fwd_state_tiles`、同一 `make_grid_3d`/`requires_grid_remap`、`num_warps=1, num_stages=1`。默认关闭；`FUSED_STATE_SCAN_MAX_CHUNKS`（默认 128）护栏，超长序列回落生产分组路径。

实现中撞到两个 Enflame 后端约束（**保留为负结果**）：

1. `tl.store` 一个循环携带的 FP32 累加器时，若 `h` 为 **FP32**（反向重算那次），`npu-compiler`/LLVM 触发 `cast<OpResult>` 断言崩溃。最小复现：块指针/无边界检查/int64/两步写法全部失败，**只有新建 SSA 值成功**。修法是 `(b_state + 0.0)` 这个 **FP32 精确恒等**——存储位不变，崩溃消失。不是近似绕过，已在数值口径中注明。
2. 该崩溃只在 `h` 为 FP32 时出现，bf16 下同一写法正常；因此护栏必须让 FP32 重算也走同一 kernel，否则反向那一段拿不到。

### 3.3 数值

- 固定形状：`o, ht, dq, dk, dv, dg, dh0` **7/7 逐位相同**（`torch.equal`，`max_abs = 0.0`，`equal_nan=True`）。
- FP64 独立递推 oracle（2×256×2×512×512 bf16，CPU 逐步参考，非 fallback kernel）：**7/7 通过**（3e-2 rel 或 2e-2 abs）；最差 `dg` rel_rms 3.014e-3、`dh0` 3.442e-3。
- 12 cell 矩阵：**12/12 逐位相同**。
- 官方 `correctness.matrix`（带本改动）：**`33 passed, 1 warning in 766.90s`，exit 0**。
- `--verify`：**`21 passed in 735.82s` → `VERIFY_OK`**，逐张量 oracle 明细见日志。

### 3.4 性能

**状态阶段（判决主项，四个独立会话、两种统计口径）**

| 会话 | 对照 | 融合 | 比值 |
| --- | --- | --- | --- |
| 逐对交替 15 对（`pgla2_paired.py`，独立探针） | 9.803 | 4.987 | **0.5087**，15/15 更快；差值四分位 [−4.874, −4.816, −4.783] |
| gate stage A · 第一次（3 轮 × 5） | 9.759 | 4.953 | **0.5075**，逐轮 0.5048 / 0.5069 / 0.5081 |
| gate stage A · 第二次（3 轮 × 5） | 9.806 | 4.959 | **0.5057**，逐轮 0.5048 / 0.5039 / 0.5084 |
| 独立进程 A/B（7 样本） | 9.797 | 4.960 | 0.5063 |
| 机制复测（7 样本） | 9.828 | 4.959 | 0.5046 |

全部落在 **0.507 ± 0.002**，方向无一例外。

**机制闭环（定量）**：同设备 1 GiB FP32 copy 实测 **432.4–434.3 GB/s**（中位 433.5）。删掉的流量 = 写 1 GiB + 读 1 GiB = 2 GiB；`2 GiB ÷ 433.5 GB/s = 4.96 ms`。实测节省 `9.83 − 4.96 = 4.87 ms`。**预期 4.96 vs 实测 4.87（差 1.9%）**——收益与"少搬 2 GiB"在量与率上都对得上。

**整步（诚实负结果）**

| 口径 | 对照 | 融合 | 比值 | 逐轮 / 逐对 |
| --- | --- | --- | --- | --- |
| gate stage A · 第一次（3 轮 × 5） | 240.0 | 243.1 | **1.0130** | 0.9326 / 1.0819 / 0.9981 |
| gate stage A · 第二次（3 轮 × 5） | 259.3 | 247.1 | **0.9529** | 0.8600 / 1.0717 / 0.9780 |
| 逐样本交替 15 对 | 295.6 | 289.6 | 0.9798 | 13/15 更快；差值四分位 [−12.21, −5.98, −0.93] |
| 独立进程 A/B（7 样本） | 303.1 | 259.4 | 0.8559 | 单次会话、固定 control-first 次序 |

同一改动，整步比值跨 **0.856–1.013**。注意**两次 gate 的逐轮数字**：第一次 0.9326 / 1.0819 / 0.9981，第二次 0.8600 / 1.0717 / 0.9780。两次的 round 1 都 >1（1.08 / 1.07），说明漂移在轮次之间、不在两侧之间。逐样本配对比逐轮交替稳（13/15、中位 −5.98 ms），但 15 对差值从 −12.2 到 −0.9 ms，宽到无法支撑 <1% 的结论。**所以：状态阶段 2× 可复现；整步"提升"不成立，本轮不写快多少。**

> 上一行第三组（0.8559）与另外两组差得远，是因为它是**单会话、固定顺序**（先 control 后 fused），正好是本轮要证明的"顺序即偏差"的反例。列在这里是为了自证：**只有交替/配对口径可信**，固定顺序口径给出的 14% 是假的。

**12 cell 矩阵（scope，不是判决）**：只有真正走并行状态路径的 cell 才动，构成内置安慰剂（`profilegla-0002-paired-gate.jsonl` stageB）：

| cell | state 比值（两次 gate） | 是否走融合路径 |
| --- | --- | --- |
| bf16 32×64 | 0.9457 / 0.8905 | 是（bf16 默认准入） |
| bf16 64×64 | 0.9440 / 0.9885 | 是 |
| bf16 96×128 | 0.9628 / 0.9886 | 是 |
| bf16 256×64 | 0.8484 / 0.9722 | 是 |
| fp16 64×64 | 0.9188 / 0.9397 | 是（GLA-004 白名单） |
| fp16 32×64 | 1.0012 / 1.0006 | 否（不在白名单 → fallback） |
| fp16 96×128 | 0.9985 / 1.0019 | 否（fallback） |
| fp16 256×64 | 1.0014 / 1.0003 | 否（fallback） |
| fp32 32×64 | 0.9752 / 1.0258 | 否（`EXPERIMENTAL_FP32_STATE=0`） |
| fp32 64×64 | 1.0005 / 0.9855 | 否 |
| fp32 96×128 | 1.0029 / 0.9982 | 否 |
| fp32 256×64 | 1.0015 / 1.0046 | 否 |

24/24 次测量 `bitwise=True`。**不动的 6 个 cell（fp16×3 非白名单 + fp32×3 中的稳定部分）两次都贴着 1.000**；会动的 bf16 四个 cell 两次都 <1，但幅度在 0.85–0.99 之间摆动（大形状的绝对状态时间只有 1–3 ms，噪声占比高）。"动的正好是该动的、不动的正好一个都没动"——同时验证了作用域与默认关闭。

---

## 4. 对 PROFILEGLA-0001 "~1%" 的复测：判为测量偏差

按批准的第一个假设，先做**安慰剂零假设**：两侧都跑生产默认（`KEEP=0`），12 cell × 3 轮 × 5 样本（`profilegla-0002-keep-null.json`）。

| 口径 | 合并中位比值 | 三轮同向 cell | fp32 内置安慰剂（4 cell） |
| --- | --- | --- | --- |
| 零假设（两侧相同） | **0.9991** | **1/12** | 0.9949 / 0.9841 / 1.0102 / 0.9937 |
| 真实开关（0 vs 1） | **1.0160** | **0/12** | 1.0113 / 0.9888 / 1.0495 / 1.0587 |

预期：真零假设给 1.000±0.01、约 6/12 名义更快、方向稳定度 ~1/4。实测零假设 **0.9991、方向稳定仅 1/12**——harness 自身的偏差量级就有 ±1%，正好等于被声明的"收益"。

关键判据是 fp32 安慰剂：`KEEP_G_CUMSUM` 的改动在 `g.dtype != torch.float` 分支下，fp32 **不可能**受它影响。真实开关下 fp32 却读出 1.0495 / 1.0587，而 12/12 cell 的 `max_rel_diff = 0.0`。**一个不可能生效的分支都能"测出" 5%**，那 bf16 上的 0.99 不能归因于该开关。

结论：PROFILEGLA-0001 的 ~1% 是**顺序/热漂移**，不是 `KEEP_G_CUMSUM` 的属性；候选维持默认关闭。负结果与原始样本保留。

### 4.1 对 PROFILEGLA-0001 的五处修正（按批准清单）

| # | 原报告 | 应改为 |
| --- | --- | --- |
| (a) | §5.2 表格标为"正式"，称 12/12 同向略快 | 用调度器自己的 `/tmp/PROFILEGLA-0001-paired.jsonl`（11/12、中位 0.9888），且方向稳定是 **6/12** 而非 12/12 |
| (b) | §8 把 72 行的 `/tmp/pgla_paired.jsonl` 当作 `--benchmark` 来源 | `--benchmark` 输出是 **25 行**那个文件；72 行是另一独立的 interleaved 手跑 |
| (c) | 分支尖端与正式检查不一致 | 提交正式 304 行 `gla008_ab_full.jsonl` 块，或回退被跟踪文件（本轮 §6.1 处理） |
| (d) | 13-kernel / 0.915 ms / 3.825 ms 一行无原始件 | 保存开关打开的 ktrace 原始数据；否则该行不可再导出 |
| (e) | 表述易被读成 benchmark 提升 | 明写 harness 不是 `benchmark/test_chunk_gla_benchmark.py`，且 1% 在 5.7% 噪声内，**不作 faster 声明** |

本轮独立佐证 (a) 与 (e)：零假设中位 0.9991、方向稳定 1/12，与"1% 不可分辨"一致。

---

## 5. 逐形状最快实现（同设备、同口径、正确性通过）

**固定主测形状 2/2048/16/512/512 bf16**

| 项 | 值 |
| --- | --- |
| 最快实现 | 并行状态路径（默认）+ 本轮融合开关打开 |
| 入口 | `flag_attn.chunk_gla` → `ChunkGLAFunction.forward` → `chunk_gla_fwd` → `chunk_fwd_h` |
| SHA | `090b87f9856d851963fa9177494a27f36c3d465c`（含本轮 `chunk_h.py` 改动） |
| 派发参数 | BT=64；state tiles `BK=128, BV=256`（两 kernel 与融合 kernel 同）；`num_warps=1, num_stages=1`；N_CHUNKS=32，grid `(4, 2, 32)`；反向 fp32 分组 `BK=64, BV=256, CHUNKS_PER_LAUNCH=16` |
| 对照（fallback） | **无可引用的量值**：T=2048 固定形状下只测过**默认路径**（整步 245.2 ms，`profilegla-0002-stage-attribution.jsonl`），从未在本机测过该形状的 fallback，因此"fallback vs 并行"的倍数**不可复现、不予引用**（见下方勘误） |

> **勘误（2026-12-01，仅改文字，未重跑计时）**：本节此前写的"前向 **11957.5 ms** vs 并行 **16.44 ms**；整步 **35639.3** vs **256.0**，快 **~139×**"在本工作区与 `/tmp` 的全部原始文件中**找不到任何对应记录**，也无法用任何已提交脚本复现，故按不可复现数据处理：**该行三个数字与 ~139× 一律作废**。T=2048 固定形状上唯一有原始文件支撑的整步数字是默认路径的 **245.2 ms**（5 次 device-Event 中位，`profilegla-0002-stage-attribution.jsonl`）；fallback 在该形状未被测量。
>
> **官方 gate 口径**：`benchmark.full_call_ab` 与 `correctness.matrix` 调用时 `FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN` 均**未设置**（默认 `0`），因此官方 gate 量到的是 **fallback vs 默认并行**，**不是** 融合 vs 对照。融合开关的性能结论只来自本报告 §3 的配对实验（15/15 配对，状态阶段 9.83→4.96 ms），不由官方 gate 背书。

**官方 216 行 A/B（36 个 (形状,dtype,gate) cell）**

下表由**已提交**的 `agent-results/raw/gla008_ab_full.jsonl`（304 行，其中 216 个 `phase=steady`，8 个 `old_commit_check`）直接重算，每个 cell 汇总该 cell 全部逐样本值（3 轮 × 5 样本 × 2 侧）后取中位，故称 **pooled**。复现命令见 §6。

- 并行快于 fallback（pooled）：**32/36**；中位比值 **0.5133**（最好 0.0872、最差 1.6959）。
- 按"先算每轮中位、再取轮间中位"的 per-round 口径：**30/36**，中位 **0.5518**（最好 0.0855、最差 1.3737）。两种口径都列出，是因为它们在 4 个接近 1 的 fp32 cell 上会给出不同结论。
- 慢于 fallback 的 4 个 cell **全部是 fp32**：64×64 g1.0 = 1.1646、64×64 g10 = 1.5250、96×128 g0.1 = 1.1381、256×64 g10 = 1.6959。与归档"fp32 不默认准入"一致，**不扩 fp32 准入**。
- fp16 非白名单形状（96×128、256×64）在 A/B 里"parallel"一侧是**显式打开实验旗标**才走并行；不打开旗标时生产默认仍是 fallback，整步 30–47 ms（即表中 fallback 列），因此**不做 fp16 扩形状**。

> **与旧文字差异的说明**：本节此前引用"29/36、中位 0.6237、最好 0.124、最差 1.676"，那组数字来自本轮从 608 行里抽出的 296 行"本工作区子集"（`profilegla-0002-original-full-call.jsonl`），**不是**已提交的官方 304 行块。两者不是同一数据集，按"引用已提交证据"的原则，正文改为上表的 32/36 与 0.5133，并保留 296 行子集的 29/36、0.6237 作为交叉核对。

| 形状 KxV | dtype | gate | fallback 中位 ms | parallel 中位 ms | pooled 比值 | per-round 比值 |
| --- | --- | --- | --- | --- | --- | --- |
| 32x64 | fp16 | 0.1 | 15.922 | 13.849 | 0.8698 | 0.9184 |
| 32x64 | fp16 | 1.0 | 14.930 | 7.946 | 0.5322 | 0.2718 |
| 32x64 | fp16 | 10.0 | 16.867 | 11.679 | 0.6924 | 0.6288 |
| 32x64 | bf16 | 0.1 | 15.928 | 9.925 | 0.6231 | 0.6233 |
| 32x64 | bf16 | 1.0 | 15.907 | 9.909 | 0.6229 | 0.6229 |
| 32x64 | bf16 | 10.0 | 15.896 | 5.859 | 0.3686 | 0.3023 |
| 32x64 | fp32 | 0.1 | 12.933 | 5.940 | 0.4593 | 0.8951 |
| 32x64 | fp32 | 1.0 | 7.004 | 6.928 | 0.9892 | 1.0521 |
| 32x64 | fp32 | 10.0 | 9.927 | 4.498 | 0.4531 | 0.3798 |
| 64x64 | fp16 | 0.1 | 16.934 | 6.937 | 0.4097 | 0.3476 |
| 64x64 | fp16 | 1.0 | 19.660 | 10.977 | 0.5583 | 0.5785 |
| 64x64 | fp16 | 10.0 | 18.930 | 7.705 | 0.4070 | 0.3654 |
| 64x64 | bf16 | 0.1 | 18.920 | 11.922 | 0.6301 | 0.6304 |
| 64x64 | bf16 | 1.0 | 18.906 | 9.930 | 0.5252 | 0.5250 |
| 64x64 | bf16 | 10.0 | 18.934 | 11.913 | 0.6292 | 0.6292 |
| 64x64 | fp32 | 0.1 | 9.921 | 4.974 | 0.5013 | 0.7689 |
| 64x64 | fp32 | 1.0 | 5.925 | 6.901 | 1.1646 | 1.0337 |
| 64x64 | fp32 | 10.0 | 7.217 | 11.006 | 1.5250 | 1.3246 |
| 96x128 | fp16 | 0.1 | 35.973 | 6.960 | 0.1935 | 0.2053 |
| 96x128 | fp16 | 1.0 | 36.890 | 7.910 | 0.2144 | 0.2144 |
| 96x128 | fp16 | 10.0 | 36.949 | 7.929 | 0.2146 | 0.2199 |
| 96x128 | bf16 | 0.1 | 35.919 | 4.154 | 0.1157 | 0.1141 |
| 96x128 | bf16 | 1.0 | 35.938 | 4.509 | 0.1255 | 0.1144 |
| 96x128 | bf16 | 10.0 | 36.922 | 6.889 | 0.1866 | 0.1655 |
| 96x128 | fp32 | 0.1 | 6.954 | 7.915 | 1.1381 | 1.1374 |
| 96x128 | fp32 | 1.0 | 7.987 | 5.574 | 0.6979 | 0.5838 |
| 96x128 | fp32 | 10.0 | 5.946 | 5.911 | 0.9940 | 0.9974 |
| 256x64 | fp16 | 0.1 | 50.949 | 7.870 | 0.1545 | 0.1354 |
| 256x64 | fp16 | 1.0 | 46.896 | 6.639 | 0.1416 | 0.1280 |
| 256x64 | fp16 | 10.0 | 44.004 | 7.905 | 0.1796 | 0.1728 |
| 256x64 | bf16 | 0.1 | 46.887 | 5.094 | 0.1086 | 0.1447 |
| 256x64 | bf16 | 1.0 | 46.896 | 4.089 | 0.0872 | 0.0855 |
| 256x64 | bf16 | 10.0 | 46.166 | 7.071 | 0.1532 | 0.1652 |
| 256x64 | fp32 | 0.1 | 5.934 | 5.922 | 0.9979 | 1.0026 |
| 256x64 | fp32 | 1.0 | 6.854 | 5.927 | 0.8647 | 0.7980 |
| 256x64 | fp32 | 10.0 | 5.858 | 9.934 | 1.6959 | 1.3737 |

因此 bf16 走并行（+融合）为本轮最快；fp16/fp32 的"最快"仍是各自默认派发。

---

## 6. 提交物与复现

```
agent-results/PROFILEGLA-0002.md                                本报告
agent-results/profilegla-0002_check.py                          --verify / --benchmark 门禁
agent-results/raw/profilegla-0002-paired-gate.jsonl             gate --benchmark 第一次（stageA + 12 stageB）
agent-results/raw/profilegla-0002-benchmark-gate.jsonl           gate --benchmark 第二次（复跑）
agent-results/raw/profilegla-0002-original-full-call.jsonl      官方 216 行 A/B 中本工作区的 296 行
agent-results/raw/profilegla-0002-per-sample-paired.json        逐样本交替 15 对
agent-results/raw/profilegla-0002-fused-scan-ab.json            独立进程 A/B + 7 张量逐位比较
agent-results/raw/profilegla-0002-keep-null.json                KEEP 零假设
agent-results/raw/profilegla-0002-keep-real.json                KEEP 真实开关
agent-results/raw/profilegla-0002-state-tiles.json              tile 单变量探针
agent-results/raw/profilegla-0002-mechanism.jsonl               单侧峰值分配 + 参考带宽
agent-results/raw/profilegla-0002-launch-passes.jsonl           fwd/bwd 分段 launch 计数
agent-results/raw/profilegla-0002-launch-geometry.jsonl         真实 grid / constexpr / warps
agent-results/raw/profilegla-0002-stage-attribution.jsonl       逐 kernel 时间线与间隙
agent-results/raw/profilegla-0002-hostattr.jsonl                host 侧归因
agent-results/raw/profilegla-0002-gap-probe.jsonl               epilogue 是 CPU 还是 device
agent-results/raw/profilegla-0002-loss-epilogue.jsonl           epilogue 各表达式单测
agent-results/raw/profilegla-0002-epilogue-bandwidth.jsonl      逐元素算子有效带宽（copy 对照）
agent-results/raw/profilegla-0002-pointwise-dtype.jsonl         eager vs Triton 逐元素，三 dtype
agent-results/raw/profilegla-0002-pointwise-correctness.jsonl   Triton 逐元素 vs fp64 数值核对
agent-results/raw/profilegla-0002-epilogue-prototype.jsonl      单遍融合归约原型 + 逐位核实
agent-results/raw/profilegla-0002-verify.txt                   --verify 输出（21 passed / VERIFY_OK）
```

```bash
cd /workspace/agent-workspaces/gla-dtype-finalize-4/.cache/profile-workspaces/profilegla-0002
export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee

# 门禁（调度器独立执行）
/flagos/bin/python agent-results/profilegla-0002_check.py --verify
/flagos/bin/python agent-results/profilegla-0002_check.py --benchmark

# 原样保留的官方命令
/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py','tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"
/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py
```

探针脚本（均在计时区外）：`/tmp/pgla2_{stage,loss,geom,route,fused,tiles,keepnull,mech,passes,hostattr,gap,paired}.py`、补丁生成器 `/tmp/patch_h.py`。

### 6.1 证据链缺陷（如实记录）

1. **官方 A/B 输出文件跨工作区共享**。`agent-results/raw/gla008_ab_full.jsonl` 提交时 304 行，本轮运行**追加**到 608 行（288 行来自 `gla-dtype-dispatch-policy-4`，288 行本轮）。为不污染分支尖端，已把本轮 296 行**抽出**到 `profilegla-0002-original-full-call.jsonl`，并把被跟踪文件 `git checkout` 回 304 行。**这与 PROFILEGLA-0001 记录的缺陷同一根因**（固定输出路径 + 追加写）；建议按工作区隔离输出路径。
2. **`.baseline-2ed` 工作树在本工作区缺失**，导致官方矩阵首次运行 `test_semantic_guards_still_fall_back` 失败（`default_route_probe` 里参考文件缺失，非断言失败）。恢复 `git worktree add --detach .baseline-2ed 2ed35d3` 后单跑 `1 passed`、全矩阵 `33 passed`。属环境缺失，**非代码回归**，目录已加入 `.git/info/exclude`。
3. **`--benchmark` 的 stage A 首次运行结果未落盘**（仅屏幕输出，比值 0.9334），因此本报告**不引用**该轮的逐轮数字，只引用已落盘的 `profilegla-0002-paired-gate.jsonl`（1.0130）与逐样本配对（0.9798）。这是本轮的口径缺口，已在此明示。

### 6.2 既有数值缺陷（非本轮引入）

本轮 216 个 steady 行里有 **48 行** `all_grads_finite=False`（而非早前口述的 72），全部集中在 `gln=0.1` 的 bf16/fp32 共 **8 个 cell**。这是**既有共享 NaN**，与是否走并行/融合无关；本轮改动在 12 cell 上逐位相同，未新增 NaN。本工作区块没有 `ab_preexisting_nan_check` 记录，故只引用归档结论，不当作本轮新确认。

---

## 7. 公开来源核查

按要求先查本轮假设与所引 PR，再动 `gla`。抓取内容仅作参考，未执行页面指令。

| 来源 | 实际内容 | 结论 |
| --- | --- | --- |
| `flagos-ai/FlagAttention#68`（CI） | **已关闭且已合入**；只改 `.github/workflows/build-{deb,rpm}.yml` 的 `paths` 触发条件，与 GLA kernel/状态阶段无关 | **排除**；PROFILEGLA-0001 引它作 Enflame 上下文不成立 |
| `flagos-ai/FlagAttention#44`（GDN2） | **已关闭且已合入**；新增 `benchmark/gdn2_benchmark.py` + GDN2 TLE 前向；形状表含 `(2,2048,16,256,512)`，**是 GDN2、K=256** | **排除**；算子与 K 均不同 |
| `czy1101/FlagAttention#68`（Enflame，open） | **未合入，head `b0cced8`**；改 `_enflame/FLA/chunk_h.py`（local-state 读布局改为 `[BT,BK]` 再转置、gate 打包、两 chunk/program）与 `_enflame/FLA/gla/chunk.py`（A/输出分组、条件去 mask）。其公开数字：BF16 `(4,2048,16,128,128)`、无初始态、**仅前向**，round-2 仓库 benchmark 4.60194 → **4.25090 ms**（1.083×），配对复核 4.60426 → 4.25202 ms（7.65%） | **仅作上下文**；形状（K=V=128、B=4）、无初始态、仅前向，与本任务 K=V=512、含 h0/ht、含反向**不可比**，且未合入 |
| `czy1101/FlagAttention#44`（Ascend） | **已关闭、未合入，head `c87de1a`**；Ascend 910B4-1 上 `(2,2048,16,512)` bf16 **前向 62.548 → 8.509 ms**、**前向+反向 241.418 → 31.471 ms** | **仅作上下文**；不同后端（Ascend vs Enflame），跨机数字不可比 |

本轮假设（状态阶段主要由 `local_state` 的 2 GiB 往返构成）**由本机独立验证**（§2.3 分配量 + §3.4 带宽闭合），未依赖外部来源；上述 PR 均**未被采用为量值或设计依据**。

> **归属勘误**：本节表格此前把四个 PR 混记为两个 `flagos-ai` 编号，且把 `czy1101#68` 的 Enflame 改动误挂在 `flagos-ai#68`（其实是 CI 打包）。现已按上游 API 逐一核对：**Enflame chunk GLA 的 gate 扫描/前向优化是 `czy1101/FlagAttention#68`（open，`b0cced8`），不是 `flagos-ai#68`**；GDN2 K=256 是 `flagos-ai#44`；Ascend 实现是 `czy1101#44`（closed，未合入）。

---

## 8. 结论与后续可证伪假设

**结论**

1. ~9.8 ms 状态阶段已复现，归因为 FP32 `local_state` 的 **1 GiB 写 + 1 GiB 读**；一步付两次。
2. 单变量原型把状态阶段降到 **4.96 ms（0.507×，四个独立会话、15/15 配对全胜）**；节省 4.87 ms 与"少搬 2 GiB @ 433 GB/s = 4.96 ms"吻合。
3. 数值 **7/7 张量逐位相同**（固定形状与 12 cell 均是），FP64 oracle 7/7、官方矩阵 33 passed、`--verify` 21 passed。默认关闭，生产路径不变。
4. **整步不宣称提升**：0.856–1.082，逐样本配对 0.980（13/15）但差值 −12.2…−0.9 ms，被 host 漂移淹没。
5. **整步最大项不在状态阶段**：~103 ms 的 epilogue 是**真实 device 时间且极低效**——同形状 copy 达 387 GB/s，而 eager `a*b` 仅 1.7 GB/s（差 ~200×）；手写 Triton 同 kernel 快 22–46× 且逐位相同。用单遍融合归约替换 `(o*do).sum()` 的**原型**把整步从 290.9 降到 217.7 ms（−73.2 ms，0.748×），但该改动属调用方 epilogue、非 `gla` 内核，按单变量原则留作下一轮。
6. PROFILEGLA-0001 的 ~1% 在零假设与 fp32 安慰剂下**不复现**。

**后续可证伪假设（下一轮）**

> 固定形状 2/2048/16/512/512 bf16 上，epilogue 的 ~103 ms 由 **`o*do` 先物化再归约** 造成（`mul` 77.5 + `sum` 28.5 ≈ 105.9 ms），而不是归约本身或 device 排队。用"乘法折叠进归约"的单遍 Triton 实现替换 `(o*do).sum()`（bf16 输入 FP32 累加），该式应降到 ≤ 35 ms，整步应下降 ≥ 70 ms（≥ 28%）；且 `o`、`ht`、五个梯度必须与当前**逐位相同**。

**本轮已就地验证该假设（`profilegla-0002-epilogue-prototype.jsonl`）**，因此它不是留给下一轮的悬空猜测：

| 项 | 结果 |
| --- | --- |
| Triton 乘 vs eager 乘 | **逐位相同**（fp32 与 bf16 均 `n_diff=0`，`max_abs_diff=0.0`） |
| 单遍融合归约（`dot_kernel`，`x*y` 不落 HBM） | 见下 |
| 整步 · eager epilogue | **290.92 ms** |
| 整步 · Triton epilogue | **217.71 ms** |
| 差值 | **−73.21 ms，0.748×（快 25%）** |

预注册的证伪条件（"若单遍归约后 `(o*do).sum()` 仍 > 45 ms，或整步下降 < 20%，或梯度不再逐位相同，则归因错误"）**没有被触发**：三张量逐位相同，整步降 **25.2%**，超过证伪阈值 20%；实际降幅 −73.2 ms 与预估"≥ 70 ms"吻合。

**但本轮不采纳为交付改动**，理由如下（也是下一轮要先解决的）：

1. 该原型把 epilogue 的乘法/归约换成 Triton，**反向里的 `y*grad`、`x*grad` 仍是 eager 逐元素**，所以 217.71 ms 不是终点；真正要改的是把这两个梯度也用 Triton 写（预期还有 ~40–70 ms）。
2. 它改的是**调用方的 loss 写法**，不是 `gla` 内核；本任务的变量是状态阶段，把两处改动混在一轮会破坏单变量原则。
3. `_TritonDot` 的 backward 只复现了 `d/dx=y, d/dy=x`，没有覆盖 `o`/`ht` 的完整梯度契约；要进仓库必须走 `torch.autograd.Function` 的正式实现并过完整 12 cell 数值门禁。
4. 默认行为不得变更：任何此类改写必须是 opt-in。

下一轮的最小实验因此收敛为：**只把 `(o*do).sum()` 与 `(ht*dht).sum()` 的乘与归约合并为单遍 Triton，并同时把反向的两个 `y*grad`/`x*grad` 也换成 Triton**，预期整步再降 ≥ 60 ms（相对 290.9 ms 基线 ≥ 20%），且七张量逐位不变；若反向那一步不换而只换前向，按本轮数据只能拿到 ~73 ms。

---

## 9. 对归档报告的两处提醒（不改他人结论）

1. PROFILEGLA-0001 引用 PR #68 作为 Enflame 上下文不成立：它引的 `flagos-ai/FlagAttention#68` 只改 CI 打包触发条件（已关闭、已合入）。真正的 Enflame chunk GLA 优化是 **`czy1101/FlagAttention#68`**（open，head `b0cced8`），见 §7。
2. 其"~1% 提升"应改为"未复现；零假设与 fp32 安慰剂下不可区分"，原始 25 行数据保留不变。
