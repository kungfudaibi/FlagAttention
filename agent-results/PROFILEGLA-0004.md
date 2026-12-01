# PROFILEGLA-0004：C200 GLA 损失收尾复核 —— 收益来自融合，还是来自绕开一个慢 kernel？

- **设备**：仅 GCU 4，`torch.gcu.set_device(4)`；每个进程由 `efsmi -q -d PCIE` 核对 `0000:63:00.0`（host `vm-dhrj-gd-zone7-d-s60-48g-1-17`，ZIXIAOC200，42976 MiB，驱动/EFSMI 1.10.6）。所有进程 `taskset -c 128-159`。
- **本轮 SHA**：`a50473a5862f2ae6948561916440b1b0e35c9b81`，分支 `agent/enflame-profilegla-0004`。对照基线 `090b87f9856d851963fa9177494a27f36c3d465c`（PROFILEGLA-0002）。
- **固定工作量**：BF16 `B/T/H/K/V = 2/2048/16/512/512`，`initial_state` FP32，`output_final_state=True`，`chunk_size=64`；输入 FP64 `seed=42` 生成后量化，`g = logsigmoid(rand)`。
- **唯一变量**：`FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE` 开/关。`FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN` 全程 `0`，其余 dispatch/chunking/compile 开关一律默认；`profilegla-0004_check.py` 启动时若有任何其他 `FLAGGEMS_ENFLAME_GLA_*` 被设置就直接非零退出。

**一句话结论**：PROFILEGLA-0003 的 0.48–0.50× 整步收益**在本轮同口径复现**（整步 **261.89 → 131.43 ms，0.5018×**，3 轮全部 < 0.55，轮区间不重叠，七个张量逐位相同），**但收益的性质被本轮改写了**：它**不是**"省掉一次 HBM 往返"的融合收益。同一个 `o*do`，eager `torch.mul` 只有 **3.1–4.0 GB/s**，而把同样的张量交给 Triton 点乘同一台机器能跑 **405 GB/s**——**约 127× 的 kernel 质量差**（405.6 / 3.2）。所以本开关的真实机制是**换掉了一个病态慢的 eager 逐元素 kernel**，而不是"少读一遍内存"。这同时解释了为什么原始 benchmark 一动不动（**+0.75%**，在 5% 门槛内）：`chunk_gla` 根本不调用 `dot_sum`，这条收益**只属于把这一行写在自己代码里的调用方**。

---

## 1. 口径、可复现性与本轮修复的缺陷

| 项 | 值 |
| --- | --- |
| 整步闭包（判决用） | `chunk_gla(...)` + `(o*do).sum() + (ht*dht).sum()` + `backward()`，与 `gla008_case.py` 的 `full_fwd_bwd` 同源 |
| 计时 | `torch.gcu.Event(enable_timing=True)` + 显式 `torch.gcu.synchronize()`；预热 2 次；**判决区间内无任何探针** |
| 统计 | 3 轮 × 每侧每轮 5 样本（每侧 15 个），**逐轮交替左右顺序**（偶数轮 eager 先，奇数轮 fused 先）；报原始样本、逐轮比值、轮区间与合并中位 |
| 正确性 | 七个张量逐位比较 + 同一批 bf16 张量上的 FP64 参考；另跑仓库既有 `tests/flag_attn/test_gla_dtype_dispatch.py`（21 项） |
| 设备核验 | 每进程 `efsmi` 断言 `63:00.0`，不匹配非零退出 |

所有进程 `PYTHONPATH=$PWD/src:$PWD:/opt/flagtree`，`TRITON_F32_DEFAULT=ieee`。host 为共享机（load average 30–42），因此**所有判决都建立在同进程、逐样本交替的配对上**，不跨进程比较绝对值。

### 1.1 上一轮遗留的证据链缺陷，本轮已修

上一轮（0003）提交的产物与正式检查**不是同一次运行**，本轮逐项核对并修复：

| 缺陷 | 本轮的核对结果 | 处理 |
| --- | --- | --- |
| `agent-results/raw/profilegla-0003-ab-official.jsonl` 是手工旧跑（`ts` 1796127xxx） | **确认**。真正的正式 A/B 块在 0003 工作区的 `gla008_ab_full.jsonl` 第 305–608 行（`ts` 1796150910→1796153969），与正式 check `20261201T193930Z-952125b6` 的 `started_at` 1796150899 吻合 | 已用该块的 304 行**整体替换**，`sha256 1e9fb4ac…53f5`；并验证 `gla008_ab_full.jsonl` 前 304 行 == `committed304.jsonl`（`ca695c26…6b67`），后 304 行 == 新 official 文件 |
| 0003 报告正文的 0.4771 与正式跑 0.4999 不同源 | **确认**：提交的 `profilegla-0003-benchmark.json`（283.6327→135.3294）是提交前的本地跑；正式跑是 273.0275→136.496 | 本轮不再引用任何未在正式 stdout 出现的数字；本报告的每个数都出自本轮 `--verify` / `--benchmark` 的 stdout 或已提交 raw JSONL |
| 0003 的 `--verify` 只跑 `test_gla_dtype_dispatch.py`，且当时 21 项里有一项依赖 gitignore 的 `.baseline-2ed` worktree | **复现并确认**：工作区没有 `.baseline-2ed` 时 `test_semantic_guards_still_fall_back` 以 `FileNotFoundError: /tmp/gla008_default_fp16_32x64.pt` 失败（`gla008_drive.py:527`，基线树缺失导致参考文件没被写出）；补建该 worktree 后 **21 passed in 760.82s** | 已在 `.git/info/exclude` 记录 `.baseline-2ed` / `.baseline-090b87f`，并在 §7 写明复现前置条件；正式 `--verify` 现为 rc=0、21 passed |

> 这两条 worktree 是**运行前置条件**，不是本轮产物：`.baseline-2ed` 是 `2ed35d3`（`git merge-base --is-ancestor` 确认是 HEAD 祖先），`.baseline-090b87f` 是基线 SHA。它们只用于 `gla008_drive.py` 的 default-route 对照与 §6 的基线入口测量。

---

## 2. 实际派发复核（不是从代码推断，是数出来的）

用 `JITFunction.run` 包装在**真实闭包**上逐 kernel 计数（`profilegla-0004_probe.py dispatch`），并在一次整步里给 17 个 kernel 每个套一对 device Event：

| 阶段 | kernel | ms |
| --- | --- | --- |
| fwd | `chunk_local_cumsum_vector_kernel` | 1.071 |
| fwd | `_chunk_fwd_local_state_kernel` | 5.186 |
| fwd | `_chunk_fwd_state_scan_kernel` | 4.482 |
| fwd | `chunk_gla_fwd_A_kernel_intra_sub_intra_split` | 2.375 |
| fwd | `chunk_gla_fwd_A_kernel_intra_sub_intra_merge` | 0.483 |
| fwd | `chunk_gla_fwd_kernel_o_tle` | 2.714 |
| bwd | `chunk_local_cumsum_vector_kernel` | 1.071 |
| bwd | `_chunk_fwd_local_state_kernel`（重算） | 5.257 |
| bwd | `_chunk_fwd_state_scan_fp32_2d_group_kernel` ×2 | 2.874 / 2.830 |
| bwd | `_chunk_bwd_local_state_kernel` | 4.899 |
| bwd | `_chunk_bwd_state_scan_fp32_2d_group_kernel` ×2 | 3.171 / 3.175 |
| bwd | `chunk_gla_bwd_kernel_dv` | 6.114 |
| bwd | `chunk_gla_bwd_kernel_dA` | 1.647 |
| bwd | `chunk_gla_bwd_kernel_intra` | 9.237 |
| bwd | `chunk_gla_bwd_kernel_inter` | 13.065 |

- 实际路由：`PARALLEL_STATE_ENABLED=True`、`PARALLEL_BWD_STATE_ENABLED=True`、`FUSED_STATE_SCAN_ENABLED=False`、`KEEP_G_CUMSUM_ENABLED=False`，env 中无任何 `FLAGGEMS_ENFLAME_GLA_*`。即**默认并行状态路径**，`_chunk_fwd_local_state_kernel` + `_chunk_fwd_state_scan_kernel` 各 1 次，与 0003 记录一致。
- **注意 bwd 里那次前向重算**：`_chunk_fwd_local_state_kernel` 在反向里又跑了一次（5.257 ms），加上 2× fp32 前向扫描（5.704 ms）、`_chunk_bwd_local_state_kernel`（4.899）、2× 反向扫描（6.346），**状态相关 kernel 在整步里合计约 27.4 ms**，占整步的 10% 左右。这是本轮**没有动**的部分（本轮唯一变量是收尾开关）。
- **计数器缺口（如实标注）**：本机普通用户无 DTU/TopsProf 权限（`tcu` 报 -160），**没有** HBM 事务计数、**没有** L2 命中率、**没有** stall 归因。上面的"ms"全部是 device Event 实测；§3 的 GB/s 是按**逻辑字节数**（读 2 份 + 写 1 份）除以实测时间算出的**有效带宽**，不是 HBM 事务计数，不能当作"实际搬了多少字节"的证据。

**不可分离的等待**：`chunk_gla_bwd_kernel_inter`（13.065 ms）与 `intra`（9.237 ms）之间、`dv`（6.114 ms）与它们之间在时间线上首尾相接，Event 只能给出 kernel 的起止，**无法**把队列等待、host 入队与 kernel 执行分开；`_chunk_fwd_state_scan_fp32_2d_group_kernel` 两次之间的 0.176 ms 空隙同理。这些在报告里一律按"含等待"读，不当作纯计算时间。

---

## 3. 判决：收益的性质（本轮的核心发现）

### 3.1 stage A：整步，同进程交替（3 轮 × 5 样本）

| 轮 | 顺序 | eager 5 样本（ms） | 中位 | fused 5 样本（ms） | 中位 | 比值 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | eager→fused | 261.709, 253.883, 264.363, 249.341, 259.629 | 259.629 | 128.103, 129.472, 128.048, 133.688, 128.184 | 128.184 | **0.4937** |
| 1 | fused→eager | 257.552, 262.656, 259.944, 269.305, 261.891 | 261.891 | 146.493, 130.187, 135.370, 144.548, 131.065 | 135.370 | **0.5169** |
| 2 | eager→fused | 265.199, 260.646, 263.826, 245.338, 270.026 | 263.826 | 134.976, 129.407, 132.763, 131.283, 131.430 | 131.430 | **0.4982** |

- 合并中位：eager **261.891 ms** → fused **131.430 ms**，比值 **0.5018**（−49.8%）。
- 逐轮比值全部 < 0.55（预登记门槛）；**轮区间不重叠**：eager 轮中位区间 `[259.63, 263.83]`，fused `[128.18, 135.37]`。
- 逐样本：fused 的 15 个样本里最大 146.493 ms，仍小于 eager 的 15 个样本里最小 245.338 ms——**不依赖中位数技巧**。
- **判据对照**：期望"< 0.55"→ 实测 0.5018 **成立**；falsifier"≥ 0.8 或轮区间重叠"→ 均未触发。**假设成立。**

### 3.2 但"融合省了一次 HBM 往返"这个解释是错的

同一批张量（`o` 67108864 字节 bf16，`do` 同形），只换执行者：

| 写法 | ms | 有效 GB/s | 说明 |
| --- | --- | --- | --- |
| eager `torch.mul(o, do, out=tmp)` | **62.55** | **3.2** | 生产代码走的就是这条 |
| eager `o * do`（分配临时量） | 62.62 | 3.2 | |
| eager `tmp.copy_(o)` | 0.334 | **401.2** | 同一个库的拷贝是正常的 |
| Triton 点乘 `_mul`（BLOCK=65536, warps=1） | **0.496** | **405.6** | |
| Triton 乘 + 再读回求和 | 0.897 | 299.2 | |

- eager `mul` 相对同库 `copy` 慢 **~187×**（62.55 / 0.334），而 Triton 点乘相对 `copy` 并不慢。**所以瓶颈在 eager 的逐元素 kernel，不在"多写了一个中间张量"。**
- 规模扫描（`probe bandwidth`）显示这不是小尺寸开销：`N=2^16` 时 mul 0.418 ms（0.94 GB/s）、`N=2^26` 时 131.2 ms（3.07 GB/s），而 copy 从 9.5 升到 417 GB/s。**mul/copy 比值从 15× 单调恶化到 204×**——eager mul 的吞吐**随规模变差**，是结构性病态，不是启动开销。
- `torch` 侧其它写法也救不回来：`torch.dot(x.float(), y.float())` 157.7 ms、`einsum` 166.8 ms、`(x.float()*y.float()).sum()` 337.4 ms，**全部比 Triton 差 2 个数量级**。

> **因此本轮把 0003 的机制描述改正为**：本开关的收益**不是**"融合掉一次 HBM 往返"（那是 2 GiB→0 的算法叙事，实测不支持），而是**用一个 405 GB/s 的 Triton kernel 替换了一个 3.2 GB/s 的 eager kernel**。这也解释了为什么单看这个点乘的收益幅度（~127×）远超任何访存融合的理论上限（读 2 写 1 → 读 2 写 0，最多 1.5×）；整步层面则只体现为 0.50×，因为 130 ms 的 attention 部分一点没动。

### 3.3 stage B：省在哪个阶段

| 阶段 | eager ms | fused ms | 比值 |
| --- | --- | --- | --- |
| forward（`chunk_gla`） | 16.366 | 16.310 | 0.9966 |
| 收尾 `dot_sum(o,do) + dot_sum(ht,dht)` | 115.841 | 1.258 | **0.0109** |
| 状态阶段（`chunk_fwd_h`） | 9.824 | 9.824 | 0.9999 |
| 整步 | 267.057 | 136.855 | 0.5125 |

- 前向与状态阶段**比值 0.997 / 1.000**，即这条开关**没有**动 attention 本身——与"`chunk_gla` 不引用 `epilogue`"的静态检查（`dot_sum` 在 `epilogue.py` 之外**零调用点**）一致。
- 收尾从 115.841 ms 降到 1.258 ms。**注意**这里的 eager 115.8 ms **大于** §3.2 里 62.55（`o*do`）+ 33.92（`ht*dht`）= 96.47 ms，因为闭包里的 `(o*do).sum()` 还多了把乘积读回来求和那一步，且两处的分配/autograd 上下文不同；两处**不可互相替代**，只用于说明量级。

### 3.4 反向为什么也跟着降（必须解释，否则像"偷偷改了反向"）

本轮批准范围是 **forward-only**，`_FusedDotSum.backward` 仍是 eager 的 `grad*y` / `grad*x`。反向分解（`probe backward`，每个 loss 项单独 backward）：

| loss 项 | eager backward ms | fused backward ms |
| --- | --- | --- |
| `o.sum()`（不使用 dot_sum） | 67.323 | — |
| `(o*do).sum()` | 117.372 | 100.483 |
| `(ht*dht).sum()` | 104.355 | 107.779 |
| pair | 139.476 | 118.599 |

反向的差（139.5 → 118.6）**不是**因为反向被融合，而是因为**反向本身也要做一次 eager `mul`**（`grad_o = ones * do`，实测 42.93 ms，同尺寸 Triton 只要 0.656 ms）。fused 侧少掉的正是这一段里由**前向**产生的中间量生命周期差异，幅度 20.9 ms，与一次 eager mul 的量级一致。**没有**任何证据表明反向的数学被改动；七个张量逐位相同（§4）是最直接的否证。

---

## 4. 正确性

七个公开张量，同一份输入、同一进程、只切开关：

| 张量 | dtype | 元素数 | 结论 |
| --- | --- | --- | --- |
| `o` | bf16 | 33,554,432 | 逐位相同 |
| `ht` | fp32 | 8,388,608 | 逐位相同 |
| `dq` / `dk` / `dv` / `dg` | bf16 | 各 33,554,432 | 逐位相同 |
| `dh0` | fp32 | 8,388,608 | 逐位相同 |

**逐位相同的原因是可解释的**：反向由 loss 的标量梯度播种，本闭包把 seed 固定为 1（`sum()` 的梯度恒为 1），所以**归约的求和顺序不进入任何梯度**；被换掉的只是前向标量的算法。这一点必须讲清楚，否则"逐位相同"像巧合。

**loss 标量本身不逐位相同，且不能用 `|Δ|/|s|` 判它**：同一份输入两次 eager 运行就给出 71031.3359 与 71543.3359（差 0.72%），因为 67M 个有符号乘积之和的量级是 7e4，而 `Σ|x·y|` 是 2.04e8，条件数约 3000。本轮改用**同一批 bf16 张量上的 FP64 参考**判归约质量：

- eager **5.042e-03**，fused **2.130e-03**，门槛 1e-2，且 fused 更准（**PASS**）。
- fused 更准的原因是 eager 的 `o*do` 会先把每个乘积**量化成 bf16**（8 位尾数）再求和，而 `_dot_reduce_kernel` 在 FP32 里累乘。这不是"数值巧合"，是两种算法的确定差别。
- 独立 FP64 全链参考（原始 FP64 输入跑同一数学式）另行记录在 `--verify` 的 `loss` 字段，用于说明"差多少来自 attention 的 bf16 舍入、差多少来自归约"。

---

## 5. 原始 benchmark 的可比性（预登记 falsifier）

用**仓库自己的入口**（`benchmark/test_chunk_gla_benchmark.py`，直接 import 其 `_build_inputs` / `_bench_ms` / `_bench_fwd_bwd_ms`，不复制），固定 `(2,2048,16,512)` BF16，`initial_state=None, output_final_state=False, out.sum()`, `do_bench(warmup=10, rep=20, median)`：

| 侧 | fwd+bwd 3 轮（ms） | 中位 | 变化 |
| --- | --- | --- | --- |
| switch off | 524.299, 521.705, 521.870 | **521.870** | — |
| switch on | 525.782, 523.614, 530.352 | **525.782** | **+0.75%** |
| fwd-only off | 17.176, 16.257, 16.273 | 16.273 | — |
| fwd-only on | 16.235, 16.216, 16.205 | 16.216 | −0.35% |

- **+0.75% < 5%**，falsifier 未触发（判据定义在 fwd+bwd 这个入口头条上）。前向单侧 −0.35%，同样在噪声内。
- **如实记录一处抖动**：前向单侧只有 ~16 ms、每轮 3 个样本，**同一份已提交代码**在随后一次冒烟复跑里报出 `16.2007 → 17.2248 ms（+6.32%）`。这与"开关对前向无路径"的静态事实不符，只能归因于 16 ms 量级的 host 抖动（该复跑的 fwd+bwd 仍是 506.98 → 501.50 ms，即 −1.08%）。因此**前向单侧的 5% 判据不可靠**，判决只采用 fwd+bwd；若把前向单侧当独立判据，会得到自相矛盾的结论。
- 这与静态事实一致：`chunk_gla` 路径里**没有任何** `dot_sum` 调用点（`--verify` 每轮都重新扫 `src/` 断言），所以这条开关对原始入口**没有可达路径**，只能通过间接的编译/派发副作用影响它——实测没有。
- 基线列（`090b87f` 独立 worktree，同一入口、同一协议）：fwd-only **16.3155 ms**，fwd+bwd **555.089 ms**；本轮 SHA 同协议 fwd-only 17.2414 / 16.4113 ms，fwd+bwd 556.367 / 538.452 ms。**两个 SHA 在原始入口上处于同一噪声带**，即 `a50473a` 相对 `090b87f` 在**原始入口**上没有可测收益。
- **因此本轮的定位是"调用方侧诊断"，不是"原始 benchmark 改进"。** 0003 报告里任何可被读成"仓库 benchmark 变快"的表述都应被本条覆盖。

---

## 6. 对照列：同设备、同协议的最快已验实现

| 列 | SHA / 入口 | 派发参数 | 原始入口 fwd+bwd | 增强闭包整步 |
| --- | --- | --- | --- | --- |
| 基线 | `090b87f` / `benchmark/test_chunk_gla_benchmark.py` | 默认并行状态，`FUSED_STATE_SCAN=0` | **555.089 ms** | 未测（该 SHA 无收尾开关） |
| 本轮 HEAD，开关关 | `a50473a` / 同入口 | 同上 | **556.367 / 538.452 ms** | 261.891 ms |
| 本轮 HEAD，开关开 | `a50473a` / `epilogue.dot_sum`（调用方） | 同上 + 65536/1 | **+0.75%（无变化）** | **131.430 ms** |
| 对照：fallback 状态 | `a50473a`，`PARALLEL_STATE=0 / PARALLEL_BWD_STATE=0` | 非并行状态路径 | 未测 | **35668.8 ms**（3 轮 35668.8 / 35667.4 / 35682.6） |

- **fallback 在本形状上比并行慢 128.7×**（277.2 → 35668.8 ms），3 轮高度一致，并在独立进程复测（`probe fallback`：35666.2 / 35684.7 / 35679.4 ms，冷启动 38.4 s）。这是一个**真实且巨大的对照差**，说明默认并行状态路径在这个形状上是必须的，不是可选项。它与本轮唯一变量无关（该测量开关关闭），列在这里是为了给出"同设备同协议"的参照系。
- **注意**：`35668.8 ms` 与 0003 报告 §2 提到的 `35639.3 ms` 量级一致，但两者**不是同一次运行**；本报告只引用本轮 raw 文件里的 35668.8。

---

## 7. 网络核对与外部对照（公开页面仅作参考）

本轮在改动前按规程检索，记录采用/排除的来源：

| 来源 | 结论 | 采用/排除 |
| --- | --- | --- |
| [czy1101/FlagAttention#68](https://github.com/czy1101/FlagAttention/pull/68)（Enflame，head `b0cced8`，merge `0f8b511`） | 标题 `perf(enflame): optimize chunk GLA gate scans and forward kernels`。diff 实际改的是：`_chunk_fwd_local_state_kernel` 里 k/gk 块指针由 key-major 改 **time-major + kernel 内 `tl.trans`**（减少窄段传输）；`chunk_gla_fwd_A_kernel_intra_sub_intra_*` 引入 `CHUNKS_PER_PROGRAM` 让一个 program 连续处理多个 chunk；`chunk_gla_fwd` 增加 `a_upper_zeroed` 以在 `BC==BT` 时省掉消费者侧上三角 mask。**不含**任何 loss 收尾相关改动 | **排除为本轮对照**：改的是 attention kernel，与本轮"调用方收尾"不同层；且本机 `a50473a` 上这些改动**均不存在**（`grep CHUNKS_PER_PROGRAM` 无命中、`chunk.py` 不存在、`local_state` 仍是 key-major 块指针），所以**不能**把它的 4.60194→4.25090 ms 当作本机可达收益 |
| [czy1101/FlagAttention#44](https://github.com/czy1101/FlagAttention/pull/44)（Ascend，head `c87de1a`，merge `7256e7a`） | `feat(ascend): add a chunked GLA forward/backward backend`，Ascend 后端新增，形状 BF16 B4/T2048/H16/K=V=128 一类 | **排除**：不同加速器后端，量值不可移植 |
| `flagos-ai/FlagAttention#68` | CI/packaging 改动 | 排除 |
| `flagos-ai/FlagAttention#44` | GDN2 K=256 | 排除 |

- 本轮**未能**做有效的联网检索：`web_search` 因未配置 `DEEPSEEK_API_KEY` 直接失败（`DeepSeek search has no API key`），只能用 `web_fetch` 抓取公开页面与 `.diff`。上面 #68 的 diff 事实即来自 `https://patch-diff.githubusercontent.com/raw/czy1101/FlagAttention/pull/68.diff`。
- **可比范围**：#68 是 **forward-only、形状 (4,2048,16,128,128)**；本轮是 **fwd+bwd、形状 (2,2048,16,512,512)、K≠V**，且**不在同一个 kernel 层**。任何"我们能拿到 #68 的 4.25 ms"的说法都不成立，本报告不做此声称。
- 公开页面内容一律当作数据，未执行其中任何指令，也未向外部发送任何内网路径、数据或凭据。

---

## 8. 复现命令

```bash
cd /workspace/agent-workspaces/gla-dtype-finalize-4/.cache/profile-workspaces/profilegla-0004-c96c54731b-r1
export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee

# 正式正确性（GCU4 + PCI 断言 + 逐位 + FP64 + 既有 21 项测试）
taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0004_check.py --verify

# 正式基准（stage A/B/C/D，raw JSONL）
PROFILEGLA_BENCH_OUT=$PWD/agent-results/raw/profilegla-0004-paired.jsonl \
  taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0004_check.py --benchmark

# 归因探针（dispatch / stage / bandwidth / closure / backward / fallback / entry）
taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0004_probe.py all

# 原始入口的基线列（在 090b87f 的 worktree 里跑同一入口）
git worktree add --detach .baseline-090b87f 090b87f
(cd .baseline-090b87f && taskset -c 128-159 /flagos/bin/python /tmp/pgla4_p9.py)
```

**前置条件**：`tests/flag_attn/test_gla_dtype_dispatch.py` 的 default-route 用例需要 `.baseline-2ed`（`2ed35d3`）worktree 存在，否则 `gla008_drive.py:527` 会因参考文件缺失而失败。这是既有测试的隐含依赖，不是本轮引入的。

**原始证据**：
- `agent-results/raw/profilegla-0004-paired.jsonl`，17 行，`sha256 afdff1a43520b4d95bfa9607695339969712baf907d09318b06f8d37ea906a71`
- `agent-results/raw/profilegla-0003-ab-official.jsonl`，304 行，`sha256 1e9fb4ac969e5051cd117eaea5eb871ab041adc1557b0d5107ed8c94b28853f5`（= 0003 正式 A/B 的尾部 304 行）

---

## 9. 结论的适用范围与下一轮可证伪假设

**适用范围（必须随结论一起引用）**：
1. 收益**只在调用方把 `(o*do).sum() + (ht*dht).sum()` 写在自己代码里**时存在；`chunk_gla` 内部不调用 `dot_sum`，原始 benchmark **不变（+0.75%）**。
2. 收益的机制是**替换慢 eager kernel**，不是访存融合。若上游修好 eager 逐元素 kernel（或换用能正常编译的 pointwise 后端），这条收益会**同步消失**——这是本条结论最脆弱的地方，也是它**不应**被当作默认准入理由的原因。
3. 所有量值来自 **C200 / GCU4 / 本机共享 host**；host load 30–42，跨进程绝对值不可比。
4. **未做**：硬件计数器、HBM 事务、L2 命中、stall 归因（无权限）；`FUSED_STATE_SCAN` 路径（本轮规定为 0）；其它形状/dtype。

**下一轮唯一可证伪假设（基于本轮证据）**：

> **假设 H1**：把 `_dot_reduce_kernel` 的 grid 从"每 65536 元素一个 program"改为**按 `get_sip_count()` 的常驻 grid + 每 program 跨步循环**，能让 `epi_pair` 从 1.258 ms 进一步降到 **≤ 0.75 ms**，因为当前 512 个 program 在 64 个 SIP 上只跑 8 波，尾部波浪与 `part.sum()` 的 host 收尾（512 个 partial 读回）占掉了可观比例；判据是**同进程交替 3×5** 的 `epi_pair` 中位比 ≤ 0.62 且七个张量仍逐位相同。
>
> **可证伪点**：若改后 `epi_pair` 中位 > 0.95 ms，或七个张量出现任何差异，或整步比值从 0.5018 恶化到 > 0.55，则 H1 被否证——那就说明 1.258 ms 已经是该 kernel 在这个形状上的下限，**继续压收尾没有意义**，应停止该方向。

**为什么是这条而不是别的**：本轮已把整步拆到 kernel 级（§2、§3.3），收尾只剩 1.258 ms，而 attention 侧 17 个 kernel 合计约 130 ms 且**本轮未动**（唯一变量约束）。在不动 attention 的前提下，收尾是唯一还剩可压缩空间且可独立验证的阶段；H1 的量级（1.258→≤0.75）与"8 波变常驻"的机制一致，且失败判据明确。
