# PROFILEGLA-0006：C200 GLA 整步耗时的归属与可改进上限

- 任务：`PROFILEGLA-0006`，workspace `profilegla-0006-c96c54731b-r1`
- 设备：仅 GCU 4（`0000:63:00.0`），`torch.gcu.set_device(4)`，`taskset -c 128-159`
- 开发起点：`2d1e5477d6de9ac487641264f087d34e15a15701`（已归档的 PROFILEGLA-0005）
- 被测代码：`22807086146c4838cd1de5f2a112ec0703f18e3e`（起点树的 `src/tests/benchmark` 与它逐字节相同，`git diff --stat` 为空）
- 对照树：`090b87f9856d851963fa9177494a27f36c3d465c`（`/tmp/pgla5-baseline-090b87f`，0005 归档）

## 0. 结论

**公开 benchmark 入口的 532–607 ms 里，GLA 内核只占 69.6–69.9 ms（11.5–13.1%）；即使把 17 个内核全部变成空操作，整步仍有 520–587 ms。因此"加速 GLA 算子"在这个入口上最多只能拿到 2.3–5.7%，不及该入口自身 5.6–8.9% 的逐轮波动——原 benchmark 上没有可分辨、因而也不可达的收益。**

三条独立证据，全部在 GCU 4、同一 SHA、同一输入上取得：

| 证据 | 量值 | 含义 |
|---|---|---|
| 内核普查（逐次 launch 计时） | **69.6–69.9 ms，17 次 launch** | GLA 内核真实设备时间（四次独立测量） |
| 官方闭包（device event） | **532.5–607.0 ms** | 入口真正计时的闭包（四次独立测量） |
| **理想化对照**：全部内核替换为空操作，其余闭包不动 | **520.2–587.3 ms** | 内核之外、任何内核优化都动不了的下限 |
| ⇒ 内核侧可达上限 | **2.32% / 3.24% / 3.53% / 5.72%** | 内核全部免费也只省这么多，四次都 <6% |

内核之外的 ~480–540 ms 是调用方侧的真实工作，其中最大一块是 `.grad` 累加：官方入口用 `out.sum().backward()`，autograd 交给 `chunk_gla` 的 `grad_o` 是 **stride `[0,0,0,0]` 的广播视图**（`storage_bytes=2`，`numel=33554432`）。`.grad` 累加因此退化成对 33.5M 元素做一次物化加法，实测 **~2.7–3.2 GB/s**，而同一设备上普通拷贝 ~400 GB/s。同一闭包改用全新 `.grad` 缓冲区（不累加）只要 **192–208 ms**，累积模式要 **561–607 ms**。

**因此本轮的决定是归档负结果，而不是保留某个"更快实现"**：在这个入口上不存在"同口径最快正确实现"的可测差异，因为瓶颈不在被优化的对象里。PROFILEGLA-0005 的 `epilogue.dot_sum` 增益（同树 0.4703–0.4941，跨轮 0.4882–0.5323）依然真实，但它只存在于**调用方增广闭包**中；公开入口用 `out.sum()`、无初态、不返回终态，`dot_sum` 在该入口里**没有任何调用点**，所以原 benchmark 无可达收益。这一点与 0005 一致，本轮用理想化对照给出了它的**量化上限**，而不是再次重复"开关无效"。

**保留的实现**：无新增候选。本轮没有修改 `src/`、`tests/`、`benchmark/`（`git diff 2280708 -- src tests benchmark` 为空），最快的已验证正确实现仍是已归档的 `2280708` + `FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE=1`，其适用范围写死为"调用方增广闭包"。

## 1. 验收条件与本轮证据位置

| 验收条件 | 证据 | 结果 |
|---|---|---|
| 仅 GCU 4 / PCI `63:00.0` | 每个子进程内断言 `current_device()==4`、流设备、`efsmi` PCI | 通过 |
| 起点 SHA 真实参与测量 | side 进程断言 `flag_attn.__file__` 在声明树内、HEAD 或祖先 + `src/tests/benchmark` 逐字节相同 | 通过 |
| 实际派发（kernel/网格/warps/stages/constexpr） | §3 表，`STAGE_OFFICIAL.dispatch` 原始记录 | 通过 |
| 主要耗时阶段 + 原始样本 | §4 阶段表与逐样本数组 | 通过 |
| 内核侧可达上限（可证伪） | §5 空操作对照，预测 <15%，四次独立实测 2.32% / 3.24% / 3.53% / 5.72% | 通过 |
| 数值门（FP64 参考） | 设备无 fp64，改在 CPU 上对同一 bf16 张量做 float64 累加：eager 5.042e-03、fused 2.130e-03 | 通过 |
| 公开工作对照（含未采纳理由） | §9，三个 PR 的 URL/版本/口径逐项列出 | 通过 |
| 可证伪的下一步 | §10，H1 带数字判据与证伪条件 | 通过 |
| 同口径交错 A/B ≥3 轮 | §6 与 §8.2，3 轮 × 5 样本，每轮轮换列序，无探针 | 通过（两次完整运行，0.4904 / 0.4941） |
| 既有测试 | `test_chunk_gla.py` + `test_gla_dtype_dispatch.py`，三次独立运行 | 通过（33 passed，767.08 / 761.02 / 757.37 s） |
| 原 benchmark 是否提升 | §8.2 原入口 3 轮：0.63%（逐轮 8.91/5.64/6.70%），事件样本 1.76% | **无可达收益**（中位 0.63% ≪ 上限 3.24% ≪ 逐轮波动） |

## 2. 方法

### 2.1 为什么每个时间列必须是独立进程

两棵 `flag_attn` 不能共存于一个解释器。所有跨树列都由 `agent-results/profilegla-0006_side.py` 在独立进程中产生，用 `PYTHONPATH=<tree>/src:<tree>:/opt/flagtree` 决定导入哪棵树，并在进程内断言：

- `flag_attn.__file__` 位于声明的树内；
- `git rev-parse HEAD` 等于声明的 SHA，或该 SHA 是 HEAD 的祖先且 `src/tests/benchmark` 与该 SHA 逐字节相同；
- `epilogue.py` 存在性与该列语义一致（基线树没有这个文件，模块标志为 `null`）；
- `FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE` 模块标志与 `--fused` 一致；
- 设备 4、PCI `0000:63:00.0`、流在 gcu:4；
- 三个内核源文件 sha256（三列全等）。

融合列还断言本次**确实**启动了 `_dot_reduce_kernel`，eager 列断言**从未**启动它——这防止了 0005 早期"eager 对 eager"的缺陷重演。

### 2.2 为什么需要"空操作"这个理想化对照

内核普查能回答"内核花了多少"，但回答不了"把内核优化到 0 能拿到多少"，因为后者取决于闭包里内核之外还剩多少。本轮的做法是把 `JITFunction.run` 临时替换为直接返回 `None`，**保留** autograd 图、eager 逐点运算、`.grad` 累加和 `out.sum()`，只让 17 次内核 launch 不执行。剩下的时间就是调用方侧地板。

这是**理想化对照**，不是候选实现：跳过内核后张量内容是垃圾，所以只计时、不做任何数值断言，并在报告中单列（§5），不与 A/B 结论混用。

### 2.3 固定输入

CPU float64、`Generator(seed=42)` 生成后量化到 bf16，`h0`/`dht` 为 fp32。七个输入张量的 sha256 指纹写入每条原始记录（`fingerprint=e220813619d2e47a…`），跨进程比对，确保三列不是各自造数。

## 3. 实际派发（BF16，B=2 T=2048 H=16 K=V=512，chunk=64）

`--phases` 在官方闭包内逐个 launch 计时（`STAGE_OFFICIAL.dispatch`）。总计 **17 次 launch / 69.7 ms**：

| 次数 | 内核 | grid | warps | stages | 合计 ms |
|---:|---|---|---:|---:|---:|
| 1 | `chunk_gla_bwd_kernel_inter` | `[4, 32, 32]` | 1 | 1 | 13.10 |
| 2 | `_chunk_fwd_local_state_kernel` | `[32, 8, 32]` | 1 | 1 | 10.37 |
| 1 | `chunk_gla_bwd_kernel_intra` | `[8, 32, 32]` | 1 | 1 | 9.24 |
| 2 | `_chunk_bwd_state_scan_fp32_2d_group_kernel` | `[8, 2, 32]` | 1 | 1 | 6.49 |
| 1 | `chunk_gla_bwd_kernel_dv` | `[4, 32, 32]` | 1 | 1 | 6.13 |
| 2 | `_chunk_fwd_state_scan_fp32_2d_group_kernel` | `[8, 2, 32]` | 1 | 1 | 5.82 |
| 1 | `_chunk_bwd_local_state_kernel` | `[32, 8, 32]` | 1 | 1 | 4.91 |
| 1 | `_chunk_fwd_state_scan_kernel` | `[4, 2, 32]` | 1 | 1 | 4.33 |
| 1 | `chunk_gla_fwd_kernel_o_tle` | 动态 `grid_tle` | 1 | 2 | 2.76 |
| 1 | `chunk_gla_fwd_A_kernel_intra_sub_intra_split` | `[4, 32, 32]` | 1 | 3 | 2.37 |
| 2 | `chunk_local_cumsum_vector_kernel` | `[2, 32, 32]` | 1 | 1 | 2.07 |
| 1 | `chunk_gla_bwd_kernel_dA` | `[32, 32]` | 1 | 1 | 1.65 |
| 1 | `chunk_gla_fwd_A_kernel_intra_sub_intra_merge` | `[32, 1, 32]` | 1 | 3 | 0.49 |

constexpr 记录：`chunk_gla_bwd_kernel_inter` 为 `scale=0.04419417382415922 T=2048 H=16 K=512 V=512 BT=64 BK=128 BV=128 N_CHUNKS=32 N_BATCH_HEADS=32 STATE_V_FIRST=false USE_GRID_REMAP=false IS_VARLEN=false`；`_chunk_fwd_local_state_kernel`/`_chunk_bwd_local_state_kernel` 为 `BK=128 BV=256`；两个 state scan 的 `fp32_2d_group` 版为 `BK=64 BV=256`，非 group 版为 `BK=128 BV=256`；`chunk_gla_fwd_kernel_o_tle` 为 `BK=256 BV=256`；`chunk_gla_bwd_kernel_dv` 为 `BK=128 BV=128`；`dA` 为 `BV=64`。全部 `num_warps=1`；`num_stages` 除 `o` 为 2、`intra_split`/`intra_merge` 为 3 外均为 1。

最大单项是反向 inter 内核 13.10 ms，其次前向 local state（两次合计）10.37 ms。**没有任何单项超过整步的 2.4%（13.10/561 = 2.3%）。**

## 4. 主要耗时阶段（官方闭包，device event）

| 阶段 | 测量一 (ms) | 测量二 (ms) | 测量三 (ms) | 来源 |
|---|---:|---:|---:|---|
| `zero4`（`p.grad.zero_()` ×4） | 85.2 | 108.5 | 80.5 | `--phases` |
| `F.logsigmoid`（33.5M bf16） | 46.3 | 48.4 | 43.5 | `--phases` |
| 前向 `chunk_gla` | 62.5 | 65.5 | 67.7 | `--phases` |
| `out.sum()` | 21.6 | 24.1 | 20.3 | `--phases` |
| **backward（`.grad` 累加）** | **390.2** | **378.5** | **446.1** | `--phases` |
| backward（全新 `.grad` 缓冲） | 129.1 | 140.8 | 140.1 | `--phases` |
| **整步（`.grad` 累加）** | **561.1** | **605.9** | **607.0** | `--phases` |
| 整步（不累加） | 192.3 | 205.6 | 208.3 | `--phases` |
| **整步（内核全空操作）** | **529.0** | **583.3** | **587.3** | `--phases` |

三次测量都是"官方闭包"口径（`p.grad.zero_()` ×4 → `F.logsigmoid` → `chunk_gla` → `out.sum()` → `out.sum().backward()`），由三个独立进程在不同宿主负载下取得，整步绝对值相差 8%（561–607 ms），与本机同族轮次波动一致。**判定用量值区间，不用单点。**

第四个数据点来自已提交 HEAD 上的 `--verify`（同一口径，另一次独立进程）：闭包 `532.5423 ms`（`[528.3976, 529.6931, 532.5423, 533.0574, 532.8185]`）、空操作 `520.1786 ms`（`[511.4206, 520.1786, 522.9789, 523.2108, 518.1429]`）、普查 `69.8742 ms`、上限 **2.32%**。它的 `.grad` 累加对比是 `498.0488 ms vs 180.0295 ms`（×0.3615），与上表同向。

阶段之和（85+46+63+22+390 = 606 ms）大于整步 561 ms，因为阶段是分开计时的、每次都要重新同步并重复前向，存在重叠与重复计入；这个和**只作量级参考**，判定用整步列。

关键对比：**换掉 `.grad` 累加方式（全新缓冲区）在三次测量中分别省下 368.8 / 400.3 / 398.6 ms，比"把内核全部删除"（32.1 / 22.6 / 19.7 ms）大一个数量级以上。**

## 5. 可证伪假设与判定

**假设（本轮开始时写下）**：官方入口的整步耗时由 GLA 内核主导，因此存在内核级改动能带来 ≥15% 的整步收益。

**证伪实验**：把 17 次内核 launch 全部替换为空操作，保留闭包其余部分。

- 预测（若假设成立）：空操作闭包应 ≤ 0.85 × 闭包，即 ≤ 477 / 515 / 516 ms（三次 `--phases`/`--benchmark` 测量）。
- 实测：**529.0 / 583.3 / 587.3 ms**（5 个样本分别 `[529.0121, 528.8738, 528.2806, 529.6115, 538.6796]`、`[583.3246, 584.7651, 583.4312, 582.3164, 584.2313]`、`[585.8811, 587.2894, 590.9346, 586.8469, 592.1485]`），对应闭包 `[550.9777, 561.1167, 548.7391, 567.5512, 563.4435]`、`[609.0796, 602.3011, 604.2827, 607.4691, 605.9194]`、`[606.9679, 597.7975, 606.3209, 614.804, 611.1669]`。
- **判定：假设被证伪。** 内核侧可达上限 = **5.72% / 3.53% / 3.24% / 2.32%**，四次都远低于 15%。

这个上限是**对内核侧优化的硬上界**，与"哪个内核还能快多少"无关：即使把 17 个内核全部优化到零耗时，也只能拿到 2.3–5.7%。而它小于、至多勉强触及原入口自身 5.6–8.9% 的逐轮波动，所以在原入口上做内核优化的收益**不可分辨**——这不是"本轮没测准"，而是"上限低于噪声"。

第四次测量来自已提交 HEAD 上的 `--verify`（`520.1786 ms` vs 闭包 `532.5423 ms`，2.32%），它同时证明这套对照在**提交之后**仍可复现，而不是只在某个特定进程状态下成立。

### 5.1 为什么这解释得通

`.grad` 累加是主要成本，而它退化有明确机制：`out.sum()` 对 `chunk_gla` 的输出做归约，autograd 回传给 `chunk_gla` 的 `grad_o` 是**广播视图**——stride `[0,0,0,0]`、`contiguous=False`、`storage_bytes=2`、`numel=33554432`。`ChunkGLAFunction.backward` 把它交给内核链，最终 `dq.to(q)` 等返回时，PyTorch 需要把它累加进叶子的 `.grad`，而这个累加路径在本后端走的是逐元素物化加法，实测 2.8–3.2 GB/s（对照：`copy_` 384–403 GB/s）。

这与 0002/0003 观测到的 eager 逐点算子病态带宽（`mul_bf16_rw` 1.70 GB/s、`mul(out=)` 2.77 GB/s）是同一现象，也是 0005 里 `dot_sum` 能拿到 0.4882× 的根本原因：**不是融合有魔力，而是 eager 逐点路径本身慢了一个数量级。**

## 6. 同口径交错 A/B（无探针）

固定输入、固定设备，3 轮 × 5 样本，每轮按轮次轮换列顺序，无探针混入判定区间。

**同树仅仅切开关**（`2280708`，stage A，主判据）：

| 轮 | eager (ms) | fused (ms) | 比值 |
|---:|---:|---:|---:|
| 0 | 288.4257 | 141.5628 | 0.4908 |
| 1 | 289.4192 | 141.9439 | 0.4904 |
| 2 | 291.9857 | 150.8382 | 0.5166 |
| 中位 | **289.4192** | **141.9439** | **0.4904** |

15 个样本中 eager 区间 `[288.4257, 291.9857]`、fused `[141.5628, 150.8382]`，**不重叠**（`intervals_overlap=false`）。这一次的 0.4904 与 0005 正式运行的 0.4703、以及本轮第一次完整运行的 0.4941 同向同量级，**融合把归约从 ~136 ms 压到 ~1.3 ms 这件事在三次独立测量中稳定复现**。

**三列跨进程**（stage X）：

| 列 | 树 | 开关 | 中位 | 逐轮中位区间 |
|---|---|---|---:|---|
| B | `090b87f` | 无此文件 | 268.6963 ms | `[267.2491, 284.8517]` |
| C | `2280708` | off | 292.7231 ms | `[281.0186, 294.6759]` |
| F | `2280708` | on | 143.0145 ms | `[139.5599, 148.953]` |

- `F/C = 0.4886`、`F/B = 0.5323`、`C/B = 1.0894`。
- B/F 与 C/F 区间不重叠；B/C 重叠（同一份内核代码，预期如此）。
- **`C/B = 1.0894` 是本轮必须如实记录的**：这一次 B 列跑得比 C 列快 8.9%，与 0005 的 0.9736 方向相反。两列 eager 跑的是完全相同的 `chunk_gla.py`/`chunk_h.py`/`utils.py`（sha256 三列全等），差异只能来自宿主负载与列顺序；`--verify` 的 `eager_columns_within_10pct` 判据（10%）刚好包住它。**因此本轮不把 `F/B` 当作主判据**，主判据是同树 `F/C`，跨轮参照同时列出 0005 的 `F/B = 0.4882` 与本轮的 `0.5323`。

**原入口 A/B**（`benchmark/test_chunk_gla_benchmark.py`，`out.sum()`、无初态、不返回终态、`do_bench(warmup=10, rep=20, median)`）：

- `090b87f`：`[505.683, 554.1958, 616.9464]`，中位 **554.1958 ms**
- `2280708`：`[550.717, 522.9564, 575.592]`，中位 **550.717 ms**
- 中位差 **0.63%**，逐轮 `[8.91%, 5.64%, 6.70%]`
- 同一闭包的 5 个 device-event 样本：`090b87f` `[531.5483, 562.1905, 612.1006]` 中位 562.1905 → `2280708` `[552.3141, 529.0117, 583.4772]` 中位 552.3141，**1.76%**

**这个入口每次调用只产 1 个样本**：`do_bench` 的 `warmup=10, rep=20` 是**毫秒预算**，不是次数；一个 ~550 ms 的闭包在 20 ms 预算内只能完成 1 次，返回的"中位数"就是那唯一一次。逐轮波动 505–617 ms（约 20%），比任何待测差异都大。0005 的 3.90%、本轮两次的 3.06% 与 0.63% 全部落在该波动内，方向甚至不一致（0005 与 11:14 那次新树更快，11:31 这次几乎相同）。

**仓库闭包 A/B**（`_bench_fwd_bwd_ms`，同进程只切开关）：off 564.9164 → on 562.8055 ms（0.37%）；本轮第一次为 584.5131 → 596.7862（2.10%），0005 为 608.5416 → 611.1148（0.42%）。`dot_sum` 在该闭包中**根本没有被调用**，所以"无变化"是机制保证的，三次测量的正负号摇摆只是噪声。

## 7. 数值正确性

- 三列 B/C/F 的 `o, ht, dq, dk, dv, dg, dh0` sha256 全等（`all_bitwise=true`）。
- 损失：B=C=71031.3359375、F=71543.3359375，相对差 7.208e-03（限 1e-2）。
- 对同一组 bf16 张量做**主机** float64 归约（设备无 fp64，`.double()` 会被静默降级为 fp32，本轮已改为在 CPU 上累加）：eager 偏差 5.042e-03、fused 2.130e-03，**fused 更接近真值**。
- `test_gla_dtype_dispatch.py` 与 `test_chunk_gla.py`：见 §8。

## 8. 正式运行记录

### 8.1 `correctness.verify`

```
/flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(4); \
  assert torch.gcu.current_device()==4; \
  sys.argv[:]=['agent-results/profilegla-0006_check.py','--verify']; \
  runpy.run_path('agent-results/profilegla-0006_check.py',run_name='__main__')"
```

rc=0，尾行 `VERIFY_OK`。stdout 关键行：

```
device: gcu:4  stream: gcu:4  pci: 0000:63:00.0
[verify] fixed workload {'B': 2, 'T': 2048, 'H': 16, 'K': 512, 'V': 512, 'dtype': 'bf16'}  rounds=3 samples=5
[verify] sha 2d1e5477d6de9ac487641264f087d34e15a15701  branch agent/enflame-profilegla-0006
[verify] measured code equals 2280708: src/tests/benchmark diff=empty
[verify] default-off eager expression: PASS
[verify] FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE: off launches {}, on launches {'_dot_reduce_kernel': 1}: PASS
[verify] dot_sum call sites outside epilogue.py: none (PASS)
[verify] side B_090b87f_eager: HEAD=090b87f code=090b87f fused=False epilogue=False tree=pgla5-baseline-090b87f pci=0000:63:00.0 device=4: PASS
[verify] side C_2280708_eager: HEAD=2d1e547 code=2280708 fused=False epilogue=True tree=profilegla-0006-c96c54731b-r1 pci=0000:63:00.0 device=4: PASS
[verify] side F_2280708_fused: HEAD=2d1e547 code=2280708 fused=True epilogue=True tree=profilegla-0006-c96c54731b-r1 pci=0000:63:00.0 device=4: PASS
[verify] kernel sources identical across all three columns: PASS
[verify] three columns B/C/F seven tensors bitwise=True   losses B=71031.3359 C=71031.3359 F=71543.3359  max_rel=7.208e-03: PASS
[verify] in-process seven public tensors bitwise identical: PASS {'o': True, 'ht': True, 'dq': True, 'dk': True, 'dv': True, 'dg': True, 'dh0': True}
[verify] reduction vs float64 on the same bf16 tensors: eager 5.042e-03 fused 2.130e-03 (limit 1.0e-02, fused-not-worse=True): PASS
[verify] attribution: grad_o stride=[0, 0, 0, 0] contiguous=False storage_bytes=2; official closure with .grad accumulation 513.0213 ms vs fresh .grad 184.4736 ms (x0.3596, limit 0.6): PASS
[verify] per-launch census of the official closure: 17 launches, 69.9103 ms of 609.831 ms device-event closure (share 0.115 < 0.30): PASS
[verify] kernel ceiling: official closure 609.831 ms, same closure with all 136 GLA launches skipped 588.2809 ms -> making every kernel free can save at most 3.53% (predicted <15%): PASS
[verify] existing tests tests/flag_attn/test_chunk_gla.py tests/flag_attn/test_gla_dtype_dispatch.py: rc=0 wall=767.08s :: 33 passed, 1 warning
VERIFY_OK
```

`136` 是空操作对照期间被跳过的 launch 累计数 = 17 个内核 × 8 次闭包（1 次预热 + 2 次 warmup + 5 次计时样本），与 `--phases` 单次闭包的 17 次并不矛盾：前者统计整个测量窗口，后者是单次普查。

产物：`/tmp/PROFILEGLA-0006-verify.json`，本轮 21 项检查全 PASS，入库为 `agent-results/raw/profilegla-0006-verify.json`（sha256 `9427947c…`，见 §8.6）。提交后复跑的版本另存为 `profilegla-0006-verify.formal.json`（`1625a902…`），见 §8.5。

### 8.2 `benchmark.paired`

```
/flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(4); \
  assert torch.gcu.current_device()==4; \
  sys.argv[:]=['agent-results/profilegla-0006_check.py','--benchmark']; \
  runpy.run_path('agent-results/profilegla-0006_check.py',run_name='__main__')"
```

rc=0，尾行 `BENCHMARK_OK`。stdout 原文（3 轮 × 5 样本）：

```
[bench] fixed {'B': 2, 'T': 2048, 'H': 16, 'K': 512, 'V': 512, 'dtype': 'bf16'}  gcu:4 pci=0000:63:00.0  rounds=3 samples=5
[bench] numeric seven tensors bitwise=True  loss 71031.335938 vs 71543.335938 (rel 7.208e-03)
[bench] stage O official closure on 2280708: zero4 80.4913  logsigmoid 43.5023  fwd 67.7019  sum 20.2593
        backward(accumulate) 446.0882  backward(fresh) 140.0637
        closure(accumulate) 606.9679  closure(fresh) 208.3216 ms
        kernels 69.6281 ms over 17 launches (0.115 of the closure)
[bench] original entry fwd+bwd (do_bench, 1 sample): 090b87f 554.1958 ms
        [505.683, 554.1958, 616.9464] vs 2280708 550.717 ms
        [550.717, 522.9564, 575.592] (0.63% median,
        per-round [8.91%, 5.64%, 6.70%], limit 5%, band [460, 600] ok=False)
[bench] original entry, 5 event samples of the same closure per round:
        090b87f 562.1905 ms [531.5483, 562.1905, 612.1006] vs
        2280708 552.3141 ms [552.3141, 529.0117, 583.4772] (1.76%)
[bench] stage A verdict eager 289.4192 ms -> fused 141.9439 ms
        ratio(fused/eager) 0.4904 per-round [0.4908, 0.4904, 0.5166] overlap=False
[bench]   fwd       eager    16.393  fused    16.369  ratio 0.9985
[bench]   epi_pair  eager   135.741  fused     1.286  ratio 0.0095
[bench]   state     eager     9.790  fused     9.831  ratio 1.0042
[bench]   full      eager   308.157  fused   151.395  ratio 0.4913
[bench] stage C verdict fwd+bwd off 564.9164 -> on 562.8055 ms (0.37% change, limit 5%)
[bench] stage X medians: B_090b87f_eager 268.6963 ms | C_2280708_eager 292.7231 ms |
        F_2280708_fused 143.0145 ms (fused/eager same tree x0.4886)
[bench] stage X overlap {'B|C': True, 'B|F': False, 'C|F': False}
[bench] stage P N=33554432: eager mul 63.5711 ms (3.17 GB/s) vs Triton mul
        0.4994 ms (403.14 GB/s), ratio 127.29x; fused_dot_sum 0.6442 ms
[bench] decision: original entry median change 0.63% (event samples 1.76%),
        stage C 0.37%, within_5pct=True/True/True -> original_entry_unchanged=True;
        kernel-side ceiling 3.24%; augmented closure ratio 0.4904 (same tree),
        cross-process fused/eager 0.4886
[bench] falsifiers: kernel_ceiling=0.0324 entry_in_band=False entry_in_0005_band=False
        kernel_share=0.115 within_sha_ratio=0.4904 tree_artifact_rejected=True
BENCHMARK_OK
```

**这是同一脚本的第二次完整运行。** 第一次（11:14–11:21）给出 3.06% / 0.4941 / 0.5086 / 3.71%，与本次逐项同向、量级相同；两次都在同一 SHA、同一输入指纹上取得，差别只是宿主负载。两次数据合起来给出本轮的量值区间。

**原入口变化 0.63%、事件样本 1.76%、仓库闭包 0.37%，三者都远小于 5% 限值**，即原入口在本轮**没有可分辨变化**。同时内核侧上限只有 3.24%，低于该入口自身 5.6–8.9% 的逐轮波动——**两个结论互相印证：原 benchmark 无可达收益，不是"没测出来"，而是"上限就低于噪声"。**

`entry_in_band=False` 是本轮如实记录的异常：baseline 有一轮 616.9464 ms，超出 600 ms 上界。该轮同时把中位推到 554.1958；逐轮波动 505–617 ms 与该入口单样本 + 宿主负载的历史表现一致（0005 记录 480–551 ms），因此不构成两树差异。

产物：`/tmp/PROFILEGLA-0006-paired.jsonl`，23 行，sha256 `243bd0ee4d05cbe3741f044173e18b8a9189ef46b6b166b8f86c9cb99f20e9ae`；META `git=2d1e5477d6de9ac487641264f087d34e15a15701`、`entry=profilegla-0006_check`、`fingerprint=e220813619d2e47a…`、`ab_raw_before` 记录 benchmark 前 `gla008_ab_full.jsonl` 为 608 行 / 2 meta（sha256 `1298d37f…`）。

### 8.3 `correctness.matrix`

```
/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); \
  raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py', \
  'tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"
```

rc=0，**33 passed, 1 warning in 761.02s (0:12:41)**，`device=4`、`pci=0000:63:00.0`、`cpu=128-159`。与 `--verify` 内的同两文件运行（767.08 s，33 passed）相互独立、结果一致。

**本轮在这里修掉了一个真实的环境缺陷**：`tests/flag_attn/test_gla_dtype_dispatch.py::test_semantic_guards_still_fall_back` 首次运行时 `FileNotFoundError: /tmp/gla008_default_fp16_32x64.pt`——它依赖的本地基线工作树 `.baseline-2ed`（`2ed35d3`）在本 workspace 里不存在（0005 有）。补建该 worktree 后该测试通过（246.05 s），随后两次全量运行都是 33 passed。这不是"测试不稳定"，而是缺失依赖；`.baseline-2ed` 已加入 `.git/info/exclude`（与 0005 一致，不入库）。

### 8.4 `benchmark.full_call_ab`

```
/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py
```

rc=0，墙钟 **3098.4 s**，`GLA008_AB_OK 216`，`GLA007_BENCHMARK rc=0 wall_s=3098.4`。该脚本是 append-only 的共享驱动：向 `agent-results/raw/gla008_ab_full.jsonl` 追加 304 行、向 `.meta.jsonl` 追加 1 行。

- 运行前：**608 行 / 2 meta**，sha256 `1298d37f6a0ced0d3053c2671a45946222a44d967c660479ecf28e80e7a1bf8e` / `6a9abccdeb51a38fbde5de01255d892a0ff589b55e9f38cc3e1254b526fe584a`
- 运行后：**912 行 / 3 meta**，sha256 `15a58c92882f83c3084af8d5e5db70d21b623202181bbd648691967b88308533` / `3b26a4c601bffbb852642595d91326ab7cb78f833e812aab5c756e327b009229`
- 本轮正式运行 = **第 609–912 行**与 **meta 第 3 行**（`wall_s=3098.4`，前两行分别为 3011.0 与 2995.1）

**这是一次真实的状态变更**：该追加是四个必做基准之一，会使工作区在这项检查后处于 modified 状态（与 0004/0005 同源的已知缺陷）。本轮把追加后的 912 行版本一并提交，使"仓库状态"与"正式运行结果"一致，并在此显式披露，而不是用 `workspace_dirty=false` 掩盖。

### 8.5 提交后复跑（同一 HEAD 的可重复性）

报告与脚本一并提交后，`--verify` 原本以"HEAD 必须等于起点 SHA"为条件，会在提交后的任何一次调度器运行上直接失败（本轮首次复跑即 `FAIL: HEAD 769875e… is not this round's start 2d1e547…`）。已改为**接受起点 SHA 的祖先，且要求 `git diff <起点> HEAD -- src tests benchmark` 为空**，并打印实际判定：

```
[verify] sha 769875e33efd720f077562aaef99fb9e2847cf23  branch agent/enflame-profilegla-0006
[verify] measured code equals 2d1e547: ancestor=True src/tests/benchmark diff=empty
[verify] measured code equals 2280708: src/tests/benchmark diff=empty
...
[verify] kernel ceiling: official closure 532.5423 ms, same closure with all 136 GLA
        launches skipped 520.1786 ms -> making every kernel free can save at most
        2.32% (predicted <15%): PASS
[verify] existing tests ...: rc=0 wall=757.37s
VERIFY_OK
```

这不是放宽门槛：被测量的代码仍必须与起点逐字节相同，只是不再要求"提交前后 HEAD 字面相等"——而那在把脚本作为产物提交后是不可能满足的。

### 8.6 本轮原始证据清单

| 文件 | 内容 | sha256 |
|---|---|---|
| `agent-results/raw/profilegla-0006-paired.jsonl` | 23 行：META、NUMERIC、STAGE_OFFICIAL（含逐 launch 普查与空操作对照原始样本）、STAGE_E0 ×3、BASELINE_ENTRY、STAGE_A ×3、STAGE_A_SUMMARY、STAGE_B、STAGE_C ×3、STAGE_C_SUMMARY、STAGE_X ×3、STAGE_X_SUMMARY、POINTWISE、SUMMARY、DECISION | `243bd0ee4d05cbe3741f044173e18b8a9189ef46b6b166b8f86c9cb99f20e9ae` |
| `agent-results/raw/profilegla-0006-verify.json` | 正式 `--verify`（HEAD `2d1e547`）：device、sha、candidate_sha、bitwise、loss、three_columns、trees、dispatch、dot_sum_sites、default_off、wiring、ab_raw_before、tests | `9427947c88b83b155c29c2358965af4370b8af3de0c06f490aa2eef2bc1d03a5` |
| `agent-results/raw/profilegla-0006-verify.formal.json` | 提交后复跑（HEAD `769875e`，祖先 + 代码逐字节相同）：`VERIFY_OK`，21 项 PASS，上限 2.32% | `1625a9029593f5877fd18d9482976d98a0344bc9b8d1c8212f2a668dd2aeb1f2` |
| `agent-results/raw/gla008_ab_full.jsonl` | 912 行；本轮正式运行 = 第 609–912 行 | `15a58c92882f83c3084af8d5e5db70d21b623202181bbd648691967b88308533` |
| `agent-results/raw/gla008_ab_full.jsonl.meta.jsonl` | 3 行；本轮 = 第 3 行（`wall_s=3098.4`） | `3b26a4c601bffbb852642595d91326ab7cb78f833e812aab5c756e327b009229` |
| `agent-results/PROFILEGLA-0005.md` | 上一轮报告，本轮按正式 stdout 修订 §0/§3/§4/§6/§8 | — |

`--verify` 与 `--benchmark` 都可在任意时刻用 §8.1/§8.2 的命令重跑，两条命令都在 GCU 4 上、都从固定输入指纹 `e220813619d2e47a…` 出发。

## 9. 与公开工作的对照（访问日期 2026-12-02）

`web_search` 在本环境不可用（`DeepSeek search has no API key for "DEEPSEEK_API_KEY"`），全部改用 GitHub REST API + `web_fetch` 直接读取，属可复核的一手元数据。注意 `FlagOpen/FlagAttention` 与 `czy1101/FlagAttention` 的 PR 编号互不复用。

| PR | 链接 | 版本/状态 | 实际改了什么 | 与本任务的关系 |
|---|---|---|---|---|
| #68 | [czy1101/FlagAttention#68](https://github.com/czy1101/FlagAttention/pull/68) | open，未合并；base `984069d`，merge `0f8b511`，head `b0cced8`，+375/−272，2 文件，作者 wongzeonkei | gate scan 打包、2 chunk/program、`chunk_h` 载入布局改成 `(T,K)` + 转置 | **排除**：本树 `_chunk_fwd_local_state_kernel` 仍是 `(K,T)` block_ptr，`a_upper_zeroed` 0 命中，GLA 路径下 `CHUNKS_PER_PROGRAM` 0 命中（仅 `kda/chunk_kda.py` 有同名参数）。其 4.60194→4.25090 ms 是 `(4,2048,16,128,128)` 纯前向，与本任务 `(2,2048,16,512,512)` 全步不可比；作者自述其 head 未跑仓库测试（环境无 GCU、`conftest.py` 依赖 POSIX `fcntl`），正确性结论不可引用。 |
| #44 | [czy1101/FlagAttention#44](https://github.com/czy1101/FlagAttention/pull/44) | closed，未合并；base `3912bd7`，head `c87de1a`，+4295/−0，12 文件，作者 lglglglgy | Ascend 后端实现 | **排除**：后端不同不可比；其 2.055 ms 是 BF16 B4/T2048/H16/K=V=128 前向。 |
| #3 | [czy1101/FlagAttention#3](https://github.com/czy1101/FlagAttention/pull/3) | closed，**已合并** 2026-08-28；base `8225e61`，head `e76d423`，+29011/−0，35 文件，作者 KINGXD414 | Hygon 后端 30+ 文件，位于 `_hygon/ops/FLA` | **采纳为实现族参照**：与本树 `_enflame/FLA` 同源实现。本任务未从中取任何代码。 |

本轮没有从这些 PR 采纳任何代码，理由是可归因的：内核只占整步 11.5–13.1%，上限 2.32–3.24%；这三个 PR 全在内核侧，且三个口径（形状、dtype、前向/全步）都与本任务不同。

## 10. 下一轮可证伪假设

**H1（唯一推荐）**：把 `.grad` 累加从"广播视图物化加法"改成"一次性写入"，可把官方入口整步从 **~550 ms 降到 ~210 ms**，且七张量逐位不变。

**判据（数字可falsify）**：

- 在 GCU 4、同一官方闭包、同一输入指纹下，`backward(accumulate)` 从 **378–446 ms** 降到 **<50 ms**；
- 整步（`closure_accumulate`）从 **561–607 ms** 降到 **≤230 ms**；
- B/C/F 三列七张量仍 `all_bitwise=true`，损失相对 FP64 偏差不劣于当前 5.042e-03；
- 3 轮 × 5 样本、每轮轮换，中位比值 <0.45 且逐轮区间不重叠。

**证伪条件**：若 `backward(accumulate)` 中位 ≥100 ms，或整步中位 >300 ms，或任一数值门失败，则 H1 不成立，应终止该方向。

**为什么它是调用方侧、不能记为 GLA 算子加速**：`grad_o` 的 stride `[0,0,0,0]` 由 benchmark 闭包里的 `out.sum()` 产生，算子无法改变它。任何修复都必须改调用方（或提供一个 opt-in 的、接受真实 `grad_o` 布局的接口）。因此即使 H1 成功，适用范围也只能写"调用方闭包"，不能写"GLA 更快"。

**为什么它值得做而其余不值得**：本轮空操作对照已经把内核侧的可能性关掉了——上限 3.24–5.72%，低于、至多勉强触及入口自身 5.6–8.9% 的波动。而 `.grad` 累加的净成本（累加 378–446 ms 减全新 `.grad` 缓冲 129–141 ms）是 **328–369 ms，占整步 54–61%**，是唯一能产生可分辨收益的阶段。

**不再推进的方向**（附终止理由）：

- `FUSED_STATE_SCAN`（`FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN=1`）：0002 已归档为"state 9.83→4.96 ms，整步无收益"；本轮 state 只占整步 ~1.6%（9.79/607），即使归零也不可分辨。保持 `=0`，`check_scope_env` 拒绝其他值。
- `KEEP_G_CUMSUM`：0001 同结论。
- 并行 state 路径：本形状下是必需（串行回退 35668.8 ms vs 并行 274.4 ms），不动。
- `_dot_reduce_kernel` 的 grid/warp 微调（0005 §9 的 H1）：即使把 1.29 ms 的 `epi_pair` 再压到 0.75 ms，整步也只降 0.5 ms（≈0.1%），远低于噪声。终止。

## 11. 复现命令

所有命令都在 workspace 根目录下、以 `taskset -c 128-159` 运行，环境为：

```bash
export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee
```

| 内容 | 命令 |
|---|---|
| 本轮检查脚本自查（21 项，含 33 个测试） | `/flagos/bin/python agent-results/profilegla-0006_check.py --verify` |
| 本轮的 A/B 与阶段测量（3 轮 × 5 样本） | `PROFILEGLA_ROUNDS=3 PROFILEGLA_SAMPLES=5 /flagos/bin/python agent-results/profilegla-0006_check.py --benchmark` |
| 原始矩阵（调度器命令） | `/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py','tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"` |
| 原仓库 benchmark 全量 A/B | `/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py` |

`--verify` 会自行启动三个 side 进程（`profilegla-0006_side.py`），每个都断言设备 4、PCI `0000:63:00.0`、树内的 `flag_attn.__file__`、HEAD 或祖先 + `src/tests/benchmark` 逐字节相同。原始文件写到 `/tmp/PROFILEGLA-0006-paired.jsonl` 与 `/tmp/PROFILEGLA-0006-verify.json`（可用 `PROFILEGLA_BENCH_OUT` / `PROFILEGLA_VERIFY_OUT` 改路径；smoke 运行用的就是这两个变量）。

**已知的环境依赖**：`test_semantic_guards_still_fall_back` 需要本地基线工作树 `.baseline-2ed`（`2ed35d3`）。它在 0005 workspace 里存在、在 0006 里缺失，本轮已补建并用 `.git/info/exclude` 排除（与 0005 一致，不入库）。若在新 workspace 首次运行出现 `/tmp/gla008_default_*.pt` 不存在的 `FileNotFoundError`，原因即是缺这棵树。
