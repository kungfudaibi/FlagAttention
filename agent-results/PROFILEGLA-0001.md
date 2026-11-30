# PROFILEGLA-0001：GLA 整步热点归因与单变量验证

**任务性质**：在 GCU 4（PCI `63:00.0`）上对 GLA 整数步做剖面归因，找出可改进的最大阶段，
做一个**单变量**改动并用无探测交替 A/B 复核。本轮**没有**取得可发布的整步提速。

- 工作区 `/workspace/agent-workspaces/gla-dtype-finalize-4/.cache/profile-workspaces/profilegla-0001`
- 起点（基线）`c66f0a9499d0fe96efe1457cc4c16461a1e996ed`（继承自 GLA-010）
- 设备：一律 `torch.gcu.set_device(4)`，`current_device()==4`，`efsmi` 报 `0000:63:00.0`
- 主机 `vm-dhrj-gd-zone7-d-s60-48g-1-17`，任务 CPU 亲和 `128-159`，可见卡集 6 张（不重映射）

## 状态

| 项 | 结果 |
|---|---|
| 官方正确性矩阵 | **33 passed, 1 warning in 738.63s, EXIT=0** |
| `--verify`（本任务门禁） | **VERIFY_OK**：21 passed in 747.99s，PCI 确认，实验默认关，逐位一致 |
| `--benchmark` | **BENCHMARK_OK**：12/12 cell 逐位一致 |
| 单变量改动 | 已实现并验证，默认关闭；**整步增益落在噪声内，不足以发布** |
| 是否改动生产路由 | 否。`src/` 只增一个默认 0 的环境开关，默认行为逐字节不变 |

本轮**没有** claim 任何"比原基准更快"。所有 probe / 理想化输入 / 替代实现 / 单阶段结果都在
§7 单列，**不进入**整步结论。

## 1. 起点核查与"最快实现"的确定

起点 HEAD **不自动**等于最快实现，必须逐形状实测。我用 `agent-results/scripts/gla008_case.py`
（同一 GCU 4、同一 FP64 seed=42 量化输入、同一阈值门 `path_rel/oracle_rel/abs_floor`）搜了
**27 个候选**（4 形状 × 3 dtype × {fallback, parallel-fp32state, parallel-fp16state}），
**27/27 全部 `ALL_PASS=True`, `grade=pass`**。

`full_fwd_bwd` 中位（ms）：

| 形状 | dtype | fallback | parallel-fp32state | parallel-fp16state | 最快 |
|---|---|---|---|---|---|
| 32×64 | fp16 | 9.764 | **3.574** | – | parallel |
| 32×64 | bf16 | 9.435 | **3.096** | – | parallel |
| 32×64 | fp32 | **2.856** | 3.056 | – | **fallback** |
| 64×64 | fp16 | 12.681 | **3.709** | 3.752 | parallel |
| 64×64 | bf16 | 12.666 | 3.393 | **3.177** | parallel |
| 64×64 | fp32 | 3.000 | **2.987** | 3.130 | 五五开（噪声内） |
| 96×128 | fp16 | 30.595 | **4.598** | – | parallel |
| 96×128 | bf16 | 29.695 | **4.126** | – | parallel |
| 96×128 | fp32 | **4.404** | 4.822 | – | **fallback** |
| 256×64 | fp16 | 39.955 | **4.567** | – | parallel |
| 256×64 | bf16 | 39.764 | **3.749** | – | parallel |
| 256×64 | fp32 | 5.042 | **4.567** | – | parallel |

**必须说清适用范围**：`(32,32) (64,128) (128,64) (128,128)` 未测，所以
`parallel-fp16state` 只在 64×64 有覆盖；这些行不能外推。FP16 在 GLA-004 白名单里只有
64×64 默认被准入，其余形状需要 `FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE=1`。

**同一 family 内部的 6–10% 差异（如 64×64 bf16 3.177 vs 3.393）在本机不可分辨**，见 §5：
fp32 的 60 次配对里 `|r15−1|` 中位就有 5.7%。因此"最快"只用于**选路由**，不用于排名。

## 2. 实际 dispatch 与门控（已核实，非推断）

`src/.../_enflame/FLA/chunk_h.py:30-70`，运行期读 env：

| 开关 | 默认 | 作用 |
|---|---|---|
| `FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE` | `1` | 并行 state 总开关 |
| `FLAGGEMS_ENFLAME_GLA_PARALLEL_BWD_STATE` | `1` | 反传 state 总开关 |
| `FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE` | `0` | 放开白名单外 fp16 |
| `FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP32_STATE` | `0` | 放开 fp32（仅 smoke） |

`EXPERIMENTAL_FP16_PARALLEL_STATE_SHAPES = {(32,32),(64,64),(64,128),(128,64),(128,128)}`；
bf16 恒准入。并行还需 `BT==64`、非 varlen、`not state_v_first`、`g is None`、`gk is not None`。

启动器：并行 6 次（`_chunk_fwd_local_state_kernel`、`_chunk_fwd_state_scan_kernel`、
`_chunk_fwd_state_scan_fp32_2d_group_kernel`、`_chunk_bwd_local_state_kernel`、
`_chunk_bwd_state_scan_fp32_2d_group_kernel`）；回退 3 次（`chunk_fwd_kernel_h` ×2、
`chunk_bwd_kernel_dh` ×1）。

## 3. 剖面：内核只占 24%，最大阶段是主机侧空转（已证实）

方法：patch `triton.runtime.jit.JITFunction.run`（`JITFunction`/`Heuristics`/`Autotuner`
最终都委派到它，所以能抓到**全部**内核；只 patch `__getitem__` 会漏掉 8/14 个）。用
`torch.gcu.Event(enable_timing=True)` 给每个内核卡时间，外加 `fwd_begin/fwd_end/loss_end/bwd_end`。

bf16 64×64，并行，B=2 T=256 H=2，FP64 seed=42：

- 整步样本 `[3.922, 3.950, 3.949, 3.867, 3.948]`，中位 **3.948 ms**
- **内核忙 0.950 ms（24.1%）**，空闲 2.998 ms
- 标记：`fwd_begin 0.017 / fwd_end 0.627 / loss_end 1.946 / bwd_end 3.931`
- **最大间隙 2.358 ms，紧挨在反向第一个内核 `chunk_local_cumsum_vector_kernel` 之前**
- 其余间隙 0.004–0.059 ms，收尾 0.094 ms

单内核（ms）：`chunk_local_cumsum_vector_kernel` 0.150 (n=2)、`_chunk_fwd_local_state_kernel`
0.147 (n=2)、`chunk_gla_bwd_kernel_intra` 0.129、`chunk_gla_fwd_kernel_o_tle` 0.070、
`chunk_gla_bwd_kernel_dv` 0.066、`chunk_gla_fwd_A_kernel_intra_sub_intra` 0.063、
scan 0.051–0.059、`chunk_gla_bwd_kernel_dA` 0.057、`chunk_gla_bwd_kernel_inter` 0.048。

**竞争解释被逐一排除**（`pgla_gapcause.py`，改"loss_end 之后主机的行为"）：

| 模式 | 整步 | loss→首内核 | cpu_after_loss | 结论 |
|---|---|---|---|---|
| `base` | 3.390 | **1.678** | **1.649** | 间隙 ≈ CPU 占用 ⇒ **主机受限**，不是设备等待 |
| `dummy`（loss 后塞一个平凡内核） | 3.584 | 1.798 | 1.524 | 间隙跟着反向前导走，不是计时器/Event 假象 |
| `sync`（loss 后显式 `synchronize()`） | 3.584 | 1.901 | 1.819 | 显式 join **不能**消除它 |

Event floor：背靠背 0.0125 ms，跨一次空 `synchronize` 0.0635 ms ⇒ 2.358 ms 间隙是
计时器下限的 **~130 倍**，不是测量误差。

`loss.backward()` 的 cProfile（~2.15 ms 累计）：`run_backward` 自耗 0.857 / 累计 2.154；
`jit.py:739 run` 9 次调用 0.155/0.584；`torch.ones_like` 0.119；`transfer_to_gcu.py:102
decorated` 19 次 0.079/0.299；`autotuner.py:506 run` 5 次 0.038/0.375；`utils.py:63 wrapper`
2 次 0.031/**1.291**。

**启动次数被排除**：6 次启动的主机入队只要 0.227 ms。
**D2H 拷贝被排除**：`chunk_gla.py` 稳态路径无 `.item()/.cpu()/.tolist()`（`chunk_h.py:133`
的 `split_offsets[-1].item()` 只在 varlen 走），且对 `Tensor.to` 打 monkeypatch 记录到
**0 次** cpu-dst 转换。

**无法区分的部分（必须记为未知）**：1.65 ms 里 autograd 引擎记账、Triton python 启动、
分配器各占多少，没有 GCU 内核计数器/SIP 效率就无法拆开。主机区间**不能**替代设备事件，
所以不填。

## 4. 计数器缺口与权限条件（C200）

- `torch.profiler` 在 `ProfilerActivity.PrivateUse1` 下**不产**设备内核事件
  （实测 `device events 0`，类别只有 `cpu_op/user_annotation/fwdbwd`），
  `supported_activities()` 也只报 `{CPU, PrivateUse1}`。
- TopsProf 以普通用户跑 `--enable-activities operator` 在 `ProfilerGetOrCreate` 直接
  `DTU_SUCCESS (-160 vs. 0)` —— 这是**权限条件**，不是用法错误。
- 因此本轮消费既有有效 trace：fork `enflame/progress-2026-11-26` 的
  `agent-results/MSA-C200-prefill-profile-2026-11-27.md` 与
  `msa-c200-2026-11-27/profiler-control.log`（TopsProf 1.9.10，operator-only + 独立 tcu）。
- **需要授权才能补的具体项**：GCU 4、PCIE/DTU 计数器、`--enable-activities operator`
  的 kernel 级事件。在此之前，"2.36 ms 主机空转里设备究竟在等什么"只能停在"主机没喂满"。

## 5. 无探测交替 A/B（本轮的判定性实验）

协议：同一进程、同一批张量、**每轮交换顺序**、`torch.gcu.Event` 卡整步
（`chunk_gla` + `(o*do).sum()+(ht*dht).sum()` + `backward`），不挂任何 launch 包装/探针，
所以样本可与归档 304 行块对照。

### 5.1 fp32 的"方向翻转"不是信号（60 次配对）

GLA-010 记录 5 次方向翻转。我用 `benchmark/test_chunk_gla_benchmark.py` 的原协议
（`do_bench(warmup=10, rep=20, return_mode="median")`）对 12 个 fp32 cell 各跑
**5 个独立进程 × 交替两侧**：

| cell | fallback | parallel | 逐次 r15 |
|---|---|---|---|
| 32×64 g0.1 | 3.132 | 3.216 | 0.98 1.02 0.94 1.01 1.06 |
| 32×64 g1.0 | 3.139 | 3.206 | 1.02 0.96 1.17 0.85 1.08 |
| 32×64 g10.0 | 3.223 | 3.007 | 0.95 0.91 0.90 1.06 1.03 |
| 64×64 g0.1 | 3.126 | 3.126 | 1.07 1.12 0.98 0.98 0.81 |
| 64×64 g1.0 | 3.239 | 2.926 | 0.90 1.00 1.00 0.87 1.05 |
| 64×64 g10.0 | 3.236 | 3.095 | 1.03 1.03 0.96 0.99 0.93 |
| 96×128 g0.1 | 4.683 | 4.725 | 1.08 1.02 1.02 0.98 0.96 |
| 96×128 g1.0 | 4.848 | 4.705 | 1.02 1.12 0.93 0.85 0.98 |
| 96×128 g10.0 | 4.653 | 4.759 | 0.99 1.00 1.13 1.11 0.92 |
| 256×64 g0.1 | 4.905 | 4.890 | 0.98 1.11 1.00 0.91 1.01 |
| 256×64 g1.0 | 4.978 | 4.887 | 1.01 0.98 0.90 0.62 0.62 |
| 256×64 g10.0 | 4.796 | 4.829 | 1.06 1.02 1.28 0.94 0.63 |

**12/12 cell 全部翻转方向，0 个方向稳定。** r15 全域 0.619–1.282，
`|r15−1|` 中位 **5.7%**、最大 38.1%。所以：

- "5 次翻转"不是异常，**正常情况是全部翻转**；
- **本机对单个 cell 的 <~10% 整步差异不可分辨**；任何"某形状 X 比 Y 快 Z%"的
  单点排名都必须给逐次样本，否则不可信；
- GLA-009 §5.2 自己写的"小于约 15% 的差异不可分辨"是对的方向，但它把"32/36 同向"
  当成了稳定性证据——那与本节不矛盾（fp16/bf16 差异远大于 10%），
  **矛盾的是**它同时用 fp32 的边缘 cell 做叙述。

### 5.2 单变量改动：`g_cumsum` 复用

**证据指向的唯一一件事**：`chunk_gla.py:2205` 在 `g.dtype != torch.float` 时把前向已经算好的
FP32 `g_cumsum` 丢掉（`g_cumsum = None`），迫使反向重算。内核时间线上这正好对应
**每步 2 次 `chunk_local_cumsum_vector_kernel`**（前向 t=0.142，反向 t=2.968）。
改动：加 `KEEP_G_CUMSUM_ENABLED`（env `FLAGGEMS_ENFLAME_GLA_KEEP_G_CUMSUM`，**默认 0**），
仅在 `!= 0` 时保留该张量。**默认路径逐字节不变。**

**机制已确认**（`pgla_ktrace.py`，patch `JITFunction.run`）：

| 开关 | 内核数 | busy ms | cumsum 启动 | 整步 ms |
|---|---|---|---|---|
| 0（默认） | 14 | 0.928 | **2** (0.150 ms) | 3.886 |
| 1（实验） | **13** | 0.915 | **1** (0.076 ms) | 3.825 |

**数值逐位一致**：`--verify` 在 64×64 bf16 与 96×128 fp16 上
`bit_identical_vs_control=True, worst_rel=0.000e+00`，且通过独立 FP64 CPU 递推 oracle
（`gla008_case.py --oracle`，`grade=pass`）。12/12 cell 的 A/B 也是逐位一致。

**但整步增益落在噪声内。** 下面是**正式** `--benchmark`（`agent-results/profilegla-0001_check.py`
`--benchmark`，12 cell × 3 轮 × 5 样本，交替、独立进程、冷 Triton 缓存，原始
`agent-results/raw/profilegla-0001-benchmark.jsonl`）：

| 形状 | dtype | control | experiment | 中位比 | 逐轮比 |
|---|---|---|---|---|---|
| 32×64 | fp16 | 9.393 | 9.313 | 0.9879 | 见 raw |
| 32×64 | bf16 | 2.990 | 2.959 | 0.9799 | 见 raw |
| 32×64 | fp32 | 3.167 | 3.137 | 0.9960 | 见 raw |
| 64×64 | fp16 | 3.434 | 3.353 | 0.9774 | 见 raw |
| 64×64 | bf16 | 3.203 | 3.128 | 0.9790 | 见 raw |
| 64×64 | fp32 | 3.259 | 3.271 | 0.9942 | 见 raw |
| 96×128 | fp16 | 30.039 | 29.933 | 0.9963 | 见 raw |
| 96×128 | bf16 | 3.733 | 3.617 | 0.9675 | 见 raw |
| 96×128 | fp32 | 4.447 | 4.408 | 0.9935 | 见 raw |
| 256×64 | fp16 | 40.155 | 40.080 | 0.9983 | 见 raw |
| 256×64 | bf16 | 3.703 | 3.631 | 0.9775 | 见 raw |
| 256×64 | fp32 | 4.725 | 4.667 | 0.9928 | 见 raw |

正式运行全局中位比 **0.9904**，12/12 cell 逐位一致、12/12 同向"略快"。
另一轮独立交替 A/B（`raw/profilegla-0001-paired-interleaved.jsonl`，72 条，
按 cell 逐轮配对比值）给的中位比是 **0.9889**，但**只有 2/12 cell 三轮同向**，
区间 0.488–1.763。

两轮的全局中位比一致落在 **0.989–0.990**（≈1.0%），但**逐轮方向不稳**（72 条那轮只有
2/12 cell 同向、区间 0.488–1.763）。对照 §5.1 的 5.7% 噪声下限，**1.0% 不可分辨**：
两轮都给"略快"，只能说明它不劣，**不能**说明它值得发布。

**为什么增益这么小**：省下的那个 cumsum 内核只占 0.076 ms / 3.9 ms ≈ **2%**，而 §3 已证明
整步被 **2.36 ms 主机空转**支配。改对了一个真实的冗余，但它不是瓶颈——这正是 §3 的预测。
**所以本轮不发布这个改动**（保持默认关闭，只留作证据）。

### 5.3 本轮发现的**最大**可改进项：fp16 准入白名单（不是内核问题）

`--benchmark` 的 stage2 顺手暴露了一件比 §5.2 大两个数量级的事：**fp16 在生产默认下，
白名单外的三个形状全走回退**。用同一套已通过的门（27/27 `ALL_PASS`）对着看：

| 形状 | 生产默认路由 | 默认 ms | 最快已验证路由 | ms | 增益 | 数值 |
|---|---|---|---|---|---|---|
| 32×64 fp16 | fallback | 9.764 | parallel-fp32state | 3.574 | **2.73×** | pass |
| 64×64 fp16 | parallel（白名单内） | 3.709 | parallel-fp32state | 3.709 | 1.00× | pass |
| 96×128 fp16 | fallback | 30.595 | parallel-fp32state | 4.598 | **6.65×** | pass |
| 256×64 fp16 | fallback | 39.955 | parallel-fp32state | 4.567 | **8.75×** | pass |

`EXPERIMENTAL_FP16_PARALLEL_STATE_SHAPES = {(32,32),(64,64),(64,128),(128,64),(128,128)}`，
`32×64 / 96×128 / 256×64` 不在其中，所以即使语义守卫全满足也会退回
`chunk_fwd_kernel_h` / `chunk_bwd_kernel_dh`。64×64 是**关键阴性对照**：它在白名单内，
两侧同路，比值必须是也确实是 1.00×。

**必须说清：这不是本轮的新发现。** GLA-006 已经测过同样的三个形状（`32x64` 2.57×、
`256x64` 9.01×、`96x128` 6.60×），并且它们**全部通过**数值门与 FP64 递推 oracle；
GLA-006 也明确记录了"默认白名单不扩宽，实验开关默认 0"这个决定。本轮只是**独立复现**
了同一量级（2.73/8.75/6.65×），差别在测量口径（本轮是 `gla008_case.py` 的整步中位）。

**所以诚实的排序是**：

1. 最大的可改进项是 **dispatch 准入策略**（2.7–8.8×），但它是一个**已经用证据做过决定的
   政策**，不是待发现的瓶颈；要动它需要单独一轮的发布判断，而不是本轮的单变量实验。
2. 内核层面的可改进空间已经被本轮证明很小：内核只占 24%，删掉一个真实冗余内核只换来
   1%（§5.2），且在 5.7% 噪声带内。
3. 剩下最大的一块是 **2.36 ms 主机空转**（§3），但它的成分在无 DTU 授权时无法拆分（§4）。

## 6. 交叉机器与公开实现对照（只作量级参考，未在本机复现）

| 来源 | 口径 | 公开值 |
|---|---|---|
| Ascend #44 | BF16 B4/T2048/H16/K=V=128 公开前向 | 2.055 ms |
| Enflame #68 | 同形状 | 4.25090 ms |
| Hygon merged #3 | 本仓实现的来源 | – |

来源 `https://github.com/czy1101/FlagAttention/pull/` + 编号。**这些数与本机不同输入、
不同精度、不同计时口径，不可直接相减**；本轮没有复现它们，也不据此 claim 任何排名。

## 7. 单列的归因证据（不进入整步结论）

- **probe**：`pgla_gapcause.py` 的 `dummy` 模式（往 loss 后塞平凡内核）只用于**排除计时器假象**，
  其 1.798 ms 不是"可优化时间"。
- **理想化输入**：Event floor 0.0125/0.0635 ms 是空跑下界，只用来给间隙定标（~130×）。
- **替代实现**：§1 的 27 个候选是**路由**对比，不是内核重写。
- **单阶段**：`fwd 0.464 / loss 1.249`（base 模式）是分解，**不可相加**成整步。

## 8. 复现命令

```bash
cd /workspace/agent-workspaces/gla-dtype-finalize-4/.cache/profile-workspaces/profilegla-0001
export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee

# 门禁（scheduler 独立跑）
/flagos/bin/python agent-results/profilegla-0001_check.py --verify
/flagos/bin/python agent-results/profilegla-0001_check.py --benchmark

# 原样保留的官方命令
/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py','tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"
/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py
```

原始数据：`/tmp/pgla_paired.jsonl`（72 行，`--benchmark` 来源）、`/tmp/pgla_flips.jsonl`
（120 行，§5.1）、`/tmp/gla_fastest.jsonl`（27 行，§1）；关键量已固化到
`agent-results/raw/profilegla-0001-*.json`。`--benchmark` 输出路径可用
`PROFILEGLA_BENCH_OUT` 覆盖，默认落 `/tmp`，**不会**覆盖已提交证据。

## 9. 对 GLA-009/GLA-010 的两处更正

1. **来源归属**：GLA-009 的 36 行表对应的是 `gla008_ab_full.jsonl` 的**前 304 行**
   （+`quiet_rep`/`quiet_rep2` 替换），**不是**后一段。按比值口径，前段 mean|Δ|=0.075、
   后段 0.268；按毫秒口径前段 0.490、后段 2.106（36 cell）。GLA-010 §1 与 GLA-009
   §1/§4.2/§4.3/§9 的"对应后段"应改为"对应前段"。
2. **`gla010_evidence_audit.py` 的 `verdict MISMATCH`** 里 `raw_sha_ok=False`、
   `block2_matches_committed=False` 是**预期**的（工作树 608 行、提交 304 行），
   但报告把它当成了失败信号。真正需要改的是叙述，不是数据。

另：GLA-010 提到的 `.git/prior-run-evidence/current-full-call.jsonl` 在本工作区
**不存在**（`ls` 为空），所以"5 次翻转 vs 审计块"这个对比我无法按原路径复现，
改用 §5.1 的 5×12 独立复测代替——结论更强：不是 5 次翻转，是 12/12 全翻。

## 10. 下一轮可证伪假设（唯一一条）

> **假设 H1**：bf16 64×64 整步 3.95 ms 里的 2.36 ms 反向主机间隙，主要成分是
> **autograd 引擎记账 + Triton python 启动**，而不是分配器。因此把反向前导的两个内核
> （`chunk_local_cumsum_vector_kernel` + `_chunk_fwd_local_state_kernel`）**提前到 loss
> 计算窗口内异步入队**，应把该间隙压到 <1.0 ms，整步降到 <3.0 ms，且
> `dq/dk/dv/dg/dh0` **逐位不变**。

**判据（可证伪）**，同一 GCU 4、同一输入、同一 `--benchmark` 口径：

- 整步中位比 **<0.85** 且 12/12 轮同向 ⇒ H1 成立，间隙是**排队**问题；
- 整步比落在 **0.94–1.06**（§5.1 的噪声带）而内核确已提前 ⇒ **H1 被否证**，
  间隙是**引擎记账**问题，应转去查 `run_backward` 那 0.857 ms 自耗。

**为什么留到下一轮**：它要改 backward 的调度结构（跨 `loss` 边界重排入队顺序），
已经超出"只改一个有证据指向的东西"的单变量约束。

## 11. 终止理由（针对"在内核层面找 GLA 整步收益"这条线）

本轮的证据足以**终止**这条线，理由是可测的三条：

1. **内核只占整步 24%**（0.950 / 3.948 ms），最大阶段是 2.36 ms 主机空转；
2. **删掉一个真实的冗余内核只换来 1.1%**，低于本机 5.7% 的噪声下限（§5.1 的 60 次配对）；
3. **路由层面的收益（2.7–8.8×）已经由 GLA-006 测过并作为政策决定保留为 opt-in**，
   不属于本轮可单变量推进的范围。

要继续在整步上拿到可观收益，只有两条路：**扩宽 fp16 默认准入**（需单独的发布判断，
证据已在 GLA-006，本轮独立复现）或**解决 2.36 ms 主机空转**（需 H1，或 DTU 授权后看
设备侧到底在等什么）。
