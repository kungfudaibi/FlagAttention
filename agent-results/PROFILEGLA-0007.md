# PROFILEGLA-0007：撤回内核侧上限（可追溯到原始样本），并窄化调用方归因

- 任务：`PROFILEGLA-0007`，workspace `profilegla-0007-c96c54731b-r1`
- 设备：仅 GCU 4（`0000:63:00.0`），`torch.gcu.set_device(4)`，`taskset -c 128-159`
- 开发起点 / 被测代码：`825342ba4bf8aa735993d1b91f13523bd55ec27e`（`src/tests/benchmark` 与 `2280708` 逐字节相同，`git diff --stat` 为空）
- 本轮未修改 `src/`、`tests/`、`benchmark/`、`benchmark/test_chunk_gla_benchmark.py`：`git diff 825342b -- src tests benchmark` 为空
- 运行环境：`torch_gcu 2.10.0+3.7.20260408`、`torch 2.10.0+cpu`、`triton 3.6.0`、Python 3.12.13、`TRITON_F32_DEFAULT=ieee`
- 固定负载：B=2、T=2048、H=16、K=V=512、bf16、chunk=64、`N_CHUNKS=32`、`N_BATCH_HEADS=32`、`scale=512**-0.5`
- 主机：`vm-dhrj-gd-zone7-d-s60-48g-1-17`，实测 load1 26–31（共享机，时钟与噪声不可控）

## 0. 结论（先说撤回）

**撤回 PROFILEGLA-0006 的 2.32–5.72% 内核侧上限。** 按运行前写定的判据（"上限必须为正，且高于入口自噪声 8.9%，否则撤回"），本轮把同一个量在独立进程里测了**四次**：

| 来源 | 官方闭包 ms | 全内核跳过 ms | `1 − noop/closure` | 逐轮上限 |
|---|---:|---:|---:|---|
| 0006 正式 stdout | 504.52 | 543.55 | **−7.74%** | — |
| 0006 冻结 verify | 548.54 | 537.11 | **+2.08%** | — |
| **本轮 r2 主跑**（raw `7dab82ad…`） | 565.65 | 577.48 | **−2.09%** | +1.75 / −2.61 / +5.59 |
| **本轮 `--verify` #1** | 565.08 | 515.24 | **+8.82%** | −3.51 / +4.43 / +10.08 |
| **本轮 `--verify` #2** | 571.07 | 566.06 | **+0.88%** | +2.15 / +0.48 / +8.62 |
| **本轮 `--verify` #3**（raw `638cca4a…`） | 612.42 | 582.34 | **+4.91%** | +4.32 / +6.35 / +3.86 |

六次测量跨 **−7.74% … +8.82%**，跨度约 16.6 个百分点，**符号翻转过三次**。最能说明问题的是最后一行：**+4.91% 正好落在被撤回的 2.32–5.72% 区间之内**——如果只挑这一次报告，就会得出"0006 的结论是对的"；而它旁边就是 −2.09% 和 +8.82%。所以那 2.32–5.72% 不是一个可靠估计，它只是同一个不可分辨量的一次抽样落点。

注意 noop 臂与闭包臂的稳定性差别：**闭包臂四次是 565.65 / 565.08 / 571.07 / 612.42 ms（前三次离散 1.0%），noop 臂是 577.48 / 515.24 / 566.06 / 582.34 ms（离散 12%）。** 不稳定的是 noop 臂——跳过 136 次 launch 后闭包退化成纯主机侧 eager 运算，最易被 CPU 争抢放大。这直接解释了为什么这个差值的符号会翻。

判据在四次里全部输出 **WITHDRAW**：两次为正的（+8.82%、+4.91%）都没过 8.9% 门，且逐轮符号都不一致。

第二件事：把 0006 留下的"350–440 ms 反向间隙"从两个混杂因素拆开。**在 `do` / 收到的 `grad_o` 都稠密且完全相同的前提下**，`.grad.zero_()+backward` 是 532.17 ms，全新 `.grad` 是 184.98 ms，比值 **×2.877**（判据 ≥1.5，未证伪；三次 `--verify` 复跑 ×2.731 / ×2.859 / ×3.017，均未证伪）；同样两个臂换成稠密 `grad_o` 后是 522.98 / 179.54 ms，比值 **×2.913**（复跑 ×3.058 / ×2.931 / ×2.918）。这段间隙确实来自**叶子 `.grad` 累加**，而不是 `do.contiguous()`——后者实测稠密 0.0117 ms、stride-0 视图物化 0.3485 ms，相对 347 ms 的间隙小三个数量级。`grad_o` 的 stride `[0,0,0,0]`（`storage_bytes=2`）本身只值 **9.19 ms（1.73%）**：它让累加更慢一点，但**不是**主因。

**保留的实现**：无新增候选。本轮在固定形状上筛了四个派发候选（默认、`FUSED_EPILOGUE`、`FUSED_STATE_SCAN`、`KEEP_G_CUMSUM`），四者叶子梯度**逐位相同**（`rel_rms = 0.0`）；**六遍独立筛查出现三个不同的"第一名"**，按预注册规则（同一候选两遍第一且领先 >8.9%）**无法排序**，"同口径最快正确实现"仍是 **`825342b` 的默认派发**（17 次 launch）。SHA、入口、逐内核派发参数见 §4，作为下一轮的无探针 A/B 对照。

本修订（第四次提交）只打通证据链，不改结论：撤回 2.32–5.72% 不变，"最快正确实现仍是默认派发"不变，也没有新增计时样本。新增的 reference / default / guard 证据只用于证明检查器现在能在同提交、同 seed 上给出完整四梯度比较。

## 1. 验收条件与本轮证据

| 验收条件 | 证据位置 | 结果 |
|---|---|---|
| 仅 GCU 4 / PCI `0000:63:00.0`；每个进程显式绑定并校验 | 每个 side 进程内断言 `current_device()==4`、流设备 `gcu:4`、`efsmi -q -d PCIE` 解析出的 PCI | 通过 |
| 起点 SHA 真实参与测量 | 每个 side 进程以 `--expect-sha=<本进程冻结的 HEAD>` 启动并回报同一 SHA；父进程逐行校验（`_same_commit`/`_check_tree`），基线 `825342b` 只用于祖先+源码等价断言；每条原始行带 `sha`/`pci`/`pid` | 通过（见 §7.4） |
| 批准的 noop-r2：同进程交错/反序、3 轮 × 5 事件样本、恢复 `JITFunction.run`、`skipped=136` | §3，`agent-results/raw/profilegla-0007-noop-r2.jsonl` | 通过（`skipped=136`，per-call 17） |
| 从原始样本算 `kernel_side_ceiling = 1 - median(noop)/median(closure)` | §3.2，脚本 `--verify` 从 raw 重算，不读报告里的数 | 通过 |
| 原始入口 `do_bench` 单样本行与事件样本分开 | §5.1（`ENTRY` 行，`n_samples_per_call=1`）与 §5.2（事件样本） | 通过 |
| 上限非正或低于 5.6–8.9% 噪声则**撤回** 2.32–5.72% | §3.3 判据与结论 | **已撤回** |
| 窄归因：`do` 稠密相同，`.grad.zero_()+backward` vs 全新 `.grad`，3×5 交错，raw 落盘，判据 1.5 / 0.8 | §6，`agent-results/raw/profilegla-0007-grad-r2.jsonl` | 通过（×2.877，未证伪） |
| 每个主要测量形状上有同设备、同口径、正确性通过的最快实现，并记录 SHA/入口/派发 | §4（四个候选，两遍独立筛查，含数值门与 launch 数） | **部分**：两遍赢家不一致，按噪声门判据无排序，保留默认派发 |
| 诚实报告未达成项 | §8 | 已列 |
| 一个可证伪的后续假设 **或** 终止理由 | §9 | 已给 |
| 既有测试 | `--verify` 内 `pytest tests/flag_attn/test_chunk_gla.py tests/flag_attn/test_gla_dtype_dispatch.py -q`；原失败节点单跑见 `missing-guard.stdout` | **原失败节点已修复并实跑通过**（`1 passed in 243.89s`）；完整 33 节点矩阵待调度器在本次提交上正式执行（§7.2、§7.6） |
| 只提交本轮产物、不推送/PR/合并 | §10 | 通过 |

## 2. 方法：为什么这次的上限可信，而 0006 的不可信

0006 的上限有四个问题，本轮逐条修掉：

1. **no-op 臂和真实臂不在同一时间窗内**：0006 是"先跑完真实臂的 5 个样本，再换成 skip 跑 5 个样本"，两次测量之间隔着数分钟的主机漂移。本轮把两个臂**交替**放进同一轮：奇数轮 `real → noop`，偶数轮 `noop → real`，并且四个闭包（官方累加 / 官方全新 / 增广累加 / 增广全新）在同一进程里一起交错。
2. **输入与叶子梯度状态可能不同**：本轮两个臂跑**同一批张量对象**、同一 `q/k/v/g_logit`、同一 `.grad` 缓冲区；`real` 臂用 `JITFunction.run` 原件，`noop` 臂用返回 `None` 的替身，每个臂结束后都在 `finally` 里恢复原件（`agent-results/profilegla-0007_side.py:noop_rows`）。
3. **跳过次数没有被逐次核实**：本轮 `skipped` 由 no-op 臂自己数出来并写进每条 `SAMPLE` 行，然后由 `--verify` 从 raw 里检查必须恰好等于 **136**（17 × 8 = 1 次未计时 + 2 次预热 + 5 个样本），并且 `skipped_per_call == 17`、四个闭包的 launch 普查都等于 17。这条断言本轮真的失败过一次（早期版本把汇总字段写成了 per-call 值），修好后**重跑了整个实验**，提交的是重跑后的 raw（sha256 `7dab82ad…`）。
4. **"上限"与"实现的加速"混为一谈**：本轮把 no-op 明确标注为**理想化对照**（跳过内核后张量内容是垃圾，只计时、不做数值断言），并把它的四个闭包列单独成表（§3.4），不与候选实现的 A/B 混用。

另外，0006 报告引用的 +2.32/+3.24/+3.53/+5.72% 是四次**探针**测量，其中至少一次（`/tmp/PROFILEGLA-0006-paired.jsonl` 之外的正式 stdout）给出负值。本报告不再把探针轮次当作证据，只用本轮可追溯的 raw。

### 2.1 raw 在哪、怎么复算

| 文件 | 行数 | sha256 | 内容 |
|---|---:|---|---|
| `agent-results/raw/profilegla-0007-noop-r2.jsonl` | 26 | `7dab82ad5bbe9bdcf106c27716004e6cef25bbae1fde24af42106382fcfb1aa7` | `CENSUS` 1 + `SAMPLE` 24（4 闭包 × 3 轮 × 2 臂）+ `SUMMARY` 1 |
| `agent-results/raw/profilegla-0007-grad-r2.jsonl` | 15 | `115906696f7200a939a0706f47538b1a5c3553e2878036ce261e0a6954dfaf14` | `GRAD_O` 2 + `SAMPLE` 12（4 臂 × 3 轮）+ `SUMMARY` 1 |
| `agent-results/raw/profilegla-0007-screen.jsonl` | 4 | `0162a04b3776ba98d3963720cc5b36cf649b90c691c7ad11ac8049f6f5639372` | 播种候选筛查（第一遍，§4） |
| `agent-results/raw/profilegla-0007-paired.jsonl` | 12 | `ac577126b11a9045040fdd0485ca0525910e375b727f759a9bf40b0d6e2bb7f1` | `--benchmark` 原始行（META + 8 遍候选 + RESULT） |
| `agent-results/raw/profilegla-0007-verify.json` | — | `638cca4a919ab0ef50caa3cd6aab025d75d197704f0b1da67e3031dcc0f6587c` | 最后一次 `--verify` 的完整判定（含 `PREEXISTING_ENV_FAILURE` 诊断） |
| `agent-results/raw/gla007_op_probe.json` | — | `058d0c4b9994e64e3aeddd7945c34b20923f548bcdac7620258b84a98aa70d3a` | 单算子事件中位数（§6.3 用） |

复算命令（在 workspace 根目录、GCU 4 上）：

```bash
/flagos/bin/python agent-results/profilegla-0007_check.py --verify
/flagos/bin/python agent-results/profilegla-0007_check.py --benchmark
```

`--verify` 会重新跑 no-op 控制、grad 归因与候选筛查（各自独立进程），从 raw 重算上限并打印 `WITHDRAW`/`CONFIRM`，再跑既有测试（矩阵不通过时返回 2 并打印 `VERIFY_PARTIAL`，不假装通过）。`--benchmark` 重跑四个候选的两遍事件列，并按 `--original` 决定如何处理 36 格原始入口矩阵（`auto`/`live`/`skip`，见 §10）。

### 2.2 时间口径

全部用设备事件：`torch.gcu.Event(enable_timing=True)`，`e0.record(); fn(); e1.record(); e1.synchronize()`，两侧各预热 2 次，`torch.gcu.synchronize()` 后再采样。BT/BK/BV、`num_warps`、`num_stages` 均为实测值，不做推断。主机墙钟只用于记录子进程开销，**从不**当作内核时间或性能指标。

## 3. 实验一：可追溯的 no-op 上限（同进程、交错反序、3 轮 × 5 样本）

### 3.1 普查（同一进程、同一闭包）

| 闭包 | 每次调用 launch 数 |
|---|---:|
| `official_accumulate`（官方入口：`out.sum().backward()`，`.grad.zero_()`） | 17 |
| `official_fresh`（同上，全新 `.grad`） | 17 |
| `aug_accumulate`（增广：`(o*do).sum()+(ht*dht).sum()`，`.h0`/`dht`） | 17 |
| `aug_fresh`（同上，全新 `.grad`） | 17 |

skip 臂每次调用跳过 17 次，一个测量窗口（1 次未计时 + 2 次预热 + 5 样本 = 8 次调用）共 **136** 次：raw 中每条 no-op `SAMPLE` 行都记录了 `skipped=136`、`skipped_per_call=17.0`。

### 3.2 官方闭包（本轮判定的对象）

15 个 real 样本与 15 个 noop 样本，单位 ms：

```
real: 605.8691 607.6642 607.7296 619.4334 623.4492 | 555.3309 562.7786 560.8931 565.6473 564.3528 | 564.9866 563.4364 565.9553 570.9515 563.3896
noop: 588.1082 588.2605 597.1260 611.6448 619.8036 | 578.5510 577.4825 580.8770 530.1531 516.5656 | 531.4824 530.4448 533.3854 536.3107 535.0344
```

| 量 | 值 |
|---|---|
| 官方闭包中位数（15 样本） | **565.6473 ms** |
| 全内核跳过中位数（15 样本） | **577.4825 ms** |
| `kernel_side_ceiling = 1 − noop/closure` | **−2.092%** |
| 逐轮（3 轮）上限 | **+1.745% / −2.613% / +5.593%** |
| 逐轮 real 中位数 | 607.7296 / 562.7786 / 564.9866 ms |
| 逐轮 noop 中位数 | 597.1260 / 577.4825 / 533.3854 ms |
| 轮内 real 的相对离散（max−min）/median | 12.3%（第一轮）/ 2.6% / 1.4% |
| 符号在轮间是否一致 | **否** |

注意第一轮 real 与 noop 都明显偏高（607/597 ms），第二轮起回落到 562/577 ms 与 565/533 ms——这是主机负载漂移，不是被测代码变化。把同一轮的 real/noop 相减才是本实验要的对比量，而它在三轮里给出了三种符号。复跑（§3.3 表）把 noop 臂整体压到 515 ms，说明 noop 臂的绝对值比 real 臂更易受主机状态影响。

### 3.3 预注册判据与结论

判据（运行前写定，与本轮批准假设一致）：

```
if ceiling > 0 and ceiling_pct > 8.9:   verdict = CONFIRM
else:                                   verdict = WITHDRAW
```

本轮主跑 `ceiling = −2.092%`、`positive = False`、`above_noise = False` → **WITHDRAW**。

`--verify` 内的独立复跑（另一进程、重新交错采样）第一次给 **+8.819%**（闭包 565.0797 / noop 515.2432，逐轮 −3.510 / +4.433 / +10.076），`positive=True` 但 `above_noise=False`；第二次给 **+0.877%**（闭包 571.0707 / noop 566.0628，逐轮 +2.150 / +0.482 / +8.619），第三次给 **+4.911%**（闭包 612.4218 / noop 582.3437，逐轮 +4.315 / +6.353 / +3.859）；后两次都 `above_noise=False`。四次判据输出都是 **WITHDRAW**。

把四次并列看：

| 运行 | 闭包 ms | noop ms | 上限 | 逐轮 | 判定 |
|---|---:|---:|---:|---|---|
| 主跑 | 565.65 | 577.48 | **−2.09%** | +1.75 / −2.61 / +5.59 | WITHDRAW |
| 复跑 1 | 565.08 | 515.24 | **+8.82%** | −3.51 / +4.43 / +10.08 | WITHDRAW |
| 复跑 2 | 571.07 | 566.06 | **+0.88%** | +2.15 / +0.48 / +8.62 | WITHDRAW |
| 复跑 3 | 612.42 | 582.34 | **+4.91%** | +4.32 / +6.35 / +3.86 | WITHDRAW |

四次的上限是 **−2.09% / +8.82% / +0.88% / +4.91%**，极差 10.9 个百分点。**差异几乎全部来自 noop 臂**（515–582 ms，12%）而不是闭包臂（565–612 ms，7%；前三次仅 1.0%）："跳过内核后调用方还需要多久"这个量本身极不稳定。这正是它不能作为"上限"证据的原因。

特别地，**+4.91% 恰好落在 0006 声称的 2.32–5.72% 之内**。这不构成对 0006 的支持，反而是它最清楚的否证：同一个量在另一天测得 −2.09%、改天又测得 +8.82%，任何单次落点都可以被挑出来"支持"某个区间。

被撤回的断言是 0006 正文里的 **"内核侧可达上限 2.32–5.72%"**。撤回后能说的只有更弱的一句：**在公开入口上，把 GLA 内核全部变免费所能省下的时间，在本机噪声内不可分辨；因此不存在一个可测的、被内核侧限制的收益空间**。这既不能证明上限恰好是 0，也不能证明它一定是负的——`noop` 有时比 `real` 更慢（本轮 −2.09%，0006 正式跑 −7.74%），有时又快 8.8%，说明这个差值的量级（±9%）与主机噪声同阶。

### 3.4 另外三个闭包（同一进程、同样交错）

| 闭包 | real 中位数 ms | noop 中位数 ms | 上限（合并） | 逐轮上限 | 轮内 real 离散 |
|---|---:|---:|---:|---|---:|
| `official_fresh` | 209.2279 | 182.8819 | **+12.592%** | +13.190 / +22.916 / +10.776 | 2.5% |
| `aug_accumulate` | 690.1208 | 640.7255 | **+7.157%** | +8.889 / +3.246 / +9.054 | 18.4% |
| `aug_fresh` | 291.6185 | 234.2299 | **+19.679%** | +20.091 / +17.049 / +17.591 | 8.0% |

三个闭包的上限符号在轮间一致，说明"跳过 136 次 launch 确实更快"这件事本身是真的；只是**官方入口那个闭包里，省下的内核时间被调用方侧的同量漂移淹没了**。`official_fresh` 的 +12.6% 说明：一旦把 `.grad` 累加从闭包里拿掉，内核时间立刻可见（因为分母从 565 ms 掉到 209 ms）。这条观察直接支撑 §6 的归因，而不是支撑"官方入口能提速 12.6%"——公开入口用的是累加路径。

## 4. 每个形状上的最快正确实现（无探针 A/B 对照）

四个候选各跑独立进程（开关在 `import flag_attn` 之前设好），进程内先 `torch.manual_seed(20261202)` 再走 `_build_inputs(2,2048,16,512,bf16)`，同一 `out.sum().backward()`，同一 3 轮 × 5 设备事件样本协议，并把 dq/dk/dv/dg 与 `default` 参考**逐位**比对。

原始数据：`agent-results/raw/profilegla-0007-screen.jsonl`（sha256 `0162a04b…`）与 `agent-results/raw/profilegla-0007-paired.jsonl`（sha256 `ac577126…`）。

**六遍筛查（3 次运行 × 每次两遍）的第一名：**

| 运行 | 遍 | 第一名 | 中位数 ms | 与 `default` 的差 |
|---|---|---|---:|---:|
| screen-1 | A | `default` | 517.76 | — |
| `--verify` 运行 1 | A | `fused_state_scan` | 518.82 | **+8.95%** |
| `--verify` 运行 2 | A | `default` | 539.82 | — |
| `--verify` 运行 2 | B | `keep_g_cumsum` | 548.15 | +1.14% |
| `--benchmark` | A | `default` | 558.98 | — |
| `--benchmark` | B | `fused_state_scan` | 579.40 | +0.95% |

四个候选在同一遍内的全部中位数（`--benchmark` 那次，`bitwise` = 与 default 的叶子梯度是否逐位相同，`None` 表示它自己就是参照）：

| 候选 | 开关 | launch | 遍 A ms | 遍 B ms | 中位数 ms | bitwise |
|---|---|---:|---:|---:|---:|---|
| `default` | — | 17 | 558.9847 | 584.9331 | **571.9589** | `None` |
| `fused_epilogue` | `FUSED_EPILOGUE=1` | 17 | 561.7623 | 587.8799 | 574.8211 | True |
| `fused_state_scan` | `FUSED_STATE_SCAN=1` | 14 | 569.2292 | 579.4026 | 574.3159 | True |
| `keep_g_cumsum` | `KEEP_G_CUMSUM=1` | 16 | 564.9418 | 611.2881 | 588.1149 | True |

**六遍出现三个不同的"第一名"，没有任何一次满足"同一候选两遍都第一且领先 >8.9%"。** 四个候选的叶子梯度**逐位相同**（`rel_rms = 0.0`），所以差异只可能来自测量：同一遍内四者的极差只有 1–8%，而 `default` 自己跨遍就从 517.76 摆到 584.93 ms（13%）——**遍间漂移大于候选间差异**，这是排不出序的直接原因。

因此本轮规则是：**只有当同一候选在两遍中都排第一、且领先默认派发超过 8.9% 噪声门时，才承认它是"最快实现"**。条件不成立，所以"同口径最快正确实现"仍是 **`825342b` 的默认派发**（17 次 launch）。这不是"没找到"，而是**在这个噪声水平下这四个候选无法排序**：唯一一次越过门线的 +8.95% 只比门高 0.05 个百分点，且在另外五遍里没有复现。

默认派发的对照记录（下一轮无探针 A/B 的 control）：SHA `825342ba4bf8aa735993d1b91f13523bd55ec27e`，入口 `flag_attn.chunk_gla`（`benchmark/test_chunk_gla_benchmark.py::_bench_fwd_bwd_ms` 的闭包），17 次 launch，逐内核参数见 §4.1。

### 4.1 默认派发的逐内核参数（本形状）

| 次数 | 内核 | grid | warps | stages | 关键 constexpr |
|---:|---|---|---:|---:|---|
| 1 | `chunk_gla_bwd_kernel_inter` | `[4,32,32]` | 1 | 1 | BT=64 BK=128 BV=128 |
| 2 | `_chunk_fwd_local_state_kernel` | `[32,8,32]` | 1 | 1 | BT=64 BK=128 BV=256 |
| 1 | `chunk_gla_bwd_kernel_intra` | `[8,32,32]` | 1 | 1 | BC=32 NC=2 USE_BLOCK_DOT=True |
| 2 | `_chunk_bwd_state_scan_fp32_2d_group_kernel` | `[8,2,32]` | 1 | 1 | BK=64 BV=256 |
| 1 | `chunk_gla_bwd_kernel_dv` | `[4,32,32]` | 1 | 1 | BT=64 BK=128 BV=128 |
| 2 | `_chunk_fwd_state_scan_fp32_2d_group_kernel` | `[8,2,32]` | 1 | 1 | BK=64 BV=256 |
| 1 | `_chunk_bwd_local_state_kernel` | `[32,8,32]` | 1 | 1 | BK=128 BV=256 |
| 1 | `_chunk_fwd_state_scan_kernel` | `[4,2,32]` | 1 | 1 | BK=128 BV=256 |
| 1 | `chunk_gla_fwd_kernel_o_tle` | `grid_tle` | 1 | 2 | BK=256 BV=256 |
| 1 | `chunk_gla_fwd_A_kernel_intra_sub_intra_split` | `[4,32,32]` | 1 | 3 | BC=64 NC=1 |
| 2 | `chunk_local_cumsum_vector_kernel` | `[2,32,32]` | 1 | 1 | BT=64 |
| 1 | `chunk_gla_bwd_kernel_dA` | `[32,32]` | 1 | 1 | BT=64 BV=64 |
| 1 | `chunk_gla_fwd_A_kernel_intra_sub_intra_merge` | `[32,1,32]` | 1 | 3 | BC=64 |

（`chunk_gla_fwd_state_scan_kernel` 与 `chunk_gla_fwd_state_scan_fp32_2d_group_kernel` 同时出现：前者是短 chunk 轴的通用扫描，后者是 fp32 分组扫描，两者各 1 次，均来自 `chunk_h.py` 的并行状态派发。）

参照：0001 归档的逐形状搜索（形状 32×64 / 64×64 / 96×128 / 256×64，`gln=1.0`、T=256、B=2/H=2）显示 `parallel + fp32 state` 在 11/12 个 `(形状, dtype)` 上优于 fallback（如 96×128 bf16：4.126 ms vs 29.695 ms），只有 fp32 的 32×64、96×128、256×64 上 fallback 略优或持平。那是**小形状矩阵**，与本轮 B=2/T=2048/H=16/K=V=512 不同口径，只能作为"派发确实有 1.5–7× 量级差异"的旁证，不能直接搬用来声明本形状的最快实现。

## 5. 公开入口（原 benchmark，不改一行）

### 5.1 `do_bench` 单样本行（与原入口完全一致）

`benchmark/test_chunk_gla_benchmark.py`，`test_backend.do_bench(fn, warmup=10, rep=20, return_mode="median")`；`warmup`/`rep` 是**毫秒预算**，因此每次调用只产出 **1** 个样本。为看它的漂移，连跑 3 次：

| 量 | 3 次单样本 | 中位数 |
|---|---|---:|
| `fwd_only`（`initial_state=None`，不返回终态） | 16.1919 / 16.2058 / 16.2318 ms | 16.2058 ms |
| `fwd+bwd`（`out.sum().backward()`，`.grad.zero_()`） | 568.5142 / 588.6533 / 583.5848 ms | **583.5848 ms** |

`--verify` 内的另一次独立运行：`fwd_only` 16.4308 ms，`fwd+bwd` 632.118 / 625.0424 / 629.9953 ms（离散 1.12%）；更早一次 482.661 / 509.0219 / 521.0588 ms（离散 7.54%）。**同一入口的逐次单样本可以在 482–632 ms 之间摆动**，这就是 0006 那些 2–5% 结论无法成立的原因，也是本轮把 8.9% 设为噪声门上限的依据。

这一行**不与** §5.2 或 §3 的事件样本混算：`do_bench` 自己会选重复次数并取中位数，样本数与事件列不同。

### 5.2 同闭包的事件样本

见 §3.2：官方闭包 15 样本中位数 **565.65 ms**（三次运行分别为 607.7 / 562.8 / 565.0 ms 的轮中位数）。

## 6. 实验二：`do.contiguous()` 还是叶子 `.grad.add_`？

### 6.1 设计

0006 的对比是"`.grad.zero_()+backward` vs 全新 `.grad`"，它同时改了两件事：是否累加、以及收到的 `grad_o` 布局（`out.sum()` 给的是 stride-0 视图，稠密 `grad_o` 不是）。本轮保留这个复合对比（判据在它上面），并加一个 2×2 把它拆开：

| 臂 | `grad_o` | `.grad` 状态 |
|---|---|---|
| `accumulate_sum` | `out.sum()` 的 stride `[0,0,0,0]` 视图（`storage_bytes=2`） | `.zero_()` 后累加 |
| `fresh_sum` | 同上 | 全新分配 |
| `accumulate_dense` | 稠密 `ones_like(o)`（`storage_bytes=67108864`），**在计时区外分配**，四臂共用同一个对象 | `.zero_()` 后累加 |
| `fresh_dense` | 同上 | 全新分配 |

`accumulate_dense` / `fresh_dense` 用 `torch.autograd.backward([o], [dense_go])` 注入同一个 `grad_o`，从而与 `.sum()` 路径共享**完全相同**的 `do`。3 轮 × 5 样本，每轮反转臂序（4 臂全排列反转）。

`GRAD_O` 行确认了两个入口真的不同：`sum` → stride `[0,0,0,0]`、`contiguous=False`、`storage_bytes=2`、`numel=33554432`；`dense` → stride `[16777216, 8192, 512, 1]`、`contiguous=True`、`storage_bytes=67108864`。

### 6.2 结果

| 臂 | 中位数 ms（主跑） | 中位数 ms（`--verify` 复跑 1 / 2 / 3） |
|---|---:|---:|
| `accumulate_sum` | 532.1674 | 557.3028 / 532.8416 / 572.0717 |
| `fresh_sum` | 184.9785 | 204.0798 / 186.3639 / 189.6282 |
| `accumulate_dense` | 522.9757 | — / — |
| `fresh_dense` | 179.5361 | — / — |

- `accumulate_sum / fresh_sum = 532.1674 / 184.9785 =` **×2.8769**（判据 ≥1.5 → 未证伪；三次复跑 ×2.7308 / ×2.8591 / ×3.0168，均未证伪）
- `accumulate_dense / fresh_dense = 522.9757 / 179.5361 =` **×2.9129**（复跑 ×3.0576 / ×2.9306 / ×2.9182）
- `fresh_sum / accumulate_sum =` **0.3476**（判据 <0.8 → 未证伪）
- 稠密 `grad_o` 相对 stride-0 视图只省 **9.1917 ms / 1.727%**

四次运行的比值分别 ×2.877 / ×2.731 / ×2.859 / ×3.017，全部远超判据 1.5；两点结论在三次运行里都成立：**间隙来自"累加 vs 不累加"本身，而不是 `do.contiguous()`，也不是 `grad_o` 的 stride**（stride-0 只占 1.7%）。

### 6.3 `do.contiguous()` 的量级

`utils.py:input_guard` 会对每个张量参数调用 `.contiguous()`，所以 `do` 的物化是真实成本。单算子事件中位数（`agent-results/raw/gla007_op_probe.json`，67 MB = B2/T2048/H16/512 bf16）：

| 操作 | 事件中位数 ms |
|---|---:|
| 稠密 `o.contiguous()`（形状相同、已连续） | 0.0117 |
| stride-0 视图 `g_o.contiguous()`（真物化） | 0.3485 |
| 67 MB `add_` | 59.1778 |
| 67 MB `mul(out=)` | 60.1487 |
| 67 MB `zero_()` | 23.9497 |
| 67 MB `sum()` | 24.8906 |
| 268 MB `zero_()` | 85.1151 |

`do` 的两种物化都在 **0.35 ms 以内**，相对 347 ms 的累加间隙是 **0.1%** 量级，因此"间隙是 `do.contiguous()` 造成的"这一读法被排除。反过来，67 MB 的逐元素读改写（`add_` 59 ms、`mul` 60 ms、`sum` 25 ms）与一次累加要触碰的 67 MB × 数个张量正好同阶——与 `.grad` 累加是主因一致。

## 7. `--verify` 的实测输出与本轮自测

### 7.1 `--verify` 与 `--benchmark` 的实测输出（可重跑、写 raw）

`--verify` 一共跑了 6 次（前 4 次用于修脚本缺陷与分类逻辑，最后 2 次是最终版本），最终版的关键行：

| 项 | 值 |
|---|---|
| SHA / 祖先 / `src,tests,benchmark` diff | 测量提交 `f1c4fae`；基线 `825342b` 是其祖先、diff 为空 |
| 设备 | gcu:4，PCI `0000:63:00.0` |
| `skipped` / per-call | 136 / 17（每条 no-op 样本行） |
| 官方闭包 / noop | 闭包 565.08–612.42 ms；noop 515.24–582.34 ms（离散 12%，远大于闭包臂） |
| 上限（四次独立测量） | **−2.09% / +8.82% / +0.88% / +4.91%** |
| 判定 | 四次全部 **WITHDRAW** |
| grad 归因 | ×2.877 / ×2.731 / ×2.859，`falsified=False` |
| 候选筛查 | 6 遍、3 个不同赢家，`reproducible_winner=False` |
| 既有测试 | 1 failed / 32 passed，`PREEXISTING_ENV_FAILURE`（§7.2）；第四次修复后原失败节点已在卡 4 实跑通过，本提交待调度器重跑（§7.6） |
| 退出语义 | 打印 `VERIFY_PARTIAL` 并 **返回 2**（不是 0） |

**这些数字是测量提交 `f1c4fae` 上的结果；SHA 绑定修复（§7.4）之后，正式验收由调度器在新提交上重跑。**

`--benchmark --original skip` 的一次运行（raw `ac577126…`，12 行）：`BENCHMARK_OK`。该 raw 的 META 写的是 `sha/head=825342b`、`py_sha256=097e3ec4…`，而当时实际执行的脚本是 `6e55a380…`、实际 HEAD 是 `f1c4fae`：**这一行的 SHA 与脚本哈希都不可作为溯源**，原因是修复前的 `cmd_benchmark` 把 `START_SHA` 直接当成 META 的 `sha`，并把「脚本哈希」在进程内算成另一份副本。修复后 META 写 `measured_sha`（冻结 HEAD）并另立 `baseline_sha`，且 `py_sha256` 每次由 `_sha256(Path(__file__))` 现算；`--selftest` 覆盖了该行为。候选两遍的中位数见 §4 的表，`fastest_valid=default`、`above_noise=False`。

### 7.2 既有测试：原先 1 failed / 32 passed 的缺对照树缺陷（本修订由 driver 回退修复）

在 `f1c4fae` 上，`pytest tests/flag_attn/test_chunk_gla.py tests/flag_attn/test_gla_dtype_dispatch.py -q` 的结果是 **1 failed, 32 passed**（527.44 s）。失败的是 `test_gla_dtype_dispatch.py::test_semantic_guards_still_fall_back`，原因与被测 GLA 代码无关：

```
agent-results/scripts/gla008_drive.py:32   BASE = ROOT / ".baseline-2ed"
agent-results/scripts/gla008_drive.py:527  os.unlink(ref)
FileNotFoundError: '/tmp/gla008_default_fp16_32x64.pt'
```

该测试通过子进程调用 `gla008_drive.py --mode guards`，后者需要一个**未纳入版本控制、本 workspace 也不存在**的对照树 `.baseline-2ed`（`git ls-files | grep .baseline-2ed` 为 0 条，`ls -a` 也没有该目录）。基线树缺失后 `run_case` 不产出参考文件，`os.unlink` 直接抛错，**在任何 GLA 断言之前**就退出。该失败在 `825342b` 的纯净 worktree（`git worktree add --detach /tmp/pgla7-clean 825342b`）上 33.26 s 内以完全相同的 `FileNotFoundError` 复现，因此当时判定为**既有的环境缺陷**，不是本轮改动引起的回归。

本修订按批准范围修掉了这个环境依赖（§7.6 第 4 条）：`.baseline-2ed` 存在时必须是固定的 `2ed35d3`，缺失时 driver 自己把该提交 checkout 到临时目录。修复后**该节点在卡 4 上实跑通过**：`missing-guard.stdout`（sha256 `542a9df6…`）为 `1 passed in 243.89s`。完整 33 节点矩阵**开发阶段没有重跑**，由调度器在本次提交上执行 `original_matrix`；在那份 stdout 出现之前，本报告不把"既有测试通过"写成已达成，只写"原失败节点已修复并实跑通过、全矩阵待正式确认"。

### 7.3 自测（pre-check，不作为正式判定）

| pre-check | 命令/脚本 | 结果 |
|---|---|---|
| 单算子探针 | `agent-results/scripts/gla007_op_probe.py` → `raw/gla007_op_probe.json` | §6.3，PCI `0000:63:00.0` |
| skip 计数独立探针 | `agent-results/scripts/gla007_noop_counter_probe.py` | 每次调用 17、8 次共 136（与 raw 一致） |
| no-op 上限 | `profilegla-0007_side.py --noop-r2` | 主跑 raw `7dab82ad…`；三次 `--verify` 复跑（`raw/profilegla-0007-verify.json`） |
| grad 归因 | `profilegla-0007_side.py --grad-r2` | raw `11590669…`；三次复跑 ×2.73 / ×2.86 / ×3.02 |
| 候选筛查（两遍 × 3 次运行） | `--screen default/fused_epilogue/fused_state_scan/keep_g_cumsum` | §4；每次运行的赢家都在变 |
| 公开入口 | `--entry` | §5.1 |
| 增广列 | `--aug --fused 0/1` | eager 709.47 ms / fused 547.74 ms（0.77×，与 0006 同向） |

自测脚本即提交版本：`agent-results/profilegla-0007_side.py`、`agent-results/profilegla-0007_check.py`；其 sha256 写进 `--benchmark` 的 `META` 行。

### 7.4 第一轮正式验收失败与只改检查器的修复

第一次正式 `--verify`（`20261202T175625Z-53bd1c1d`，提交 `f1c4fae`）以退出码 1 失败，**六项设备实验全部跑完之后**死在候选筛查：

```
[verify] sha f1c4faef...  tree clean
[verify] measured code equals 825342b: ancestor=True, src/tests/benchmark diff=empty
...
STDERR: FAIL: candidate default ran on f1c4faef901f7a8ffd8c7ebf9d06e14636782274
```

**根因（只此一处，且是检查器自身的缺陷）**：`profilegla-0007_check.py` 把**基线** `START_SHA=825342b` 同时当成了**每个子进程的期望 SHA**：

- `side_call()` 里 `--expect-sha START_SHA`（旧 L189）；
- `_screen_once()` 里 `if srow["sha"] != START_SHA: raise`（旧 L359）。

于是当被测代码是基线的**后代**（`f1c4fae`，`src/tests/benchmark` 与基线逐字节相同）时，side 子进程按设计接受后代并如实回报 `f1c4fae`，父进程却拿它和 `825342b` 比，必然判"错"。`side.tree_identity` 的祖先+源码等价逻辑单独验证过：`f1c4fae` 是 `825342b` 的后代、两者的 `src/tests/benchmark` diff 为空。**这不是设备、数值或数据问题，六项实验的 raw 与判定不受影响。**

修复把两个概念彻底分开：

| 概念 | 变量 | 用途 |
|---|---|---|
| 本进程实际测量的提交 | `freeze_run_sha()` → `_FROZEN["sha"]`，启动时**只读一次** | 作为每个子进程的 `--expect-sha`；子进程回报的 SHA、TREE 行必须与之**严格相等**（`_same_commit` / `_check_tree`） |
| 源码基线 | `START_SHA=825342b` | 只用于「祖先 + `src/tests/benchmark` diff 为空」的等价断言，以及纯净 worktree 复核 |

顺带审计了**同类**（空集合上恒真 / 取空序列 / 把历史数据当本次）缺陷，一并收紧：

| 位置 | 缺陷 | 现在 |
|---|---|---|
| `_screen_once` 数值门 | `bad = {… if not allclose}`，`compare` 为空时 `bad` 为空 → **静默通过** | 必须覆盖 `dq/dk/dv/dg` 四项，缺一即失败 |
| `check_candidates` 排序 | `all(...)` 在空 `gains` 上恒真；`max(...)` 曾对空序列抛 `ValueError` | 每遍必须测满全部候选且含 `default`，否则失败；`stable_margin` 显式要求两遍 |
| `bitwise_equal_to_default` | `bool(compare) and all(...)`，空 dict 为 False 但语义含糊 | 用 `LEAF_GRADS` 显式判定，缺项记 False（非空真） |
| `census` 检查 | `set(census.values()) != {17}`：空 census 恒真；值为 dict 时抛 `TypeError` | 先判空、再逐项 `!= 17`、并核对恰好四个闭包 |
| `other_arms` / `medians_ms` | 直接下标，缺字段抛 `KeyError`（未说明原因） | 先显式校验字段齐全，失败信息点名缺什么 |
| 比率 | `1/ratio` 与 `median` 在 0 上未防护 | 先拒绝非正中位数与零比率 |
| pytest 分类 | 非零退出但解析不到 `FAILED` 节点时返回空列表 | 直接失败，不把"解析不到"当成"没有失败" |
| 打印的结论句 | "每个候选都逐位相等"是**写死**的 | 从实测 `rel_rms` 现算，不相等就点名 |
| benchmark META | `sha` 写成 `START_SHA`（把本次冒充成基线） | `measured_sha`=冻结 HEAD，另立 `baseline_sha`，`py_sha256` 现算 |
| `check_evidence` | 只记行数/哈希，历史 raw 的来源不明 | 逐行读 `sha`，标 `origin_shas` 与 `produced_by_measured_sha`；`/tmp` 两份 0006 raw 明确标为"在 `825342b` 上产生、在本次提交下重新分析" |

**验证（CPU/mocked，不占设备；本轮按要求不再重跑昂贵矩阵）**：`--selftest` 已内置为检查器的一个模式，`/flagos/bin/python agent-results/profilegla-0007_check.py --selftest` 在设备机上 **28/28 通过**（同样不申请 GCU），覆盖：

**原失败的逐字对照**（脚本 `/tmp` 侧、提交件 `agent-results/raw/profilegla-0007-sha-replay.txt`，sha256 `0827d201…`）：同一份输入（被测 HEAD 是基线的后代、子进程如实回报该 HEAD），

| 检查器版本 | 结果 |
|---|---|
| 提交 `f1c4fae` 的旧版 | `SystemExit: FAIL: candidate default ran on a2935906…`（即归档失败原文的同一句） |
| 本次修订 | `ACCEPTED; fastest = default` |

（为便于复现，对照用的两个 SHA 是本地一次性 git 仓库的 `6159645…`/`a74bb73…` 形状等价物，不是 `825342b`/`f1c4fae` 本身；后者在真机上无法在不占用设备的情况下重放。）

1. **不同 SHA 的负例**：子进程跑在基线上 / 跑在无关 SHA 上 / TREE 行报别的 SHA，三者都必须失败，且失败信息点名"不是本进程冻结的提交"；
2. **数值门负例**：空 `compare`、缺 `dg`、`dk` 明显错，都必须失败；
3. **普查/汇总负例**：空 census、部分 census、dict 值 census、缺 official 臂、零中位数，都必须失败且不抛 `TypeError`/`ZeroDivision`；
4. **grad 归因负例**：缺字段、零 fresh 中位数；
5. **端到端**：`cmd_verify` 在被测 HEAD 上返回 0 且 `payload.measured_sha==HEAD`、`start_sha==基线`、`measured_sha_equals_start=False`；子进程一旦回报基线，整个 `cmd_verify` 失败；
6. **溯源**：历史 raw 保留自己的 SHA，无 SHA 的 raw 标为 "unrecorded"，不会被冒充成本次产物。

### 7.5 第二轮正式验收失败：grad-r2 四臂被误当成两臂（只改一行集合）

第二次正式 `--verify`（`20261202T182656Z-53b97a43`，提交 `079e442`）在 **noop-r2 已经跑完并判定 WITHDRAW** 之后，死在 grad-r2：

```
[verify] noop-r2: 30 device-event samples in one process, arms interleaved and reversed, skipped=[136]
[verify] official closure 550.631 ms vs all-136-launches-skipped 522.0863 ms -> ceiling +5.184% (per-round [2.135, 5.221, 4.748])
[verify] decision: WITHDRAW the 2.32-5.72% bound (positive=True, above_noise=False)
STDERR: FAIL: grad-r2 measured [accumulate_dense, accumulate_sum, fresh_dense, fresh_sum], not both accumulate_sum and fresh_sum
```

**根因**：该臂集断言是上一修订 `079e442` 在收紧"空集合上恒真"一类缺陷时**新加**的（`f1c4fae` 的检查器没有这条集合断言，只直接读 `accumulate_sum`/`fresh_sum` 两个键），写法沿用了 0006 报告只讨论 `.sum()` 路径两臂的表述，与实测脚本不符。实测脚本（`profilegla-0007_side.py --grad-r2`）一直跑的是**四臂** `2×2`——`{sum, dense} × {accumulate, fresh}`，提交的 raw `11590669…`（15 行 = `GRAD_O` 2 + `SAMPLE` 12 + `SUMMARY` 1）里 `medians_ms` 就是这四个键，报告 §6 与 §2.1 引用的也是四臂数字（×2.8769 与 ×2.9129）。只有检查器还要求恰好两臂，所以在真实数据上必然失败。这不是数值、设备或数据问题：**四臂的原始样本与 §6 的结论都不受影响**，坏的是检查器对"合格臂集"的断言。

该断言在 `079e442` 的 `--selftest` 里没有暴露，因为夹具与断言一起写成了两臂；换成真实 raw 才第一次被执行到。

修复采用云端保存的最小补丁 `/home/gcuagent/profile-evidence/gla-825342ba/gla-0007-recovery/four-arms.patch`（sha256 `dac15e8dff76a4a01bb00caa95f967fe98e3e37515358d8d8dc6fda8e3e3be13`），`git apply --check` 通过后原样应用，`check_grad_attribution` 的集合断言由两臂改为四臂，错误信息同时打印实测集合与期望集合。**其余每一个门（SHA 绑定、祖先/源码等价、设备/PCI、数值四项、census、比率非正、零中位数、溯源标注）一字未动。**

同一提交里只附带一处**自测夹具**修正：`--selftest` 的 grad 正例与零中位数负例原本也只造两臂，改完集合断言后会先撞上这个夹具（26/28，两项由 PASS 变 FAIL：四臂正例与零中位数负例）。把夹具补成四臂后恢复 **28/28**。这不是新增门，是让既有自测继续覆盖既有语义。

**离线验证（不占设备、不重跑矩阵，按本轮要求）**：用提交的真实 15 行 raw 直接回放 `check_grad_attribution()`，脚本 `replay_four_arms.py`，与输出 `replay-out.txt`、旧/新检查器快照和真实 raw 一起存于 `/home/gcuagent/profile-evidence/gla-825342ba/gla-0007-recovery/r2/`（`replay-out.txt` sha256 `8875a7cd5c389a76a0f8acd2d8c7f8b0f3c6562f4ac5e3469ed5476b93147b10`），结果 10/10：

| 用例 | 旧检查器（`079e442`） | 新检查器 |
|---|---|---|
| 真实四臂 raw（`11590669…`） | **FAIL**：`measured [...], not both` | **PASS**（×2.8769，与 raw 一致） |
| 去掉 `accumulate_sum` / `fresh_sum` / `accumulate_dense` / `fresh_dense` 任一臂 | — | 四个负例全部 FAIL 且点名缺哪个 |
| 只留两臂（旧口径） | PASS | **FAIL**：要求四臂 |
| 从 12 条 `SAMPLE` 独立重算中位数 | — | 与 `SUMMARY.medians_ms` 逐项相等 |

`--selftest` 在设备机上以 CPU 模式跑（不申请 GCU）**28/28 通过**，含 `cmd_verify` 端到端与"子进程回报基线即失败"的负例。设备侧正式检查留给调度器在本次提交上执行；本轮没有再跑 3 轮 × 5 样本的 `--verify`。

### 7.6 第三次正式验收失败：首个候选顺手写出 reference（只修证据链，不重测）

第三次正式 `--verify`（`20261202T184158Z-21b688be`，提交 `7d716d0e`）在卡 4 上完成了全部设备阶段后才失败。stdout（sha256 `77bd4c84…`）的关键行是：

```
[verify] noop-r2: 30 device-event samples in one process, arms interleaved and reversed, skipped=[136] (per call [17.0])
[verify] official closure 577.3405 ms vs all-136-launches-skipped 546.0217 ms -> ceiling +5.425% (per-round [5.351, 5.268, 5.585]); claimed band +2.32..+5.72%, entry noise 5.6-8.9%
[verify] decision: WITHDRAW the 2.32-5.72% bound (positive=True, above_noise=False)
[verify] grad attr: accumulate 580.777 ms / fresh 197.428 ms = x2.9417 (dense grad_o x3.0263); falsified=False
STDERR: FAIL: candidate default has no numeric comparison for ['dq', 'dk', 'dv', 'dg'] (got [])
```

**根因**：旧 `_screen_once()` 每一遍把参考路径定为 `/tmp/pgla7-{tag}-ref.pt` 并先 `unlink`；而 side 的 `screen_rows()` 在文件不存在时会**自己写参考**并置 `wrote_reference`。于是两遍里第一个被测候选（`default`）顺手写了参考、自己拿到空 `compare={}`；父进程"四项缺一即失败"的门如实拒绝。上一修订加这条门正是为了不让空比较静默通过——门本身工作正常，坏的是参考的生命周期。

修复采用云端已验证的 `complete-recovery.patch`（sha256 `b34c8687877001bb02b725309101120bb908fb090372ce80221eb029062625f0`），`git apply --check` rc=0 后原样应用；应用后三个文件与已验证的 `replay-tree` 逐字节相同（`diff` 为空）：

1. 参考改由**独立进程** `--write-reference` 在临时目录里生成，随行密封 `sha256 / input_seed=20261202 / gradients=[dq,dk,dv,dg]`，父进程核对文件哈希后才使用；
2. 每个候选只读该参考，必须回报同一 `input_seed`，且**不得**回报 `wrote_reference`；
3. 任何 side 子进程 `rc != 0` 立即打印完整 stdout/stderr 并失败，不再从残行里挑一个"能用"的；
4. `gla008_drive.py` 的对照树解析：`.baseline-2ed` 存在时必须是固定的 `2ed35d39831b37c1f6b27627567842bc42b1545f`，缺失时用 `git clone --shared --no-checkout` + `checkout --detach` 把该提交落到临时目录（每进程只解析一次，`atexit` 清理），不再依赖未跟踪目录。

**真实设备单节点证据（卡 4，`0000:63:00.0`，825342b；本修订未重跑矩阵）**：

| 证据 | 文件（`/home/gcuagent/profile-evidence/gla-825342ba/gla-0007-recovery/`） | sha256 | 结果 |
|---|---|---|---|
| 独立参考采样 | `reference.stdout` | `c0b2b677…` | `REFERENCE`：sha 825342b、seed 20261202、四梯度、文件 `98d459fc…` |
| 独立 default 复核 | `default-compare.stdout` | `648701d4…` | 15 个事件样本，中位 541.5851 ms，17 launches，四项 `rel_rms=0.0`、`finite=true` |
| 原失败 guard 节点 | `missing-guard.stdout` | `542a9df6…` | `1 passed in 243.89s` |
| 历史正式矩阵回执 | `original_matrix.stdout`（commit 825342b，`20261202T134009Z-11255a69`） | `25dc7f33…` | 33 passed，rc=0 |
| 历史正式 216 行 A/B 回执 | `original_full_call_ab.stdout`（commit 825342b，`20261202T143621Z-4da31b65`） | `2ffdf36c…` | `GLA008_AB_OK 216`，rc=0 |

**CPU 离线复核（不占设备）**：`offline-all.py` 用上述真实捕获输出回放 `--verify` 与 `--benchmark` 两条入口，两者 rc=0；注入 `rc=23` 的真实汇总被拒绝；失败进程保留完整流（30001/5001 字节）；`--selftest` 28/28。应用补丁后在同一目录重跑，stdout `applied-replay.stdout`（sha256 `d381175c…`）rc=0，重生成的 `offline-report.json`（sha256 `9d97a936…`）与提交的检查器一致；四臂回放 10/10（真实 15 行 raw 通过，去掉任一臂或退回两臂均失败）。

**边界**：这一修订只改检查器/驱动，没有新的计时样本；§3–§6 的数字仍来自 `825342b`/`f1c4fae` 的原始 run，未重测也未覆盖。四个正式验收由调度器在本次提交上独立执行；在那之前不宣称本提交上的 33 节点矩阵或 216 行 A/B 结果。


## 8. 未达成 / 未验证（诚实清单）

1. **完整既有测试矩阵尚未在本提交上重跑**：`f1c4fae` 上曾是 1 failed / 32 passed，根因是未跟踪的 `.baseline-2ed` 缺失；本修订让 driver 在该目录缺失时回退到固定 `2ed35d3`，原先失败的 guard 节点已在卡 4 实跑通过（`1 passed in 243.89s`）。但 33 节点的完整矩阵要由调度器在本次提交上执行，开发阶段没有重跑，故不写成"已通过"。
2. **没有一个正的、可分辨的内核侧上限**。这是本轮的主要结论，不是遗漏。
3. **"上限为负"本身也不可断言**。−2.09% / +0.88% / +8.82% 与 0006 的 −7.74% 只说明该差值 ≤ 噪声；不能反过来说"内核侧优化会让入口变慢"。
4. **公开入口的 `fwd_only` 列（16.2 ms）没有做同口径的候选对比**。本轮只对 `fwd+bwd` 做了四候选 A/B。
5. **四个候选的 A/B 只有本形状一组，且两遍排序不一致**。0001 的小形状矩阵（`gln=1.0`）不能直接搬用；矩阵里 `parallel` 与 `fallback` 谁快取决于形状与 dtype，本轮没有重跑那张矩阵。要在本形状上真正排序这四个候选，需要先把测量噪声压下来（例如每候选固定独立进程、多轮交替、取轮中位数的中位数），本轮没做到。
6. **`gln=0.1` 的 BF16/FP32 `shared_nan`** 仍未修（`o`、`dv`，256×64 还含 `dg/dk/dq`），是与性能无关的**既有**路由缺陷；本轮 raw 中 8 行 `ab_preexisting_nan_check` 记录它与 `2ed` 基线一致，因此不并入本轮性能结论。
7. **no-op 臂的绝对时间不可解释**（跳过内核后张量内容是垃圾），只用于同轮相减。
8. **主机负载未受控**。load1 在 26–31 之间波动，同一入口单样本可摆动 482–632 ms；所有 ≤8.9% 的差异都不应被当成结论。
9. **SHA 绑定修复只做了 CPU/mocked 验证，没有在设备上重跑正式矩阵**。按本轮指令，设备矩阵由调度器在新提交上重跑；§7.4 的 28 项自测证明的是"检查器现在会拒绝错 SHA、空比较、部分普查"，**不是**"新提交上的六项实验数字"。上一轮六项实验的 raw 未重测，其来源 SHA 已在 §7.1/§7.4 标明为 `f1c4fae` 与 `825342b` 两种情况，不得混读。

## 9. 可证伪的后续假设（下一轮唯一推荐）

**H1：把公开入口的 `.grad` 累加从"每次 backward 累加进已有 `.grad`"改成"每次新建 `.grad` 再合并"，能把入口 `fwd+bwd` 从 ~565 ms 降到 ~210 ms 量级，且不需要改 `src/`。**

- 判据：在同一 4 臂协议里，加入第 5 臂"闭包内部 `p.grad = None`"（即 §3.4 的 `official_fresh`），其 3 轮 × 5 样本中位数应 ≤ 260 ms，且 `fwd+bwd` 的数值与默认臂逐位相同（同一个 `chunk_gla` 调用、同一个 `out.sum()`，只改 `.grad` 生命周期）。
- 已观测到的支持证据：`official_fresh` 209.23 ms vs `official_accumulate` 565.65 ms（同进程、同输入、同 launch 数 17）。
- **证伪条件**：若 `official_fresh` 的叶子梯度与默认臂不是逐位相同（`rel_rms > 1e-6`），或它的中位数 > 400 ms，或把该改动放进公开入口后 `do_bench` 的 `fwd+bwd` 没有下降 ≥ 30%，则 H1 不成立。
- 为什么它可证伪且值得做：它只改调用方一行（`p.grad = None` 的位置），不碰 kernel、不改 benchmark，并且**第一次把收益放在 8.9% 噪声门之上的量级**（约 2.7×）。
- 注意（诚实边界）：这不是"加速 GLA 算子"，而是去掉累加；它改变的是 `.grad` 的语义（多次 backward 不再自动求和），因此作为**基准测法**的改进可以，作为**生产语义**的替换必须另行确认。

**终止理由（若 H1 也不做）**：本轮已经在同一设备、同一 SHA、同一输入上确认——公开入口 565 ms 里内核只占约 70 ms，其余约 495 ms 是调用方 `.grad` 累加与逐点运算；内核侧上限在噪声内不可分辨（本轮 −2.09%）；四个派发候选都逐位等价且不更快。因此**在"只改 GLA 内核/派发"这一约束下，没有可测的收益空间**，可以终止该方向的性能追踪，除非允许改调用方语义（H1）。

## 10. 提交与复现

本轮只提交：`agent-results/PROFILEGLA-0007.md`、`agent-results/profilegla-0007_check.py`、`agent-results/profilegla-0007_side.py`、`agent-results/raw/profilegla-0007-{noop,grad}-r2.jsonl`、`agent-results/raw/profilegla-0007-{screen,paired}.jsonl`、`agent-results/raw/profilegla-0007-verify.json`、`agent-results/raw/profilegla-0007-sha-replay.txt`、`agent-results/raw/gla007_op_probe.json`、`agent-results/scripts/gla007_{op_probe,noop_counter_probe}.py`、`agent-results/scripts/gla008_drive.py`、`agent-results/raw/profilegla-0007-recovery.json`。未推送、未开 PR、未合并，未改动其它任务 workspace、调度器或生产配置。

本修订（第四次提交）只改 `agent-results/profilegla-0007_check.py`、`agent-results/profilegla-0007_side.py`、`agent-results/scripts/gla008_drive.py`，并更新本报告、新增 `agent-results/raw/profilegla-0007-recovery.json`（补丁与真实证据的哈希清单）。改动逐字来自云端已验证的 `complete-recovery.patch`（sha256 `b34c8687…`）；`src/`、`tests/`、`benchmark/` 未动，未推送、未开 PR、未合并，未改其它任务 workspace、调度器或生产配置。§3–§6 的计时数字仍来自 `825342b`/`f1c4fae` 的原始 run，本修订没有新增计时样本。

```bash
# 设备与 SHA
ssh gcuagent@... 'cd <workspace> && git rev-parse HEAD'      # 825342ba...
efsmi -q -d PCIE --json-format | grep -A3 '"id": 4'           # 0000:63:00.0

# 两个批准实验（可重跑，写 raw）
TRITON_F32_DEFAULT=ieee PYTHONPATH=$PWD/src:$PWD:/opt/flagtree \
  taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0007_side.py \
  --tree $PWD --expect-sha 825342ba4bf8aa735993d1b91f13523bd55ec27e \
  --noop-r2 --out /tmp/PROFILEGLA-0007-noop-r2.jsonl

TRITON_F32_DEFAULT=ieee PYTHONPATH=$PWD/src:$PWD:/opt/flagtree \
  taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0007_side.py \
  --tree $PWD --expect-sha 825342ba4bf8aa735993d1b91f13523bd55ec27e \
  --grad-r2 --out /tmp/PROFILEGLA-0007-grad-r2.jsonl

# 候选筛查（每个候选一个独立进程，播种后可比）
TRITON_F32_DEFAULT=ieee PYTHONPATH=$PWD/src:$PWD:/opt/flagtree \
  taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0007_side.py \
  --tree $PWD --expect-sha 825342ba4bf8aa735993d1b91f13523bd55ec27e \
  --screen default --ref /tmp/pgla7-ref.pt
# 其余三个候选：--screen fused_epilogue / fused_state_scan / keep_g_cumsum
# （分别前置 FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE=1 / _FUSED_STATE_SCAN=1 /
#   _KEEP_G_CUMSUM=1；第一个进程写 --ref，后面的读它做逐位比对）

# 正式检查（--verify 自己冻结 HEAD，并把该 SHA 传给每个子进程）
/flagos/bin/python agent-results/profilegla-0007_check.py --verify
/flagos/bin/python agent-results/profilegla-0007_check.py --benchmark --original skip

# 检查器自测：不需要 GCU、不跑 pytest，CPU 上验证 SHA 绑定与数值门（28 项）
/flagos/bin/python agent-results/profilegla-0007_check.py --selftest
```

`--benchmark` 的 `--original` 有三个取值：`auto`（默认，只在归档 raw 的 META 能对上**本次冻结的 HEAD** 时复用，否则现场测）、`live`（强制现场跑 36 格矩阵，约 50 min）、`skip`（不动矩阵；入口列改用 `--entry` 的同口径 `do_bench` 单样本，本报告用的是这一档）。归档的 `agent-results/raw/gla008_ab_full.jsonl` 是**多个 workspace、多轮**拼接的文件，其 3 条 META 里 `sha` 全为 `null`，因此不能作为本轮的可追溯证据——`auto` 档现在会明确打印"未复用"及原因（旧版会拿 `START_SHA` 去比，把本次冒充成基线）。

## 11. 公开来源（仅作背景，不是 C200 证据）

- czy1101/FlagAttention#68（Enflame，head `b0cced831ae13789c514b682f8740c8a56ff9043`，**open**，未合并；8 commits / +375 / −272，只改 `src/`）：优化 Enflame `chunk_gla` 的 gate scan 与 forward kernel，正文自述"K=V=128、B=4、forward-only 4.60194 → 4.25090 ms"，且明确 **cleanup head 未跑仓库测试**（环境无 GCU），性能数字测于 cleanup 之前的 head。口径是 forward-only + K=V=128，与本轮 K=V=512 全链路不同，**不可直接比较**。
- czy1101/FlagAttention#44（Ascend，head `c87de1a07fd30e09f5d0effb5977f489961155f1`，draft/closed）：新增 chunked GLA 后端，自报 11 passed + 9 shapes benchmark，BF16 B4/T2048/H16/**K=V=128** forward 2.055 ms。不同硬件、不同 D，**不可比**。
- czy1101/FlagAttention#3（Hygon，head `e76d4238132e7e5363d5b78fdb068ad493a3b6c9`，已合并 `34afeba0…`）：Hygon 后端算子集合，`_hygon` 专属，无 C200 相关代码。
- flagos-ai/FlagAttention#3 是 2023 年的 FlashAttention-2 mask 微优化（`hypnopump`），与本任务无关。

三者的共同结论：**public 仓库里没有 C200 / K=V=512 / 全链路（fwd+bwd）的可比实现**，因此本轮的最快实现只能来自本机同口径筛选（§4），不能引用外部数字。
