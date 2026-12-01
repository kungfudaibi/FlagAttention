# PROFILEMSA-0004 · decode 单变量（`BLOCK_SIZE_H` 16 vs 8）归因与合并 #2 原入口复测

- **日期**：2026-12-01
- **开发起点**：`2882a861cdd4826d76d0ef2f7b98a8f644f8718b`（分支 `agent/enflame-profilemsa-0004`，无 remote，未 push / 未开 PR / 未 merge）
- **提交链**：`2882a86..HEAD`，全在 `agent/enflame-profilemsa-0004` 上（`git log --oneline 2882a86..HEAD` 可列全；提交数会随文档修订增加，不在此写死）。其中**源码只有一个提交**（`1e6fa82`，唯一 hunk + harness），**正式 `--verify` / `--benchmark` 跑在 `943baa4`**（该提交同时含报告与全部 raw 证据），其余提交只涉及 `agent-results/`。
- **检查适用性**：`src/.../sparse_attn.py` 仍是 `d9ff9789…`、`profilemsa-0004_check.py` 仍是 `415521fd…`，与 `943baa4` 逐字节相同（`git show 943baa4:<path> | sha256sum` 已核）；`git diff --stat 943baa4..HEAD` 只含 `agent-results/` 下的文档与日志。故该两条 PASS 对当前 HEAD 依然成立。
- **工作区**：`.cache/agent-workspaces/msa-physical-pages-fb664f8/.cache/profile-workspaces/profilemsa-0004-6edf1c829b-r1`
- **设备**：仅 GCU 5（PCI `0000:83:00.0`，UUID `TS9B37120204`，SN `A0D5460520864`，`sip_count=24`，`multi_processor_count=2`，cpu affinity `128-255`），全程 `taskset -c 160-191`
- **软件**：`/flagos/bin/python` 3.12.13、torch 2.10.0+cpu、torch_gcu 2.10.0+3.7.20260408、Triton 3.6.0、EFSMI 1.10.6
- **本轮性质**：公司评审批准的**单变量**实验（H1 细化）；同时对 PROFILEMSA-0003 做一版修订级的来源/引用修正

本报告所有数字都由本轮的 raw 文件重算（`agent-results/raw/`），不从旧报告转抄；引用旧轮处必标文件名与 sha256。

---

## 0. 结论摘要

| 项 | 本轮结果 |
| --- | --- |
| **H1（唯一可falsify判据）** | **成立（三次独立复现）**：direct+H16 = **0.20017 / 0.20492 / 0.20310 ms**，三次都在预注册的 `0.194–0.205` 带内，比 nomerge2 快 **0.031 / 0.022 / 0.027 ms** |
| 单变量代价 | H16−H8 = **+0.00997 ms（+5.24%）**；三次复现 6.44% / 5.24% / 5.22%（取后两次为正式值）。只值 ~5%，**不是** 20% 收益的来源 |
| 数值 | `cand_h8`、`cand_h16`、`chunk1_merge` 三者输出**逐位相同**（sha `b1b9fc33…`）；H16 没有改变任何一位 |
| 派发 | 逐 launch 探针证明 h8 / h16 两臂**只有 `BLOCK_SIZE_H` 不同**（`single_variable=True`） |
| decode 全链（本 harness，Event，6 进程/臂×10 样本） | 0.33100 → 0.28439 ms（−14.08%）；主阶段 0.24411 → 0.19020（−22.08%） |
| decode 原入口口径（`do_bench` 200/300/median） | 全链 **0.68897 ms**（单进程）× 8 进程 **0.6891 ms**，与 0003 正式轮 `0.6888` 独立吻合 |
| 合并 #2 原入口 16 进程 ABBA（干净 SHA `06c7427`） | 全链 0.68910 → **0.64275 ms**（−6.73%），**8/8 配对**候选更快，4/4 轮中位更快 |
| **0003 来源修正** | 在 `1ebdeda` 树上重跑 32 进程，每条 `[arm]` 带 `source_sha256=67bece0b…` + `git_head=1ebdeda…` + `git_dirty=False`；decode −7.44%、prefill −8.41%，与 0003 正式轮重合 |
| `--verify` | **PASS**（19 + 25 测试全过，`[verify-checks]` 的 11 个布尔全 True） |
| `--benchmark` | **PASS**（exit 0；提交后 SHA 上按调度器配置命令复跑仍 PASS） |
| 默认行为 | **未变**：候选仍是 opt-in；本轮**不**把任何开关设为默认 |

**三句话（数字口径见各节，勿跨口径相减）**：
1. H1 预测成立——把 `BLOCK_SIZE_H` 固定回 16、其余不变，direct 路径仍在 0.20 ms 量级，且比"两块不 merge"快 0.031 ms。归因不在 tile 大小。
2. 但 H8 仍比 H16 快 0.010 ms（5.24%），所以 H8 是**真实的次要收益**，只是量级远小于"消掉第二块 split-K 归一化"。
3. 本轮同时把 0003 的来源缺口补上：`1ebdeda` 树上 **32 个**独立进程逐一打印 `source_sha256=67bece0b…`、`git_head=1ebdeda…`、`git_dirty=False`，并同量复现了 0003 的 decode/prefill 数字（§8）。

---

## 1. 本轮改了什么、没改什么

### 1.1 源码（唯一改动文件，单一 hunk）

`src/flag_attn/runtime/backend/_enflame/msa/sparse_attn.py`，sha256 `d9ff978932cecd20ce4185c26c7bfacc6cea53459ed9f6db22381adc4a6bceeb`。

相对**归档候选**（PROFILEMSA-0003 的 `1ebdeda`，sha `67bece0b…`）**只多一个 hunk**：把 `@triton.heuristics` 里的 `BLOCK_SIZE_H` lambda 提成函数 `_decode_block_size_h`，加一个测量开关：

```python
def _decode_block_size_h(args):
    base = max(8 if args["DIRECT_OUTPUT"] else 16,
               triton.next_power_of_2(args["gqa_group_size"]))
    if (os.environ.get("FLAG_ATTN_MSA_DECODE_HEAD_TILE") == "16"
            and args["DIRECT_OUTPUT"] and args["max_topk"] > 4):
        return 16
    return base
```

相对基线 `2882a86` 合计 **+81 / −23 行（1634 → 1692 行，净 +58），git 归为 5 个 hunk**：除上面这个，其余四个都是候选 `1ebdeda` 原有的（`_decode_direct_output()` 提取、`topk_chunk_budget` 提取、两个测量臂 `chunk1_merge`/`nomerge2`、`skip_merge` 早返回）。逐一对照见 `raw/verify.log.txt` 的 `[provenance]` 与 §2。

**为什么必须改源码而不是传 launch 参数**：Triton 3.6.0 的 `Heuristics.run` 会用 `kwargs[v] = heur({...})` **覆盖**调用方传入的 `BLOCK_SIZE_H`，所以"只改一个 constexpr"必须在 heuristics 源头做，不能靠 kwargs。这条是本轮实验设计能成立的前提。

**开关的作用域被刻意收窄**：只有 `DIRECT_OUTPUT` 为真**且** `max_topk > 4` 时才可能改写。出厂路径 `group_size==8 and max_topk<=4` 永远看不到这个开关——这一点由 §4 的 `[dispatch-offscope]` 逐 launch 探针证明，不是靠阅读代码断言。

### 1.2 没改什么

默认派发分支、默认常量、prefill 派发、其它任务 workspace、调度器、生产配置：全部未动。`git status --porcelain` 在每次正式测量前为空（`git_dirty=False` 打在每条 `[arm]` 行里）。

---

## 2. 最快且正确的同设备实现（无探针，作为 A/B 对照）

本轮沿用"同一入口、同一输入、同一设备、全新进程"的无探针比较。**HEAD 不是最快实现**，只作回归参照。

| 形状 | 臂 | 实测派发（逐 launch 探针） | attention (ms) | FP64 误差 / 门限 | 正确 |
| --- | --- | --- | --- | --- | --- |
| decode `(1,1,4096,16,96)` | HEAD（对照） | grid `(2,16)`，chunks=2，`DIRECT_OUTPUT=False`，`BLOCK_SIZE_H=16`，+ merge `(1,48)` | 0.24411 | 2.003e-4 / 2.079e-2 | 是 |
| decode | **`cand_h8`（最快）** | `FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1`；grid `(1,16)`，chunks=1，`DIRECT_OUTPUT=True`，`BLOCK_SIZE_H=8`，无 partial、无 merge | **0.19020** | 1.488e-4 | 是 |
| decode | `cand_h16`（H1 实验臂） | 同上 + `FLAG_ATTN_MSA_DECODE_HEAD_TILE=16`；grid `(1,16)`，chunks=1，`DIRECT_OUTPUT=True`，`BLOCK_SIZE_H=16` | 0.20017 | 1.488e-4 | 是 |
| decode | `chunk1_merge` | 1 chunk 但保留 partial + merge `(1,48)` | 未计时（仅数值/派发） | 1.488e-4 | 是 |
| decode | `nomerge2` | grid `(2,16)`，chunks=2，`BLOCK_SIZE_H=16`，**merge 未 launch** | 0.23112 | 7.916e-2（rel 1.999） | **否** |

**对照认定**：decode 对照 = `cand_h8`，源码 sha `d9ff9789…`，入口 = 合并 #2 原入口 `benchmark/minimax_sparse_attention_benchmark.py@72a2e4f`（本仓库逐字节副本 `agent-results/raw/bench_72a2e4f.py`，sha `8bde62b1…`），开关 `FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1`，派发 `grid (1,16) / chunks=1 / DIRECT_OUTPUT=True / BLOCK_SIZE_H=8`。全部可由 `raw/benchmark.log.txt` 的 `[dispatch-*]` 行逐 launch 复核。

**prefill 本轮不重测**：H1 只涉及 decode 的 `BLOCK_SIZE_H`，prefill 走 `_gqa_sparse_fwd_direct` 的另一套 heuristics。本轮只做派发回归（§4，`grid=(8192,16,1), BLOCK_SIZE_H=8, EARLY_V_DMA=None`），确认没被波及。

---

## 3. H1：把 `BLOCK_SIZE_H` 换回 16，收益还剩多少

### 3.1 预注册判据（在任何测量之前写定）

- **成立**：`h16 ≤ 0.215 ms` **且** `nomerge2 − h16 ≥ 0.015 ms`
- **否证**：`h16 ≥ 0.225 ms` **或** `nomerge2 − h16 ≤ 0.005 ms`
- 两者之间：**不下结论**

### 3.2 实测

四臂共用同一份输入（`kv_sha=7599f39b13143c12`、`q_sha=8a66ef965f4463ee`）、同一 kernel、同一页表，每臂 6 个独立进程 × 10 个 `torch.gcu.Event` 样本 = **60 样本/臂**，ABBA 交错：

| 臂 | attention 中位 | min | max | stdev | Δ vs HEAD |
| --- | --- | --- | --- | --- | --- |
| HEAD | 0.24411 | 0.23271 | 0.29119 | 0.01049 | — |
| **`cand_h8`** | **0.19020** | 0.18429 | 0.21499 | 0.00705 | −22.08% |
| **`cand_h16`** | **0.20017** | 0.19143 | 0.22902 | 0.00892 | −18.00% |
| `nomerge2` | 0.23112 | 0.22333 | 0.25422 | 0.00803 | −5.32% |

三个关键距离：

```
h16 − h8                    = +0.00997 ms   (+5.24%)   ← 单变量代价
nomerge2 − h16              = +0.03095 ms               ← 归一化 vs tile
HEAD − nomerge2             = +0.01299 ms               ← 少一次 merge launch
HEAD − cand_h8              = +0.05391 ms   (−22.08%)   ← 总收益
```

- `h16 = 0.20017 ≤ 0.215` ✔，`nomerge2 − h16 = 0.03095 ≥ 0.015` ✔ → **判据两段都满足，H1 成立**。
- `h16` 落在预注册带 `0.194–0.205` 内（`h16_in_band=true`）。
- 原始判词（`[decode-h1]`）：`"verdict": "supported"`，`"reading": "direct+H16 keeps the direct-output advantage over the 2-chunk no-merge arm; the H16->H8 coupling is not what produces the gain"`。

### 3.3 预算拆分（相对 HEAD 的 0.05391 ms）

| 组成 | 值 | 占比 |
| --- | --- | --- |
| 去掉 merge launch（HEAD → `nomerge2`） | 0.01299 ms | 24.1% |
| 消掉第二块 split-K 在线重归一化（`nomerge2` → `cand_h16`） | 0.03095 ms | 57.4% |
| `BLOCK_SIZE_H` 16 → 8（`cand_h16` → `cand_h8`） | 0.00997 ms | 18.5% |

这与 PROFILEMSA-0003 的结论**同向但更细**：0003 只能说"归一化主导、merge 占 26.3%"，因为它把 H16→H8 混在了候选臂里；本轮把这一项单独量出来，是 **18.5%**，不是 0，也不是主项。

### 3.4 三条独立佐证

1. **逐位相同**：`cand_h8` 与 `cand_h16` 输出 sha 都是 `b1b9fc33…`（`[decode-drift] cand_h16_vs_cand_h8: bitwise_equal=true, max_abs=0.0`）。H16 是**纯性能**变量，不动任何数值——所以两臂的差值 0.00997 ms 不含"算得不一样"的混淆。
2. **槽位偏置小**：第一/第二槽位中位差 `cand_h8 −0.06%`、`cand_h16 −1.71%`、`head +0.30%`、`nomerge2 +0.56%`，都远小于要判别的 5.24%。
3. **三次独立复现**（三个不同进程集，其中一次在**提交后的 SHA `943baa4` 上按调度器配置命令**跑）：

| 运行 | HEAD | `cand_h8` | `cand_h16` | `nomerge2` | `nomerge2−h16` | tile 代价 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 首次（`raw/benchmark_run1_crash.log.txt`） | 0.24533 | 0.19082 | 0.20310 | 0.23013 | 0.02703 | +6.44% | supported |
| 正式轮（`raw/benchmark.log.txt`） | 0.24411 | 0.19020 | 0.20017 | 0.23112 | 0.03095 | +5.24% | supported |
| 配置命令轮（`raw/benchmark_cfg.log.txt`） | 0.24140 | 0.19475 | 0.20492 | 0.22709 | 0.02217 | +5.22% | supported |

`nomerge2 − h16` 三次落在 0.022–0.031 ms，都远高于阈值 0.015；`h16` 三次都在 0.200–0.205，都在带内；H16/nomerge2 比值按上表行序为 0.8825 / 0.8661 / 0.9024。tile 代价三次为 6.44% / 5.24% / 5.22%，**后两次高度一致，首次略高**（首次运行还带有上一进程的缓存状态，且结尾崩溃，故不作正式值）。

---

## 4. `--verify`（`raw/verify.log.txt`，sha256 `bef8da668008fa05…`，exit 0）

```
[pytest] test_minimax_sparse_attention.py   19 passed, 1 warning in 343.26s
[pytest] test_minimax_benchmark_compat.py   25 passed, 14 warnings in 6.59s
[verify-checks] pytest_ok=True decode_arms=True decode_drift=True
                dispatch_head=True dispatch_h8=True dispatch_h16=True
                single_variable=True dispatch_chunk1=True
                dispatch_nomerge2=True dispatch_offscope=True
                dispatch_prefill=True
[verify] PASS
# 11 个布尔：pytest_ok, decode_arms, decode_drift, dispatch_{head,h8,h16,chunk1,nomerge2,offscope,prefill}, single_variable
```

除跑仓库自带两套测试外，还做四件独立的事：

**(a) 独立 FP64 参考**（不调用被测算子，逐页 walk + 在线 softmax，FP64 累加）：

| 臂 | max_abs_err | rel | 门限 `2e-2 + 2e-2·|ref|max` | 重跑逐位 | 输出 sha |
| --- | --- | --- | --- | --- | --- |
| HEAD | 2.003e-4 | 0.005057 | 2.079e-2 | 是 | `08d48c0e…` |
| `cand_h8` | 1.488e-4 | 0.003756 | 2.079e-2 | 是 | `b1b9fc33…` |
| `cand_h16` | 1.488e-4 | 0.003756 | 2.079e-2 | 是 | `b1b9fc33…` |
| `chunk1_merge` | 1.488e-4 | 0.003756 | 2.079e-2 | 是 | `b1b9fc33…` |
| `nomerge2` | 7.9159e-2 | 1.9985 | — | — | `b94799d8…`（**故意无效**） |

`nomerge2` 的误差正好对应"少了归一化"，这是它只能用于计时归因、不能当结果的量化证据。上表 `rel` 取 `--benchmark` 的 6 位值；`--verify` 同一量按 3 位有效数字打印为 `rel=2`，`tol=0.02079`（即 `2e-2 + 2e-2·|ref|max` 的简写），两处不矛盾。

**(b) 单变量探针**：`cand_h8` 与 `cand_h16` 的 launch 元数据在 `grid / NUM_TOPK_CHUNKS / DIRECT_OUTPUT / BLOCK_SIZE_D / USE_FP8 / num_warps / num_stages` 上**逐项相同**，只有 `BLOCK_SIZE_H` 是 8 vs 16 → `single_variable=True`。

**(c) 作用域探针**：形状 `(1,1,4096,16,128)`（`group_size=8`、topk 4、`total_q*num_kv_heads=16`，出厂规则本就选 direct）在只设 `FLAG_ATTN_MSA_DECODE_HEAD_TILE=16` 时，launch 仍是 `BLOCK_SIZE_H=8, DIRECT_OUTPUT=True` → 开关**不进入**出厂路径。

**(d) prefill 回归**：默认态 `grid=(8192,16,1)`、`BLOCK_SIZE_H=8`、`EARLY_V_DMA=None`，与本轮改动无关。

---

## 5. `--benchmark`（`raw/benchmark.log.txt`，sha256 `722ee6ef99c097e7…`，exit 0）

同一入口、同一输入、同一设备，**每臂一个全新进程**（避免 Triton/allocator 状态跨臂泄漏），3 轮 ABBA × 2 槽位 = 6 进程/臂，每进程每 scope 10 个 Event 样本 = 60 样本/臂。

| 阶段 | HEAD | `cand_h8` | `cand_h16` | `nomerge2` |
| --- | --- | --- | --- | --- |
| `index_decode` | 0.14337 | 0.14880（+3.79%） | 0.15530（+8.32%） | 0.14493（+1.09%） |
| `attention_decode` | 0.24411 | **0.19020（−22.08%）** | 0.20017（−18.00%） | 0.23112（−5.32%） |
| `full_step` | 0.33100 | **0.28439（−14.08%）** | 0.29617（−10.52%） | 0.31919（−3.57%） |

**`index_decode` 是不该动的对照**：这条路径完全不看 `BLOCK_SIZE_H`，四臂走同一份 `minimax_m3_index_decode`。它显示 +1% ~ +8% 的散差，说明**这个 scope 的进程间噪声有 5–8% 量级**——所以收益不能用单次全链差值来读，必须看 attention 主阶段（同一 kernel、同一次 launch 内只差一个 constexpr）。

**全链的 −14.08% 比主阶段的 −22.08% 小**，因为 `index_decode` 这一项在候选臂上是**正的**（`cand_h8 +0.00543`、`cand_h16 +0.01193` ms）。按绝对量做可加性核对：

| 臂 | Δ`index_decode` | Δ`attention_decode` | 两项之和 | Δ`full_step` |
| --- | --- | --- | --- | --- |
| `cand_h8` | +0.00543 | −0.05391 | −0.04848 | −0.04661 |
| `cand_h16` | +0.01193 | −0.04394 | −0.03201 | −0.03483 |

两臂的"分段之和"与实测全链差在 0.002 ms 内吻合，说明全链差确实是两段之和、没有第三种效应。但 `index_decode` 的 +0.005~+0.012 ms **不该被当作真实代价**：它跑的是同一个 kernel、同一份输入，合格实现应当逐位相同（`--verify` 的 `decode_drift` 也确认了这一点）。这个正值是本 harness 该 scope 的测量噪声，约为其自身中位的 4–8%。

**因此本报告的正式收益引用 attention 主阶段（−22.08%）与配对结果，全链百分比只作量级参考**，且必须与上表的绝对量一起读，不能单独引 −14.08%。

**原入口口径**（同一进程内用合并 #2 自己的 `bench_fn` → `do_bench(200/300/median)`）：

| 臂 | attention (do_bench) | 每进程 6 个中位 |
| --- | --- | --- |
| HEAD | 0.53200 | 0.52638, 0.52518, 0.53342, 0.55000, 0.54018, 0.53058 |
| `cand_h8` | **0.41922** | 0.42123, 0.41721, 0.41584, 0.41372, 0.42222, 0.42127 |
| `cand_h16` | 0.42905 | 0.42876, 0.42410, 0.43664, 0.43568, 0.42933, 0.42219 |
| `nomerge2` | 0.52843 | 0.52774, 0.53664, 0.52010, 0.52587, 0.53079, 0.52912 |

**提交后按调度器配置命令的复跑**（`raw/benchmark_cfg.log.txt`，sha256 `1f3e93c287162701…`，HEAD `943baa4`，exit 0，`[benchmark-status] PASS`）：`head 0.24140` / `cand_h8 0.19475` / `cand_h16 0.20492` / `nomerge2 0.22709`；`h16_in_band=true`、`verdict=supported`、`direct_gap_vs_nomerge2=0.02217`、`tile_cost=5.22%`；原入口口径 `head 0.54540` / `cand_h8 0.42594` / `cand_h16 0.43384` / `nomerge2 0.52728`。此为**第三次独立复现**，且是唯一一次跑在提交后的 SHA 上。

冷口径/暖口径比例 `0.53200 / 0.24411 = 2.18×`，与 0003 记录的 `2.06–2.20×` 一致。**两种口径各自成表，不跨口径相减**。

---

## 6. 合并 #2 原入口的 16 进程 ABBA（干净 SHA）

`raw/formal_benchmark.log.txt`（sha256 `d759bdb083bdd287…`），每 arm 一个全新进程，A/B 各 8 个，4 轮 ABBA（`A B B A` / `B A A B` 交替），无失败。

每个 `[arm]` 行打印：五个 `FLAG_ATTN_MSA_*` 逐一取值、PCI、UUID、`warmup=200 rep=300 return_mode=median`、`bench_sha256=8bde62b1…`、`source_sha256=d9ff9789…`、`git_head=06c7427a…`、`git_dirty=False`。

| 轮 | A（HEAD）全链 | B（`cand_h8`）全链 |
| --- | --- | --- |
| r1 | 0.6963, 0.6880 | 0.6441, 0.6592 |
| r2 | 0.7326, 0.6902 | 0.6255, 0.6597 |
| r3 | 0.7031, 0.6863 | 0.6153, 0.6414 |
| r4 | 0.6777, 0.6782 | 0.6520, 0.6324 |
| **中位** | **0.68910** | **0.64275** |

- 全链 **−0.04635 ms（−6.73%）**；按 `min` 为 0.6777 → 0.6153（−0.0624）。
- **8/8 配对** B 更快；**4/4 轮**中位 B 更快。
- 主阶段 attention：0.52430 → 0.40720 ms（−0.1171，−22.33%）。
- 与 0003 正式轮 `0.6888 → 0.6413`（−6.90%）**独立吻合**：本轮 A 0.6891 高 0.0003（0.04%），B 0.64275 高 0.00145（0.23%）。两轮在不同 SHA、不同进程集上得到同一结论，说明 0003 那组数字本身没问题——**缺的只是来源标注**。

> 说明：本轮跑的是 16 进程（每臂 8），不是 0003 的 32 进程（每臂 8，但 decode+prefill 各半）。0003 的 32 进程里有 16 个是 prefill，decode 部分同样是每臂 8 个，故两者**样本量可比**。prefill 本轮不重测（§2）；0003 的 prefill 已在 §8.2 的来源重跑里复现（742.188 → 679.741 ms）。

> 三次 decode 全链的独立测量（不同 SHA、不同进程集）给出同一结论：0003 正式轮 `0.6888 → 0.6413`（−6.90%）、0003 来源重跑 `0.68495 → 0.63400`（−7.44%，§8.2）、本轮干净 SHA `0.68910 → 0.64275`（−6.73%）。三者极差 0.7 个百分点。

---

## 7. 与 PROFILEMSA-0003 的两处数字矛盾：已消解

修正审查要求解释 `nomerge2 0.23138 vs 0.22894` 和 `isolated decode 0.32561 vs 0.33537`。本轮把两个来源都取到并逐项对齐：

### 7.1 两个来源是什么

| 来源 | 文件 | sha256 |
| --- | --- | --- |
| **正式 stdout**（调度器记录，权威） | `state/runs/PROFILEMSA-0003/20261201T055507Z-79b1123d/checks/20261201T093743Z-e588874c/stdout.log` | — |
| **本地日志**（0003 报告 §4/§5 引用） | `profilemsa-0003/agent-results/raw/benchmark.log.txt` | 已在 0003 报告登记 |

### 7.2 逐项差异（同 tag、同字段，直接对齐）

| tag | 臂 | 正式 stdout | 本地日志 | 差 |
| --- | --- | --- | --- | --- |
| `decode-decomposition` | control | 0.24577 | 0.24481 | −0.00096 |
| | candidate | 0.19498 | 0.19374 | −0.00124 |
| | **nomerge2** | **0.22894** | **0.23138** | **+0.00244** |
| | chunk1_merge | 0.24631 | 0.24758 | +0.00127 |
| `decode-chain` | control | 0.33355 | 0.33506 | +0.00151 |
| | candidate | 0.29329 | 0.29094 | −0.00235 |
| `decode-attention` | control | 0.24796 | 0.25116 | +0.00320 |
| | candidate | 0.19334 | 0.19548 | +0.00214 |
| `decode-isolated-summary` | control | 0.37337 | 0.38164 | +0.00827 |
| | **candidate** | **0.33537** | **0.32561** | **−0.00976** |

**结论**：两组数字不是"谁对谁错"，而是**两次独立运行**（同 harness、同设备、同输入）。0003 报告 §4/§5 引的是本地那次，而调度器存档的是另一次。两次的差异量级（0.001–0.010 ms）与该 harness 的进程间噪声（本报告 §5 的 `index_decode` 散差 5–8%）一致。

**因此 0003 报告的问题不是数字错，而是引用与存档不一致且未标注**。本轮的处理：**以正式 stdout 为准**（它是调度器实际记录的、可被审计的那一份），0003 的 §3/§4 数字需要按正式 stdout 重述；本地日志保留为"另一次运行"。

**这对 H1 判据的影响**：0003 的 H1 用的是 `nomerge2` 与锚点 0.237 的距离。
- 正式 stdout：`0.22894`，距锚点 **0.00806** → "归一化主导"成立（阈值 0.02）。
- 本地日志：`0.23138`，距锚点 **0.00562** → 同样成立。
- **两种取法都支持同一结论**，所以 H1 不是被数字挑选出来的。本轮 §3 的结论独立于这两者（用本轮自己的 `nomerge2 = 0.23112`，距锚点 0.00818）。

### 7.3 `isolated decode` 的 0.33537 / 0.32561

这两个是**独立进程**口径的 decode 全链（4 进程/臂 × 5 样本）。差值 0.00976 ms（2.9%），落在该口径的进程间散差内（正式 stdout 里 control 的 stdev 是 0.05344，候选是 0.05182——比这个差值大一个量级）。**两个数都不能当作"候选的精确值"**，只能当作"候选比对照快 10–15%"这一方向性证据。0003 报告把 0.32561 当作点估计引用而没给区间，是本轮要纠正的表述方式。

---

## 8. PROFILEMSA-0003 的来源/引用修正（本轮新增证据）

### 8.1 缺口是什么

0003 正式 32 进程日志 `formal_benchmark.log.txt` 里，**32 条 `[arm]` 行的 `git_head` 全部是 `2882a861…`**，且**没有任何 `source_sha256` 字段**：

```
$ grep -o "git_head=[0-9a-f]*" formal_benchmark.log.txt | sort | uniq -c
     32 git_head=2882a861cdd4826d76d0ef2f7b98a8f644f8718b
$ grep -c "source_sha256" formal_benchmark.log.txt
0
```

而候选的源码改动其实在**未提交的工作树**里（`1ebdeda` 是事后才提交的）。所以那 32 个数字**无法从日志本身证明测的是哪份字节**——这正是修正审查指出的引用缺陷。

### 8.2 本轮的补法：在 `1ebdeda` 树上重跑，逐进程记录字节哈希

`raw/formal_run_p3.sh` + `raw/formal_bench.py`（新增 `PROFILEMSA_REPO` 环境变量，让它能把 `sys.path` 指向另一个 checkout，只读，不写入）：

```bash
R=<0004 工作区>  P3=<0003 工作区>  bash agent-results/raw/formal_run_p3.sh
```

- 目标树：`profilemsa-0003`，`git rev-parse HEAD = 1ebdedad16f8db6cd88ca6c4b4ba361aaba8a709`，`git status --porcelain` 为空。
- 源码 sha：`67bece0b96fc9e5f2533f7439ba660200e2f59d364e947a2e85d2ed3e1e0ab09`（与 0003 报告 §1.1 声称的一致）。
- 32 个全新进程，4 轮 ABBA，decode 与 prefill 各半，与原 0003 正式轮完全同构。

**结果**：32 个进程全部完成、0 失败；每条 `[arm]` 行现在都带 `source_sha256=67bece0b…`、`git_head=1ebdeda…`、`git_dirty=False`，逐进程可核：

```
$ grep -o "git_head=[0-9a-f]* git_dirty=[A-Za-z]*" p3_provenance_formal.log.txt | sort | uniq -c
     32 git_head=1ebdedad16f8db6cd88ca6c4b4ba361aaba8a709 git_dirty=False
$ grep -o "source_sha256=[0-9a-f]\{64\}" p3_provenance_formal.log.txt | sort | uniq -c
     32 source_sha256=67bece0b96fc9e5f2533f7439ba660200e2f59d364e947a2e85d2ed3e1e0ab09
```

**这一轮同时复现了 0003 的正式数字**（`raw/p3_provenance_formal.log.txt`，sha256 `5d27a2988782cb82…`），而且是**在能证明字节的 SHA 上**：

| 形状 | 臂 | 本轮重跑（`1ebdeda`，8 进程/臂） | 0003 正式轮 |
| --- | --- | --- | --- |
| decode `1x4096x16x96` | A 出厂 | 0.68495 ms | 0.6888 |
| | B `DIRECT_BUDGET=1` | **0.63400 ms** | 0.6413 |
| | Δ 全链 | **−0.05095 ms（−7.44%）** | −0.0475（−6.90%） |
| | Δ 主阶段 | −0.12660 ms（−24.00%） | −0.1186（−22.71%） |
| prefill `1x8192x16x96` | A 出厂 | 742.18830 ms | 742.1844 |
| | B `EARLY_V_DMA=1` | **679.74140 ms** | 679.3798 |
| | Δ 全链 | **−62.44690 ms（−8.41%）** | −62.8047（−8.46%） |

- 每臂 8 进程、4 轮 ABBA；decode **8/8** 配对 B 更快、**4/4** 轮更深；prefill 同样 **8/8**、**4/4**。
- prefill 的 A 中位与 0003 只差 **0.004 ms**（0.0005%），decode 的 A 中位差 0.004 ms（0.5%）。两轮几乎重合，说明 0003 的数字**本身是对的**，缺的确实只是来源标注。
- 本轮 B 略快于 0003 B（decode −0.0073 ms、prefill −0.36 ms），在进程间散差内。

### 8.3 0003 报告的引用修正要求（交给下一轮执行）

本轮已给出**可核对的原始材料**，但 0003 报告文本本身在另一工作区、属另一个任务的产物，**本轮不修改它**（约束：不改其它任务 workspace）。需要下一轮按下列清单改：

1. **§3/§4 的数字换成正式 stdout**（`0.24577 / 0.19498 / 0.24631 / 0.22894`；chain `0.33355 → 0.29329`；isolated `0.37337 → 0.33537`），并在表下注明"本表数字取自正式检查 stdout `<run-id>`，与 §5 引用的 `raw/benchmark.log.txt` 是两次独立运行，差异见 §X"。
2. **`raw/benchmark.log.txt` 的引用降级**为"另一次运行"，不再作为 §3/§4 的唯一来源。
3. **`nomerge2` 与 `isolated` 两处矛盾**按 §7 的对照表写清，不再让读者自己发现两份文件不一致。
4. **补 `source_sha256`**：至少引用本轮 §8.2 的逐进程记录；若要用原 32 进程日志，必须附上"该日志的 `git_head` 全是基线 SHA、源码改动在未提交工作树中"的说明。
5. **PR #18 的引用**补 URL、版本、口径（见 §10）。
6. **CPU generator 偏离**写成可比性限制（见本报告 §9.2）。

---

## 9. 可复现命令

```bash
R=/workspace/agent-workspaces/msa-stage-profile/.cache/agent-workspaces/msa-physical-pages-fb664f8/.cache/profile-workspaces/profilemsa-0004-6edf1c829b-r1
P3=/workspace/agent-workspaces/msa-stage-profile/.cache/agent-workspaces/msa-physical-pages-fb664f8/.cache/profile-workspaces/profilemsa-0003
cd "$R"
export PYTHONPATH="$R/src:$R:/opt/flagtree"
export TRITON_CACHE_DIR=/tmp/profilemsa-0004-triton
unset FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET FLAG_ATTN_MSA_DECODE_HEAD_TILE \
      FLAG_ATTN_MSA_DECODE_EXPERIMENT FLAG_ATTN_MSA_PACKED_K \
      FLAG_ATTN_MSA_PHYS_PAGE FLAG_ATTN_MSA_EARLY_V_DMA

efsmi -L | awk '$1==5'                       # 设备闸门：PCI/UUID
efsmi -i 5 -q -d USAGE                       # 占用闸门（见 §9.1）

taskset -c 160-191 /flagos/bin/python agent-results/profilemsa-0004_check.py --verify
taskset -c 160-191 /flagos/bin/python agent-results/profilemsa-0004_check.py --benchmark

# 调度器配置里的两条（提交后已逐条跑过，均 exit 0）
taskset -c 160-191 /flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(5); assert torch.gcu.current_device()==5; sys.argv[:]=['agent-results/profilemsa-0004_check.py',sys.argv[1]]; runpy.run_path('agent-results/profilemsa-0004_check.py',run_name='__main__')" --verify
taskset -c 160-191 /flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(5); assert torch.gcu.current_device()==5; sys.argv[:]=['agent-results/profilemsa-0004_check.py',sys.argv[1]]; runpy.run_path('agent-results/profilemsa-0004_check.py',run_name='__main__')" --benchmark
taskset -c 160-191 /flagos/bin/python agent-results/msa011_physical_pages.py --device 5 --verify
taskset -c 160-191 /flagos/bin/python agent-results/msa011_physical_pages.py --device 5 --benchmark

R="$R" bash agent-results/raw/formal_run.sh            # 16 进程原入口 ABBA
python3 agent-results/raw/parse_formal.py agent-results/raw/formal_benchmark.log.txt

R="$R" P3="$P3" bash agent-results/raw/formal_run_p3.sh   # 0003 来源重跑（32 进程）
```

### 9.1 设备闸门的一个实测修正（重要）

`efsmi 1.10.6` 的 `pmon -i N` **不是按设备过滤的**：同一批 PID 会同时出现在 `-i 2`、`-i 3`、`-i 5` 的输出里。本轮实测：

```
$ for d in 2 3 5; do efsmi pmon -i $d -c 1 | tail -2; done
2  791127 ... set_device(2) ...
3  791127 ... set_device(2) ...     ← 同一个 PID
5  791127 ... set_device(2) ...     ← 同一个 PID
```

所以 0003 那套"`pmon -i 5` 有外部 pid 就拒绝测量"的闸门**在本机会假阳性**（本轮就被它挡了两次，而实际 GCU 5 占用为 0.0%）。本轮的闸门改为**采样 `efsmi -i 5 -q -d USAGE`**（10 次 × 0.2 s，阈值 1.0%），并把 `pmon` 行作为上下文记录下来、显式标注 `pmon_is_device_scoped=false`。

每个计时子进程在**计时结束后再采一次**；若那时占用 > 1%，该进程以 `exit 4` 退出、由父进程重试该槽位（最多 4 次）。本轮 16 个正式进程全部一次通过，无重试。

### 9.2 唯一记录到的偏离

安装的 torch_gcu 拒绝非 CPU 的 `torch.Generator`（`Expected a 'cpu' device type for generator`），因此 harness 把 generator 建在 CPU 上。**种子（decode `100000`、prefill `0`）与调用顺序完全不变，两臂共用同一份输入**；`kv_sha=7599f39b13143c12`、`q_sha=8a66ef965f4463ee` 在各轮之间逐位一致，可与 0003 的同一对哈希对照。

**这是可比性限制，不是等价替换**：CPU 与 GCU 的 RNG 实现不同，本报告的数据分布因此**不能**与在真机上用 GCU generator 生成的分布逐位对比；它只保证**本轮各臂之间**用的是同一份数据。

---

## 10. 公开来源核查（本轮实际抓取）

`web_search` 在本环境不可用（`DeepSeek search has no API key for "DEEPSEEK_API_KEY"`），因此全部改用 `api.github.com` / `raw.githubusercontent.com` 直接抓取，失败记录在 §10.3。

### 10.1 采纳

| 来源 | 版本/标识 | 用途 | 与本轮的关系 |
| --- | --- | --- | --- |
| [flagos-ai/FlagAttention PR #104](https://github.com/flagos-ai/FlagAttention/pull/104) | merged，head `894d3c7c6f50`，merge `aa5c46fd5384`，merged_at `2026-10-29` | "perf(enflame): optimize MiniMax M3 sparse attention prefill and decode" | **关键**：它同时引入了 `direct_output` 规则与 `BLOCK_SIZE_H = 8 if DIRECT_OUTPUT else 16` 的耦合 |
| 同 PR 的 `sparse_attn.py`@`aa5c46fd` | blob `a7d535d5f80bb7f20a7e76bcbd315382a8de47ce`，1538 行 | 核对出厂 heuristics 原文 | 见 §10.2 的逐字对照 |
| 同 PR 的 `sparse_attn.py`@`872514c8`（PR base） | blob `762745adc94b858d359338965d9de5c0edf77b5c`，1358 行 | 确认 H16→H8 是 #104 **新引入**的 | 见下 |
| [flagos-ai/FlagAttention PR #129](https://github.com/flagos-ai/FlagAttention/pull/129) | merged，merge `3912bd75af73`，`2026-11-09` | "fix: resolve operator test failures across ... Enflame" | 只影响测试兼容，不改 decode 派发 |
| [czy1101/FlagAttention PR #2](https://github.com/czy1101/FlagAttention/pull/2) | head `1efdeabd4ece…`，merge `72a2e4f9700d0e98…` | 合并 #2 原入口 `benchmark/minimax_sparse_attention_benchmark.py` | 本轮 §6 用的就是它的 blob（`8bde62b1…`） |
| [czy1101/FlagAttention PR #18](https://github.com/czy1101/FlagAttention/pull/18) | head `17c3b0794ff2…`，merge_commit `a67c8094049f…`，**`merged: false`（未合并）** | BI-V150 跨机参考 | 见 §10.4 |

### 10.2 关键对照：H16→H8 是 #104 新引入的

| 版本 | `BLOCK_SIZE_H` heuristics | `direct_output` 规则 |
| --- | --- | --- |
| PR #104 **base** `872514c8`（blob `762745ad…`） | `max(16, next_power_of_2(gqa_group_size))` | 已有 `not use_fp8 and max_topk <= 4 and group_size == 8 and head_dim == 128 and total_q*num_kv_heads >= 16` |
| PR #104 **merge** `aa5c46fd`（blob `a7d535d5…`） | `max(8 if DIRECT_OUTPUT else 16, next_power_of_2(gqa_group_size))` | 同上（**未变**） |
| 本仓库基线 `2882a86` | 同 `aa5c46fd` | 同上 |
| 本仓库候选 `1ebdeda` / 本轮 `d9ff9789` | 在 `DIRECT_OUTPUT` 为真时给 **8**；本轮开关可强制回 **16** | 新增 opt-in 分支（`max_topk <= 16 and topk_chunk_budget == 2`） |

**这条对上 H1 的意义**：`direct_output` 规则在 #104 前后**完全没变**，变的是 heuristics 里顺带的 `8 if DIRECT_OUTPUT`。也就是说，"direct 路径 + H8"是 #104 把两个独立决定写进了同一个表达式；本轮把这个耦合拆开做单变量，正对着上游那次提交的具体形态。**这也解释了为什么 H1 值得做**：如果 8 是必要的（例如 MMA 形状约束），那么候选的收益里就有一块不能归给归一化。

**上游从未把这两个决定分开测过**：PR #104 给出的是 39 个形状的端到端 geomean（prefill 1.6396×、decode 1.8534×、all 1.7350×，B0 → Stage 5），没有 `BLOCK_SIZE_H` 的消融。所以本轮的 5.24% 是**公开材料里没有的数**。

### 10.3 排除与失败

| 项 | 原因 |
| --- | --- |
| `web_search` | `DeepSeek search has no API key for "DEEPSEEK_API_KEY"`，全程不可用 |
| `raw.githubusercontent.com` 直连（`urllib` / `curl` / `web_fetch`） | 三次超时或 `fetch failed`；改用 `api.github.com/contents`（base64）成功 |
| `api.github.com/repos/czy1101/FlagAttention/pulls/104` | **404**——#104 在上游 `flagos-ai/FlagAttention`，不在 fork `czy1101/FlagAttention`。改用上游仓库取到 |
| PR #18 的 merge commit | API 返回 `merged: false`；`merge_commit_sha` 字段存在但**未合并**，引用时必须写明，不能当已合入 |

### 10.4 跨机参考的可比性边界

PR #18 记录 BI-V150 上 decode `1x4096x16x96` 全链 **0.0621 ms**、prefill `1x8192x16x96` **72.1324 ms**（torch 2.7.1 / Triton 3.6.0 / CUDA_VISIBLE_DEVICES=3，26 passed / 1 skipped，原 benchmark 1 passed）。

本机同形状冷口径（§5）：decode 全链 `0.68897 ms`、attention `0.53200 ms`。**慢约 11.1×**。

**本轮不做跨机归因**：设备代差、kernel 生态、页表实现、编译器版本都不同，且本机无可用硬件计数器（§11），无法把差距拆到具体单元。该对比只用来说明绝对性能仍有数量级差距，**不用于评价本轮改动**。

---

## 11. 探针、理想化输入与未知项

| 类别 | 文件 | 用途 | 为什么不能当正式结论 |
| --- | --- | --- | --- |
| 派发探针 | `raw/benchmark.log.txt` 的 `[dispatch-*]` | 逐 launch 记录 grid / constexpr / `env_at_launch` | 无计时，只证明"开关是否到达 launch" |
| 作用域探针 | `[dispatch-offscope]` | 证明开关不进出厂路径 | 同上 |
| 分解臂 | `nomerge2` | H1 的中间点 | 输出未归一化（rel err 1.999），**不是有效结果** |
| 首次运行 | `raw/benchmark_run1_crash.log.txt` | 独立复现 H1 方向 | 结尾因脚本 bug 崩溃（`chunk1_merge` 未计时却参与 min），**数值可用、不作为正式记录** |
| 冷/暖两口径 | §5 | 量级对照 | **不跨口径相减**，只比百分比 |

### 11.1 硬件计数器：仍然拿不到

普通用户下 `topsprof` 失败（`Check failed: status == DTU_SUCCESS (-160 vs. 0)`，无 gcu profile data）。仓库里现有的唯一一份 C200 有效 trace（`profile-evidence/672ce2b0…/MSA-C200-prefill-profile-2026-11-27.md` + `msa-c200-2026-11-27/`）是**另一个形状/另一个源码基线**（`062ec84`，Q=1024、KV=16384、8 头）的 prefill，只能作定性参考。

**因此本报告的归因全部来自受控 A/B 与无探针对照**。凡涉及"这段等的是 DMA 还是计算"、"两个引擎是否重叠"处，本报告一律标注**未知**，不做推测。具体未测项：

- `_gqa_sparse_decode_kernel_enflame` 内部的 MMA 占用率、DMA 等待、SIP 利用率；
- H8→H16 的 0.00997 ms 究竟来自占用率、寄存器压力还是 MMA tile 形状；
- merge launch 的 0.01299 ms 是 launch 开销还是 partial buffer 的额外访存。

要拿到这些，需要 `topsprof` 在 **GCU 5 + 本 kernel + 本形状**上采集设备事件，这需要授权（root 或 DTU 权限）；本轮未申请，也未用 host 区间替代设备事件。

---

## 12. 结论、适用范围与未满足项

### 12.1 可下的结论

1. **H1 成立**：把 `BLOCK_SIZE_H` 固定回 16、其余不变，direct 路径仍是 0.20017 ms，落在预注册带内，且比 nomerge2 快 0.03095 ms。**候选收益的主项是消掉第二块 split-K 的在线重归一化，不是 H16→H8。**
2. **H16→H8 是真实的次要项**：+0.00997 ms（5.24%），方向稳定（三次独立复现，5.22%–6.44%）、逐位相同（不动数值）。它值得保留，但不能解释 22% 的收益。
3. **数值无回归**：`cand_h8` / `cand_h16` / `chunk1_merge` 三者输出**逐位相同**，FP64 误差 `1.488e-4`（门限 `2.079e-2`），各自重跑逐位可复现。
4. **默认行为未变**：候选与 H1 开关都是 opt-in；`--verify` 的 `[dispatch-offscope]` 证明开关不进入出厂 `topk<=4` 路径；prefill 派发未受影响。
5. **合并 #2 原入口**：干净 SHA `06c7427` 上 16 进程 ABBA，全链 0.68910 → 0.64275 ms（−6.73%），8/8 配对、4/4 轮一致；与 0003 正式轮的 `0.6888 → 0.6413` 独立吻合。

### 12.2 适用范围（明确边界）

| 结论 | 适用 | **不**适用 |
| --- | --- | --- |
| H1（归一化主导） | `(B,Q,S,KVH,QH)=(1,1,4096,16,96)`，BF16，D=128，TopK=16，`topk_chunk_budget==2` | 其它 topk、其它 group_size、FP8、prefill |
| H16→H8 = 5.24% | 同上 | 不能外推到 group_size=8 的出厂路径（那条路径本来就用 8） |
| `nomerge2` 的 0.23112 | 只用于计时分解 | **任何**正确性结论 |
| −22.08%（主阶段） | 本 harness 的暖口径 Event | 冷口径（用 §5 的 `do_bench` 表） |
| −6.73%（原入口全链） | 冷口径、16 进程 | 不能与暖口径相减 |

### 12.3 未满足 / 仍开放的条件

| 项 | 状态 | 缺什么 |
| --- | --- | --- |
| 本轮 `--verify` / `--benchmark` 正式 stdout | **由调度器独立产生**（本机已按同一命令复跑，结果见 `raw/verify_cfg.log.txt`、`raw/benchmark_cfg.log.txt`） | 调度器侧的 `checks/` 由它自己落盘 |
| Goal (a) 基线复现 + 全链样本 | **已做**（§5、§6） | — |
| Goal (b) Index Decode / Attention Decode 分段样本 + 派发 | **已做**（§5、§4） | — |
| Goal (c) 保留/归档裁决 | **建议保留为 opt-in**，见 §12.4 | 需要一次独立的"默认派发变更"评审才能改默认 |
| PROFILEMSA-0003 来源证据 | **已补齐**（§8.2：32 进程、逐进程 `source_sha256` + `git_head` + `git_dirty=False`） | — |
| PROFILEMSA-0003 报告文本的引用修正 | **未做**（§8.3 给了清单与材料） | 不允许本轮改其它任务 workspace |
| 硬件计数器归因 | **未做**（§11.1） | `topsprof` 需要授权 |
| prefill 的 H1 型单变量消融 | **未做**（§2：H1 只涉及 decode 的 `BLOCK_SIZE_H`） | prefill 自身的收益已在 §8.2 复现（−8.41%），但其内部归因未拆 |

### 12.3.1 调度器原口径回归（`msa011_physical_pages.py --device 5`，原样调用、未改一行）

`raw/msa011_check.log.txt`（sha256 `36af30e3e2ec3ef4…`），两次调用各 exit 0：

| 项 | 结果 |
| --- | --- |
| `--verify` | **PASS** |
| `--benchmark` | **PASS**，`[verdict] chain candidate wins` |
| 全链 | 5.0677 → 5.0437 ms（−0.0240，**1.0048×**），**7/7 轮**候选更快 |
| 主阶段 attn | 3.6782 → 3.6334 ms（−0.0449，1.0123×），6/7 轮 |
| score+topk | 1.5470 → 1.5445 ms（−0.0025，1.0016×），4/7 轮（噪声） |
| 分项 | `_gqa_sparse_fwd_direct` −0.1119 ms、`_gqa_sparse_common_prefix` +0.0548 ms |
| 闸门 | 前后两次 `[gate]`/`[post-gate]` 都是 `usage=0.0%`、`foreign_pids=[]` |

该脚本测的是 `PREFILL_SHAPES[6] = (1,1024,16384,1,8)`（`group_size=8`，`FLAG_ATTN_MSA_PACKED_K=1` vs `+PHYS_PAGE=1`），与两个主测形状不同，**只作回归证据**，不并入 §5/§6 的收益。

> 过程记录（保留）：此前的第一次 `--benchmark` 收尾时 `[post-gate]` 检出一个外部进程（`select_comb2.py longq_stage8192`），脚本按设计打印 `WARNING: a foreign process appeared during the run` 并仍判 PASS（`5.0887 → 5.0469`，7/7 轮）。上表引的是**无邻居那次**；有邻居那次的数字（1.0083×）与它同向，量级差 0.35 个百分点。两次都保留在 `raw/` 的会话记录里，不挑选。

### 12.4 裁决：保留为 opt-in，不设为默认

**建议保留**，理由三条：

1. 收益真实且可复现（−22.08% 主阶段，8/8 配对），数值逐位相同，无回归。
2. 但它现在是**环境变量开关**，不是有测试覆盖的默认路径。把它设为默认需要单独一轮：改默认判据、补 `topk_chunk_budget` 的边界测试（现在的 `== 2` 是硬条件）、在更多形状上验证不会误触发。
3. 本轮的实验目的是**归因**（H1），不是发布。把测量开关顺手变成产品行为，会混淆两件事。

**保留的形态**：`FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1` 保持 opt-in；`FLAG_ATTN_MSA_DECODE_HEAD_TILE` 是**纯测量**开关，不应进入任何发布配置（若将来要固化 H8，应直接把 heuristics 写成常量并加注释，而不是靠环境变量）。

### 12.5 下一个可falsify假设

> **在 `(1,1,4096,16,96)` 上，H16→H8 的 0.00997 ms 来自寄存器压力而非 MMA tile 形状。**
>
> 判据：若把 `BLOCK_SIZE_H` 固定为 8 但人为把 `num_warps` 从 1 提到 2（等价于降低每线程寄存器压力），耗时**不应**显著下降（< 0.003 ms）；若下降 ≥ 0.005 ms，则说明瓶颈是占用率而非 tile 形状。
>
> 为什么值得做：它决定"8"这个常量在其它 `gqa_group_size` 上是否也该用，直接影响能不能把 H8 推广到 group_size≠6 的形状。所需工作：一个新 heuristics 开关 + 同样的 ABBA 协议，约 40 分钟机时。

**若不打算继续**：终止理由是本轮已经把 22% 收益拆成 24.1% / 57.4% / 18.5% 三块，剩余可优化空间（5.24%）小于跨口径噪声（§5 的 5–8%），继续拆分的性价比低于去攻 prefill（§8.2 已在 `1ebdeda` 上把 prefill 的 −8.41% 复测出来，且它的绝对量是 62.4 ms，是本轮 0.010 ms 的六千倍）。

---

## 13. 产物清单

| 文件 | 内容 | sha256 前缀 |
| --- | --- | --- |
| `agent-results/PROFILEMSA-0004.md` | 本报告 | — |
| `agent-results/profilemsa-0004_check.py` | `--verify` / `--benchmark` / 隐藏 `--decode-arm` | `415521fd9bf0df44…` |
| `raw/verify.log.txt` | `--verify` 全量（44 测试 + FP64 + 派发） | `bef8da668008fa05…` |
| `raw/benchmark.log.txt` | `--benchmark` 全量（逐样本、逐 launch） | `722ee6ef99c097e7…` |
| `raw/benchmark_run1_crash.log.txt` | 第一次运行（H1 独立复现，结尾崩溃） | `af08f10d6a6378c1…` |
| `raw/formal_benchmark.log.txt` | 16 进程原入口 ABBA 全量 | `d759bdb083bdd287…` |
| `raw/bench_72a2e4f.py` | 合并 #2 原入口的 git blob 副本 | `8bde62b1c625601e…` |
| `raw/formal_bench.py` | 原入口驱动（打印 env / sha / git_head / dirty） | — |
| `raw/formal_run.sh` | 16 进程 ABBA 驱动 | — |
| `raw/formal_run_p3.sh` | 0003 来源重跑驱动（32 进程，只读 P3） | — |
| `raw/parse_formal.py` | 从 `formal_benchmark.log.txt` 重算全部中位/配对 | — |
| `raw/p3_provenance_formal.log.txt` | 0003 来源重跑 32 进程全量（逐进程 git_head + source_sha256） | `5d27a2988782cb82…` |
| `raw/msa011_check.log.txt` | 调度器原口径 verify + benchmark 全量 | `36af30e3e2ec3ef4…` |
| `raw/verify_cfg.log.txt` | 提交后 SHA 上按调度器配置命令的 `--verify` | `8be730873550a5d7…` |
| `raw/benchmark_cfg.log.txt` | 提交后 SHA 上按调度器配置命令的 `--benchmark`（第三次复现） | `1f3e93c287162701…` |

**提交范围**：只提交本轮产物到 `agent/enflame-profilemsa-0004`，未 push、未开 PR、未 merge、未改其它任务 workspace。
