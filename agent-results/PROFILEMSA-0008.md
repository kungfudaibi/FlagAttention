# PROFILEMSA-0008 · A/B 配对顺序标签的订正、负控与未改动 12 对正式门

- **日期**：2026-12-03
- **开发起点 SHA**：`3e367eff1bbce2a01492c296726961e5abdb9d02`（分支 `agent/enflame-profilemsa-0008`；无 remote，未 push、未开 PR、未 merge）
- **工作区**：`.cache/agent-workspaces/msa-physical-pages-fb664f8/.cache/profile-workspaces/profilemsa-0008-6edf1c829b-r1`
- **被订正轮次**：PROFILEMSA-0007，run `20261202T202422Z-6753f943`，结果 commit `d9c98fd9458ea93e280ae437c346b4c00f5a4ee2`，正式 `benchmark:paired` check `20261202T231922Z-a18ddf97`，stdout sha256 `ee4ad5c8aa3f71ecc83d294fa428d0ed793f38c40a288a4d1abec7d4d94add5f`
- **设备**：仅 GCU 5（PCI `0000:83:00.0`，UUID `TS9B37120204`，SN `A0D5460520864`，`sip_count=24`、`multi_processor_count=2`）；每个进程先 `torch.gcu.set_device(5)` 并断言 `current_device()==5`，再由 `efsmi -L` 第 5 行核对 PCI/UUID
- **软件**：`/flagos/bin/python` 3.12.13、torch 2.10.0+cpu、torch_gcu 2.10.0+3.7.20260408、Triton 3.6.0、EFSMI 1.10.6
- **本轮性质**：公司审查批准的**单变量**修正——只改 A/B 配对的 `first_arm` 标签，使每个 pair 的 `first_arm` 取**物理位置更早**那一臂（`min(position_i, position_j)`，即 slot 1 取 `four[2]`），加"标签必须等于该更早位置的实测臂"的断言，加一个**故意用旧标签**的失败例，然后在**新区提交**上原样重跑 12 对 ABBA/BAAB 的正式 `benchmark:paired`。臂、输入、计时器、统计与判据全部不变；`src/` 无任何改动。

> **三类证据，全文分列，不混用**
> 1. **归档正式列（本轮只做 CPU 重放，不重测）**：PROFILEMSA-0007 的正式 `benchmark:paired` stdout `ee4ad5c8…`，即本轮要订正标签的那份原始数据。仓库内副本 `agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt`（sha256 `ee4ad5c8…`，50985 B），与调度器 `checks/20261202T231922Z-a18ddf97/stdout.log` 逐字节相同。
> 2. **本轮 precheck（开发自跑，非正式）**：在 `3e367eff` + 未提交 harness 上自跑的 4 个 check，raw 见 §3.3。它们**不是**调度器在结果 commit 上执行的正式检查，报告里每一处都标 `precheck`。
> 3. **本轮正式列（待调度器执行）**：本轮提交后由调度器在结果 commit 上独立执行 4 个 check；本报告给出命令与预期，**不预填**任何尚未产生的 stdout 哈希。

---

## 0. 结论摘要

| 项 | 本轮结果 |
| --- | --- |
| **假设的"改哪里"** | 已按批准范围执行：`build_pairs` 里 slot 1 由 `(3, 2)` 改为 `(2, 3)`，`first_arm` 取 `four[min(i,j)]`，并加 `assert row["first_arm"] == four[earlier_pos]["arm"]`（`AssertionError("first_arm is not the earlier position's arm")`）。`src/`、测试、benchmark 入口、臂定义、输入、计时器、统计、判据 0 改动（§1） |
| **标签订正是否真的改了东西** | **是，且只改标签**：对归档正式 stdout 重放，36 行 `[paired-orig]` 中 **18 行标签错**（每个 scope 6 行，**全部在 slot 1**），slot 0 的 18 行原本就对；订正后 36/36 全部等于更早位置的实测臂；**36/36 的 `delta_ms` 逐位不变**（§4） |
| **负控（证明修正不是 no-op）** | 故意喂旧标签 → 断言在 `('attention_decode', 0, 0, 1)` 以 `printed baseline earlier fastest` 失败；喂"更晚位置"标签 → 在 `('attention_decode', 0, 0, 0)` 失败；喂缺标签输入 → 失败。三种拒绝都在本轮 `--verify` 里现场重跑（§4.3） |
| **归档正式数据上的期望观测** | **成立**：订正标签后 `[paired-direction]` 的 full_step 两stratum 仍为 **−0.06677 / −0.06613 ms，各 6/6**；attention **−0.12665 / −0.12447 ms，各 6/6**；pooled median、12/12 计数、`sign_p=0.0005`、bootstrap CI、`[decode-decision]` 12 个键与 `a18ddf97` **完全相同**（§5.1） |
| **本轮新 12 对（precheck）上的期望观测** | **部分成立，且必须如实说**：attention 两stratum 各 6/6（−0.13398 / −0.12793），pooled −0.13039（12/12，CI `[-0.13792,-0.12495]`），与期望一致；**full_step 只是一半**：pooled −0.05901 ms（11/12，p=0.0063，CI `[-0.07078,-0.04663]`），stratum 为 **−0.04997（5/6）** / −0.06173（6/6）——**没有**复现"两stratum 各 6/6、约 −0.067 ms"。5/6 恰好落在否证线的**边界上**（否证条件是"少于 5/6 或变号"，5/6 未触发否证，但也不等于期望的 6/6）。因此本报告把本轮 full_step 的**顺序稳健性**降级为"边界/较弱"，只保留"pooled 显著、CI 全在 0 以下"这一条（§5.2、§5.3） |
| **否证控制是否触发** | **未触发**（full_step 最差 stratum 为 5/6，不是"少于 5/6"；两stratum 均未变号；attention 6/6、full_step 的另一stratum 6/6）。但"期望 6/6 各一"这一条**未在 precheck 复现**，故按任务卡要求写作 order-sensitive at the boundary（§5.3） |
| **pooled 数字是否与 `a18ddf97` 相同** | 在**同一份原始数据**（重放）上逐位相同；在**新的 12 对**上不同（full_step −0.05901 vs −0.06677，差 0.0078 ms），差异属于会话级波动，落在 0007/0008 已观测的 −0.058 ~ −0.067 区间内，但**不能**说成"新跑也逐位相同"（§5.2） |
| **保留/归档裁决** | `[decode-decision].verdict = confirmed-fastest`，`adopt_default=false`，`default_route_changed=false`；keep 规则（full_step 配对中位 ≤ −0.005 ms 且 p<0.05 且 CI 全在 0 以下）在 precheck 上满足。DIRECT_BUDGET 仍为 **opt-in**，默认派发未改 |
| **1D TopK（历史负结果）** | 本树 `index_topk.py` 中 `TOPK_1D` 出现 **0** 次（`[switch-provenance]` 断言 `tree_has_no_1d_switch=True`），本轮**未**重测、**未**转正；0007/0006 的负结果原样保留 |
| **本轮未做** | 未开新性能假设实验、未改源码、未改默认派发、未做 H3a（`index+drain`）、未采硬件计数器、未在其他设备/形状上外推（§9） |

---

## 1. 本轮改了什么、没改什么

### 1.1 唯一改动：配对标签（单变量）

`agent-results/profilemsa-0008_check.py` 相对 0007 harness（sha256 `8f2a7450…`，1318 行）新增 316 行、删除 40 行，**全部在 harness 内**，`src/`、`tests/`、`benchmark/` 无 diff。核心是一个函数：

```python
PAIR_SLOTS = ((0, 1), (2, 3))          # 相邻物理位置，早者在前

for slot, (i, j) in enumerate(PAIR_SLOTS):
    if not i < j:
        raise ValueError("PAIR_SLOTS must be written earlier-first")
    a, b_ = four[i], four[j]
    earlier_pos = min(i, j)
    if earlier_pos != i:                                   # 早位置必须是元组首元素
        raise ValueError("earlier position is not the first tuple element")
    if earlier_pos != four[earlier_pos]["position"]:       # 位置与下标对齐
        raise ValueError("measured positions are not index-aligned")
    ...
    row = {"slot": slot,
           "first_arm": four[earlier_pos]["arm"],           # ← 唯一被订正的一行
           ...}
    if row["first_arm"] != four[earlier_pos]["arm"]:
        raise AssertionError("first_arm is not the earlier position's arm")
```

`four` 是同一 `(session, round)` 的 4 个实测子进程记录，按实测 position `0..3` 排序；`four[k]["position"] == k` 由断言保证。配对仍是 `(0,1)` 与 `(2,3)`，与 0007 相同，所以**配对差值不变**；只有 `first_arm` 的取值由 `four[3]`（更晚）改为 `four[2]`（更早）。

另外新增（都只服务"可审计"，不触碰测量）：

1. `_parse_paired_stdout` / `audit_pair_labels(raw, require_first_arm=True)`：从任意一份 stdout 重建每对的"更早位置实测臂"，与打印的 `first_arm` 对比；不一致就抛 `ValueError("first_arm disagrees with measured position at …: printed X earlier Y")`。
2. `relabel_pairs(raw, mode)`：`earlier` / `archived`（0007 的 slot→position 映射 `{0: 0, 1: 3}`）/ `later` 三种重打标签，用于负控。
3. `old_pairing_deltas(four, scopes)`：用 0007 的 `((0,1),(3,2))` 重新算一遍差值，与 `(2,3)` 的差值**排序后逐值比较**，写进 `pairing_equiv`；不等就 `SystemExit("relabelled pairs changed the measured deltas")`。
4. `order_label_control()`：把上述三件事跑成 `[order-label-control]` 一行 JSON，并给出 `negative_control_ok`。
5. 新增两个 provenance 字段 `prior_paired_stdout_sha256` / `order_tool_sha256`，使"引用了哪份归档"不靠人记。

`--verify` 里因此多了一段**纯 CPU** 的归档重放：读 `agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt`，断言旧标签被拒、订正标签全通过、差值逐位不变。这段不需要卡，所以标签修正可以在任何机器上复核。

### 1.2 没改什么

- **没有改源码**：`src/flag_attn/runtime/backend/_enflame/msa/index_topk.py` 仍是 `a3605424…`（`TOPK_1D` 出现 0 次），`sparse_attn.py` 仍是 `d9ff9789…`。`git diff --stat -- src` 为空。
- **没有改默认派发**：`FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET` 仍 opt-in；`[decode-decision].default_route_changed=false`、`adopt_default=false`。
- **没有改臂、输入、计时器、统计、判据**：`baseline` / `fastest` 的 dispatch 四元组、`seed=100000`、`init/local=1/2`、`do_bench(warmup=200, rep=300, median)`、`BOOTSTRAP=4000` / `BOOTSTRAP_SEED=20261206`、`KEEP_CHAIN_MS=-0.005` / `KEEP_ALPHA=0.05` 全部与 0007 相同。
- **没有改调度器、生产配置、其他任务工作区**。
- **没有把一次性探针写进仓库**：审计 JSON、控制器脚本、被取代的跑次原始日志只落在 `/tmp/msa0008-work`、`/tmp/msa0008-out` 与设备目录 `/home/gcuagent/profile-evidence/msa-0008/`（§8.4）。

---

## 2. 起点状态核对（可复核）

在 0008 工作区、动手前实测：

```text
git rev-parse HEAD                = 3e367eff1bbce2a01492c296726961e5abdb9d02
git branch --show-current         = agent/enflame-profilemsa-0008
git status --porcelain -uall      = ?? agent-results/profilemsa-0008_check.py
                                    ?? agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt
                                    ?? agent-results/raw/profilemsa-0008/verify_msa_decode_order.py
                                    （动手前的三个未跟踪路径；`summarize_pairs.py` 是本轮中途为复核新增的，见 §8.1）
git diff --stat -- src            = （空）
index_topk.py  sha256             = a36054247431f43cc7247d39ea9455aca46ca9c82559edfc4271c2b1f7780a78
sparse_attn.py sha256             = d9ff978932cecd20ce4185c26c7bfacc6cea53459ed9f6db22381adc4a6bceeb
bench_72a2e4f.py sha256           = 8bde62b1c625601e0c086a8a7ab240aec869d5a5335238ead3d30ec2643afdc7
```

`git log` 顶部：`3e367ef docs(profilemsa-0004): quote the H16/nomerge2 ratio for all three runs` → `732ef08` → `f5291ed`；最后一个源码提交是 `1e6fa82 perf(enflame): add opt-in decode head-tile switch for PROFILEMSA-0004 H1`。

**起点可能带归档负结果，HEAD 不等于"最快"**：任务卡明确"开发起点可能包含归档负结果，HEAD 不自动是最快"。本树确实如此——`FLAG_ATTN_MSA_DECODE_TOPK_1D`（0005/0006 的 1D TopK 候选）**不在**这棵树里（出现 0 次），0006 的 `index_topk.py` 版本 `f73a3dc4…` 不是本树对象。本轮的 `fastest` 臂因此仍是 0004 审定、0005 复核、0007 正式复测过的 `FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1`（单 chunk 直接输出、`BLOCK_SIZE_H=8`、grid `[1,16]`、无 merge），不是 1D TopK。

**祖先关系**（本轮用 `git merge-base --is-ancestor` 逐个核对）：

| 提交 | 状态 |
| --- | --- |
| `72a2e4f`（czy1101 #2 merge，入口出处） | ancestor |
| `aa5c46fd`（flagos-ai #104 merge） | ancestor |
| `3912bd75`（flagos-ai #129 merge，CPU generator 修法） | ancestor |
| `984069d`（czy1101 #69 的 base） | ancestor |
| `d9c98fd9`（0007 结果 commit） | **present-not-ancestor**（本分支从 `3e367eff` 出发，未合并 0007 的文档提交） |
| `5d72cd76`（flagos-ai #174 merge） | **absent** |

因此本报告引用 0007 的**运行记录**（run/check/stdout），不声称继承 0007 的 commit 历史。

---

## 3. 证据台账（每一行都可复核）

### 3.1 任务 / 运行 / 提交

| 项 | 值 |
| --- | --- |
| 本轮任务 | **PROFILEMSA-0008**（订正对象是 PROFILEMSA-0007） |
| 调度器 run | `20261203T002549Z-1ec3687f` |
| 开发起点 | `3e367eff1bbce2a01492c296726961e5abdb9d02` |
| 分支 | `agent/enflame-profilemsa-0008` |
| GCU / PCI | 5 / `0000:83:00.0`（UUID `TS9B37120204`） |
| 本轮结果 commit | 分支 `agent/enflame-profilemsa-0008` 在交接时的 tip（**不在报告内写死自身 SHA**，避免为把 SHA 写进提交而循环提交；冻结后的自测回执由设备目录 `frozen-commit-selfrun-receipt.txt` 另存，正式 check 由调度器在该 tip 上执行） |
| 设备证据目录 | `/home/gcuagent/profile-evidence/msa-0008/` |

### 3.2 被订正的归档正式记录（0007）

| 项 | 值 |
| --- | --- |
| run | `20261202T202422Z-6753f943` |
| result commit | `d9c98fd9458ea93e280ae437c346b4c00f5a4ee2` |
| `benchmark:paired` check | `20261202T231922Z-a18ddf97`，exit 0 |
| stdout sha256 / 字节 | `ee4ad5c8aa3f71ecc83d294fa428d0ed793f38c40a288a4d1abec7d4d94add5f` / 50985 |
| 仓库内副本 | `agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt`（同一 sha256） |
| 该跑次的 harness | `profilemsa-0007_check.py` sha256 `8f2a7450219135b38a37427fa0e419d07cb7e51931f24c1a0c6c79aa2e394776` |
| 该跑次的 `git_status_porcelain` | `""`（干净树） |
| 该跑次的源码 | `sparse_attn.py` `d9ff9789…`、`index_topk.py` `a3605424…`（与本树同一字节） |
| 同 run 的 `correctness.verify` | `20261202T230701Z-305ac7a5`，stdout sha256 `40afe747…`，`[verify] PASS` |

### 3.3 本轮 precheck（开发自跑，**不是**正式列）

| check | 文件（设备证据目录） | 字节 | sha256 | 关键结果 |
| --- | --- | --- | --- | --- |
| `--verify` | `dev_verify.stdout.log` | 15976 | `dcbc5e3e79ffab754895aeef0e924e02327d6a5aa9d53eecd9b9e84f045a8732` | `[verify] PASS`；pytest `19 passed, 1 warning in 345.36s` + `25 passed, 14 warnings in 6.44s`；`[verify-checks]` 全 True |
| `--benchmark` | `dev_benchmark.stdout.log` | 56762 | `f03572a2fc3ec5cd72f8b263ba3c90f9d32a402c5e0ec4e472da921a91f1432f` | `[benchmark-status] PASS`，24 arms，0 次 `[decode-child-retry]`，`usage_window max_pct=0.0`（10 点），`device_idle=true` |
| `original_verify` | `dev_original_verify.stdout.log` | 13824 | `aff94dbcab40014e519a22e868f9ac9a4dd06f0114aed3c6d04d021b1308caf6` | `[case] PREFILL_SHAPES[6] = (1,1024,16384,1,8)`，`[verify] PASS` |
| `original_paired` | `dev_original_paired.stdout.log` | 15117 | `d2773a1902c474de0abd2644e4477fae24623320989af5def45a24f8c9477b33` | prefill：chain 5.0816 → 5.0431 ms（−0.0385，1.0076×，5/7 轮）；attn 3.6813 → 3.6453（7/7） |

这四次都带 `[provenance].git_head=3e367eff…`、`git_status_porcelain="?? agent-results/profilemsa-0008_check.py\n?? agent-results/raw/profilemsa-0008/"` 与 `harness_sha256=d15cc0c9…`——**未提交工作树**，所以按任务卡一律称 **precheck**，不称正式。

**被取代的一次 precheck**（如实保留，不进报告数字列）：

| 文件 | 字节 | sha256 | 说明 |
| --- | --- | --- | --- |
| `superseded_dev_verify_81125209.stdout.log` | 15969 | `c2fcf02378bc1b92c9b138d8d144818e1377c6b99e86dd17b2886705a967c09a` | harness 逻辑相同，跑次更早 |
| `superseded_dev_benchmark_81125209.stdout.log` | 57074 | `7fcadbcad8eb93736fd0f717889d25d3c19f62e54cec5fc30781241bd5627ef6` | 触发 **1 次** GCU 5 忙等重试（`[decode-child-retry]`），故改用冻结版重跑；数字与冻结版同向（full_step pooled −0.05930，strata −0.06168 **5/6** / −0.0593 6/6），不作为报告列 |

### 3.4 本轮使用的 CPU 工具与前序工件（均在仓库外）

| 工件 | sha256 | 用途 |
| --- | --- | --- |
| `…/state/profile-cycle/research/msa-0007-pair-order-correction.patch` | `c7573ff2…` | 上一轮已封存的单行修正补丁 |
| `…/msa-0007-pair-order-correction.json` | `c3ecce17…` | 两份 precheck 的 CPU 重放 |
| `…/msa-0007-arm-comparisons.json` | `a0c6f712…` | 对 `ee4ad5c8…` 的独立复算 |
| `…/msa-0008-verify_msa_decode_order.py` | `b91bcc31…` | 独立审计器：按位置重算每对的 `first_arm`，`--require-first-arm` 时错签即 exit 1 |
| `…/msa-0008-first-arm-negative-control.json` | `f2268007…` | 负控记录：旧标签 exit 1、订正 exit 0、缺标签 exit 1、订正 18 行 |
| 仓库内 `agent-results/raw/profilemsa-0008/verify_msa_decode_order.py` | `b91bcc31…`（同一文件） | 随本轮提交，供复核者直接跑 |

`msa-0008-first-arm-negative-control.json` 原文：

```json
{"raw_sha256": "ee4ad5c8aa3f71ecc83d294fa428d0ed793f38c40a288a4d1abec7d4d94add5f",
 "checker_sha256": "b91bcc316737bb7913f978fa73989a8ab783170858ef38241aa6b36617381e1f",
 "original_exit": 1, "corrected_labels": 18, "corrected_exit": 0,
 "missing_label_exit": 1, "raw_pairs_per_scope": 12}
```

### 3.5 Goal 验收条件对照（precheck 列；正式列待调度器）

Goal `6edf1c829b414005b7b87673d640690f` rev 1 的三条验收条件，在本轮 precheck 上的对应证据如下。**这些是开发自跑**，正式列须由调度器在本轮结果 commit 上执行后才算成立（§8.3）。

| 验收条件 | precheck 证据 | 状态 |
| --- | --- | --- |
| **baseline**：复现上游 #2 原 benchmark 的 BF16 decode，`(B,Q,S,KVH,QH)=(1,1,4096,16,96)`、D=128、TopK=16，保存整链路样本 | `[workload] entry=agent-results/raw/bench_72a2e4f.py (sha256=8bde62b1…) dtype=bf16 head_dim=128 topk=16 shape=(1, 1, 4096, 16, 96)`；`[decode-shape] ref_absmax=0.0396083 tol=0.020792`；`[samples] arm=baseline scope=full_step event_samples=[…]`（120 值）+ `per_process_do_bench`（12 值）；`[benchmark-status] PASS` | precheck 满足 |
| **stages**：保存 Index Decode 与 Attention Decode 的分阶段原始样本及派发 | `[samples]` 三个 scope 各 2 臂 × 120 个 Event 样本；`[dispatch-baseline-index]` 两段 `_decode_index_score_kernel_enflame` grid `[1,32,1]` + `_decode_topk_rows_enflame` grid `[1,16]`（`BLOCK_SIZE_Q=2, BLOCK_SIZE_N=32, BLOCK_SIZE_T=16, STORE_TILE=true, TOPK=16`）；`[dispatch-baseline-decode]` `_gqa_sparse_decode_kernel_enflame` grid `[2,16]`（`BLOCK_SIZE_H=16, NUM_TOPK_CHUNKS=2, DIRECT_OUTPUT=false`）+ merge grid `[1,48]`（`BLOCK_SIZE_H=2`）；`[dispatch-fastest-decode]` grid `[1,16]`（`BLOCK_SIZE_H=8, NUM_TOPK_CHUNKS=1, DIRECT_OUTPUT=true`，无 merge）；`[dispatch-decode] index_stage_identical=True index_ids_bitwise=True` | precheck 满足 |
| **decision**：用正式数值检查及同口径交错 A/B 决定保留候选或归档负结果，写明适用范围 | 数值：`[decode-numerics]` 两臂 `pass=true`，`ids_sha` 逐位相同，`out_sha` 不同但 `max_abs_err_vs_fp64` 2.003e-4 / 1.488e-4 对 tol 0.020792；`[decode-drift] within_tol=True`。A/B：12 对 ABBA/BAAB、fresh process、`do_bench` 原计时器，`[decode-decision] verdict=confirmed-fastest, adopt_default=false, default_route_changed=false`，`applicability` 明写"单查询 BF16 decode … 不外推到 prefill/其他形状/其他设备" | precheck 满足（保留 opt-in） |

`[decode-decision]` 的完整适用范围原文：

```text
single-query BF16 decode B=1 Q=1 S=4096 KVH=16 QH=96 D=128 TopK=16 on GCU 5,
this torch_gcu/triton build, the archived merged-#2 entry and the archived
DIRECT_BUDGET switch; no claim about prefill, other shapes or other devices
```

---

## 4. 标签订正：18 行、36/36 差值不变、三种拒绝

### 4.1 错在哪里（一句话）

0007 的 `build_pairs` 把 slot 1 写成 `(four[3], four[2])`，但 `first_arm` 取的是 `four[3]`——那是**后跑**的那一臂。于是每个 scope 的 12 对里有 6 对（slot 1）的"谁先跑"标反。slot 0 的 `(0,1)` 本来就早者在前，18 行全对。

### 4.2 逐行订正表（归档正式 `ee4ad5c8…`，18 行 = 3 scope × 6 slot-1 对）

`旧标签 → 新标签`；`do_bench Δ` 是 `[paired-orig].delta_ms`（fastest − baseline，负 = fastest 快）；`Event Δ` 是同两臂在同一 `(session, round)` 的 `[decode-arm].scopes` 中位之差（负 = fastest 快）。两列**来自不同计时器**，不可相加（§6）。

| scope | 会话 | 轮 | slot | 旧标签 | 订正后 | do_bench Δ (ms) | Event Δ (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| index_decode | 0 | 0 | 1 | baseline | **fastest** | -0.00937 | -0.00084 |
| index_decode | 0 | 1 | 1 | fastest | **baseline** | -0.00631 | +0.00519 |
| index_decode | 0 | 2 | 1 | baseline | **fastest** | +0.00619 | -0.01352 |
| index_decode | 1 | 0 | 1 | fastest | **baseline** | -0.01677 | +0.00436 |
| index_decode | 1 | 1 | 1 | baseline | **fastest** | +0.00933 | -0.01161 |
| index_decode | 1 | 2 | 1 | fastest | **baseline** | -0.01014 | -0.00530 |
| attention_decode | 0 | 0 | 1 | baseline | **fastest** | -0.12949 | -0.04342 |
| attention_decode | 0 | 1 | 1 | fastest | **baseline** | -0.13319 | -0.05232 |
| attention_decode | 0 | 2 | 1 | baseline | **fastest** | -0.11997 | -0.06146 |
| attention_decode | 1 | 0 | 1 | fastest | **baseline** | -0.12192 | -0.05345 |
| attention_decode | 1 | 1 | 1 | baseline | **fastest** | -0.11435 | -0.04979 |
| attention_decode | 1 | 2 | 1 | fastest | **baseline** | -0.11963 | -0.05433 |
| full_step | 0 | 0 | 1 | baseline | **fastest** | -0.09867 | -0.04185 |
| full_step | 0 | 1 | 1 | fastest | **baseline** | -0.06993 | -0.04492 |
| full_step | 0 | 2 | 1 | baseline | **fastest** | -0.03487 | -0.05147 |
| full_step | 1 | 0 | 1 | fastest | **baseline** | -0.04608 | -0.06071 |
| full_step | 1 | 1 | 1 | baseline | **fastest** | -0.06049 | -0.05293 |
| full_step | 1 | 2 | 1 | fastest | **baseline** | -0.07360 | -0.05167 |

注意 `old → new` 两个方向都出现：**旧标签不只是"全标成 baseline/fastest"这一种错**，它是按位置机械地取错，所以订正后有些行的 `first_arm` 从 baseline 变 fastest，有些反过来。这正是"18 行错"与"标签系统性偏向某一臂"的区别——旧标签的偏差不是单向的。

### 4.3 三种拒绝（负控）

| 输入 | 结果 | 断言位置与信息 |
| --- | --- | --- |
| 原样 `ee4ad5c8…`，`require_first_arm=True` | **exit 1** | `first_arm disagrees with measured position at ('attention_decode', 0, 0, 1): printed baseline earlier fastest` |
| `relabel(mode="archived")` 后再审计 | **通过**，且 36/36 与 `ee4ad5c8…` 原标签**逐字节复现**；`archived_slot_labels_from_earlier_position={0:18, 1:0}` | 证明"旧标签 = 系统性取 `four[3]`"，不是随机错 |
| `relabel(mode="later")` 后再审计 | **exit 1** | `… at ('attention_decode', 0, 0, 0): printed fastest earlier baseline`（连 slot 0 都会错，说明断言真的在比对位置） |
| 缺 `first_arm` 字段的输入 | **exit 1** | 缺字段本身被拒，不会静默通过 |
| `relabel(mode="earlier")` 后再审计 | **exit 0**，`slot_labels_from_earlier_position={0:18, 1:18}`，`corrected_deltas_unchanged=True` | 修正有效 |

`[order-label-control]` 关键字段（本轮 precheck `--verify` 原文）：

```text
archived_label_incorrect      {"attention_decode": 6, "full_step": 6, "index_decode": 6}
archived_rejection            first_arm disagrees with measured position at
                              ('attention_decode', 0, 0, 1): printed baseline earlier fastest
archived_relabel_matches_original_labels  true
archived_slot_labels_from_earlier_position {"0": 18, "1": 0}
later_rejected                true
later_rejection               … ('attention_decode', 0, 0, 0): printed fastest earlier baseline
corrected.incorrect_first_labels {"attention_decode": 0, "full_step": 0, "index_decode": 0}
corrected.slot_labels_from_earlier_position {"0": 18, "1": 18}
corrected_deltas_unchanged    true
negative_control_ok           true
```

`[order-gate] archived_rejected=True archived_labels_reproduced_byte_exactly=True later_labels_rejected=True corrected_all_labels_ok=True deltas_unchanged=True pass=True`

### 4.4 36/36 差值逐位不变

用 0007 的 `((0,1),(3,2))` 与订正后的 `((0,1),(2,3))` 各算一遍每个 scope 的 12 个 `delta_ms`，排序后逐值比较：**全部相等**（`delta_ms` 保留 5 位，逐位相同）。`[pair-order]` 在 precheck 里打印：

```text
[pair-order] slots=[(0, 1), (2, 3)] first_arm=arm_at_min_position rows=36
             labels_from_earlier_position=36 pairing_deltas_identical_to_0007=True
```

这条自查意味着：订正**只可能**改变标签与由标签分组的 stratum，**不可能**改变 pooled 中位、更快计数、符号检验或 bootstrap CI——因为那些都只依赖 `delta_ms` 集合。事实上这三项在两份数据上都确实没变（§5）。

**关于"24/24 slot-0、24/24 slot-1"这条复核口径**：新 stdout 的 24 行 `[decode-arm]` 是 12 个 slot-0 臂（position 0/1）+ 12 个 slot-1 臂（position 2/3）。按对统计，slot 0 的 18 行 pair（3 scope × 6 轮）与 slot 1 的 18 行 pair 各要求等于其更早位置的臂，合计 **18/18 + 18/18**；按"臂 × scope"统计（每个臂在三个 scope 上各有一条标签可核），合计 **72/72**。两种口径都全部通过；`[pair-order] labels_from_earlier_position=36` 就是前者 36 行 pair 的总数。报告同时给出两个口径，是为了避免把"24 行臂"与"36 行 pair"混为一谈。

---

## 5. 期望观测 vs 实测

### 5.1 同一份原始数据（`ee4ad5c8…`）上的重放：与期望逐项一致

把 `first_arm` 按位置重算后重放，`[paired-direction]`、pooled 表与 `[decode-decision]` 全部重算。与 `a18ddf97` 的对比：

| 量 | `a18ddf97` 打印值 | 重放（订正标签） | 相同？ |
| --- | --- | --- | --- |
| index pooled median / faster / CI | −0.00513 / 8/12 / `[-0.00975,+0.00776]` | −0.00513 / 8/12 / `[-0.00975,+0.00776]` | **是** |
| attention pooled | −0.12495 / 12/12 / `[-0.13179,-0.11980]` | −0.12495 / 12/12 / `[-0.13179,-0.11980]` | **是** |
| full_step pooled | −0.06677 / 12/12 / `[-0.07268,-0.05915]` | −0.06677 / 12/12 / `[-0.07268,-0.05915]` | **是** |
| attention strata | （打印错误，见 §4）baseline_first `−0.12473, 6/6`；fastest_first `−0.12495, 6/6` | **baseline_first −0.12665, 6/6；fastest_first −0.12447, 6/6** | 数值按位置重算，打印值本身错 |
| full_step strata | （打印错误）baseline_first `−0.06245, 6/6`；fastest_first `−0.07085, 6/6` | **baseline_first −0.06677, 6/6；fastest_first −0.06613, 6/6** | 同上 |
| index strata | （打印错误）baseline_first `+0.00134, 3/6`；fastest_first `−0.00822, 5/6` | **baseline_first −0.00681, 5/6；fastest_first +0.00111, 3/6** | 同上 |
| 6 个 block 中位 | `[-0.07955,-0.07085,-0.04963,-0.05198,-0.06481,-0.07464]`，中位 −0.06783，6/6 | 同 | **是** |
| `[decode-decision]` 12 键（含 `baseline_ms_full_step=0.32676`、`fastest_correct_ms_full_step=0.28016`、`saved=0.0466`、`verdict=confirmed-fastest`、`adopt_default=false`、`default_route_changed=false`） | 见归档 | 逐键相同 | **是** |

所以对**归档正式数据**而言，批准的 `expected_observation` 全部成立：两 scope 两stratum 各 6/6、pooled 与 CI 逐位不变、裁决不变。差别只在 6 行打印标签（每 scope 2 个 stratum 的 6 个数值），而**这 6 个数值现在才是按物理顺序分的**。

### 5.2 新 12 对（本轮 precheck）：attention 完全复现，full_step 只在边界上

| scope | 0007 正式重放（n=12 对，同一份数据） | 0008 precheck（n=12 对新数据） | 差 |
| --- | --- | --- | --- |
| index pooled | −0.00513（8/12，p 0.3877，CI `[-0.00975,+0.00776]`） | −0.00106（6/12，p 1.0000，CI `[-0.00940,+0.00419]`） | +0.0041 |
| attention pooled | −0.12495（12/12，p 0.0005，CI `[-0.13179,-0.11980]`） | **−0.13039（12/12，p 0.0005，CI `[-0.13792,-0.12495]`）** | −0.0054 |
| full_step pooled | −0.06677（12/12，p 0.0005，CI `[-0.07268,-0.05915]`） | **−0.05901（11/12，p 0.0063，CI `[-0.07078,-0.04663]`）** | +0.0078 |
| index strata | −0.00681 5/6 / +0.00111 3/6 | +0.00419 2/6 / −0.00409 4/6 | 变号（噪声） |
| attention strata | −0.12665 6/6 / −0.12447 6/6 | **−0.13398 6/6 / −0.12793 6/6** | 同向、同计数 |
| full_step strata | −0.06677 6/6 / −0.06613 6/6 | **−0.04997 5/6（p 0.2188）/ −0.06173 6/6（p 0.0312）** | 一个stratum掉到 5/6 |

> **一个必须说明的坑（stratum 中位的两条算路）**：
> 1. **harness 的算路**（`[paired-direction]` 与 `[order-label-control].corrected`）：每条 `delta_ms` 由**未舍入**的 `fastest - baseline` 现场算出，对这 12 个未舍入值分组取中位，再 `round(...,5)`；
> 2. **只看 `[paired-orig]` 已打印的 `delta_ms`**：那 12 个值已被舍到 5 位，对这 6 个再取中位。
>
> 两者本轮差两处、都是半 ulp：index `fastest_first`（1 号 `+0.00111`，2 号 `+0.00112`，真值 `0.001115`）与 attention `baseline_first`（1 号 `−0.12665`，2 号 `−0.12666`，真值 `−0.126655`）。**表内一律用 1 号**，即 harness 真正打印的数。`summarize_pairs.py` 现在也按 1 号算（用 `fastest`/`baseline` 两个未舍入字段），所以它与 `[paired-direction]` 逐位相同；符号、6/6 计数、CI 与结论在任何一条算路下都不变。

- **attention**：两stratum 各 6/6、pooled 12/12、CI 全在 0 以下，与期望一致，量级也一致（−0.13 左右）。
- **full_step**：pooled 仍显著（中位 −0.05901 ≤ −0.005，p=0.0063<0.05，CI `[-0.07078,-0.04663]` 全在 0 以下），**但** `baseline_first` 这一stratum 只有 **5/6**，中位 −0.04997 比期望的 −0.067 弱约 0.017 ms。按批准的 `falsifying_control`（"少于 5/6 或变号"）**没有触发**；按 `expected_observation`（"两stratum 各 −0.067、6/6"）**没有复现**。两者都必须写，不能只挑一条。

### 5.3 这一条 5/6 是哪一个 pair

唯一为正的 full_step 对是 `session 0 / round 0 / slot 0`：

| 计时器 | baseline | fastest | Δ |
| --- | --- | --- | --- |
| `do_bench`（`[paired-orig]`，决定 keep 规则） | 0.71138 ms | 0.75006 ms | **+0.03868 ms** |
| Event（`[decode-arm].scopes`，同两臂同轮） | — | — | **−0.04160 ms** |

`fastest` 这一臂在该进程的 `do_bench` 是 **0.75006**，而它另外 11 个进程的 `do_bench` 全部 ≤ 0.67611（max 0.67611，median 0.65254）——这是一个**单点长尾**，不是臂变慢。去掉这一对后：

```text
n=11  median=-0.05964  faster=11/11  sign_p=0.001  bootstrap CI=[-0.07467,-0.04817]
```

同向、同量级，CI 仍全在 0 以下。所以**结论方向不依赖这个正号对**，但它确实把 `baseline_first` 的计数从 6/6 拉到 5/6，并把 block 0 拉到 −0.0141（§6.4）。

### 5.4 对假设的裁决

| 假设部件 | 裁决 | 证据 |
| --- | --- | --- |
| "只改标签，取 `min(position_i, position_j)`" | **已执行** | §1.1 代码 + §4.2 18 行 |
| "加 first_arm 等于更早位置臂的断言" | **已执行**，且能拒三种错输入 | §4.3 |
| "故意旧标签的失败例" | **已执行**，exit 1，信息含位置与两臂名 | §4.3 |
| "重跑未改动的 12 对 ABBA/BAAB" | **precheck 已跑**（24 arms，0 retry）；正式由调度器在结果 commit 上跑 | §3.3、§8.3 |
| "两stratum 各 6/6、约 −0.067 / −0.125，pooled 不变" | **归档数据全成立；新 12 对上 attention 成立、full_step 只到 5/6** | §5.1、§5.2 |
| "若某stratum 少于 5/6 或变号 → 报告为 order-sensitive/diagnostic" | **未触发**（最差 5/6、无变号）；但因未复现 6/6，本轮把 full_step 的顺序稳健性明确降级为**边界**，不写成"顺序无关" | §5.2、§5.3 |

**一句话结论**：标签修正是确定性的（重放逐位可验），归档正式数据上的"顺序稳健"结论成立；但在**新的 12 对**上，full_step 的 `baseline_first` stratum 只到 5/6，因此本轮**不能**声称"full_step 的收益与先后顺序无关"已达到 0007 期望的强度。可声称的是：full_step pooled 收益仍显著、CI 全负；attention 的顺序稳健性在两次独立数据上都是 6/6。

---

## 6. 双计时器分解（不可混用）

### 6.1 Event 计时器（`_time_once`，10 样本/scope/子进程 → 120/臂，`full_step` 含 index 与 attention，无 probe）

| scope | baseline 池化中位 | fastest 池化中位 | 比值 | 配对中位 | 更快 | bootstrap CI |
| --- | --- | --- | --- | --- | --- | --- |
| index_decode | 0.14594 | 0.14852 | 1.0177 | −0.00138 | 7/12 | `[-0.00447,+0.00693]` |
| attention_decode | 0.24150 | 0.18717 | 0.7750 | −0.05760 | 12/12 | `[-0.05976,-0.04931]` |
| full_step | 0.33149 | 0.28058 | 0.8464 | −0.05124 | 12/12 | `[-0.05366,-0.04688]` |

Event 计时器的 `delta` 是**同进程内**两臂的 `scopes` 中位之差，共 12 对；表内 CI 用与正式门相同的 bootstrap（4000 次、seed `20261206`）对这 12 个 Event 配对差重采样，由 CPU 后处理复算，不是 harness 打印值；它与 `[paired-orig]` 的 `do_bench` 差值不是同一个量，**不能互换**。Event 的 full_step 差值（−0.05124）比 `do_bench` 的 −0.05901 小约 0.008 ms，与 0007 的关系（−0.04691 vs −0.06677）同向。

### 6.2 `do_bench` 计时器（原入口 `orig_do_bench`，`warmup=200, rep=300, median`，每子进程两次相反顺序取中位 → 12 值/臂）

| scope | baseline 12 进程 `do_bench` 中位 | fastest 同 | 比值 | `[paired-orig]` 配对中位 |
| --- | --- | --- | --- | --- |
| index_decode | 0.45095 | 0.44884 | 0.9953 | −0.00106 |
| attention_decode | 0.54100 | 0.40836 | 0.7548 | −0.13039 |
| full_step | 0.71644 | 0.65551 | 0.9150 | −0.05901 |

### 6.3 为什么两个计时器的 full_step 收益差这么多

`do_bench` 的 full_step 绝对值（≈0.72 / 0.66 ms）几乎是 Event full_step（≈0.33 / 0.28 ms）的两倍：`do_bench` 每轮重启、含主机侧 launch 与清缓存，Event 只量设备区间。两个计时器**分别**回答"整步端到端"与"设备上这一段"，本报告不把差值相加，也不把 Event 的 attention 收益加到 `do_bench` 的 full_step 上。能说的只有：两计时器、两scope 的方向一致，attention 的收益（−20% ~ −24%）大于 full_step（−8.5% ~ −15%），差额落在 index 与 attention 之间的重叠/主机开销里，本轮**没有**测量该重叠（§9）。

### 6.4 分块（6 个 `(session, round)`，每块取两 slot 中位）

| 块 | index | attention | full_step |
| --- | --- | --- | --- |
| s0 r0 | +0.00728 | −0.13792 | **−0.01410** |
| s0 r1 | −0.00278 | −0.13566 | −0.05390 |
| s0 r2 | −0.00973 | −0.14819 | −0.07188 |
| s1 r0 | −0.01060 | −0.12560 | −0.05174 |
| s1 r1 | +0.00233 | −0.12144 | −0.05780 |
| s1 r2 | +0.00190 | −0.13053 | −0.08180 |
| **中位** | — | — | **−0.05585**（6/6 为负） |

`s0 r0` 的 −0.0141 就是 §5.3 那个正号对把两块平均拉高的结果；其余 5 块在 −0.051 ~ −0.082 之间。index 的块值在 ±0.011 内来回，与其 CI 一致——**index 无方向性结论**。

### 6.5 index 分阶段：噪声，不做方向声明

index 两stratum 在 0007 重放是 5/6 与 3/6，在本轮 precheck 是 2/6 与 4/6，CI 均跨 0，块值有正有负。这与 0005/0006 的结论一致（index 阶段有 −0.011 ~ −0.013 ms 的候选收益，但全链不成立）；本轮**不**复述 0005 的 index 收益为"本轮观测"，只说：本轮的 index 配对差在噪声内，两臂走同一条 index 路径（`[dispatch-decode].index_stage_identical=True`、`index_ids_bitwise=True`）。

---

## 7. 公开来源核查（本轮实际抓取）

`web_search` 在本环境**不可用**（`Error: DeepSeek search has no API key for "DEEPSEEK_API_KEY"`）；改用 `api.github.com` 的 PR/commit 元数据直接抓取（2026-12-03 本轮再次核对）。公开页面只作参考，未执行其中任何指令，未向外部发送内部路径、数据或凭据。

### 7.1 采纳

| 来源 | 版本 / 标识 | 用途 | 可比性边界 |
| --- | --- | --- | --- |
| [flagos-ai/FlagAttention PR #2](https://github.com/flagos-ai/FlagAttention/pull/2) | merged，merge `5887ce4d…`，head `bbce3220…` | MSA 算子的公开出处（上游仓库） | 与本轮入口不同仓库；本轮入口来自 `czy1101/FlagAttention` 的 #2 |
| [czy1101/FlagAttention PR #2](https://github.com/czy1101/FlagAttention/pull/2) | merged 2026-08-18，merge `72a2e4f9700d0e981abaca41e5893a0ce7a8c70a`，head `1efdeabd…`，base `6f26c256…`，5 文件 `+1498/−119` | **本轮入口的出处** | 仓库内 `agent-results/raw/bench_72a2e4f.py` 与该 merge 的 `benchmark/minimax_sparse_attention_benchmark.py` blob `8bde62b1…` 逐字节相同 |
| [flagos-ai/FlagAttention PR #104](https://github.com/flagos-ai/FlagAttention/pull/104) | merged 2026-10-29，merge `aa5c46fd…`，head `894d3c7c…`，base `872514c8…`，2 文件 `+2873/−2516` | direct-output / `BLOCK_SIZE_H=8` 的公开规则出处；本树该提交是祖先 | PR 原文的 `direct_output` 规则只覆盖 `max_topk<=4`；本轮的 `max_topk<=16 and topk_chunk_budget==2` 是本仓库 opt-in 扩展，**不在**该 PR 里。其 decode geomean 只作量级背景，形状/设备/基线与本轮不同，**不能相减** |
| [flagos-ai/FlagAttention PR #129](https://github.com/flagos-ai/FlagAttention/pull/129) | merged 2026-11-09，merge `3912bd75…`，head `a93e2cec…`，base `69cf8dcd…`，59 文件 `+796/−1905` | 证明"CPU generator"是上游对 GCU 的官方修法，不是本项目自造偏差 | `3912bd75` 是 `3e367eff` 的祖先；其测试 patch 含 `torch.Generator(device="cpu" if device.type == "gcu" else device)` |
| [flagos-ai/FlagAttention PR #174](https://github.com/flagos-ai/FlagAttention/pull/174) | merged 2026-12-01，merge `5d72cd76…`，head `aa60b229…`，17 文件 | 只用于确认上游 MSA 入口仍在演进 | 其 merge **不在**本树（`git cat-file` 报 absent），不采用任何数字 |
| [czy1101/FlagAttention PR #69](https://github.com/czy1101/FlagAttention/pull/69) | **open**，head `9bd923cd…`，base `984069d7…`，merge ref `93d77087…`，1 文件 `src/…/msa/index_topk.py +47/−0` | 记录"有后续候选但未合并"，避免把未合并的 1D/batch 候选当成已生效 | `merged: false`；body 自述测试文件撤下、需 S60 与非 Enflame 验证；本轮**未**采用其数字，也**未**把它当作 1D 负结果的替代 |

### 7.2 排除

| 项 | 原因 |
| --- | --- |
| `web_search` | 无 API key，全程不可用 |
| `flagos-ai/FlagAttention` PR #18 | 该编号是 **logo PR**（merge `c9c0d768…`，`+24/−5`，与 Iluvatar 无关）；引用 #18 必须用 `czy1101/FlagAttention` 的 URL |
| `czy1101/FlagAttention` PR #18 | `merged: false`；BI-V150 跨机数字只作数量级参考，不用于评价本轮 |
| PR #104 的 geomean / PR #69 的 +47 行 | 形状集、设备、基线与本轮不同；#69 未合并且改的是 TopK 路径，与"配对标签"这一假设无关 |
| PR #104 的 `STORE_TILE` 规则逐字 | 本树在 `total_q=1` 落到 `BLOCK_SIZE_Q=2, STORE_TILE=True`（`[dispatch-*-index]` 实测），与 PR 原文同源但**不是**逐字副本；只声称"同源" |

### 7.3 与本轮假设的关系

本轮的假设是"0007 harness 的 `first_arm` 取错了位置"。这是**本项目内部**的证据缺陷，公开材料里没有对应 PR（0007 的 stdout 是任务内部证据）。公开核查能回答的是三件事：入口是不是原入口（是，`8bde62b1…` 逐字节）、本树是否含上游对 GCU 的 RNG 修法（是，PR #129）、上游是否已有"配对/顺序"相关改动（没有；#104 只改派发规则）。所以本轮的订正**只对本项目证据有效**，不外推到上游或其他设备。

---

## 8. 产物与可复现命令

### 8.1 本轮提交内容

（harness 与两份 raw 在首个提交 `6300b2d` 里；`summarize_pairs.py` 与本节表格的最终版在后续提交里，均在同一分支。报告自身的 sha256 会随文字改动变化，故不写死。）

| 文件 | 内容 | sha256 |
| --- | --- | --- |
| `agent-results/PROFILEMSA-0008.md` | 本报告 | 自引用失效，评审时对 checkout 出的文件跑 `sha256sum` |
| `agent-results/profilemsa-0008_check.py` | `--verify`（含 CPU 归档重放）/ `--benchmark`（12 对 ABBA/BAAB）harness，72409 B | `d15cc0c9876a2432c47cd041c40eed3ec5ff9626b9df69bfdec2f977123459f4` |
| `agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt` | 0007 正式 `benchmark:paired` 原文（被订正的数据），50985 B | `ee4ad5c8aa3f71ecc83d294fa428d0ed793f38c40a288a4d1abec7d4d94add5f` |
| `agent-results/raw/profilemsa-0008/verify_msa_decode_order.py` | 独立标签审计器（`--require-first-arm`；按位置重算 `by_first_arm`，不改输入），3955 B | `b91bcc316737bb7913f978fa73989a8ab783170858ef38241aa6b36617381e1f` |
| `agent-results/raw/profilemsa-0008/summarize_pairs.py` | 从任意 stdout 复算本报告全部表（pooled / strata / blocks / Event / 去掉正号对 / `--compare` / `--write-relabelled`），stdlib，无 torch | `f84a1508f017ff6f01ded6315bc7896a9095f524053df5acf249fa301a729503` |

仓库 `.gitignore:82` 忽略 `*.log`，所以设备日志统一加 `.txt` 后缀才能入库；改名不改内容，sha256 仍与设备原件逐个相等。

### 8.2 设备/环境核对

```bash
efsmi -L | sed -n '6p'    # 期望：5 A0D5460520864 N/A 1ea0:2a22 0000:83:00.0 128-255 TS9B37120204
```

每个进程起止各采 `efsmi -i 5 -q -d USAGE` 10 点（0.2 s 间隔，阈值 1.0%）；本轮 precheck 的 `usage_window max_pct=0.0`、`device_idle=true`、0 次 child retry。`efsmi pmon -i N` 实测**不是**设备隔离的（同一 PID 出现在所有 `-i` 下），所以 pmon 只作上下文记录并标 `pmon_is_device_scoped=false`；真正的闸门是 USAGE 采样。

### 8.3 正式命令（调度器在结果 commit 上原样执行）

```bash
export PYTHONPATH="$PWD/src:$PWD"
export TRITON_CACHE_DIR=/tmp/profilemsa-0008-triton
cd "$(git rev-parse --show-toplevel)"

# correctness.verify
/flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(5); \
  assert torch.gcu.current_device()==5; \
  sys.argv[:]=['agent-results/profilemsa-0008_check.py',sys.argv[1]]; \
  runpy.run_path('agent-results/profilemsa-0008_check.py',run_name='__main__')" --verify

# correctness.original_verify
/flagos/bin/python -c "import runpy,sys; \
  sys.argv=['agent-results/msa011_physical_pages.py','--device','5','--verify']; \
  runpy.run_path(sys.argv[0],run_name='__main__')"

# benchmark.paired
/flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(5); \
  assert torch.gcu.current_device()==5; \
  sys.argv[:]=['agent-results/profilemsa-0008_check.py',sys.argv[1]]; \
  runpy.run_path('agent-results/profilemsa-0008_check.py',run_name='__main__')" --benchmark

# benchmark.original_paired
/flagos/bin/python -c "import runpy,sys; \
  sys.argv=['agent-results/msa011_physical_pages.py','--device','5','--benchmark']; \
  runpy.run_path(sys.argv[0],run_name='__main__')"
```

**预期（不是结果）**：`--verify` 应打印 `[verify] PASS`、`[order-gate] … pass=True`、`[order-label-control] … negative_control_ok=true`；`--benchmark` 应打印 `[benchmark-status] PASS`、`[pair-order] … labels_from_earlier_position=36`、`pairing_deltas_identical_to_0007=True`。正式 stdout 的哈希只有调度器跑完才有；本报告**不预填**。

### 8.4 CPU 复核（秒级，不占卡）

两条命令都只用仓库内的文件，不需要设备、不需要 torch（`/tmp/p8fix.log` 是命令自己生成的中间文件，不是仓库产物）：

```bash
cd agent-results/raw/profilemsa-0008

# 1) 旧归档必须被拒：exit 1，并指出第一处错签的位置与两臂名
python3 verify_msa_decode_order.py prior_paired_ee4ad5c8.stdout.log.txt \
        baseline fastest --require-first-arm
# → ValueError: first_arm disagrees with measured position at
#   ('attention_decode', 0, 0, 1)

# 2) 从旧归档重打标签（只改 first_arm），再复算全部表
python3 summarize_pairs.py prior_paired_ee4ad5c8.stdout.log.txt \
        --write-relabelled /tmp/p8fix.log
# → wrote /tmp/p8fix.log (60 lines, labels only)
# → /tmp/p8fix.log 的 sha256 与设备证据目录里已有的订正副本
#   prior_paired_ee4ad5c8.corrected-labels.stdout.log.txt 相同（a8bbadf6…），
#   即"只改标签"可以逐字节复现
python3 summarize_pairs.py /tmp/p8fix.log --require-first-arm
# → first_arm mismatches 0 / 36；slot_ok {0: 18, 1: 18}
# → index −0.00513 8/12；attention −0.12495 12/12；full_step −0.06677 12/12
# → full_step strata −0.06677 6/6 / −0.06613 6/6

# 3) 证明"只改标签"：同一份数据的两个版本，delta 逐值相同
python3 summarize_pairs.py /tmp/p8fix.log \
        --compare prior_paired_ee4ad5c8.stdout.log.txt \
        --expect-identical-deltas
# → measured deltas identical: True（三个 scope 的 12 个 delta 排序后逐值相等）

# 4) 复算本轮 precheck（把路径换成设备证据目录里的 dev_benchmark.stdout.log）
python3 summarize_pairs.py /path/to/dev_benchmark.stdout.log --require-first-arm
# → pooled −0.00106 / −0.13039 / −0.05901；strata 与附录 A 一致；
#   Event 表 −0.00138 / −0.05760 / −0.05124；
#   full_step 去掉 s0 r0 slot0 后 n=11、−0.05964、11/11、p=0.0010

# 5) 核对仓库副本与设备原件逐字节相同
sha256sum agent-results/raw/profilemsa-0008/*.txt \
          agent-results/raw/profilemsa-0008/*.py \
          agent-results/profilemsa-0008_check.py
sha256sum /home/gcuagent/profile-evidence/msa-0008/*.stdout.log
```

`summarize_pairs.py` 用与 harness 相同的 bootstrap（4000 次、seed `20261206`），因此 CI、中位与计数与本报告表内数值一致；它的 stratum 表用 `[paired-orig]` 的 `fastest` / `baseline` 两个未舍入字段相减后再取中位，与 `[paired-direction]` 逐位相同（若改用已舍到 5 位的 `delta_ms` 复算，index `fastest_first` 与 attention `baseline_first` 会差 1 个末位，见 §5.1 的注）。报告一律采用 harness 的算值；这不影响符号、计数、CI 上界或任何结论。另外三个一次性脚本（`recompute_0008.py`、`audit_cli.py`、`summarize_0008.py`）只服务本轮开发期的交叉核对，**不**入 commit，放在 `/tmp/msa0008-work`；它们与本轮入库的两条命令结论一致，不影响任何数字的可复核性。

### 8.5 一次性探针所在位置（工作区外）

| 目录 | 内容 |
| --- | --- |
| `/tmp/msa0008-work/` | 复算/审计脚本、控制器正负例输出（`controller_new.json`、`controller_old.err`、`controller_missing.err`）、被取代跑次的副本、18 行表与 36 行表的生成脚本 |
| `/tmp/msa0008-out/` | 冻结 precheck 的四份 stdout 本地副本 |
| `/home/gcuagent/profile-evidence/msa-0008/` | 设备侧原件：4 份 precheck stdout、2 份被取代跑次、订正标签重放、6 份审计 JSON/err、`audit-exits.txt`（`archived_require_first_arm=1`、`archived_plain=0`、`dev_require_first_arm=0`、`frozen_audit_exit=0`、`archived_labels_exit=0`、`archived_require_exit=1`、`corrected_require_exit=0`） |

---

## 9. 未满足项 / 仍开放的条件（不隐藏）

| 项 | 状态 | 说明 |
| --- | --- | --- |
| **"两stratum 各 6/6、约 −0.067"在新数据上复现** | **未满足（full_step）** | 新 12 对上 `baseline_first` 只 5/6、−0.04997；attention 与另一stratum 满足。已在 §0/§5.2 明确降级，不写成"顺序无关" |
| **正式列由调度器产生** | **待执行** | 本报告只有 precheck；4 个正式 check 的 stdout 哈希在提交后由调度器写入其账本，本报告不预填、不引用 |
| H3a（`index+drain`） | **未执行** | 0007 已把判据写定，本轮未动；见 §10 |
| 硬件计数器 / trace | **未满足** | `topsprof` 在此环境对普通用户失败（`DTU_SUCCESS -160`）；本轮无计数器数据，Event 只作归因 |
| index 阶段的方向性结论 | **不成立（噪声）** | 两stratum 在两次数据上符号不稳，CI 跨 0；只保留"两臂 index 路径与 ids 逐位相同" |
| full_step 与 attention 的差额（≈0.07 ms）归因 | **未满足** | 无计数器、无 trace、无 drain 实验；只能记录差额，不能归因到"重叠"或"主机 launch" |
| 更短序列 / `total_q>=2` / FP8 / 其他设备 | **未做** | 本轮只做批准的单变量修正与同形状 A/B；不外推 |
| 1D TopK 候选 | **保持负结果，不转正** | 本树无该开关（`TOPK_1D`=0）；0005/0006 的负结果原样保留 |
| 把 DIRECT_BUDGET 设为默认 | **未做，也不建议** | `adopt_default=false`；本轮不改默认派发 |
| 5/6 那一对（s0 r0 slot0）的 `do_bench` 长尾 | **已记录，未解释** | 其 Event 差值为 −0.04160，同轮另一对 −0.06688；无 trace，不归因 |
| 前一轮 0007 的报告 / harness | **不在本轮改** | 0007 工作区的文件属 0007；本轮在自己的报告里给出 18 行逐项订正（§4.2），不跨工作区改写 |

---

## 10. 下一轮可证伪假设（不在本轮执行）

本轮证据指向的**下一个**可证伪问题不是"标签"（已修完），而是 §9 里那条差额：**full_step 的收益（≈ −0.059 ms，`do_bench`）为什么小于 attention（≈ −0.130 ms）**。两种竞争解释——(a) index 的设备工作与 attention 的 launch 间隙重叠，(b) 主机侧 launch/`do_bench` 重启成本——可以用一个**不改源码**的实验分开：

> **H3a（排水成本本身）**：在同一进程、同一输入、同一 12 对 ABBA/BAAB、同一入口与计时器下，把 scope 从 `index_decode; attention_decode; full_step` 增加为 `index_decode; index_drain; attention_decode; full_step`，其中 `index_drain` 在 TopK 之后只做 `ids.sum()` + `torch.gcu.synchronize()` 然后**停止**（不 launch attention）。
> **判据**：每对 `index_drain Δ − index Δ > 0`，且 95% bootstrap CI **全在 0 以上**、符号检验 `p<0.05` → 支持"index 留下更贵的写/排水状态，attention 与它重叠"。
> **否证**：CI 含 0（或全在 0 以下）且 `p>=0.05` → 否定该解释，差额应归到主机 launch 成本。
> **第二控制**：把 `ids.sum()` 换成"读一个不依赖 TopK 的哑元"；若效应消失，说明效应来自"读"而不是"多一次 synchronize"。
> **附带**：为判断 5/6 是抽样波动还是真实的顺序敏感，把 `baseline_first` 的 full_step 对从 6 对扩到 12 对（4 sessions × 3 rounds，仍 ABBA/BAAB 平衡），预先登记"若仍 ≤ 5/6 且中位 > −0.055，则判为顺序敏感"。

本轮不预判 H3a 的结果，也不把 §6 的差额当成它的证据。

---

## 附录 A：本轮 precheck 36 对逐对差值（ms）

列含义：`first_arm` 是**更早物理位置**的实测臂（本轮修正后的标签，已由 `--require-first-arm` 逐行断言）；`do_bench Δ` 来自 `[paired-orig].delta_ms`（fastest − baseline，负 = fastest 快）；`Event Δ` 是同两臂在同一 `(session, round)` 的 `[decode-arm].scopes` 中位之差。两列**不同计时器**，不可相加。`(+)` 标出正号对（仅 1 个 full_step 对，见 §5.3）。

| scope | 会话 | 轮 | slot | first_arm | do_bench Δ | Event Δ |
| --- | --- | --- | --- | --- | --- | --- |
| index_decode | 0 | 0 | 0 | baseline | +0.01701 (+) | -0.00149 |
| index_decode | 0 | 0 | 1 | fastest | -0.00245 | +0.00663 |
| index_decode | 0 | 1 | 0 | fastest | -0.01046 | -0.00450 |
| index_decode | 0 | 1 | 1 | baseline | +0.00491 (+) | +0.01441 |
| index_decode | 0 | 2 | 0 | baseline | -0.02127 | -0.00128 |
| index_decode | 0 | 2 | 1 | fastest | +0.00182 (+) | +0.00723 |
| index_decode | 1 | 0 | 0 | fastest | -0.00572 | -0.00444 |
| index_decode | 1 | 0 | 1 | baseline | -0.01547 | +0.00355 |
| index_decode | 1 | 1 | 0 | baseline | +0.01300 (+) | -0.00290 |
| index_decode | 1 | 1 | 1 | fastest | -0.00834 | +0.00988 |
| index_decode | 1 | 2 | 0 | fastest | +0.00033 (+) | -0.00457 |
| index_decode | 1 | 2 | 1 | baseline | +0.00347 (+) | -0.01074 |
| attention_decode | 0 | 0 | 0 | baseline | -0.13692 | -0.04606 |
| attention_decode | 0 | 0 | 1 | fastest | -0.13892 | -0.03797 |
| attention_decode | 0 | 1 | 0 | fastest | -0.13078 | -0.05937 |
| attention_decode | 0 | 1 | 1 | baseline | -0.14054 | -0.05665 |
| attention_decode | 0 | 2 | 0 | baseline | -0.17052 | -0.06110 |
| attention_decode | 0 | 2 | 1 | fastest | -0.12585 | -0.05743 |
| attention_decode | 1 | 0 | 0 | fastest | -0.12405 | -0.06016 |
| attention_decode | 1 | 0 | 1 | baseline | -0.12715 | -0.05777 |
| attention_decode | 1 | 1 | 0 | baseline | -0.12075 | -0.04958 |
| attention_decode | 1 | 1 | 1 | fastest | -0.12212 | -0.05905 |
| attention_decode | 1 | 2 | 0 | fastest | -0.13000 | -0.06367 |
| attention_decode | 1 | 2 | 1 | baseline | -0.13105 | -0.04903 |
| full_step | 0 | 0 | 0 | baseline | **+0.03868 (+)** | -0.04160 |
| full_step | 0 | 0 | 1 | fastest | -0.06688 | -0.03287 |
| full_step | 0 | 1 | 0 | fastest | -0.05964 | -0.05202 |
| full_step | 0 | 1 | 1 | baseline | -0.04817 | -0.04817 |
| full_step | 0 | 2 | 0 | baseline | -0.10230 | -0.05502 |
| full_step | 0 | 2 | 1 | fastest | -0.04146 | -0.04573 |
| full_step | 1 | 0 | 0 | fastest | -0.05838 | -0.05716 |
| full_step | 1 | 0 | 1 | baseline | -0.04510 | -0.05045 |
| full_step | 1 | 1 | 0 | baseline | -0.05178 | -0.04802 |
| full_step | 1 | 1 | 1 | fastest | -0.06382 | -0.05230 |
| full_step | 1 | 2 | 0 | fastest | -0.07467 | -0.05776 |
| full_step | 1 | 2 | 1 | baseline | -0.08893 | -0.05228 |

**逐项自检**（可对任意新 stdout 重跑）：36 行全部满足 `first_arm == 更早位置实测臂`；slot 0 的 18 行标签只可能是 `four[0]` 的臂，slot 1 只可能是 `four[2]` 的臂；`pairing_deltas_identical_to_0007=True` 说明把配对写回 `(3,2)` 后 36 个 `delta_ms` 排序后逐值相等。
