# PROFILEGLA-0003：C200 GLA gate 扫描候选复核 —— 哪些负载有可复现的整链收益

- **设备**：仅 GCU 4，`torch.gcu.set_device(4)`；每次运行由 `efsmi` 核对 `0000:63:00.0`（host `vm-dhrj-gd-zone7-d-s60-48g-1-17`，ZIXIAOC200，42976 MiB，驱动/EFSMI 1.10.6）。所用进程一律 `taskset -c 128-159`。
- **开发起点 / A/B 对照 SHA**：`090b87f9856d851963fa9177494a27f36c3d465c`（归档的 PROFILEGLA-0002）。分支 `agent/enflame-profilegla-0003`。
- **固定工作量**：BF16 `B/T/H/K/V = 2/2048/16/512/512`，`initial_state` FP32，`output_final_state=True`，`chunk_size=64`；输入为 FP64 `seed=42` 生成后量化，`g = logsigmoid(rand)`，`h0/dht` 保持 FP32。
- **结论一句话**：C200 上 GLA 整链的可复现收益**不在 attention kernel 里，而在调用方的损失收尾**——`(o*do).sum() + (ht*dht).sum()` 这两个 67M/8.4M 元素的逐元素乘加在 eager 下要 **140.4 ms**，单趟 Triton 归约只要 **1.27 ms**；作为**选装**开关（默认关闭）替换后，整步 **283.6 → 135.3 ms（0.477×，−52.3%）**，3 轮 × 每侧每轮 5 样本（每侧共 15 个）逐轮同向，七个公开张量**逐位相同**。gate 扫描类候选（融合状态扫描）在同口径 2×2 里只拿到 **0.967×（−3.3%）**，且本轮官方 A/B 的 36 个 cell 里 5 个变慢、全部是 fp32——**不建议作为默认准入**。

---

## 1. 口径与可复现性

| 项 | 值 |
| --- | --- |
| 整步闭包 | `chunk_gla(...)` + `(o*do).sum() + (ht*dht).sum()` + `backward()`（与 `gla008_case.py` 的 `full_fwd_bwd` 同源） |
| 计时 | `torch.gcu.Event`；预热 2 次；**判决用的计时区间内无任何探针**（无 `JITFunction.run` 包装、无 profiler、无 clone/读标量） |
| 统计 | 3 轮 × 每轮每侧 5 样本（每侧共 15 个），**逐样本交替左右顺序**（偶数轮 eager 先、奇数轮 fused 先），报原始样本、逐轮比值、合并中位 |
| 正确性 | 七个张量逐位比较 + 独立 FP64 参考（见 §3） |
| 设备核验 | 每进程 `efsmi -q -d PCIE --json-format` 断言 `63:00.0`，不匹配直接非零退出 |

所有进程 `PYTHONPATH=$PWD/src:$PWD:/opt/flagtree`，`TRITON_F32_DEFAULT=ieee`。host 为共享机（load average 全程 ~25–34），因此**所有结论都建立在"同进程、逐样本交替"的配对上**，不跨进程比较绝对值。

**不可复现项（如实标注）**：本机无 TopsProf/DTU 权限、无硬件计数器，因此**没有** HBM 事务计数、**没有** L2 命中率、**没有** 指令级 stall 归因。下文量值全部来自 device Event、`memory_allocated` 峰值与 `JITFunction.run` 计数。

**本轮唯一变量**：`FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE`（`...FLA.gla.epilogue.FUSED_EPILOGUE_ENABLED`），默认 `0`。关闭时 `epilogue.dot_sum(x, y)` 的字面实现就是 `(x * y).sum()`，因此**仅仅 import 这个模块不会改变任何结果**（§3.1 有断言）。

---

## 2. 起点复核：PROFILEGLA-0002 的 hold 项已修正

reviewer 要求"不改动 0002 的计时、只修文字"。§5 的缺陷与其处理：

| 项 | 处理 |
| --- | --- |
| §5 "前向 11957.5 / 整步 35639.3 / ~139×" | **标注为不可复现并作废**。该组数字在 worktree 与 `/tmp` 全量原始文件中**无任何对应记录**，也无已提交脚本能复现。0002 的 §5 已改为"无可引用的量值"，并指向唯一有原始文件的整步数字（默认路径 245.2 ms，`profilegla-0002-stage-attribution.jsonl`） |
| §5 的 216 行 A/B 表 | **由已提交的 304 行块重算**，不引旧文数字。见 §5.2 |
| 官方 gate 的口径 | 明确写入：`correctness.matrix` 与 `benchmark.full_call_ab` 调用时 `FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN` **未设置（默认 0）**，故 gate 量到的是 **fallback vs 默认并行**，不是融合 vs 对照 |
| §5 SHA 指针 | 由 `689f449` 改为本轮实际对照 `090b87f` |
| §7/§9 的仓库归属 | 已按上游 API 逐一核对改正（见 §7） |

**证据链缺陷（0002 §6.1 指出，本轮修复）**：`agent-results/raw/gla008_ab_full.jsonl` 是**只追加**的共享文件——多棵树、多轮运行都往里 append，因此"文件里的 304 行属于哪次运行"无法自证。本轮做法：

1. 把**已提交**的 304 行存档为 `agent-results/raw/gla008_ab_full.committed304.jsonl`（sha256 `ca695c26…896b67`），此后只读；
2. 本轮官方 A/B 追加进同一文件后，**按字节校验前 304 行与原块完全一致**，再把第 305 行起的 304 行**切出**为 `agent-results/raw/profilegla-0003-ab-official.jsonl`；
3. 用 `git checkout` 把被 append 的受跟踪文件恢复到提交状态（sha256 复核仍为 `ca695c26…`）。

于是"哪 304 行属于本轮"有了字节级证据，而不再靠 `meta.jsonl` 的一句自述。

---

## 3. 单变量实验：单趟归约的前向收尾

### 3.1 设计

被替换的对象是调用方在 `chunk_gla` 之后、`backward()` 之前的那一行 `(o*do).sum() + (ht*dht).sum()`。它的问题是**两步**：先 `o*do` 生成 67M 元素的 BF16 中间张量写回 HBM，再读回来求和。单趟归约把二者合一：

```python
@triton.jit
def _dot_reduce_kernel(x_ptr, y_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(part_ptr + pid, tl.sum(x * y))
```

`part.sum()` 在 host 侧收尾（grid 只有 512/128 个 partial，可忽略）；`_FusedDotSum` 的 backward 按 `grad*y`、`grad*x` 回传，**反向路径的数学与 eager 完全一致**，只是不做融合（本轮批准范围是 **forward-only**，反向保持原样）。

默认值选择有实测依据：`block ∈ {2048…65536} × warps ∈ {1,2,4,8}` 共 24 组全扫（§4.1），`65536/1` 的 pair 中位 **1.019 ms** 最小；`131072/1` 触发 `OutOfResources`（local memory 1572480 > 1572352），`131072/2` 为 1.111 ms，收益 0.09 ms 不值得占满 local memory，故默认取 **65536 / num_warps=1**。

### 3.2 判决（stage A：整步，同进程交替）

| 侧 | 15 个原始样本（ms） | 中位 |
| --- | --- | --- |
| eager（对照） | 283.6, 264.0, 281.9, 266.5, 286.6, 290.2, 285.4, 275.3, 299.4, 274.9, 286.0, 279.0, 293.1, 274.4, 289.8 | **283.633** |
| fused（实验） | 135.1, 134.3, 134.9, 146.5, 138.9, 138.6, 135.3, 134.9, 139.7, 136.1, 135.5, 135.2, 135.1, 134.9, 138.5 | **135.329** |

- 比值 **0.4771**（−52.3%）；逐轮比值 **0.4792 / 0.4769 / 0.4729**，三轮全部同向，极差仅 0.6 个百分点。
- 逐样本看，fused 的 15 个样本**全部**小于 eager 的**每一个**样本（fused 最大 146.5 < eager 最小 264.0），不依赖中位数技巧。
- 预登记假设是"290.9→~217.7 ms（0.748×）"。**实测比预期更省**：实际降到 0.477×，因为原型阶段（`profilegla-0002-epilogue-prototype.jsonl`）测的 217.7 ms 里仍包含一段未优化的收尾；本轮把 grid 从 2048 提到 65536 后收尾本身降到 1.3 ms。
- 判据复核：两次归约分别 0.650 / 0.419 ms，**远低于 45 ms 上限**；整步降幅 52.3%，**远超 20% 下限**；七个张量逐位相同（§3.3）。**假设成立。**

### 3.3 正确性：七个张量逐位 + 独立 FP64 参考

同一份输入、同一进程，仅切换开关：

| 张量 | dtype | 元素数 | 结论 |
| --- | --- | --- | --- |
| `o` | bf16 | 33,554,432 | 逐位相同 |
| `ht` | fp32 | 8,388,608 | 逐位相同 |
| `dq` | bf16 | 33,554,432 | 逐位相同 |
| `dk` | bf16 | 33,554,432 | 逐位相同 |
| `dv` | bf16 | 33,554,432 | 逐位相同 |
| `dg` | bf16 | 33,554,432 | 逐位相同 |
| `dh0` | fp32 | 8,388,608 | 逐位相同 |

梯度逐位相同的**原因**是可解释的：反向由 loss 的标量梯度播种，而本轮的闭包把 loss 的 seed 固定为 1（`sum()` 的梯度恒为 1），所以**归约的求和顺序不影响任何梯度**；被替换的只是前向标量的计算方式。这一点必须讲清楚，否则"逐位相同"看起来像巧合。

**损失标量本身并不逐位相同**，且**不能**用相对误差 `|Δ|/|s|` 判它：

- 同一份输入，**两次 eager 运行**给出 `71031.3359` 与 `71543.3359`（差 0.72%）。67M 个有符号乘积之和的量级是 7e4，而 `Σ|x·y|` 是 **2.04e8**，即条件数 ~3000；eager 自己的求和顺序（分块 + 树形）就不稳定，任何"逐位相同"的要求在 eager 内部都无法满足。
- 因此改用 **L1 相对误差** `|s − s64| / Σ|x·y|`：fused **2.51e-06**，落在 eager 自身的漂移范围内；对 FP64 参考，fused 甚至**更准**（`o`：7.63e-07 vs eager 1.81e-06；`ht`：5.54e-11 vs 1.52e-10），因为单趟归约在 FP32 里累加、没有先量化成 BF16 中间张量。

> 这一条是本轮**修正过的判据**。第一版 `--verify` 用 `|Δ|/|s| < 1e-5` 判 loss，先后两次跑出 `rel=0` 和 `rel=7.2e-03`——不是代码变了，而是 eager 自己每次都不一样。把判据换成 L1 相对误差后，同一份代码稳定通过。原始失败记录保留在会话中，未删。

### 3.4 时间省在哪里（stage B 归因）

| 阶段 | eager ms | fused ms | 比值 |
| --- | --- | --- | --- |
| forward（`chunk_gla`） | 16.374 | 17.932 | 1.095 |
| 收尾 `dot_sum(o, do)` | 89.199 | 0.650 | 0.007 |
| 收尾 `dot_sum(ht, dht)` | 45.096 | 0.419 | 0.009 |
| 收尾合计 | 140.372 | 1.273 | 0.009 |
| backward（含收尾的反向） | 149.136 | 121.278 | 0.813 |
| 状态阶段（`chunk_fwd_h`） | 9.777 | 9.853 | 1.008 |

**forward 的 1.095 是噪声，不是回归**：前向路径在本轮**一行未改**（`epilogue.py` 不被 `chunk_gla` 引用，只在调用方显式调用 `dot_sum` 时生效）。同一脚本前一次运行该行是 `ratio=0.9992`，本轮 1.095，两次都落在 host 抖动范围内；不据此宣称任何前向变化。同理状态阶段的 1.008 也是噪声。

**backward 的 0.813 需要单独解释**，因为它看起来像"反向也被加速了"，而本轮明确是 forward-only。三步排查：

1. **kernel 数完全相同**：`JITFunction.run` 计数，eager 与 fused 各 9 次 launch，且 9 个 kernel 名**逐一同名**（cumsum、local_state、2× fwd_state_scan_fp32、bwd_local_state、2× bwd_state_scan_fp32、dv、dA、intra、inter）。
2. **不是 allocator 残留**：在 eager 收尾之后插 `empty_cache()` 再计时反向，得 146.794 ms，与不插的 146.706 ms 无差别——排除"eager 的 134 MB 临时张量把缓存打碎"这一解释。
3. **差距确实在收尾自己的反向分支**：把两侧的收尾都换成 `o.sum() + ht.sum()`（**图结构完全相同、无 67M 归约**），反向降到 **49.898 ms，两侧一致**。也就是说 attention 的反向在两种模式下都是 ~50 ms，剩下的 ~97 ms（eager）/ ~66 ms（fused）都是收尾的反向：eager 要真正物化 `grad*y`、`grad*x` 两个 67M 张量，fused 的 backward 虽未融合但省掉了中间乘积的往返。

因此整链 −148.3 ms 的构成是：**收尾前向 −139.1 ms**（140.372→1.273）＋ **收尾反向 −31.0 ms**（实测差），attention 的前向与反向**均未改变**。这个拆分比"整步快了 52%"更诚实，也说明了为什么收益不能归给任何 attention kernel。

---

## 4. 复核已有候选：哪些负载有可复现的整链收益

### 4.1 归约几何扫描（24 + 4 组，原始样本全部落盘）

`o` 为 67M bf16、`ht` 为 8.4M fp32；eager 对照 `o` **104.994 ms**、`ht` **59.864 ms**。节选（完整 28 行见 `profilegla-0003-probes.jsonl`）：

| block | warps | `o` ms | `ht` ms | 合计 ms |
| --- | --- | --- | --- | --- |
| 2048 | 4 | 12.009 | 3.499 | 15.508 |
| 8192 | 4 | 3.669 | 1.115 | 4.783 |
| 16384 | 1 | 1.228 | 0.486 | 1.714 |
| 32768 | 1 | 0.753 | 0.408 | 1.161 |
| **65536** | **1** | **0.620** | **0.398** | **1.019** |
| 65536 | 2 | 0.727 | 0.403 | 1.130 |
| 65536 | 4 | 0.900 | 0.449 | 1.350 |
| 131072 | 2 | 0.681 | 0.430 | 1.111 |
| 131072 | 1 | — | — | `OutOfResources`（local memory 1572480 > 1572352） |

规律清晰：`warps` 越大越差（同一 block 下 8 warps 约是 1 warp 的 2.7–3 倍），`block` 越大越好直到 65536 触顶；`131072/2` 与 `65536/1` 差 0.09 ms，在噪声内。

### 4.2 2×2：{默认派发, 融合状态扫描} × {eager 收尾, 融合收尾}

这是本轮"最快实现"问题的**直接**问法——同一 SHA、同一进程、同一份张量、逐样本交替：

| 组合 | 中位 ms | min | max | 相对 base |
| --- | --- | --- | --- | --- |
| base（默认并行 + eager 收尾） | 296.035 | 275.454 | 336.277 | 1.0000 |
| state（融合状态扫描 + eager 收尾） | 286.393 | 274.197 | 312.764 | **0.9674** |
| epi（默认并行 + 融合收尾） | 151.820 | 143.940 | 164.444 | **0.5128** |
| both（两者都开） | 141.392 | 134.322 | 146.764 | **0.4776** |

逐轮 `state/base` = 0.9021 / 1.0380 / 0.9964——**一轮赢、一轮输、一轮平**，合并 0.967。相比之下 `epi/base` = 0.4816 / 0.5439 / 0.4931，三轮全部同向且幅度一致。

**结论**：融合状态扫描的整链收益**不可复现**（3 轮里 2 轮在噪声内，中位 −3.3%，与 0002 自己记录的"整步只稳定拿到约 2%"一致）；收尾融合的收益**可复现**（三轮同向、−49%，且 −139.1 ms 有阶段级归因）。`both` 只比 `epi` 好 0.93×，且这点差异小于 host 抖动——**不应**把两者叠加宣称为 0.478× 的复合收益。

### 4.3 官方 A/B：36 个 cell 的整链收益分布

`benchmark.full_call_ab`（`agent-results/scripts/gla007_dtype_ab.py`，`--rounds 3 --samples 5`）本轮**在本 SHA 上重跑**，rc=0，wall 2984.9 s，216 个 steady 行：**31/36** 个 cell 的默认并行快于 fallback，pooled 中位 **0.4278**（最好 0.0919、最差 1.7144）；per-round 口径 32/36，中位 0.4185。

变慢的 5 个 cell **全部是 fp32**：32×64 g0.1 = 1.714、32×64 g10 = 1.008、64×64 g1.0 = 1.148、96×128 g0.1 = 1.041、256×64 g0.1 = 1.528。与归档"fp32 不默认准入"一致，**本轮不扩 fp32 准入、不扩 fp16 形状**。

---

## 5. 决策

| 候选 | 同口径量值 | 正确性 | 决策 |
| --- | --- | --- | --- |
| **单趟归约收尾（本轮新增）** | 整步 **0.477×**（−52.3%），三轮同向；收尾 **140.372→1.273 ms** | 七张量逐位相同；FP64 L1 误差比 eager 更小 | **保留为选装开关**（默认关）。不进默认路径：它改的是调用方代码而非 kernel，是否使用应由调用方决定 |
| 融合状态扫描（0002 候选） | 2×2 里 **0.967×**（−3.3%），逐轮 0.902/1.038/0.996 | 0002 已验证七张量逐位相同 | **不提升为默认**；维持 opt-in。整链收益不可复现，只有状态阶段自身的 9.8→5.0 ms 是稳的 |
| fp32 默认准入 | 5/36 个 fp32 cell 变慢（最多 1.714×） | — | **不扩** |
| fp16 形状扩展 | 非白名单形状整步 30–47 ms，无收益 | — | **不扩** |

**本轮交付的"最快且正确"实现**（固定主测形状，同设备同口径）：入口 `flag_attn.chunk_gla` + 调用方 `epilogue.dot_sum`，SHA `090b87f` + 本轮 `gla/epilogue.py`，派发参数 `BT=64`、state tiles `BK=128/BV=256`、`num_warps=1, num_stages=1`、`N_CHUNKS=32`、grid `(4,2,32)`、反向 fp32 分组 `BK=64/BV=256/CHUNKS_PER_LAUNCH=16`；归约 `BLOCK=65536, num_warps=1`。

---

## 6. 复现

```bash
cd /workspace/agent-workspaces/gla-dtype-finalize-4/.cache/profile-workspaces/profilegla-0003-c96c54731b-r1
export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee

# 正确性门（非零退出即失败；含真实 pytest 21 项）
taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0003_check.py --verify

# 配对 A/B（3 轮 × 5 样本，逐样本交替；写 JSON 并打印全量原始样本）
taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0003_check.py --benchmark \
    --out agent-results/raw/profilegla-0003-benchmark.json

# 归因探针（几何扫描 / 2×2 / kernel 计数 / 反向归因）
taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0003_probe.py \
    --out agent-results/raw/profilegla-0003-probes.jsonl --samples 9

# 报告表格全部由原始文件重算，不手抄
/flagos/bin/python agent-results/profilegla-0003_report_tables.py
```

调度器的两条正式检查：

```bash
/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py','tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"
/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py
```

本轮实测：前者 **33 passed in 776.31 s**（原文见 `agent-results/raw/profilegla-0003-correctness-matrix.txt`）；后者 **rc=0, wall 2984.9 s, 216 steady rows**（原文见 `agent-results/raw/profilegla-0003-ab-official.jsonl` 与其 `.meta.jsonl`）。

**原始数据清单**

| 文件 | 内容 |
| --- | --- |
| `raw/profilegla-0003-benchmark.json` | stage A/B 全量样本、逐轮比值、七张量比对、FP64 参考、判据结论 |
| `raw/profilegla-0003-probes.jsonl` | 几何扫描 28 行、2×2 逐轮、kernel 计数、反向归因 |
| `raw/profilegla-0003-verify.txt` | `--verify` 完整 stdout（含 pytest 汇总） |
| `raw/profilegla-0003-correctness-matrix.txt` | 调度器 correctness.matrix 原文 |
| `raw/profilegla-0003-ab-official.jsonl` | 本轮官方 A/B 的 304 行（从共享文件中切出） |
| `raw/gla008_ab_full.committed304.jsonl` | 此前已提交的 304 行，只读存档（sha256 `ca695c26…896b67`） |

---

## 7. 外部对照（仅上下文，跨机/跨形状，不可比）

| 来源 | 状态 | 公开数字 | 为何不可比 |
| --- | --- | --- | --- |
| [czy1101/FlagAttention#68](https://github.com/czy1101/FlagAttention/pull/68) | **open**，head `b0cced8`；改 `_enflame/FLA/chunk_h.py` 与 `gla/chunk.py` | BF16 `(4,2048,16,128,128)`、无初始态、**仅前向**：round-2 仓库 benchmark 4.60194 → **4.25090 ms**（1.083×）；配对复核 4.60426 → 4.25202 ms（7.65%） | K=V=128、B=4、无 h0/ht、仅前向；未合入 |
| [czy1101/FlagAttention#44](https://github.com/czy1101/FlagAttention/pull/44) | **closed、未合入**，head `c87de1a`；Ascend 实现 | Ascend 910B4-1，bf16 `(2,2048,16,512)`：前向 62.548 → **8.509 ms**，前向+反向 241.418 → **31.471 ms** | 不同后端（Ascend vs Enflame），不可跨机比较 |
| [flagos-ai/FlagAttention#68](https://github.com/flagos-ai/FlagAttention/pull/68) | **closed、已合入** | 只改 `.github/workflows/build-{deb,rpm}.yml` 的 `paths` | 与 GLA kernel 无关；0002 曾误引为 Enflame 上下文 |
| [flagos-ai/FlagAttention#44](https://github.com/flagos-ai/FlagAttention/pull/44) | **closed、已合入** | 新增 GDN2 TLE 前向，形状表含 `(2,2048,16,256,512)` | 是 GDN2 且 K=256，算子与 K 均不同 |

> 0002 §7 曾把 Enflame 的 gate 扫描/前向优化误挂在 `flagos-ai#68`（实为 CI 打包）。正确归属是 **`czy1101#68`**（open，`b0cced8`）；GDN2 K=256 是 `flagos-ai#44`；Ascend 是 `czy1101#44`。本轮已在 0002 正文改正。

---

## 8. 未解决与限制

1. **收尾替换需要调用方改一行代码**。本轮没有把它接进 `chunk_gla` 内部，因为 `(o*do).sum()` 属于训练循环而非算子；生产是否采用由调用方决定。默认关闭，import 不改变任何行为。
2. **反向未融合**。批准范围是 forward-only；反向的 `grad*y`/`grad*x` 仍是 eager，仍要物化两个 67M 张量（约 40–70 ms）。若后续要再省这一段，需要单独批准并单独验证——**本轮不宣称这部分**。
3. **loss 标量不可逐位比较**，只能给 L1 相对误差（fused 2.51e-06，eager 自身漂移 0.72%）。任何要求"loss 也逐位相同"的门都会在 eager 内部随机失败。
4. **融合状态扫描的整链收益不可复现**（2×2 三轮里两轮在噪声内）。若后续要复活该候选，应当只声称状态阶段本身的 9.8→5.0 ms，并给出该阶段的独立配对证据，而不是整步倍数。
5. **host 抖动**使单次 `fwd`/`state` 阶段比值在 0.99–1.10 之间跳动；凡未改动的路径，本轮一律按噪声处理，不报收益。
6. **无硬件计数器**，因此"为什么 eager 的逐元素乘加只有 1.7 GB/s"只能从分配量与带宽反推，不能给 stall 级证据。

---

## 9. 提交物

| 文件 | 说明 |
| --- | --- |
| `src/flag_attn/runtime/backend/_enflame/FLA/gla/epilogue.py` | 选装单趟归约（默认关，65536/1，越界回落 eager） |
| `agent-results/profilegla-0003_check.py` | 正式门：`--verify` / `--benchmark` |
| `agent-results/profilegla-0003_probe.py` | 归因探针（几何 / 2×2 / kernel 计数 / 反向归因） |
| `agent-results/profilegla-0003_report_tables.py` | 由原始文件重算本报告全部表格 |
| `agent-results/PROFILEGLA-0002.md` | hold 项文字修正（§5 不可复现标注、304 行重算、gate 口径、SHA、§7 归属） |
| `agent-results/raw/profilegla-0003-*.{json,jsonl,txt}` | 上述原始证据 |

不推送、不提 PR、不合并；未改动其它任务工作区、调度器与生产配置。
