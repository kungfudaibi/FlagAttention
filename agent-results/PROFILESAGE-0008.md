# PROFILESAGE-0008：固定 stage 日志的逐样本复核、`PREFETCH_V` 单变量消融与可比性判定

**任务范围。** 在独立克隆
`/workspace/agent-workspaces/sage-review-fix-5/.cache/profile-workspaces/profilesage-0008-b28563cebb-r1`
（分支 `agent/enflame-profilesage-0008`，开发起点 `77ddda08db76db541c7a8bf710a3334f7bebaeb1`）中，
按公司审查代理批准的两项工作执行：(1) 用固定 0007 stage 日志的**设备事件逐样本**重算阶段占比，
并复核 `quant_only`（1.4956/2.9054/5.7162 ms）；(2) 唯一的单变量消融——
固定 `block_m=512, prefetch_k_next=False`，只把 `PREFETCH_V` 改为 `False`。
本轮不新增其他优化、不改默认路由、不推送/合并。

| 项目 | 值 |
| --- | --- |
| 克隆 | `.../.cache/profile-workspaces/profilesage-0008-b28563cebb-r1` |
| 开发起点 | `77ddda08db76db541c7a8bf710a3334f7bebaeb1`（默认路径零改动） |
| 分支 | `agent/enflame-profilesage-0008` |
| 设备 | **仅 GCU 5**，PCI `0000:83:00.0`，SN `A0D5460520864`，SIP 24，41846 MiB |
| CPU | `taskset -c 160-191`（运行前后各校验一次，未漂移） |
| 栈 | Python 3.12.13 / torch 2.10.0+cpu / torch_gcu 2.10.0+3.7.20260408 / Triton 3.6.0 |
| 正式入口 | `benchmark/test_sage_attention_benchmark.py`，sha256 `2b53a27c1543c151dd6bab2ad6f40f8d1dc24f56cbc3ef20d7ce6288e22f239f`（未修改） |
| 候选源码 | `src/.../sage_attention/attn_qk_int8_per_block.py`，sha256 `0ffa8a7163016e37905361c8fe97609e3a5663ed1fac5a216328f1c94a5d5477`（`+47/−18`，承接 0007） |
| 检查脚本 | `agent-results/profilesage-0008_check.py`，sha256 `5aeb95639e9d9111ce3caaf26aeb9eb948cc51695b418a388e9290ebf0491035` |
| 默认基线 | `77ddda0` 的 `block_m=None → BLOCK_M=128`，`kernel_default` |

GCU 6（`84:00.0`）与 GCU 7（`a3:00.0`）全程未触碰。每个脚本在第一次设备操作前用 `efsmi`
校验 PCI 与序列号，不匹配即退出，**不回退到别的卡**。

---

## 0. 结论摘要

1. **审查提出的两项证据缺口都已闭合，且结论可逐样本复算。** 固定日志（git blob
   `15f23e8…`，文件 sha256 `204fb79d…`，32154 字节）的 9 组 × 20 个真实设备事件重放后，
   `whole_512_pfF` 的 `quant/span` 逐样本中位数为 **36.3155% / 22.9169% / 13.3572%**
   （T=1024/2048/4096），与已发表值逐位一致；`quant_only` 从同一提交的正式 stdout 原始样本
   重算得 **1.4956 / 2.9054 / 5.7162 ms**，也逐位一致。重放**不访问设备**，纯 CPU 可复现。
2. **`host_total` 不能当作单臂时延，边界已被量化。** 同一份日志里 `whole_512_pfF` 的
   `host_total` 中位数为 15.0005 / 51.1152 / 148.5905 ms，而设备事件 span 只有
   3.9212 / 12.3801 / 42.1739 ms；**每个长度都有 19/20 个样本满足
   `host_total > 1.5×span`**。原因是探针在每次 `measured()` 之后还为其他臂排了两次
   未计时的 `plain_step`，下一次主机计时的同步会把这批排队工作算进来。
   因此 `host_total − span` **不能**识别主机开销，本报告只用设备事件做阶段归因。
3. **`quant_only` 与「步内量化括号」是两个不同的量，不能互相替代。** 前者是独立
   `do_bench` 臂（n=301/155/81，T4096 存在 ~7.26 ms 慢模式），后者是同一步内 e0→e1 的
   事件括号（n=20，T2048 存在 2.81↔3.50 ms 双峰）。两者数值接近但不可互换；报告中分列。
4. **PREFETCH_V 消融：预登记的零假设被否定，但预登记的证伪线未触发。**
   `median(512pfF)/median(pvF)` 在三个形状为 **1.0204 / 1.0280 / 1.0293**，
   即关掉 `PREFETCH_V` 反而慢 **2.0% / 2.7% / 2.9%**（逐轮 5/5 同向，轮间极差 ≤0.15%）。
   这超出 1.00±0.02 的零假设带，但**没有**越过 1.03 的证伪线。
   同时 GCUIR 静态计数显示两者的 `memref.dma_wait` **完全相同（26 vs 26）**，
   `dma_start` 也相同（9 vs 9）——所以「关掉 PREFETCH_V 会减少 dma_wait」这一机制解释
   **不被静态证据支持**，2–3% 的差异只能来自调度/重叠，而不是等待次数。
   结论：**保留 `PREFETCH_V=True`**，本轮不采纳新优化。
5. **最快的同设备、同口径、正确性通过的实现仍是 0007 的 `kernel_512_pfF`**
   （`block_m=512, prefetch_k_next=False, prefetch_v=True`），本轮独立复现为
   **2.5814 / 9.6634 / 36.7125 ms**，相对默认 128 宽 tile 快 **1.5094 / 1.4929 / 1.5082 倍**
   （逐轮 5/5 同向；池化口径 1.5099 / 1.4926 / 1.5074）。它与默认路径**逐位相同**。
   但这两个改动**有交互**：`prefetch_k_next=False` 在 128 宽 tile 上是负收益，
   所以 1.5 倍是「512 宽 tile + 关 K 预取」的联合效果，不能单独归因于宽度（见 §6.1）。
6. **`benchmark_comparable=false`（正式标注）。** 原 provider `torch_sdpa` 在本镜像上是
   主机回退：`aten::_to_cpu` → `_scaled_dot_product_flash_attention_for_cpu` → 拷回，
   三个形状都被 profiler 抓到，且 `host_fallback=true`。设备原生 SDPA 基线**不存在**，
   因此本报告**没有任何 host 比值**，所有比值都是 Sage 臂对 Sage 臂。
7. **默认路由零改动。** `block_m=None` 仍解析为 128，默认输出与归档基线 `77ddda0`
   逐位相同（sha256 相同，T1024 与 2049×64 两个形状都验证），42 个仓库测试通过。

---

## 1. 本轮假设与判据（跑数前固定）

| 项 | 内容 |
| --- | --- |
| 主假设（审查给定） | 固定 `block_m=512, prefetch_k_next=False`，只改 `PREFETCH_V=False`，相对现 512pfF 的比值应为 1.00±0.02 |
| 证伪条件 | 比值 **> 1.03**（即 `PREFETCH_V=False` 明显更慢）⇒ 推翻「减少 dma_wait」解释 |
| 次判据 | 3 轮以上交错；本轮用 **5 轮**，奇数轮正序、偶数轮**完全逆序**，逐轮记录执行槽位 |
| 归因判据 | 静态 GCUIR `dma_wait`/`dma_start` 计数是否随开关变化；设备事件 span 是否同向变化 |
| 重放判据 | 固定日志的逐样本 `quant/span` 中位数必须复现 36.3155% / 22.9169% / 13.3572%（容差 2e-4），`quant_only` 必须复现 1.4956 / 2.9054 / 5.7162 ms（容差 0.01 ms） |
| 协议 | 原 benchmark 入口、原 shape、BF16 输出、seed 42、warmup 25 ms、rep 100 ms、中位数统计、`return_mode="all"` 保留全部原始样本 |
| 探针 | `--benchmark` 中**没有**任何 stage 探针；探针只在 `--stages` 单独运行 |

判据写进脚本常量（`PV_BAND=0.02`、`PV_FALSIFY=0.03`、`ROUNDS=5`、
`STAGE_SHARE_TOLERANCE=2e-4`），不是事后挑选。

---

## 2. 外部来源核查（先查后改）

`web_search` 在本环境不可用（`DeepSeek search has no API key for "DEEPSEEK_API_KEY"`），
因此改用公开 GitHub API 直接读取原始元数据与 patch。本轮实际取到：

| 来源 | 版本/编号 | 实际内容 | 是否采用 |
| --- | --- | --- | --- |
| `https://api.github.com/repos/czy1101/FlagAttention/pulls/72` | PR #72，state=`open`，`merged_at=null`，head `123e2058dd8910e7a9732de2f163a9e4d40f4571`，base `984069d7e0e57791f3ffcbe2639fff1f10905423`，updated `2026-11-27T08:53:58Z`，9 commits，2 files，`+14/−6` | 标题 `perf(enflame): optimize SageAttention quantization and K reuse`。`merge_commit_sha=f4988769…` 是**未合并 PR 的测试合并提交**，不是 main 上的合并 | 采用其**机制与形状来源**，不采用其数值 |
| `https://api.github.com/repos/czy1101/FlagAttention/pulls/72/files` | 同 PR | 改动 2 个文件：`attn_qk_int8_per_block.py` `+6/−4`（D128 `min_k_reuse_blocks` 64→8，D64 保持 32）；`quant_per_block.py` `+8/−2`（Q/K 两个量化 launch 显式 `num_warps=1`） | 仅作对照；本轮**不采纳**（见 §10） |
| 本仓库 `77ddda0` 的 `quant_per_block.py` | 起点 | `_QUANT_NUM_WARPS=1`、`_QUANT_NUM_STAGES=1`，Q/K 两处都已显式 1 warp | PR 的第二项改动**在本基线已存在** |
| `SAGE-005` 报告（本仓库归档） | 本机 | `aten::_scaled_dot_product_flash_attention` 是另一个算子、FP16 输出、设备驻留；`F.scaled_dot_product_attention` 是 host fallback | 前者只作参考，**排除**在所有比值之外 |
| PR #72 正文的性能表 | S60 物理卡 7，较旧代码点，整链含 Q/K 量化 | 12.045→4.871 / 30.802→14.629 / 87.683→48.734 ms；T1024 量化 8.226→~1.49 ms | **不可比**：设备、代码点、计时范围都不同，仅作可复现输入 |

这一版 PR 的路径是 `src/flag_attn/runtime/backend/_enflame/**sageattention**/…`，而本仓库
`77ddda0` 的实际布局是 `_enflame/**sage_attention**/…`（`git ls-tree` 确认无 `sageattention`
目录），因此该 patch **无法原样应用**，只能按机制重写——这也是本轮不直接 cherry-pick 的原因之一。

PR 正文自述的验证状态也必须如实转述：清理后的 head **没有**在 S60 上跑过仓库测试，
其性能表是更早 head 的记录；PR 仍要求「S60（物理卡 7）+ 至少一个非 Enflame 后端」复跑。

---

## 3. 改动范围与可审计性

相对 `77ddda0`，源码只有一处文件、`+47/−18`，全部是**显式可选**路径：

- `block_m` 允许 `{64,128,256,512}`；`>128` 仅 D128，D64 传 512 抛
  `ValueError: block_m > 128 is only supported for head_dim 128`（本轮实测）。
- `block_m > Q_SCALE_BLOCK` 时用 `tl.static_range` 逐 128 行块做标量选择，替代原来的两路
  `where`；尾部块沿用 `qo_len` 掩码。
- 新增 `wide_d128_tile = explicit_block_m and head_dim==128 and BLOCK_M>128`，
  只在该条件下让 `FIRST_TILE_FAST` / `PREFETCH_V` / `PREFETCH_K_NEXT` 跟随宽 tile。
- `block_m=None` 时 `explicit_block_m=False`，上述分支全部不进入 ⇒ 默认路径逐位不变。

宽度轴的搜索空间在本轮**关闭**：`block_m=1024` 被 launcher 以
`ValueError: block_m must be 64, 128, 256 or 512` 拒绝（负对照日志
`raw/profilesage0008/probe_block_m_1024.log`），同一输入下 512pfF 仍为 2.5835 ms，
所以 512 是本实现允许的最宽 tile，不存在「再宽一点更快」的未测分支。

`--verify` 每次都重新用 `git show 77ddda0:<file>` 重建归档模块并与当前默认输出比 sha256，
把「默认没变」变成可执行断言，而不是口头声明。

---

## 4. 正确性门（预检，非正式门）

`--verify` 在 GCU 5 上的预检结果（原始日志 `raw/profilesage0008/precheck_verify.log`）：

| 门 | 结果 |
| --- | --- |
| 设备 | `device_index=5`，`pci=0000:83:00.0`，`serial=A0D5460520864`，`bare_gcu_resolves_to=gcu:5` |
| benchmark 源码 | sha256 与 `2b53a27c…` 一致，`unchanged=true` |
| 候选源码 | sha256 `0ffa8a71…`，与 0007 归档一致 |
| 仓库测试 | `pytest tests/flag_attn/test_sage_attention.py tests/flag_attn/test_sage_bottleneck.py -q` → **42 passed**，`pytest_exit=0` |
| float64 参考 | 33 条记录（3 主形状 + 1089 尾 + 2049×64），cosine ≥ 0.999998，relL2 ≤ 0.00179，全部通过 0.999 / 0.01 门 |
| 默认 vs 归档 | T1024 `d6ddb9ab…`，2049×64 `80dc200c…`，两侧 sha256 相同，`bitwise_identical=true` |
| D64 宽 tile | `block_m=512` → `ValueError`，`rejected=true` |
| 宽度一致性 | 128/256/512/512pfF/512pfF_pvF/128pfF 与默认**逐位相同**（`max_abs_diff=0.0`）；只有 `64T` 不同（`0.001953125`），保留为负对照 |
| `PREFETCH_V=False` 等价性 | 4 个形状全部与 512pfF **逐位相同**（`max_abs_diff=0.0`） |

`PREFETCH_V=False` 逐位等价这一点很重要：消融只改调度，不改数学，因此性能差异能干净地归给调度。

### 4.1 数值比较（`--benchmark` 的 numeric 记录，同一份输入）

| 形状 | cosine vs float64 | relL2 vs float64 | cosine vs provider | relL2 vs provider | 与默认逐位相同 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4×32×1024×128 | 0.999998462 | 0.0017559 | 0.999850273 | 0.0124243 | 是（`d6ddb9ab…`） |
| 4×32×2048×128 | 0.999998455 | 0.0017615 | 0.999849379 | 0.0123914 | 是（`913607e7…`） |
| 4×32×4096×128 | 0.999998470 | 0.0017523 | 0.999850452 | 0.0120860 | 是（`0c57ab08…`） |

表中「vs provider」一列只说明**数值接近 host 参考**，不参与任何速度比较。
全部 6 个 kernel 臂在同一形状上的 sha256 相同，说明宽度与预取开关**没有改变输出**；
任务门限是 cosine ≥0.99、relL2 ≤0.05，实测余量都在一个数量级以上。

---

## 5. 固定 stage 日志的逐样本重放（本轮新增，CPU-only）

`--replay-stages` 不导入 torch、不碰设备，只做三件事：校验日志身份、从逐样本事件重算、
把已发表值当断言核对。日志身份双重固定：

- git blob id `15f23e829f64374eebc891d5f44b574968c2faf0`（内容身份）
- 文件 sha256 `204fb79d5a14bb399a4b664f8c81562a2e6d9652f856767d186a0ca4044009d5`，32154 字节

### 5.1 逐样本占比（`quant/span`，先算每样本比值再取中位数）

| arm | T=1024 | T=2048 | T=4096 |
| --- | ---: | ---: | ---: |
| `whole_default`（128） | 27.2347% | 16.4478% | 10.3775% |
| `whole_512_pfT` | 35.3013% | 21.9235% | 12.7336% |
| `whole_512_pfF` | **36.3155%** | **22.9169%** | **13.3572%** |
| 已发表值 | 36.3155% | 22.9169% | 13.3572% |

（若改用「中位数之比」则为 36.2878 / 22.9166 / 13.3553，与逐样本中位数相差 <0.03 个百分点；
本报告统一用逐样本中位数，并在脚本里同时输出两个口径供核对。）

### 5.2 阶段中位数（ms，20 样本/臂）

| arm | T | quant | attn | span | quant 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 1024 | 1.4271 | 3.8132 | 5.2401 | 27.23% |
| 512pfT | 1024 | 1.4240 | 2.6101 | 4.0345 | 35.30% |
| 512pfF | 1024 | 1.4229 | 2.4969 | 3.9212 | 36.32% |
| default | 2048 | 2.8141 | 14.2978 | 17.1118 | 16.45% |
| 512pfT | 2048 | 2.8206 | 10.0479 | 12.8678 | 21.92% |
| 512pfF | 2048 | 2.8371 | 9.5435 | 12.3801 | 22.92% |
| default | 4096 | 6.3863 | 55.1479 | 61.5079 | 10.38% |
| 512pfT | 4096 | 5.6437 | 38.6669 | 44.3063 | 12.73% |
| 512pfF | 4096 | 5.6325 | 36.5378 | 42.1739 | 13.36% |

每个样本都满足 `span − quant − attn ≤ 1e-4 ms`（最大 1e-4，浮点噪声量级），说明三个括号
自洽、没有漏掉一个未归因的段。逐样本 `quant` 占比的极差也很小（例如 512pfF T1024
36.096%–42.274%），不是靠少数离群点撑起来的中位数。

**同臂内分解的结论**：量化在两侧是同一个算子、同一份 Q/K，三个形状的 quant 差异只有
+0.0042 / −0.0231 / +0.7538 ms（T4096 的 default 臂反而更慢，因为它在同一轮落在量化慢模式）。
把 span 差按括号拆开：attention 贡献 **99.8% / 100.5% / 96.3%**，量化只贡献
**0.3% / −0.5% / 3.9%**（default/512pfF 的 attn 比为 1.5272 / 1.4982 / 1.5093）。
所以 512 的收益不是「量化变快」，而是「attention 变快」；量化**占比**上升只是分母变小的结果。

### 5.3 主机边界与 host SDPA

| 指标（512pfF） | T=1024 | T=2048 | T=4096 |
| --- | ---: | ---: | ---: |
| 设备事件 span | 3.9212 | 12.3801 | 42.1739 |
| `host_total` 中位数 | 15.0005 | 51.1152 | 148.5905 |
| `host_sync` 中位数 | 14.8224 | 50.9193 | 148.3835 |
| `host_enqueue` 中位数 | 0.1829 | 0.1914 | 0.1979 |
| `host_total / span` 中位数 | 3.60 | 4.05 | 3.52 |
| `host_total > 1.5×span` | **19/20** | **19/20** | **19/20** |

`host_total` 与 `host_sync` 几乎相等、而 `host_enqueue` 只有 ~0.2 ms，说明主机时间几乎全部
花在**同步等待**上，而这段等待包含探针替其他臂排下的工作。因此：
`host_total` 不是被侧臂的隔离时延；`host_total − span` 也不是主机开销。归因只用 span/quant/attn。

同一日志的 host SDPA 记录（3 样本，`device_event=false`，仅墙钟）：

| T | 原始样本（ms） | 中位数 |
| --- | --- | ---: |
| 1024 | 132.3440 / 127.2537 / 125.9788 | 127.2537 |
| 2048 | 424.1549 / 426.3760 / 427.7509 | 426.3760 |
| 4096 | 1539.8911 / 1544.6954 / 1547.9882 | 1544.6954 |

这组数字是 **CPU 算术 + 两次拷贝**，不是设备阶段，本报告不把它与任何 Sage 臂相除。

### 5.4 `quant_only` 的独立重算

从同一提交（`1bd269c0`）的正式 paired stdout（sha256 `a7834bb9…`，152847 字节）的原始样本
重算，不读已发表的中位数：

| 臂 | T=1024 | T=2048 | T=4096 |
| --- | ---: | ---: | ---: |
| `quant_only` 池化中位数 | **1.4956** | **2.9054** | **5.7162** |
| 样本数（5 轮） | 301 | 155 | 81 |
| 逐轮中位数 | 1.4965/1.4944/1.4955/1.4949/1.4970 | 2.8731/2.8934/3.7129/3.3403/2.9165 | 5.6944/5.7271/5.6911/5.7328/5.7130 |
| 最小 / 最大样本 | 1.4846 / 1.8882 | 2.8661 / 3.7332 | 5.6673 / 7.2844 |
| 已发表值 | 1.4956 | 2.9054 | 5.7162 |

T2048 第 3、4 轮（3.7129 / 3.3403）与 T4096 的单点 7.2844 ms 是明显的量化慢模式，
与 §5.2 步内量化的双峰（2.81↔3.50 ms）是同一个调度现象。**池化中位数落回已发表值，说明发表值本身可复算**；
但「量化在整步中占多少」与「量化单独跑多快」必须分开读，不能用一个替代另一个。

---

## 6. 主实验：5 轮交错 A/B（无 stage 探针）

### 6.0 对照基线：开发起点不自动等于最快

任务要求「为每个主形状找出同设备、同协议、正确性通过的最快实现，并把其 SHA、入口、
dispatch 参数当作无探针 A/B 的对照」。本轮把**开发起点 `77ddda0` 的默认 128 宽 tile**
当作对照 A（不是把它当作最快），B 是 `block_m=512, prefetch_k_next=False`：

| 形状 | 最快实现 | 源码 sha256 | 入口 | grid | BLOCK_M | BLOCK_N | PF_V | PF_K_NEXT | q blocks | warps / stages |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| 4×32×1024×128 | `kernel_512_pfF` | `0ffa8a71…` | `flag_attn.sage_attention.forward → _attn_fwd` | 256 | 512 | 128 | True | **False** | 2 | 1 / 1 |
| 4×32×2048×128 | `kernel_512_pfF` | `0ffa8a71…` | 同上 | 512 | 512 | 128 | True | **False** | 4 | 1 / 1 |
| 4×32×4096×128 | `kernel_512_pfF` | `0ffa8a71…` | 同上 | 1024 | 512 | 128 | True | **False** | 8 | 1 / 1 |

对照 A（`77ddda0` 默认）：grid 1024/2048/4096，`BLOCK_M=128`，`PREFETCH_V=True`，
`PREFETCH_K_NEXT=True`，`NUM_Q_BLOCKS=8/16/32`，warps/stages 同为 1/1。
两臂的 `FIRST_TILE_FAST=True`、`QK_SCALE_BEFORE_DOT=True`、`K_PREDEQUANT=False`、
`K_TILE_MAJOR=False`、`EVEN_M=EVEN_N=True` 全部相同，**唯一变化是 tile 宽度与 K 预取**。

所以「起点 SHA=最快」这个默认假设在本轮被**否定**：512 宽 tile 在三个形状都快 ~1.5 倍。

协议：原入口、原 shape、BF16 输出、seed 42、warmup 25 ms、rep 100 ms，
`do_bench(..., return_mode="all")` 保留全部样本，报告中位数。
10 个臂（provider、4 个 kernel 对照、4 个整步、`quant_only` 及参考算子）每轮全跑，
**奇数轮正序、偶数轮完全逆序**，逐条记录 `slot` 与 `order_reversed`。

### 6.1 内核阶段（只含 `_attn_fwd`，不含量化）

| arm | T=1024 | T=2048 | T=4096 |
| --- | ---: | ---: | ---: |
| `kernel_default`（128） | 3.8978 | 14.4232 | 55.3419 |
| `kernel_128_pfF` | 4.0278 | 15.1685 | 58.8668 |
| `kernel_256_pfT` | 3.0614 | 11.1408 | 43.1422 |
| `kernel_512_pfT` | 2.6898 | 10.1761 | 38.8281 |
| `kernel_512_pfF` | **2.5814** | **9.6634** | **36.7125** |
| `kernel_512_pfF_pvF` | 2.6348 | 9.9307 | 37.7843 |

**搜索空间内其余臂相对最快臂的慢速倍数**（`median(其他)/median(512pfF)`，5 轮配对中位数）：
`512pfT` = 1.0423 / 1.0534 / 1.0578，`256pfT` = 1.1865 / 1.1528 / 1.1751，
`default` = 1.5094 / 1.4929 / 1.5082，`128pfF` = 1.5607 / 1.5702 / 1.6041
（5 轮配对中位数；池化中位数给出的值与此相差 <0.06%）。
没有第二个臂在任何形状上快过 512pfF，且各臂的轮间极差 <0.6%，排序稳定。

**两个变量并不独立，必须如实说明。** `prefetch_k_next=False` 在 128 宽 tile 上是**负收益**
（`128pfF` 比 `default` 慢 3.3% / 5.2% / 6.4%），在 512 宽 tile 上是**正收益**
（`512pfF` 比 `512pfT` 快 4.2% / 5.3% / 5.8%）。也就是说，最终候选的 1.5 倍
**不能全部归给 tile 宽度**：它是「宽度 512」与「关掉 K 预取」两个改动的联合效果，
且这两个改动的符号在 128 上会翻转。脚本对 T2048/T4096 自动发出 `interaction_note`
记录这一事实。因此本报告的因果表述是：
**512pfF 作为一个整体是最快且正确的配置**；不宣称「宽度单独贡献 1.5 倍」。

逐轮配对比值 `median(512pfF)/median(default)`：
1.5122/1.5085/1.5108/1.5094/1.5086（T1024）、1.4937/1.4917/1.4934/1.4929/1.4928（T2048）、
1.5088/1.5070/1.5092/1.5082/1.5077（T4096）。中位 1.5094 / 1.4929 / 1.5082，
五轮全部 >1；执行槽位上 512pfF 先于 default 3 次、后于 2 次，两方向比值差 <0.3%，未见顺序偏置。

### 6.2 整步（量化 + 内核 + 同步）

| arm | T=1024 | T=2048 | T=4096 |
| --- | ---: | ---: | ---: |
| `whole_default` | 5.3301 | 17.2013 | 62.3334 |
| `whole_512_pfT` | 4.1228 | 12.9615 | 45.9701 |
| `whole_512_pfF` | **4.0087** | **12.4763** | **42.3199** |
| `whole_512_pfF_pvF` | 4.0679 | 12.7414 | 43.3562 |
| `quant_only` | 1.4974 | 2.8939 | 5.7226 |

整步按池化中位数的比值是 1.3297 / 1.3787 / 1.4729，逐轮比值中位数是
1.3301 / 1.3801 / 1.4665（两个口径都给，避免只挑一个），五轮同向，但**整步有明显慢模式**
（T4096 `whole_default` 样本最大 116.28 ms，`whole_512_pfF` 最大 78.46 ms；
T2048 有一轮 default 30.98 ms）。因此整步数字**只作方向性证据**，头条指标用内核阶段。

### 6.3 判据核对

| 判据 | T=1024 | T=2048 | T=4096 |
| --- | --- | --- | --- |
| 512pfF/default ≥ 1.4 | 1.5094 ✅ | 1.4929 ✅ | 1.5082 ✅ |
| 5/5 轮同向 | ✅ | ✅ | ✅ |
| 512pfF 快于 512pfT | 1.0423 ✅ | 1.0534 ✅ | 1.0578 ✅ |
| `PREFETCH_V` 消融 pfF/pvF | 1.0204 ⚠️ | 1.0280 ⚠️ | 1.0293 ⚠️ |
| 是否越过 1.03 证伪线 | 否 | 否 | 否（1.0293 差 0.0007） |
| 静态 `dma_wait`（pfF / pvF） | 26 / 26 | 26 / 26 | 26 / 26 |

**`PREFETCH_V` 消融的读法（必须精确）**：

- 关掉 `PREFETCH_V` 后**更慢** 2.0%–2.9%，逐轮 5/5 同向，轮间极差 ≤0.15%（例如 T4096
  1.0299/1.0294/1.0293/1.0291/1.0291）。这不是噪声。
- 它**超出** 1.00±0.02 的零假设带（T1024 差 0.0204，T2048/4096 更远），所以
  「关掉无影响」这个零假设**被否定**。
- 但它**没有**越过 1.03 的证伪线，所以按预登记判据，**不能**宣布「减少 dma_wait」假设被证伪。
- 真正推翻机制解释的是**静态计数**：两臂 GCUIR 的 `dma_wait` 都是 26、`dma_start` 都是 9，
  `matmul` 都是 4，`max_local/max_shared` 也相同。关掉预取**没有减少任何等待点**，
  却慢了 2–3% ⇒ 差异来自指令调度与访存重叠，不来自等待次数。
- 结论：**`PREFETCH_V=True` 保留**；它是个真实但小的收益项，不是可删的冗余开关。

---

## 7. 整步与主阶段归因（本轮独立复跑的设备事件）

`--stages` 在 GCU 5 上单独运行（`raw/profilesage0008/precheck_stages.log`），4 个整步臂交错，
每臂 20 个样本，探针不进入 `--benchmark`。

| arm | T | quant | attn | span | 逐样本 quant 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 1024 | 1.4259 | 3.8148 | 5.2398 | 27.21% |
| 512pfT | 1024 | 1.4283 | 2.6103 | 4.0383 | 35.37% |
| 512pfF | 1024 | 1.4234 | 2.4973 | 3.9205 | 36.29% |
| pvF | 1024 | 1.4263 | 2.5543 | 3.9818 | 35.84% |
| default | 2048 | 2.8303 | 14.3041 | 17.1376 | 16.52% |
| 512pfT | 2048 | (3.4998) | 10.0484 | 13.5493 | (25.83%) |
| 512pfF | 2048 | (3.5054) | 9.5438 | 13.0495 | (26.86%) |
| pvF | 2048 | (2.9010) | 9.8157 | 12.7447 | (22.82%) |
| default | 4096 | 5.6391 | 55.1646 | 60.8117 | 9.27% |
| 512pfT | 4096 | 5.6381 | 38.6704 | 44.3127 | 12.72% |
| 512pfF | 4096 | 5.6327 | 36.5387 | 42.1822 | 13.36% |
| pvF | 4096 | 5.6319 | 37.6298 | 43.2641 | 13.02% |

T1024 与 T4096 与 §5 的固定日志高度一致（36.29% vs 36.32%，13.36% vs 13.36%），说明重放口径正确。
**T2048 的四个量化括号全部不可用**：512pfT/512pfF 的 20 个样本**全部**落在 3.50 ms 慢模式，
default 是 16 快 4 慢、pvF 是 11 快 9 慢，四个臂的 quant 与 span 被不同程度抬高，
占比与 span 都不能跨臂比较。这正是「步内量化括号是双峰」的直接证据，也是为什么 §5 的已发表值
必须用固定日志复算、而不能用一次新跑替代。

**用 attention 括号做独立交叉验证（这一步不受量化双峰影响）。**
三个形状的 attention 中位数之比 `attn(pvF)/attn(512pfF)` 为
**1.0228 / 1.0285 / 1.0299**，与 §6 内核阶段直接测得的 **1.0204 / 1.0280 / 1.0293**
在三个形状上分别相差 0.24 / 0.05 / 0.06 个百分点。两套完全独立的测量
（一轮设备事件探针 vs 五轮交错 `do_bench`）给出同一个方向、同一个量级，
所以「关掉 `PREFETCH_V` 慢 2%–3%」不是某一套测量的伪影。
同理 `attn(default)/attn(512pfF)` = **1.5276 / 1.4988 / 1.5098**，与 §5.2 固定日志的
1.5272 / 1.4982 / 1.5093 逐形状吻合在 0.06 个百分点内。

同一轮次的 host SDPA（仅墙钟，标注为 host fallback）：
124.1771/123.5044/121.9319、422.3954/417.9087/424.627、1532.2004/1537.7348/1545.8149 ms。
每个长度仍是 19/20 个样本 `host_total > 1.5×span`，与固定日志一致，边界结论可复现。

**硬件计数器**：`topsprof 1.9.10` 在本机仍以
`Check failed: status == DTU_SUCCESS (-160 vs 0)` 退出 134，`/dev/dtu*` 不存在。
计数器为空缺，报告中不引用任何计数器数值；阶段归因全部来自设备事件 + 静态 IR 计数。

---

## 8. 编译产物（静态 IR 计数，解释「为什么更宽更快」）

六个内核臂在 T1024 同一输入上的实际编译结果（`raw/profilesage0008/precheck_artifacts.log`）：

| arm | grid | BLOCK_M | PREFETCH_V | PREFETCH_K_NEXT | matmul | dma_start | dma_wait | max_local | max_shared |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| default | 1024 | 128 | True | True | 4 | 6 | 26 | 1572352 | 8388608 |
| 128pfF | 1024 | 128 | True | False | 4 | 6 | 22 | 1572352 | 8388608 |
| 256pfT | 512 | 256 | True | True | 4 | 7 | 28 | 1572352 | 8388608 |
| 512pfT | 256 | 512 | True | True | 4 | 9 | 30 | 1572352 | 8388608 |
| 512pfF | 256 | 512 | True | False | 4 | 9 | 26 | 1572352 | 8388608 |
| 512pfF_pvF | 256 | 512 | **False** | False | 4 | 9 | **26** | 1572352 | 8388608 |

三点可读的事实：

1. 宽 tile 把 grid 从 1024 降到 256（程序数 4×↓），`dma_start` 从 6 升到 9，而 `dma_wait`
   **没有随 tile 变宽而增加**（26）。所以 512 的收益不是靠减少等待点，而是靠更少的程序、
   每个程序摊到更多有效工作。
2. `prefetch_k_next=False` 在 128 与 512 上都把 `dma_wait` 从 26 降到 22 / 30 降到 26，
   但耗时方向相反：128 上三个形状都**更慢 3.3% / 5.2% / 6.4%**，512 上都**更快 4.2% / 5.3% / 5.8%**。
   **等待点数量与耗时不同向**，因此不能用 `dma_wait` 计数做性能预测。
3. `PREFETCH_V=False` 的 IR 与 512pfF **完全同构**（同 matmul/dma_start/dma_wait/上限），
   只有调度顺序不同 ⇒ 2–3% 的差异纯粹来自发射顺序，不是资源或等待点变化。

这些是静态结构计数，不是耗时，也不是流量；本报告不把 opcode 计数当性能。

---

## 9. 决定与适用范围

| 项 | 决定 |
| --- | --- |
| 候选 | **保留 `block_m=512, prefetch_k_next=False, prefetch_v=True`**（`kernel_512_pfF`），源码 `0ffa8a71…` |
| 依据 | 三形状 1.5094 / 1.4929 / 1.5082 倍，逐轮 5/5 同向；与默认逐位相同；42 测试通过；float64 门通过 |
| `PREFETCH_V` | **保持 True**；关掉慢 2.0–2.9%，且不减少任何 `dma_wait` |
| 默认路由 | **零改动**（`block_m=None → 128`，逐位回归通过） |
| 新优化 | 本轮**不采纳**任何新优化；`PREFETCH_V` 消融是负结果 |
| `benchmark_comparable` | **false**：本镜像无设备原生 SDPA 基线，provider 是 host 回退 |
| 比值口径 | 全部为 **Sage 臂 vs Sage 臂**（同设备、同输入、同 BF16 输出、同 `do_bench` 协议） |
| 适用范围 | B4/H32/D128、T∈{1024,2048,4096}、无 mask、HND、FP16 输入、BF16 输出、GCU 5；**不**外推到 D64、带 mask、变长或 T8192 |
| 未完成条件 | 设备原生 SDPA 基线在本镜像不存在 ⇒ 原任务的「与原生 SDPA 同口径对照」**无法在本机完成**，只能标注不可比 |

`benchmark_comparable=false` 不是措辞问题，而是数据判据：provider 路径被 profiler 抓成
`aten::_to_cpu` + `_scaled_dot_product_flash_attention_for_cpu`（`host_fallback=true`，
三个形状都是），`host_path_ops` 计数为 1/1。只要这个事实不变，任何「相对 SDPA 加速 N 倍」
的说法都不成立。

---

## 10. 后续可证伪假设（下一轮，单变量）

**假设。** 把 D128 的 `min_k_reuse_blocks` 从 **64** 改成 **8**（公开 PR #72 的改动，
本机 `attn_qk_int8_per_block.py:754` 当前值为 64），使 T4096 的 `K_PREDEQUANT` 翻成 `True`：
K 只反量化一次到 FP16 临时，而不是在每个 Q 程序里逐 KV tile 重做。

**触发条件可以精确算出来。** `k_reuse_blocks = cdiv(qo_len, BLOCK_M) × num_kv_groups`，
512pfF 在三个形状是 `cdiv(T,512) × 1 = 2 / 4 / 8`。阈值 8 只在 **T4096** 触发，
T1024/2048 保持 `K_PREDEQUANT=False`。这自带一个**同形状负对照**：
如果 T1024/2048 的 dispatch 或耗时有任何变化，说明改动泄漏到了不该生效的路径。

**为什么本机不该期待 PR 的 −22%。** 这是本轮必须写明的定量理由：
inline 反量化的算术量是「每 KV tile 处理 `HEAD_DIM×BLOCK_N` 个元素」，
而同一 tile 的 `tl.dot` 是 `BLOCK_M×BLOCK_N×HEAD_DIM` 次乘加，
两者之比约 `1/BLOCK_M`。PR #72 的 11%–22% 是在 **BLOCK_M=128** 上测的（重复因子 1/128），
本轮候选是 **BLOCK_M=512**（重复因子 1/512），同样的绝对工作量被摊薄 4 倍；
所以本机的合理预期是个位数百分比，**不是** 20%。若实测真有 20%，反而应先怀疑测错了。

**预测（可证伪）。**

1. T4096 的 `K_PREDEQUANT` 变为 `true`（dispatch 记录可查），且 attention 括号降 **≥3%**
   （≤35.44 ms，以 §6 的 36.5387 ms 为基准）。达不到 3% 即判为「不值得」。
2. T1024/2048 的 dispatch 与耗时**不变**（比值 1.00±0.01）。
3. 整步（含量化、额外 predequant launch 与 FP16 K 临时）也必须降 **≥2%**；
   若只有内核降、整步不降或反升，则新增 launch 与临时把收益吃掉，判定**不适合整链**。
4. 数值必须与 512pfF 一致：cosine ≥0.9999、max_abs_diff 在 FP16 1 ulp 内；
   若逐位相同则更好（同一 dequant 数学，只是布局从 (N,D) 变 (D,N)）。

**证伪条件。** 任一项成立即判假设不成立、候选维持现状：
T4096 attention 降幅 <3%；或 T1024/2048 出现 >1% 变化；或整步降幅 <2%；
或数值超出 1 ulp。

**代价与风险（必须计入）。** predequant 新增一次 kernel launch 和一块 FP16 K 临时
（2 字节/元素；T4096、B4、H32 时约 `4×32×4096×128×2 B = 128 MiB`，不是 32 MiB——
上一版估算漏乘了 head 数，这里更正）。这块临时在大 shape 上会挤占显存带宽，
必须在整步里如实计入；PR #72 的 S60 数字只能当机制来源，不能当本机预期。

**若该假设失败。** 备用单变量是把阈值取 4（让 T2048 也触发），但它会同时改变两个形状、
失去负对照，优先级低于上面的 8。若两条都不成立，则本轴的结论是
「512 宽 tile 已经把 K 反量化摊薄到不值得单独预处理」，应终止这条线，
转而记录为**termination reason**，而不是继续加码。

---

## 11. 原始证据与复现

### 11.1 文件与哈希（`agent-results/raw/profilesage0008/`）

| 文件 | sha256 | 说明 |
| --- | --- | --- |
| `stages_0007.log` | `204fb79d5a14bb399a4b664f8c81562a2e6d9652f856767d186a0ca4044009d5` | 固定 0007 stage 日志，32154 字节，git blob `15f23e8…` |
| `formal_paired_0007.stdout.log` | `a7834bb9739e339e25fd45a64ed7a53f5b706796cf7353fc69def1a67e3e10cb` | 0007 正式 paired stdout（234 行），`quant_only` 原始样本来源 |
| `precheck_verify.log` | `1537484ad8676be8bb1302b1cdb84751935ad2b27c3a9ac244cc5b672661f399` | `--verify` 预检（42 passed） |
| `precheck_benchmark.log` | `f35e36fe636b0b5d9fa41861cfa0a54080c51cefa5cc9e7d7b4a667a9b89f995` | `--benchmark` 预检（5 轮，`benchmark_comparable=false`） |
| `precheck_stages.log` | `06d49cd8a2ebb8b3ad58eccfa70480232c69d8fd21410d3771a0f653b82e2c48` | `--stages` 预检（设备事件） |
| `precheck_artifacts.log` | `2b249411c66aa4b554207ceefb67d37e1725391c3cb79722970b3266a0628f0b` | `--artifacts` 预检（GCUIR 计数） |
| `probe_block_m_1024.log` | `f239471b605f0aceaeb541fb80833c4a933b88ba65d246108f6c9d0a67a51918` | 负对照：`block_m=1024` 被 `ValueError` 拒绝 |

`stages_0007.log` 与 `formal_paired_0007.stdout.log` 的来源提交 `1bd269c0` **不在本克隆对象库中**
（本克隆只有 `77ddda0` 及其祖先），所以这两份证据以「git blob id + 文件 sha256 + 字节数」
三重固定后随本轮一起提交，脚本每次运行都重新核对三项，任一不符即非零退出。

以上全部为**预检**（自跑），正式检查由调度器在本会话结束后独立执行；
本报告不把预检数字冒充正式结果。

### 11.2 复现命令（克隆根目录，GCU 5）

```bash
# 0) 设备确认（每次运行前）
efsmi -q | head -20        # 期望 0000:83:00.0 / A0D5460520864

# 1) CPU-only 重放：固定 stage 日志 + quant_only（不需要设备，约 1 s）
/flagos/bin/python agent-results/profilesage-0008_check.py --replay-stages

# 2) 正确性 + 默认逐位回归 + PREFETCH_V 等价性（约 60 s）
PYTHONPATH=/opt/flagtree taskset -c 160-191 \
  /flagos/bin/python agent-results/profilesage-0008_check.py --verify

# 3) 主实验：5 轮交错、顺序轮换并奇偶反向、无探针（约 12 min）
PYTHONPATH=/opt/flagtree taskset -c 160-191 \
  /flagos/bin/python agent-results/profilesage-0008_check.py --benchmark

# 4) 阶段归因（设备事件，约 2 min）
PYTHONPATH=/opt/flagtree taskset -c 160-191 \
  /flagos/bin/python agent-results/profilesage-0008_check.py --stages

# 5) 静态 IR 计数（约 1 min）
PYTHONPATH=/opt/flagtree taskset -c 160-191 \
  /flagos/bin/python agent-results/profilesage-0008_check.py --artifacts

# 6) 调度器使用的正式口径（runpy 包装，脚本自行插入 src 与 /opt/flagtree）
/flagos/bin/python -c 'import runpy,sys; sys.argv[:]=["agent-results/profilesage-0008_check.py","--verify"]; runpy.run_path("agent-results/profilesage-0008_check.py", run_name="__main__")'
/flagos/bin/python -c 'import runpy,sys; sys.argv[:]=["agent-results/profilesage-0008_check.py","--benchmark"]; runpy.run_path("agent-results/profilesage-0008_check.py", run_name="__main__")'
```

`--verify` 与 `--benchmark` 在任一协议/数值门失败时**退出码非零**；`--replay-stages`
在已发表值无法复现时同样非零（本轮实测退出 0）。`--benchmark` 每次运行至少 3 轮
（本轮 5 轮），打印设备、形状、逐轮原始样本、逐轮中位数、整步与主阶段时间、数值比较、
执行槽位与顺序方向。

---

## 12. 自查与已知弱点

1. **`PREFETCH_V` 消融的比值方向必须写清。** 本报告定义
   `ratio = median(512pfF)/median(pvF)`，>1 表示「保留 PREFETCH_V 更快」。
   若读者按相反方向读，会得到 0.98 的错觉。脚本里同时输出 `speedup_pfF_over_pvF`
   与原值，避免歧义。
2. **零假设与证伪线不一致时按预登记判据报。** 1.0204/1.0280/1.0293 落在
   「拒绝 1.00±0.02」与「未达 >1.03」之间；本报告两边都写，不挑一个说成结论。
3. **整步有慢模式。** T4096 `whole_default` 最大 116.28 ms、整步逐轮比值出现 2.33/2.71 的
   离群轮；因此整步只作方向性证据，头条用内核阶段。这与 0007 的判断一致。
4. **步内量化括号是双峰。** 本轮 T2048 的 512pfT/512pfF 20 个样本全部落在 3.50 ms 慢模式，
   其占比与 span 都不可跨臂比较；固定日志那一轮的中位数是 2.8371 ms（快模式为主），
   但同一臂内仍能看到 2.80–2.83 与 3.50–3.70 两簇。两个口径都保留，不互相替代。
5. **`quant_only` 的慢模式只抬高尾部，不抬高池化中位数**：T2048 池化 2.9054 对快模式轮
   2.8731（+1.1%），T4096 池化 5.7162 对快模式轮 5.6911（+0.4%），但单样本最大值
   7.2844 比中位数高 27%。本轮如实给出逐轮中位数与极值，没有只报最快一轮。
6. **`benchmark_comparable=false` 仍未解决。** 本轮无法提供设备原生 SDPA 基线；
   这是镜像能力问题，不是测量问题。原任务的同口径对照条件因此**保持未完成**。
7. **PR #72 未被合并、未在 S60 复跑清理后 head。** 本报告只引用其机制与形状，
   不引用其数值，也不声称它在本机有效。
8. **`host_total` 的解释边界**已在 §5.3 量化（19/20 样本 >1.5×span）。
   任何把 `host_total` 当单臂时延、或把 `host_total−span` 当主机开销的读法都不成立。
