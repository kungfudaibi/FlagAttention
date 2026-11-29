# GLA-010 evidence bundle

设备无关、只读的复核材料，对应 `agent-results/GLA-010.md`。这里没有任何生产代码、
测试或基准参数的改动，全部数字都可以从提交的文件重算。

## 文件

| 文件 | 行数/大小 | sha256 | 说明 |
|---|---|---|---|
| `raw/gla010_formal_block.jsonl.gz` | 304 行 / 156363 B | `160a8254…` | 被复核的正式 A/B 块（gzip -9） |
| （解压后） | 304 行 / 3209169 B | `2cdb9824…` | 与官方 608 行文件的第二段逐字节相同 |
| `raw/gla010_audit_summary.json` | 55834 B | `d3119262…` | 审计脚本对上述块的完整输出（含每个 cell 的两种估计量、NaN 明细、阶段模型、量化与负载统计） |
| `scripts/gla010_evidence_audit.py` | — | — | 审计脚本本身；哈希内嵌在脚本的 `EXPECT` 中，不匹配即退出码 1 |
| `scripts/gla010_probe_overhead.py` | — | — | §5.1 的 probe 对照（需 GCU 4，非正式基准） |

外部只读来源（不在本仓库内，路径写死以便核对）：

| 文件 | sha256 |
|---|---|
| `<official>/agent-results/raw/gla008_ab_full.jsonl`（608 行） | `613fb8de…` |
| 其第 1–304 行（历史段，= `git show fa47bb0:…`） | `ca695c26…` |
| 其第 305–608 行（正式段） | `2cdb9824…` |
| `<official>/agent-results/raw/gla008_ab_full.jsonl.meta.jsonl`（2 行） | `6c8bc802…` |

`<official>` = `/workspace/agent-workspaces/gla-dtype-finalize-4`（只读，不要写入）。

## 复现

```bash
# A. 只审计提交的块（不需要官方文件、不需要 GPU）
python3 agent-results/scripts/gla010_evidence_audit.py

# B. 完整溯源链（需要官方只读文件与原始 stdout）
python3 agent-results/scripts/gla010_evidence_audit.py \
    --raw    /workspace/agent-workspaces/gla-dtype-finalize-4/agent-results/raw/gla008_ab_full.jsonl \
    --meta   /workspace/agent-workspaces/gla-dtype-finalize-4/agent-results/raw/gla008_ab_full.jsonl.meta.jsonl \
    --stdout .git/prior-run-evidence/20261126T084902Z-99354043-stdout.log \
    --out    /tmp/gla010_audit.json

# C. 未来某一轮重跑块（例如 scheduler 写到 .git/prior-run-evidence/ 的那份）
python3 agent-results/scripts/gla010_evidence_audit.py \
    --formal .git/prior-run-evidence/current-full-call.jsonl
```

模式由内容决定，不由参数决定：

- `recorded`：块的 sha256 等于 `2cdb9824…`，此时才做 608 行溯源与 stdout 逐行比对；
- `new-run`：任何其他 304 行块；跨文件哈希显示 `SKIPPED`/`N/A`，结构、路由、设备、
  样本数、NaN 确认、两种估计量与阶段模型照常检查，因此可以直接和报告 §4 的表对比。

退出码：`0` = 全部检查通过；`1` = `MISMATCH`，`failed_checks` 会指出具体行或字段
（已用“删掉一行样本 + 翻转一个 `device_ok`”的坏样本验证过会失败）。

## 审计脚本检查什么

1. **溯源**：608 行 = 历史 304 + 正式 304；历史段 == `fa47bb0` 的 blob；正式段 == 本目录的
   gzip；`.meta.jsonl` 哈希；stdout 的 216 条 `AB` 行与 raw 的 216 条 steady 中位逐条相等。
2. **结构**：304 行、216 steady（108/108）、80 cold、8 `old_commit_check`、8
   `ab_preexisting_nan_check`（全部 `confirmed`）、单一 `tree`、12 组 `base_sha256`、
   每行 5 个正样本、`device_ok`/`gcu_current_device=4`/`stream_device=gcu:4`。
3. **路由纯净性**：并行行只能出现并行 kernel，回退行只能出现回退 kernel；
   `local_state_autograd` 必须全是 `torch.float32`；全自动微分路径在侧内唯一。
4. **数值**：1188 个比较的通过/失败分布、失败是否全落在 `shared_nan` 行、
   NaN 掩码是否两侧相同、阈值占用、整步峰值显存逐对相等。
5. **NaN 对照**：同一轮 `steady` 回退侧 vs 并行侧的 NaN 张量集合（8/8 应相同）。
6. **两种估计量 + 三估计量一致性**：`pooled`、`r15`、`best-case`；方向不一致的 cell
   单独列出（`estimators.ambiguous`），不会被悄悄归入某一侧。
7. **阶段模型与可分辨性**：`full_delta ~ stage_delta` 的斜率/R²/残差、计时量化比例、
   快/慢模式、慢模式比例的运行内漂移、回退-并行的配对相关性、probe launch 数检验。

## 边界

- 本目录不包含任何性能主张；结论与限制以 `GLA-010.md` §7 为准。
- `gla010_probe_overhead.py` 是探索性对照，**不是**正式基准，不写
  `agent-results/raw/gla008_ab_full.jsonl`，也不参与任何阈值判定。它需要 GCU 4，
  且必须由 scheduler 的锁保证独占；不要在别的任务运行时手工执行。
- 正式入口（`matrix`、`full_call_ab`）只通过 scheduler 执行，不在此目录直接调用。
