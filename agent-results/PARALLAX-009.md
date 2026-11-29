# PARALLAX-009 修订报告：官方 32 节点全部通过，并定位 3601 s 超时的真实成因

- **任务**：PARALLAX-009，仅在 GCU 1（PCI `33:00.0`）上运行
- **工作区**：`/workspace/agent-workspaces/parallax-kernel-profile-1/.cache/revision-workspaces/parallax-009`
- **起点（复现基准，非已接受的性能记录）**：`5ad35f249e3c420171279fcdeb7b211abf0f3244`
- **分支**：`agent/enflame-parallax-009-revision`
- **结论一句话**：上一轮 3601 s 超时**不是** kernel 变慢，而是 Triton/FlagTree 的 autotune 全量重调耗时；本次全套 32 节点判定**通过**（3036.10 s），同一套件在调优表已存在时只需 **40.66 s**，相差 **74.6×**。因此本轮**不提交速度记录**，只提交"超时成因已被证伪/证实"的结论与一条可falsify的后续方向。

---

## 1. 先读上一轮的负面结果（按要求先读，再动手）

`.git/prior-run-evidence/` 中的原始记录（未修改、未删除）：

| 文件 | 内容 |
|---|---|
| `20261126T094907Z-babb70d3-record.json` | check 记录：`exit 124`，`baseline=9eca4bb`，`commit=5ad35f2`，`device=1`，`pci=33:00.0`，`cpu=32-63` |
| `20261126T094907Z-babb70d3-stdout.log` | **恰好 13 字节，全部是 `.`** |
| `20261126T094907Z-babb70d3-stderr.log` | 262 字节，只有 GCU allocator 警告 |
| `previous-result.json` | `state=pending/rework`，`missing_correctness` + `failed_correctness: ["target"]` |

关键点：上一轮 check 的 argv 是 `... tests/flag_attn/test_parallax.py -q`，**只有 `-q`**，没有 `-vv`、没有 `--durations=0`。所以 3601 s 的运行只留下 13 个点，**没有任何逐用例信息**。这正是本轮必须补齐的证据缺口。

`_pytest/terminal.py` 在每个 `logreport` 之后会 flush，因此**点数是可靠的"已完成用例"计数器**：13 个点 = 恰好完成 13 个节点。

### 13 个点对应哪些节点

本工作区的 `tests/flag_attn/test_parallax.py`（552 行，未改动）共 15 个 `CASES` × 2 种 dtype + 2 个拒绝用例 = **32 个 node id**（完整列表见 `agent-results/raw/PARALLAX-009/collected-nodeids.txt`）。按 pytest 的收集顺序，前 13 个是：

```
 1 dense-B1-T63-H1-HQ1-D64-scale1-float16
 2 dense-B1-T63-H1-HQ1-D64-scale1-bfloat16
 3 dense-B3-T111-H2-HQ2-D100-scale1-float16
 4 dense-B3-T111-H2-HQ2-D100-scale1-bfloat16
 5 dense-B3-T1024-H2-HQ8-D60-scale0.1-float16
 6 dense-B3-T1024-H2-HQ8-D60-scale0.1-bfloat16
 7 dense-B3-T1024-H2-HQ8-D128-scale0.1-float16
 8 dense-B3-T1024-H2-HQ8-D128-scale0.1-bfloat16
 9 dense-B4-T2048-H2-HQ8-D64-scale0.1-float16
10 dense-B4-T2048-H2-HQ8-D64-scale0.1-bfloat16
11 window-B1-T63-H1-HQ1-D64-W16-float16
12 window-B1-T63-H1-HQ1-D64-W16-bfloat16
13 window-B3-T111-H2-HQ2-D100-W32-float16
14 window-B3-T111-H2-HQ2-D100-W32-bfloat16   ← 第 14 个在飞行中被杀
```

即**上一轮死在第 14 个节点（`window-B3-T111` 的 bf16）**，前 13 个已完成。

这不是推测，而是用**已有测试 + 共享 cache 的写入时间**双重对齐出来的：

- 上一轮窗口 `08:49:06Z–09:49:07Z`，共享 cache 中 parallax autotune 写入共 20 次，**全部落在第 5–10 号用例（dense）**：`08:51:09` fwd fp16 D60、`08:54:22` dqr_fused、`08:57:14` dkv_grouped、`08:58:18` fwd bf16、`09:01:31` dqr_fused bf16、`09:04:25` dkv_grouped bf16（=节点 5、6）；`09:05:37` fwd fp16 D128、`09:06:00` preprocess fp16、`09:07:18` dqr、`09:12:52` dkv_grouped、`09:14:05` fwd bf16、`09:14:28` preprocess bf16、`09:15:47` dqr bf16、`09:21:20` dkv_grouped bf16（=节点 7、8）；`09:22:34` fwd fp16 T2048、`09:31:31` dqr_fused fp16、`09:34:47` dkv fp16、`09:36:02` fwd bf16、`09:44:58` dqr_fused bf16、`09:48:12` dkv bf16（=节点 9、10）。**`09:48:12` 之后没有任何写入**，`09:49:07` 被杀。
- 换成"每完成一个用例就写一次 autotune"的节拍，20 次写入 / 6 个重用例 ≈ 每个用例 ~3.3 次，与节点 5–10 恰好吻合；而第 11–13 号用例（`window-B1-T63`、`window-B3-T111` fp16）是**轻用例**，几乎不留 autotune 写入，所以 13 个点之后停在 14 号完全自洽。

---

## 2. 本轮做了什么（设备绑定与"不做子集"的约束）

### 2.1 设备核验（先验证，再执行）

- sysfs：`0000:33:00.0` → vendor `0x1ea0`，device `0x2a22`
- `efsmi`：id 1 = Bus 33 / Dev 00 / Func 0
- 调度器 `preflight` → `{"task_id":"PARALLAX-009","pci":"33:00.0","branch":"## agent/enflame-parallax-009-revision"}`
- 运行进程 `/proc/3283711/fd` → `/dev/gcu2` → sysfs `0000:33:00.0`

这里有一个**必须写明的反直觉事实**：`torch.gcu` 的**设备序号不等于 sysfs 的 `/dev/gcuN` 序号**。torch 设备 1 打开的是 `/dev/gcu2`；sysfs 映射为 `gcu0→83:00.0, gcu1→43:00.0, gcu2→33:00.0, gcu3→34:00.0, gcu4→84:00.0, gcu5→a3:00.0`。若按 `/dev/gcu1` 反推，会错误地认为锁的是 `43:00.0`。完整记录见 `device-binding.txt`。

### 2.2 跑的是**完整原始 pytest 文件**，不是子集

- 命令行：`tests/flag_attn/test_parallax.py -q -vv --durations=0`
- 与调度器 `target` 完全一致（调度器 `execute()` 会包成 `timeout --signal=TERM --kill-after=10s 14400s taskset -c 32-63 <argv>`）
- **参数化没有被裁剪**：15 个 `CASES` × 2 dtype 全在
- **测试文件、数值阈值、benchmark 负载、计时边界、统计方式、默认值、路由均未修改**（`git diff HEAD -- tests/ src/` 为空）

### 2.3 关于"正式记录"的诚实披露

调度器 `exec PARALLAX-009 correctness target` 被拒绝，返回 `run is not active or reviewable`。原因是**本会话自己的 `launch PARALLAX-009` 进程（PID 2549554）仍持有 `gcu1.lock`**，`state= running`、`checks: []`。我**没有**去杀这个进程、也没有绕过锁，而是用调度器**完全相同的包装命令**（同样的 `timeout`、同样的 `taskset -c 32-63`、同样的 `/flagos/bin/python -c "...pytest.main..."`）在容器内手动执行。

因此：**本次 32/32 通过是"正式等价"的补充运行，不是调度器 `checks` 记录**。这个区别不掩饰，`exec` 记录目前仍然是空的。

---

## 3. 核心结果：全套 32/32 通过，但时间是 3036 s

```
32 passed, 1 warning in 3036.10s (0:50:36)
START_UTC=2026-11-29T09:03:10Z  END_UTC=2026-11-29T09:53:53Z
ELAPSED=3043  RC=0
```

日志：`agent-results/raw/PARALLAX-009/formal-full-warm.log`

**比上一轮的 3601 s 超时好，但仍然 ~50 分钟**。所以超时只是**被勉强躲过，不是被结构性解决**。（注意日志名里的 `warm` 指的是"共享 cache 已有历史内容"，不是"这个套件已经调过参"。）

### 3.1 逐节点耗时：88 % 集中在 6 个节点

`--durations=0` 给出的逐节点耗时（`node-durations.tsv` 为完整表格）：

| 节点 | 冷跑 (s) | 热跑 (s) | 倍数 |
|---|---:|---:|---:|
| 17 `window-B2-T2048-H2-HQ8-D64-W256-float16` | 475.87 | 3.37 | 141× |
| 18 `…-bfloat16` | 474.24 | 3.21 | 148× |
| 15 `window-B3-T1024-H2-HQ8-D128-W64-float16` | 451.35 | 1.75 | 258× |
| 16 `…-bfloat16` | 457.81 | 1.68 | 273× |
| 19 `window-B2-T1024-H2-HQ2-D64-W200-float16` | 407.91 | 0.27 | 1511× |
| 20 `…-bfloat16` | 408.34 | 0.25 | 1633× |
| 21–30（varlen 等 10 个） | 28.8–34.6 | 0.06–0.57 | ~100× |
| 其余（dense/轻用例） | 0.04–9.05 | 同量级 | ~1× |

**6 个节点 = 2675.5 s / 3035.9 s = 88.1 %**。而且这 6 个节点全部是 **`window` + 大 shape**（node id 15–20，正好是"3 个最重的 window 形状 × 2 dtype"）。

关键观察：**dense 用例这次是"热"的**（`dense-B3-T1024-D60` 只要 2.10 s），说明它们命中了 11-26 留下的调优表；而**这 6 个 window 形状是第一次真正调参**。

### 3.2 逐阶段 → 具体用例的映射

用共享 cache 中 autotune 写入的 mtime 反推（`phase-events.tsv` + `/tmp/p9/case_map.py`），今天 09:03–09:53 的写入与 6 个慢节点严格一一对应：

```
09:05 fwd fp16        → 15      09:26:53 dkv_grouped fp16
09:06 dqr fp16        → 15      09:28:18 fwd bf16        → 18
09:11 dkv_grouped fp16→ 15      09:31:28 dqr_fused bf16   → 18
09:12 fwd bf16        → 16      09:34:47 dkv_grouped bf16 → 18
09:14 dqr bf16        → 16      09:36:10 fwd fp16        → 19
09:18 dkv_grouped bf16→ 16      09:38:31 dqr_fused fp16   → 19
09:20 fwd fp16        → 17      09:41:35 dkv fp16        → 19
09:23 dqr_fused fp16  → 17      09:42:58 fwd bf16        → 20
09:26 dkv_grouped fp16→ 17      09:45    dqr_fused bf16   → 20
                                09:48    dkv bf16        → 20
```

**每一个慢节点内部都是四段编译/调优**：`fwd` → `bwd_kernel_preprocess` → `bwd_kernel_dqr`（或 `dqr_fused`）→ `bwd_kernel_dkv_grouped`（或 `dkv`）。

---

## 4. 把 3036 s 拆开：到底是"算"还是"等"？

这是本轮最关键的一步。如果只看到"50 分钟"，无法判断是 kernel 慢、还是编译慢，也就无法给出下一步。所以我做了一个**直接测量**：对同一个重节点，分别用"私有全新 cache"和"已调优的共享 cache"跑，并在进程内挂 hook，把耗时分成 `Autotuner._bench`、编译、真实 launch 三段。

### 4.1 冷跑（私有 cache `/tmp/p9_decomp_a`）

节点 `window-B3-T1024-H2-HQ8-D128-W64-float16`：

```json
{"fp32_reference_s": 2.22,
 "operator_first_call_s": 479.66,
 "operator_second_call_s": 0.004,
 "steady_wall_ms_median": 3.28,
 "steady_device_ms": 3.199,
 "compiles": 46,
 "autotune_bench_calls": 46,
 "autotune_bench_s": 476.937,
 "run_outside_bench_s": 0.002,
 "numeric_pass": true}
```

### 4.2 热跑（共享 cache，同一节点）

```json
{"fp32_reference_s": 1.852,
 "operator_first_call_s": 2.683,
 "steady_wall_ms_median": 3.261,
 "compiles": 4,
 "autotune_bench_calls": 0,
 "autotune_bench_s": 0.0,
 "numeric_pass": true}
```

### 4.3 结论（这是可证伪的强结论）

| 分量 | 冷跑 | 热跑 |
|---|---:|---:|
| FP32 参考实现（测试自身） | 2.22 s | 1.85 s |
| **autotune 基准测试** | **476.94 s** | **0.00 s** |
| 编译（bench 外） | 0.00 s | 0.034 s |
| kernel 真实执行（bench 外） | 0.002 s | 0.043 s |
| 稳态单次调用（wall） | 3.28 ms | 3.26 ms |
| 稳态单次调用（设备事件） | 3.20 ms | 3.18 ms |

**99.4 %（476.9 / 479.7）的冷节点时间花在 `Autotuner._bench` 里**。也就是说，**kernel 本身只要 3.3 ms**，而为了给它挑一个配置，要花 8 分钟。`run_outside_bench_s = 0.002 s` 说明：bench 阶段之外的 launch 几乎不占时间——**这就是"等"，不是"算"**。

这次拆分直接回答了"能否区分 compute 与 wait"：**能**。控制手段是"私有全新 cache vs 共享已调优 cache"这一对同设备、同输入、同代码的 A/B，而不是靠猜。

### 4.4 全套层面的 A/B：40.66 s vs 3036.10 s

同一台机器、同一设备、同一输入、同一代码，**完整原始套件**再跑一遍（此时 6 个重形状的调优表已在共享 cache 中）：

```
32 passed, 1 warning in 40.66s
ELAPSED=47  RC=0
```

日志：`agent-results/raw/PARALLAX-009/formal-second-warm.log`

**3036.10 s → 40.66 s，74.6×**。逐节点对比在 `node-durations.tsv`（冷/热/倍数三列）。

这一步是**预先声明并被验证的预测**：如果 3036 s 真是编译/调优，那么调优表补齐后应当掉到分钟级；如果 kernel 真的慢，40 s 不可能。**预测成立**，所以"超时源于调优，不是 kernel 退化"是被证实而非被假设的。

---

## 5. 为什么调优表总是不命中？（机制，已用控制实验证明）

### 5.1 观察到的事实

- 同一个 tuning key `[1024, 128, 4, 64, *fp16]` 在共享 cache 里对应**三个不同的目录**：11-16 07:01（`6UFLZU7U…`）、11-16 11:21（`OKLOQHSK…`）、11-29 09:05（`NCV6UIA7…`）。
- 但 `src/.../parallax/parallel.py` 在 HEAD 上**逐字节相同**（`git diff HEAD` 为空，md5 `8a89292e…` 两个工作区一致）；`libtriton.so` 的 mtime 是 **2026-10-25 09:44:39**，`/opt/flagtree` 下**没有任何 `.py` 比 11-16 12:11 更新**。
- 三个目录里的 `configs_timings` **配置集合与顺序完全相同**（9 项，首项 `{'BK':128,'BS':32}, warps=1, stages=1`）。
- 目录名 = `base32(raw_sha256)`：我用 hex `68abea20…` 解出的 `NCV6UIA7KBKOWTIEQK…` 与今天的实际目录**逐字符吻合**，所以命名规则已确认，不是猜测。

### 5.2 机制：`JITFunction.cache_key` 把**行号**算进哈希

`triton/runtime/jit.py:528` 的 `cache_key`：

```python
self.hash = dependencies_finder.ret + str(self.starting_line_number)
```

**行号参与哈希**。而 `Autotuner.check_disk_cache` 的 pre-image 把 `fn.cache_key` 作为一个位置元素：

```python
key = [triton_key(), backend.hash(), fn.cache_key,
       str(sorted(env_vars.items())), str(tuning_key)] + [str(c) for c in configs]
```

### 5.3 控制实验（`lineshift-control.txt`）

我用两个真实模块做纯 Python 对照（不碰设备、不写 cache）：

```
baseline            line   6  key 46b218afd881c854b8ec2a71
comment above       line   7  key 9e30f4c6aa646c1c9d40ee29  changed=True
shifted +2 lines    line   8  key 1b8578d359c5e994ae15677c  changed=True

comment insertion changes cache_key : True
line shift alone  changes cache_key : True
```

**仅仅插入一行注释**，`cache_key` 就变了。

### 5.4 推论（这是本轮对后续修订最重要的结论）

`parallel.py` 正是每个 PARALLAX 修订都要改的文件。**只要在 kernel 上方增删任何一行（注释、import、常量、分支），该 kernel 的 `cache_key` 就会变，整张调优表立即作废，全套必须重付 ~2700–3400 s 的调优代价。**

这就解释了两件看似矛盾的事，并使它们自洽：

1. 为什么 11-16 有 window 的调优（07:01/11:21 两批），11-26 只有 dense —— 11-16 10:33 的 `5de5483`（row-tile 代码）到 11-16 12:11 的 `5ad35f2` 之间改动了 `parallel.py`，把 11-16 那批 window 调优**孤儿化**了；11-26 的运行按当时的用例顺序只走到 dense 就被杀，没机会重建 window 表。
2. 为什么今天 dense 是热的（命中 11-26 的 dense 表），window 是冷的（11-26 从未为 window 调参）—— 于是 6 个 window 形状在 09:05–09:48 各付一次全量调优，共 ~2675 s。

### 5.5 尚未确定的部分（明确标注为 unknown，不当作结论）

我**没能**把 11-16 11:21 与 11-29 09:05 两个目录的**完整 pre-image 逐元素复现**（`triton_key` / `backend.hash()` / `env_vars` / `configs` 的字符串化细节，与 `Config.__str__` 的精确格式有关）。我尝试的几种 env 假设（`ieee` / 空 / 加 `TRITON_CACHE_AUTOTUNING`）都没有命中目标目录。

**但这不影响主结论**：主结论建立在两组直接测量上——
- 冷/热同节点 A/B：476.94 s vs 0.00 s 的 `_bench` 时间；
- 全套 A/B：3036.10 s vs 40.66 s。

机制解释（行号进哈希）只用于说明"为什么每一轮都要重付"，并且已由 5.3 的控制实验独立证实。**如果后续需要精确追到 pre-image，应当用 `check_disk_cache` 里直接打印 `parts` 的方式，而不是在外面重算**；这一点我列为下一轮的一个候选动作，但**不是**本轮结论的必要条件。

---

## 6. cache 状态（只记录，绝不清空）

按任务要求，**没有清理任何共享 cache**：

| 时刻 | 目录数 | 大小 |
|---|---:|---|
| 开始时 | 5730 | ~5.8 GB |
| 运行中 | 5850 | — |
| 09:49 结束 | 5994 | — |
| 10:31 现在 | **6114** | **6.5 GB** |

按日期统计 parallax 的 `.source` 目录：11-13: 154，11-16: 1184，11-26: 231，11-29: 219（合计 1788）。autotune JSON 目录共 135 个。

**一个曾被误读、现已纠正的点**：早先我注意到"`src` 目录 1788 个、autotune JSON 目录 135 个、交集为 0"，并一度以为这是"缓存永不命中"的证据。**这是错的**：Triton 把 `*.autotune.json` 与编译产物写在**不同的** cache 目录里（autotune 目录只放 JSON，编译目录只放二进制），这是正常设计。决定性证据是 §4.2 的热跑：`autotune_bench_calls = 0`，说明 **JSON 命中确实生效了**。特此更正，避免把正常行为当成缺陷。

### 并发干扰（必须披露）

运行期间另一个 agent 的 GDN2 任务（`PROFILEGDN2-0003`，PID 3310301/3310303/3310306/3323603）在 **CPU 0-31** 上运行，并往**同一个共享 cache** 写 `_chunk_gdn2_*` / `_attn_fwd` 目录；主机 load average 约 24–30。所以：

- **GCU 1 未被共享**（设备绑定已核验），但**共享 Triton cache 被共享**；
- 冷跑与热跑的绝对秒数含**编译期 CPU 争用**成分，**不适合**做跨日精确对比；
- 这不影响"调优 vs 执行"的定性拆分（476.9 s vs 0.00 s 差三个数量级），但**不能**把 3036 s 与 40.66 s 的比值当作干净的加速比。

---

## 7. 与"最快正确实现"的关系（按要求核对真实派发，不引用未经核实的记录）

按研究记录要求，我先核对"最快正确版本"的真实 dispatch 与开关，而不是照抄旧报告的结论：

- PARALLAX-006/007 的静态表（`PARALLAX_STATIC_D64=1`）确实把冷跑从 389.56/386.02 s 降到 36.77/36.44 s（10.59×），autotune 配置数为 **0**，峰值 reserved 从 274.7 MB 降到 6.3 MB；稳态差异在噪声内（ratio 0.974，p=0.071，9/9 符号稳定）。
- PARALLAX-008 的 row-tile（`PARALLAX_ROW_TILE_D64=1`）把整调用从 776–780 µs 降到 620 µs（FP16 与 BF16 均是 −20 %，ratio 0.79）；dkv −41.6 %、dqr −12.4 %、fwd −4~5.7 %。

**但这两者都没有被接受为默认，也都不构成本轮的"速度记录"**：

- PARALLAX-007 明确 STOP 于"把静态表设为默认"（配置脆弱；shipped BF16 DQR 比最优邻居慢 5–8 %）。
- PARALLAX-008 的 row-tile 同样是 **opt-in、默认关闭**。

而 §5.4 的测量显示：今天跑的 3036 s 走的是**默认路径**（`PARALLAX_STATIC_D64`、`PARALLAX_ROW_TILE_D64`、`PARALLAX_FIXED_D64` 三个环境变量**均未设置**，见 `environment.txt`）。所以本轮测到的慢，是**已发布默认值**的慢，不是某个 opt-in 实验分支的慢。

**本轮不主张任何吞吐/加速记录**：正确性刚刚完成，而且 §6 的并发争用使跨日比值不可比。若要主张速度，必须另开修订、在独占 cache 的条件下重做 A/B。

---

## 8. 未解决的疑点（诚实列出）

1. **精确 pre-image 未复现**：见 §5.5。机制（行号进哈希）已由独立控制实验证实，但"11-16 11:21 那个目录到底由哪一组 `parts` 生成"仍未逐元素确认。
2. **3036 s 含编译期 CPU 争用**：GDN2 同跑，load ~24–30。所以"冷跑 = 纯编译成本"是上界估计，不是净成本。
3. **调度器 `checks` 仍为空**：`exec` 因本会话 `launch` 进程持锁而被拒（`run is not active or reviewable`）。本轮结果只能记为"正式等价补充运行"。要让 `checks` 落地，需要结束当前会话的 `launch` 进程后重新 `exec`——这会改变会话状态，我没有擅自做。
4. **第 14 号节点在上一轮的确切死亡点**：由"13 个点 + 20 次 autotune 写入全部落在节点 5–10"推出，属**强推断**而非直接日志（上一轮只有 `-q`，没有逐用例输出）。这是上一轮命令行的缺陷，不是本轮的推断错误。

---

## 9. 下一步：一个由证据驱动、可证伪的动作

**不要**继续调 kernel（§4 已证明 kernel 只要 3.3 ms，调它没有意义）。**也不要**把静态表或 row-tile 设为默认（已被 007/008 否决）。

**建议的单一动作**：给 autotune 的 key 增加一个**与源码行号解耦的稳定标识**，让小改 `parallel.py` 不再作废整张表。

具体做法（最小、可回退、不碰数值与路由）：
在 `parallel_parallax_*_kernel` 上显式传入稳定的 `cache_key`（或 `Autotuner` 的 `key=` 参数），用"kernel 语义版本字符串"替代 `starting_line_number`。这样：
- **不改变**任何 kernel 的生成代码、数值、dispatch、窗口/路由逻辑；
- 只有当 kernel **语义**真的变化时才需要人工 bump 版本号；
- 纯注释/import/重排不再触发全量重调。

**可证伪的预测**：在此改动之后，
- 冷跑**第一次**仍会付出 ~2700 s（这是不可避免的，因为旧表本来就没命中）；
- 但**第二次**修改 `parallel.py` 的无关注释后再跑，**应当仍然 40 s 量级**，而不是退回 3000 s 量级。

**判据**：在同一设备、同一输入、同一代码下，做"加一行注释 → 跑全套"的 A/B。若时间仍 ~40 s，预测成立；若回到 ~3000 s，则我的机制解释被推翻，需要回到 §5.5 用 `check_disk_cache` 直接打印 `parts` 重新定位。

**这一动作必须另开修订**，因为：(a) 它改的是 runtime 的缓存策略，不是 kernel；(b) 本轮的职责是"把超时成因查清 + 正确性跑通"，不是引入新机制；(c) 它需要独占 cache 的干净 A/B，而本轮环境有 GDN2 争用。

---

## 10. 复现指令

### 10.1 完整原始套件（正式等价运行）

```bash
ssh -o BatchMode=yes -i /home/dsagent/.ssh/id_ed25519 -p 22226 gcuagent@127.0.0.1
cd /workspace/agent-workspaces/parallax-kernel-profile-1/.cache/revision-workspaces/parallax-009
export PYTHONPATH="$PWD/src:$PWD:/opt/flagtree"
export TORCH_GCU_ENABLE_INT64_AND_UINT64=1
export TRITON_CACHE_AUTOTUNING=1

timeout --signal=TERM --kill-after=10s 14400s taskset -c 32-63 \
  /flagos/bin/python -c "import sys,torch,torch_gcu,pytest; \
    torch.gcu.set_device(1); assert torch.gcu.current_device()==1; \
    raise SystemExit(pytest.main(sys.argv[1:]))" \
  tests/flag_attn/test_parallax.py -q -vv --durations=0
```

- **冷跑**（重形状未调优）：~3036 s
- **热跑**（同一 cache 再跑一次）：~41 s

### 10.2 单节点冷/热拆分

```bash
export PYTHONPATH="$PWD/src:$PWD:/opt/flagtree"
export PARALLAX_WS="$PWD"

# 冷：私有全新 cache
rm -rf /tmp/p9_cold && mkdir -p /tmp/p9_cold
TRITON_CACHE_DIR=/tmp/p9_cold taskset -c 32-63 /flagos/bin/python \
  agent-results/scripts/parallax009_decompose.py \
  --case window-B3-T1024-H2-HQ8-D128-W64 --dtype float16 --mode cold

# 热：共享 cache（不要清空）
unset TRITON_CACHE_DIR
taskset -c 32-63 /flagos/bin/python \
  agent-results/scripts/parallax009_decompose.py \
  --case window-B3-T1024-H2-HQ8-D128-W64 --dtype float16 --mode warm
```

### 10.3 行号进哈希的控制实验（纯 Python，不碰设备）

```bash
export PYTHONPATH=/opt/flagtree
taskset -c 32-63 /flagos/bin/python agent-results/scripts/parallax009_lineshift.py
```

### 10.4 调度器记录（当前会被拒，附原因）

```bash
cd /home/dsagent/gcu-agent-orchestrator
python3 -m orchestrator --config config.json exec PARALLAX-009 correctness target
# → orchestrator: run is not active or reviewable
#   原因：本会话的 `launch PARALLAX-009`（PID 2549554）仍持有 gcu1.lock
```

---

## 11. 证据清单

`agent-results/raw/PARALLAX-009/`：

| 文件 | 说明 |
|---|---|
| `formal-full-warm.log` | 冷跑全套：**32 passed in 3036.10s**，RC=0 |
| `formal-second-warm.log` | 热跑全套：**32 passed in 40.66s**，RC=0 |
| `node-durations.tsv` | 逐节点 cold / warm / ratio |
| `decompose-cold.json` | 单节点冷跑拆分（`_bench` 476.94 s，kernel 3.28 ms） |
| `decompose-warm.json` | 单节点热跑拆分（`_bench` 0.00 s） |
| `cachekey-trace.jsonl` | 4 个 kernel 的 cache dir + 命中情况 |
| `lineshift-control.txt` | 注释/位移改变 `cache_key` 的控制实验 |
| `phase-events.tsv` | 阶段 → 用例的时间映射 |
| `environment.txt` | 版本、env、cache 状态、设备 |
| `device-binding.txt` | 设备 1 → `/dev/gcu2` → `33:00.0` 的完整链路 |
| `collected-nodeids.txt` | 32 个 node id 全表 |
| `run-command.txt` | 实际命令行 |

脚本：`agent-results/scripts/parallax009_{decompose,cachekey,lineshift}.py`

**本报告与上述证据均在本工作区内提交，未 push。**
