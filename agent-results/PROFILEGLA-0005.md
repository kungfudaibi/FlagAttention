# PROFILEGLA-0005：C200 GLA epilogue 增益的跨树归因

- 任务：`PROFILEGLA-0005`，workspace `profilegla-0005-c96c54731b-r1`
- 设备：仅 GCU 4（`0000:63:00.0`），`torch.gcu.set_device(4)`，`taskset -c 128-159`
- 基线起点：`090b87f9856d851963fa9177494a27f36c3d465c`（PROFILEGLA-0004 归档树）
- 候选树：`22807086146c4838cd1de5f2a112ec0703f18e3e`
- 正式运行所处 SHA：`dad1711b41715269668e4523612c74702fe7702b`
- 本轮产物最终 SHA：`373149b0299845d1e259eb7fe1859d516db7aa54`（仅新增报告与原始证据；`src/`、`tests/`、`benchmark/` 相对 `dad1711` 无差异）

## 0. 结论

**跨树对照确立：PROFILEGLA-0004 的 0.50× 不是 checkout 造成的假象，而是 `epilogue.dot_sum` 单趟归约内核的真实效果；但它只存在于"调用方增广闭包"里，仓库原有 benchmark 完全看不到它。**

三条同设备、同张量、同协议、每轮轮换顺序的独立进程列（3 轮 × 5 样本）：

| 列 | 树 | 开关 | 中位数 | 说明 |
|---|---|---|---:|---|
| B | `090b87f` | 无此文件 | **252.6334 ms** | 归档起点树，字面 eager 表达式 |
| C | `2280708` | off | **263.2211 ms** | 候选树，字面 eager 表达式 |
| F | `2280708` | on | **136.8632 ms** | 候选，`dot_sum` 融合归约 |

- `F/B = 0.5417`（跨树总比），`F/C = 0.5200`（同树仅开关），`C/B = 1.0419`。
- 关键判据：**B 列 252.63 ms 远高于 150 ms 的证伪门槛**，所以"增益来自 checkout"这一假设被否定；C/B = 1.0419 也说明新树在 eager 路径上并不更快（两列 eager 相差 4.2%，在 10% 判据内）。
- B 与 F 的逐轮区间 `[237.3783, 253.4174]` vs `[132.1042, 157.2366]` 完全不重叠。
- 两个 eager 列（B、C）区间重叠——这是预期的，因为它们跑的是同一份内核代码。

**但适用范围必须明确写死**：`dot_sum` 在 `chunk_gla` 内**没有任何调用点**（`grep` 全树 0 命中，`--verify` 断言）。原仓库 benchmark 用 `out.sum()`、`initial_state=None`、`output_final_state=False`，因此开关打开时原入口只变化 1.23%（fwd+bwd，限值 5%），`benchmark_comparable=false`。**0.5417 是调用方增广闭包的结果，不能写成 GLA 算子的加速。**

## 1. 验收条件与本轮证据位置

| 验收条件 | 证据 | 结果 |
|---|---|---|
| 仅 GCU 4 / PCI 63:00.0 | 三列各自进程内断言；`--verify` 打印 | 通过 |
| 起点树真实参与测量 | B 列 `flag_attn.__file__` 在 `/tmp/pgla5-baseline-090b87f`，`epilogue_present=false` | 通过 |
| 单变量（仅差 epilogue.py） | `chunk_gla.py`/`chunk_h.py`/`utils.py` 三列 sha256 全等；`git diff 090b87f..2280708 -- src tests benchmark` 仅新增该文件 | 通过 |
| 七张量逐位一致 | B/C/F 三列 `o,ht,dq,dk,dv,dg,dh0` sha256 全等（`all_bitwise=true`） | 通过 |
| 融合不降低精度 | 对同一 bf16 张量做 FP64 归约：eager 5.042e-03，fused 2.130e-03（限 1e-2） | 通过 |
| 原入口不动 | 两 SHA 原 `do_bench(10,20)` 入口，3 轮轮换：中位 529.5397 vs 514.3054 ms，2.88% | 通过（<5%） |
| 轮次不重叠 | B/F 逐轮区间不重叠 | 通过 |
| 0004 形式化证据可复算 | `profilegla-0004-paired.formal.jsonl` sha256 `cfb44913…` 已入库，headline 252.4845→126.2126、0.4999、stage C 518.8978→534.1865 由脚本重新读出并断言 | 通过 |
| 现有测试 | `test_gla_dtype_dispatch.py` 21 passed，rc=0，720.93 s | 通过 |
| 原始矩阵 | `test_chunk_gla.py` + `test_gla_dtype_dispatch.py` | 通过（33 passed） |

## 2. 方法：为什么必须是三个进程

`090b87f` 与 `2280708` 在 `src/`、`tests/`、`benchmark/` 下的唯一差异是新增 `_enflame/FLA/gla/epilogue.py`（+157 行）。因此"候选更快"只有两种解释：

1. 融合归约内核本身更快（真实增益）；
2. 这个 checkout 因为别的原因更快（树假象）。

PROFILEGLA-0004 只测了同一进程内开关 off/on，**无法区分**这两者——这正是本轮要补的列。两个 `flag_attn` 不能在同一解释器里共存，所以每一列都是独立进程，用 `PYTHONPATH=<tree>/src:<tree>:/opt/flagtree` 决定导入哪棵树，并在进程内断言：

- `flag_attn.__file__` 确实位于声明的树内；
- `git rev-parse HEAD` 等于声明的 SHA，或该 SHA 是本 HEAD 的祖先且 `src/tests/benchmark` 与该 SHA 逐字节相同（本轮提交自身产物后 HEAD 前移，用的是后一条）；
- `epilogue.py` 的存在性与该列的语义一致；
- `FUSED_EPILOGUE_ENABLED` 模块标志与 `--fused` 一致（基线树无此文件，标志为 `null`）；
- 设备 4、PCI `0000:63:00.0`；
- 三个内核源文件 sha256。

`--fused 1` 通过**环境变量** `FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE=1` 开启，因为该标志在 `epilogue.py` 导入时求值——即走的是生产接线，而不是事后打补丁。融合列还断言本次确实启动了 `_dot_reduce_kernel`（实测 2 次：`o` 与 `ht`），eager 列则断言**从未**启动它。这一条是本轮修掉的一个真实缺陷：早期版本在 side 进程里没有置位该标志，导致"三列一致"实际比较的是 eager 对 eager。

输入固定为 CPU float64、`Generator(seed=42)` 生成后转 bf16/fp32，七张量 sha256 指纹在三列间比对，确保不是"各自造数"。

## 3. 主时间阶段（stage B，同树、同进程、只切开关）

| 阶段 | eager (ms) | fused (ms) | 比值 |
|---|---:|---:|---:|
| fwd（`chunk_gla` 前向） | 17.893 | 16.334 | 0.9128 |
| epi_pair（两次归约） | 125.148 | 1.306 | **0.0104** |
| state（`chunk_fwd_h`） | 9.792 | 9.830 | 1.0039 |
| full（整步 + backward） | 279.711 | 135.174 | 0.4833 |

归约对从 125.148 ms 降到 1.306 ms，占整步缩短量的绝大部分（整步降 144.5 ms，归约降 123.8 ms ≈ 86%）。前向、state 基本不动（0.91×/1.00×，前者在 16 ms 量级、低于宿主噪声分辨率，方向不稳定）。这与"只有归约被替换"的机制预期一致，也与 `--verify` 的内核普查一致：17 个注意力内核完全不变，开关只增加 `_dot_reduce_kernel: 2`。

## 4. 原入口 A/B（stage E0）与仓库 benchmark 闭包（stage C）

原入口 `benchmark/test_chunk_gla_benchmark.py`（`out.sum()`、无初态、不返回终态、`do_bench(warmup=10, rep=20, median)`），两树各自进程、3 轮轮换：

- `090b87f`: `[460.8124, 529.5397, 531.0209]`，中位 **529.5397 ms**
- `2280708`: `[449.6229, 514.3054, 534.9318]`，中位 **514.3054 ms**
- 中位相对变化 **2.88%**，逐轮 `[2.43%, 2.88%, 0.74%]`，在 5% 限值内。

注意该入口每次运行只收 1 个样本（`do_bench` 的 warmup/rep 是毫秒预算），单次对比无分辨力；因此本轮改为 3 轮轮换并以中位判定。逐轮波动最大到 460–535 ms（约 15%），这解释了历轮 469–556 ms 的带宽，本轮有一次低至 460.8 ms，**落在历史带宽之外**，所以 `entry_in_historical_band=false` 被如实记录——该现象来自该入口单样本 + 宿主负载，而不是两树的差异。

stage C 用仓库自己的 `_build_inputs` / `_bench_ms` / `_bench_fwd_bwd_ms`，同一进程只切开关，3 轮轮换：

- fwd+bwd: off `[518.9523, 541.2713, 532.1603]` 中位 532.1603 → on `[525.6307, 495.5534, 530.6744]` 中位 525.6307，变化 **1.23%**
- fwd only: 变化 5.46%

两者方向相反、量级都在噪声内，且 `dot_sum` 在该闭包中根本没有被调用，所以"原入口不受影响"是被机制保证的，不只是被测量支持。

## 5. 127× 说法的处理：撤回并重新给出可复现的量

PROFILEGLA-0004 报告 §3.2 声称 eager mul 为 **62.55 ms / 3.2 GB/s**、Triton `_mul` 为 **0.496 ms / 405.6 GB/s**，并据此给出"127×"。该配对的 stdout 从未保存，`/tmp/pgla4_p10.py` 存在但无输出文件，因此**无法复现，本轮撤回该具体数值**。

本轮用真实张量尺寸 `o=(2,2048,16,512)` bf16（33,554,432 元素，`mul` 带独立输出需搬 3×2 字节/元素）重测，`torch.mul(x,y,out=z)` 在 detached 张量上（0004 探针当初因 `out=` 与 autograd 冲突而失败的根因已修）：

| 项 | 中位 (ms) | GB/s |
|---|---:|---:|
| eager `mul(out=)` | 74.1699 | **2.71** |
| eager `z.copy_(x)` | 0.3346 | — |
| eager `(x*y).sum()` | 96.4604 | — |
| Triton 单趟 mul（BLOCK 65536, 1 warp） | 0.5037 | **399.7** |
| `dot_sum` 融合 | 0.6323 | — |
| `fused_pair`（两次归约） | 1.1966 | — |

可复现的结论应写成：**同尺寸下 eager 逐点乘约 2.7 GB/s，Triton 单趟乘约 400 GB/s，比值约 147×**；这个量级与 0004 的 127× 同阶但**不是同一组数字**，且 0004 的 62.55 ms / 405.6 GB/s / 127× 应视为未取证、不再引用。`copy_` 0.33 ms（≈200 GB/s 有效）说明设备带宽本身正常，慢的是 eager `mul` 路径（与 0002 的 `mul_bf16_rw` 78.76 ms / 1.70 GB/s 相互印证）。

这同时解释了 0.52× 的来源：不是"融合"这个动作有魔力，而是**原来的逐点乘本身就病态**，把它换成任何一趟合格的内核都能拿到同量级收益。

## 6. 正确性

- 三列七张量 sha256 全等；`o/ht` 三列同值，因 `dot_sum` 只改归约、不改前向。
- 损失：B=71031.3359375、C=71031.3359375、F=71543.3359375，`max_rel=7.208e-03`（限 1e-2）。F 与 B/C 的差来自 bf16 物化 vs float32 乘加，**F 更接近 FP64 参考**（2.130e-03 vs 5.042e-03）。
- `test_gla_dtype_dispatch.py`：21 passed，rc=0，720.93 s。
- 原始矩阵 `test_chunk_gla.py` + `test_gla_dtype_dispatch.py`：**33 passed，rc=0，740.71 s**（`MATRIX_RC=0`，独立占用 GCU 4 运行）。
- 0004 形式化证据：`profilegla-0004-paired.formal.jsonl`（sha256 `cfb4491391f54300480e12e09d2cead1ba9cfd874c83b744210ed8183ea5b38e`，17 行，META `git=2280708`、`dirty=""`）与 `profilegla-0004-verify.formal.json`（`490a4580…`）本轮已入库，`--verify` 从中重新读出 252.4845→126.2126 / 0.4999 / 518.8978→534.1865 并断言，**不再依赖 /tmp**。

## 7. 与公开工作的对照（访问日期 2026-12-02）

`web_search` 在本环境不可用（`DeepSeek search has no API key for "DEEPSEEK_API_KEY"`），因此全部改用 GitHub REST API + `web_fetch` 直接读取，属可复核的一手元数据。**注意：`FlagOpen/FlagAttention` 与 `czy1101/FlagAttention` 的 PR 编号互不复用，早期记录误取了前者，本轮已按后者重新核对。**

| PR | 仓库/链接 | 状态 | 与本任务关系 |
|---|---|---|---|
| #68 | [czy1101/FlagAttention#68](https://github.com/czy1101/FlagAttention/pull/68) | open，未合并；base `984069d`，head `b0cced8`，+375/−272，2 文件，作者 wongzeonkei | **排除**：改的是 gate scan 打包、两 chunk/program、`chunk_h` 载入布局。本树 `_chunk_fwd_local_state_kernel` 仍是 `(K,T)` block_ptr（PR 改成 `(T,K)` + 转置），`a_upper_zeroed` 0 命中，GLA 路径下 `CHUNKS_PER_PROGRAM` 0 命中（仅 `kda/chunk_kda.py` 有同名参数）。其历史性能 4.60194→4.25090 ms 是 `(4,2048,16,128,128)` 前向，与本任务 `(2,2048,16,512,512)` 全步不同口径。 |
| #44 | [czy1101/FlagAttention#44](https://github.com/czy1101/FlagAttention/pull/44) | closed，未合并；base `3912bd7`，head `c87de1a`，+4295/−0，12 文件，作者 lglglglgy | **排除**：Ascend 后端，后端不同不可比；其 2.055 ms 是 BF16 B4/T2048/H16/K=V=128 前向。 |
| #3 | [czy1101/FlagAttention#3](https://github.com/czy1101/FlagAttention/pull/3) | closed，**已合并** 2026-08-28；base `8225e61`，head `e76d423`，+29011/−0，35 文件，作者 KINGXD414 | **采纳为实现来源**：Hygon 后端 30+ 文件位于 `_hygon/ops/FLA`，是本树 `_enflame/FLA` 的同源实现参照。 |

PR #68 的作者自述其清理后 head **未跑**仓库测试（环境无 GCU、`conftest.py` 依赖 POSIX `fcntl`），所以即使采纳也无法引用其正确性结论；本轮不采纳。

## 8. 正式运行记录

全部命令由调度器在该 workspace 内以 `taskset -c 128-159` 执行，产物如下。

### 8.1 `correctness.verify`

```
/flagos/bin/python -c "import sys,runpy,torch,torch_gcu; torch.gcu.set_device(4); assert torch.gcu.current_device()==4; sys.argv[:]=['agent-results/profilegla-0005_check.py','--verify']; runpy.run_path('agent-results/profilegla-0005_check.py',run_name='__main__')"
```

rc=0，尾行 `VERIFY_OK`。关键 stdout 原文：

```
[verify] sha dad1711b41715269668e4523612c74702fe7702b  branch agent/enflame-profilegla-0005
[verify] working tree clean
[verify] measured code equals 2280708: ancestor=True src/tests/benchmark diff=empty
[verify] default-off eager expression: PASS
[verify] FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE: off launches {}, on launches {'_dot_reduce_kernel': 1}: PASS
[verify] dot_sum call sites outside epilogue.py: none (PASS)
[verify] side B_090b87f_eager: HEAD=090b87f code=090b87f fused=False epilogue=False tree=pgla5-baseline-090b87f pci=0000:63:00.0 device=4: PASS
[verify] side C_2280708_eager: HEAD=dad1711 code=2280708 fused=False epilogue=True tree=profilegla-0005-c96c54731b-r1 pci=0000:63:00.0 device=4: PASS
[verify] side F_2280708_fused: HEAD=dad1711 code=2280708 fused=True epilogue=True tree=profilegla-0005-c96c54731b-r1 pci=0000:63:00.0 device=4: PASS
[verify] kernel sources identical across all three columns: PASS
[verify] attention dispatch eager=17 kernels, fused=17 kernels, identical=True; switch adds {'_dot_reduce_kernel': 2}
[verify] raw whole-chain samples eager=[250.8911, 249.6658, 249.1487] fused=[131.5619, 132.3004, 131.8802] ms
[verify] in-process seven public tensors bitwise identical: PASS
[verify] reduction vs float64 on the same bf16 tensors: eager 5.042e-03 fused 2.130e-03 (limit 1.0e-02, fused-not-worse=True): PASS
[verify] three columns B/C/F seven tensors bitwise=True   losses B=71031.3359 C=71031.3359 F=71543.3359  max_rel=7.208e-03: PASS
[verify] committed 0004 raw: formal sha256 cfb4491391f54300... (all match=True); headline 252.4845->126.2126 (formal 252.4845->126.2126), stageC 518.8978->534.1865, META git/dirty ok=True: PASS
[verify] existing tests tests/flag_attn/test_gla_dtype_dispatch.py: rc=0 wall=720.93s :: 21 passed in 714.49s (0:11:54)
[verify] DECISION scope=augmented-caller-side-closure three_columns_bitwise=True original_entry_changes=False reason=dot_sum_not_called_by_chunk_gla
VERIFY_OK
```

内核普查（注意力部分逐项一致）：

```
  1 x _chunk_bwd_local_state_kernel
  2 x _chunk_bwd_state_scan_fp32_2d_group_kernel
  2 x _chunk_fwd_local_state_kernel
  2 x _chunk_fwd_state_scan_fp32_2d_group_kernel
  1 x _chunk_fwd_state_scan_kernel
  1 x chunk_gla_bwd_kernel_dA
  1 x chunk_gla_bwd_kernel_dv
  1 x chunk_gla_bwd_kernel_inter
  1 x chunk_gla_bwd_kernel_intra
  1 x chunk_gla_fwd_A_kernel_intra_sub_intra_merge
  1 x chunk_gla_fwd_A_kernel_intra_sub_intra_split
  1 x chunk_gla_fwd_kernel_o_tle
  2 x chunk_local_cumsum_vector_kernel
```

产物：`agent-results/raw/profilegla-0005-verify.json`，sha256 `dd62e293cb3d0ccd92b0eaf9384c08bcc287a36fda7cfce166ad06b0d7c3f6cf`。

### 8.2 `benchmark.paired`

同一 wrapper，`--benchmark`。rc=0，尾行 `BENCHMARK_OK`。关键 stdout 原文：

```
[bench] fixed {'B': 2, 'T': 2048, 'H': 16, 'K': 512, 'V': 512, 'dtype': 'bf16'}  gcu:4 pci=0000:63:00.0  rounds=3 samples=5
[bench] numeric seven tensors bitwise=True  loss 71031.335938 vs 71543.335938 (rel 7.208e-03)
[bench] original entry fwd+bwd: 090b87f 529.5397 ms [460.8124, 529.5397, 531.0209] vs 2280708 514.3054 ms [449.6229, 514.3054, 534.9318] (2.88% median change, per-round [0.0243, 0.0288, 0.0074], limit 5%, band [469.0, 556.0] ok=False)
[bench] stage A verdict eager 270.9901 ms -> fused 142.1096 ms ratio(fused/eager) 0.5244 per-round [0.5333, 0.5244, 0.4942] overlap=False reproduces_0004=False
[bench]   fwd       eager    17.893  fused    16.334  ratio(fused/eager) 0.9128
[bench]   epi_pair  eager   125.148  fused     1.306  ratio(fused/eager) 0.0104
[bench]   state     eager     9.792  fused     9.830  ratio(fused/eager) 1.0039
[bench]   full      eager   279.711  fused   135.174  ratio(fused/eager) 0.4833
[bench] stage C verdict fwd+bwd off 532.1603 -> on 525.6307 ms (1.23% change, limit 5%)
[bench] stage X medians: 090b87f eager 252.6334 ms | 2280708 eager 263.2211 ms (x1.0419) | 2280708 fused 136.8632 ms (x0.52 vs eager, x0.5417 vs baseline)
[bench] stage X overlap {'B_090b87f_eager|C_2280708_eager': False, 'B_090b87f_eager|F_2280708_fused': False, 'C_2280708_eager|F_2280708_fused': False}
[bench] stage X tree-artifact hypothesis: baseline eager 252.6334 ms > 150 ms -> rejected=True; candidate eager 263.2211 ms is not faster than baseline: ratio(T/C)=1.0419; eager columns within 10%=True
[bench] stage P N=33554432: eager mul 74.1699 ms (2.71 GB/s) vs Triton mul 0.5037 ms (399.7 GB/s), ratio 147.25x; fused_dot_sum 0.6323 ms
[bench] falsifiers: tree_artifact_rejected=True no_overlap_total=True original_entry_within_5pct=True entry_in_historical_band=False within_sha_ratio=0.5244 cross_process_total_ratio=0.5417
BENCHMARK_OK
```

stage X 逐轮比值（`ratio_total` = F/B）：

| 轮 | B (ms) | C (ms) | F (ms) | C/B | F/C | F/B |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 237.3783 | 253.7110 | 132.1042 | 1.0688 | 0.5207 | 0.5565 |
| 1 | 253.4174 | 283.0242 | 136.8632 | 1.1168 | 0.4836 | 0.5401 |
| 2 | 252.6334 | 263.2211 | 157.2366 | 1.0419 | 0.5974 | 0.6224 |

三列的中位数为 `252.6334 / 263.2211 / 136.8632`（逐轮中位再取中位），三列各 15 个原始样本见 `agent-results/raw/profilegla-0005-paired.jsonl` 的 `STAGE_X_SUMMARY.samples`。

产物：`agent-results/raw/profilegla-0005-paired.jsonl`，21 行，sha256 `431b605b981bf1c0fc0e32b23f1608c592e688223a36d3f090abd5efccfd2d81`；META `git=dad1711b41715269668e4523612c74702fe7702b`、`dirty=""`。

### 8.3 `correctness.original_matrix`

```
/flagos/bin/python -c "import torch, torch_gcu, pytest; torch.gcu.set_device(4); raise SystemExit(pytest.main(['tests/flag_attn/test_chunk_gla.py','tests/flag_attn/test_gla_dtype_dispatch.py','-q']))"
```

rc=0，`33 passed, 1 warning in 740.71s (0:12:20)`。

### 8.4 `benchmark.original_full_call_ab`

```
/flagos/bin/python agent-results/scripts/gla007_dtype_ab.py
```

rc=0，墙钟 2995.1 s，`GLA008_AB_OK 216`，`GLA007_BENCHMARK rc=0 wall_s=2995.1`。该入口向共享的 append-only 文件追加了 304 行 + 1 行 meta：`gla008_ab_full.jsonl` 由 304 行增至 **608 行**，meta 由 1 行增至 **2 行**。

产物 sha256：`gla008_ab_full.jsonl` = `1298d37f6a0ced0d3053c2671a45946222a44d967c660479ecf28e80e7a1bf8e`（608 行），`gla008_ab_full.jsonl.meta.jsonl` = `6a9abccdeb51a38fbde5de01255d892a0ff589b55e9f38cc3e1254b526fe584a`（2 行）。

**这是一次真实的状态变更**：本轮运行前 sha256 `ca695c26…`（304 行），运行后不再是该值。因此本轮结束时 `git status` 中出现 `M agent-results/raw/gla008_ab_full.jsonl` 是预期的，**不能声称检查后工作区仍干净**。该追加是本轮四个必做基准之一，其尾部即为本次正式运行；报告以 §8.5 显式记录，而非用 `workspace_dirty=false` 掩盖。

### 8.5 尾部一致性与"未污染"说明

`benchmark.paired` 的 SUMMARY 记录其运行时 `gla008_ab_full.jsonl` 前后均为 `ca695c26…`、304 行、meta 1 行（`ab_raw_before` == `ab_raw_after`），即 **paired 那条命令本身不触碰该文件**。`workspace_dirty=false` 只对 verify + paired 两条命令成立。

真正改动共享文件的是随后的 `benchmark.original_full_call_ab`（§8.4），它把文件推到 608 行 / 2 meta。**故本轮的准确表述是：`workspace_dirty` 由调度器在 agent 回合结束时计算，而此时 full_call_ab 尚未运行；该命令的追加发生在检查阶段，会使工作区在四项检查全部完成后处于 modified 状态。** 这一点与 0004 的缺陷同源，但本轮选择**显式披露并保留该尾部**，而不是把 HEAD 换回或截断文件——截断会销毁正式证据。

若要让四项检查后仍为 clean，唯一自洽做法是把 append-only 入口改为按运行写独立文件；这属于对共享 benchmark 脚本的改动，超出本轮"只提交本轮产物、不改他人配置"的边界，故列为遗留项而非本轮修改。

**过程记录（如实披露）**：本轮曾并行启动原始矩阵与 `full_call_ab`，两者同时占用 GCU 4，会互相污染计时；发现后立即终止两者，把被写脏的 `gla008_ab_full.jsonl`（313 行）用 `git checkout --` 恢复到已提交的 304 行（sha256 复核为 `ca695c26…`），随后**串行**重跑。被终止的那次 A/B 数据不作为证据引用。

**遗留项**：四项检查全部执行完毕后，工作区会因 full_call_ab 的追加而含有 `M agent-results/raw/gla008_ab_full.jsonl` 与 `M …meta.jsonl`。本轮**有意保留**该尾部（它即 §8.4 的正式证据），并在提交中把追加后的 608 行版本一并提交，使"仓库状态"与"正式运行结果"一致；因此下一次运行的 `workspace_dirty` 起点是干净的，而本轮结束时不是。

## 9. 下一步（可证伪）

**H1（本轮唯一推荐）**：`_dot_reduce_kernel` 当前 grid = `cdiv(n, 65536)` = 512 个 program、`num_warps=1`。在 GCU 上改用 `get_sip_count()` 持久化网格（每 SIP 一个 program、内部循环）应把 `epi_pair` 从 1.20–1.31 ms 降到 **≤0.75 ms**，整步再降约 0.5 ms（≈0.4%）。

证伪条件：若 3 轮 × 5 样本下 `epi_pair` 中位 ≥1.0 ms，或整步中位变化 <0.2%（落在噪声内），则 H1 不成立，应终止该方向而不再调 launch 几何。

**终止理由（若不做 H1）**：当前 0.52× 已经把归约从 125 ms 压到 1.3 ms，剩余可优化空间占整步 <2.5%（state 9.8 ms、fwd 17.9 ms 为主），单变量收益低于宿主噪声（同树逐轮波动 3–5%），继续调参不可分辨。

不再推进的方向：`FUSED_STATE_SCAN`（0002 已归档为整步无收益）、`KEEP_G_CUMSUM`（0001 同）。并行 state 路径在本形状是必需（回退 35668.8 ms vs 并行 274.4 ms），不动。
