# 燧原 S60 MSA Prefill TopK 选择实验

## 目标与基线

对照 GCU IR A-K 预取 Direct `ahead_alpha_akgcu` 与现有的每程序 16 query 串行 TopK。在同一批输入上比较一次全量 bitonic 排序、逐轮 score/index 组合归约，以及截断 bitonic merge。目标为 BF16 B1 Q1024 KV16384 KVH1 H8 D128 TopK16，Score 使用 page-major 布局。FlagAttention 工作树固定在 `26368f05f4c93d574597f5c47b039fabd7add726`。同一张 GCU 5（PCI `0000:83:00.0`）串行独占运行。

## 全量排序与组合归约

| TopK 实现 | TopK 三轮中位数范围 | 整链三轮中位数范围 | 整链配对中位差范围 |
|---|---:|---:|---:|
| 基线 tile 16 | 0.5566–0.5572 ms | 3.8789–3.8839 ms | — |
| 全量 bitonic tile 4 | 2.8805–2.8806 ms | 6.1981–6.2106 ms | +2.313–2.328 ms |
| 全量 bitonic tile 8 | 1.9720–1.9721 ms | 5.2943–5.3005 ms | +1.407–1.419 ms |
| 组合 argmax tile 16 | 0.6919–0.6927 ms | 4.0131–4.0151 ms | +0.129–0.132 ms |

每轮 24 对，共三轮。三种候选的 TopK 延迟各有 72/72 对增加。单独记录选页 kernel 的设备 event，另跑完整链路且仅加首尾 event。基线的 Torch、FlagTree、编译缓存环境与各 arm 一致。所有 arm 在默认输入和种子 17、73、127 的 TopK ID 及 BF16 attention 输出逐字节一致。三个构造 prefix 的 CPU oracle 检查通过，覆盖同分按页号、NaN、±Inf、±0、init/local 页优先级及 `-1` 补位。

全量 bitonic 会搬移配对 FP32 score / int32 page ID。GCU IR 中 sort4/sort8 分别有 401/413 个 `memref.dma_wait` 静态位置，tile16 基线有 58 个。这与两种排序路径变慢一致。静态位置数量会受分支和循环影响。组合 argmax 把读 score 和 index 的两个选择步骤并为 tuple 归约，其 GCU IR 展开了更多 `arith.cmpf`，编译器仍需执行多轮归约。

## 截断 bitonic 选择

截断版本先按每 16 项构造 bitonic 序列，合并时配对保留较优项，候选宽度按 128、64、32、16 递减。对交换与裁剪规则的 1,000 个 CPU 样本验证通过。FlagTree GCU 在降低用于 split 的多维 transpose 时触发 `please check layout of this transop` 断言。将成对裁剪改成二元素 tuple reduce 后，仍触发 `bad slice layout parent`，因此该版本只有离线编译结论。见 `offline-reduce.log`。

## 复现

复制本目录顶层的七个 Direct 依赖文件和 `full-sort/` 下的三个 Python 文件到同一容器目录 `/tmp/msa-topk-select`。沿用独占锁及 `taskset -c 160-191`，从固定 FlagAttention 工作树启动。Python 使用 `/flagos/bin/python`，`PYTHONPATH` 包含工作树的 `src`、工作树根和 `/opt/flagtree`。设置 `TOPS_VISIBLE_DEVICES=0,1,2,3,4,5`，并用 `TRITON_CACHE_DIR=/tmp/msa-topk-select/cache` 保留冷编译产物。

```sh
/flagos/bin/python -u /tmp/msa-topk-select/bench_cached.py sort4 sort8 pair16
```

`full-sort/board-cached.log` 保存全部配对样本和正确性检查，`fatbins.sha256` 记录设备二进制的 SHA-256。`full-sort/board.log` 保留第一次冷编译及 240 秒超时的原始记录。

离线编译可将本目录顶层的 `precompile.py` 和 `select_kernels.py` 放在同一目录，在相同 FlagTree 环境下运行 `/flagos/bin/python -u precompile.py 2 4`。`3 4` 检查 split/join 版本。
