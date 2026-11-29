# 燧原 C200 MSA 16K Prefill 优化进展

当前板测配置为 **GCU IR A-K 预取 + TopK 每程序 16 行**。在固定 BF16、B=1、Q=1024、KV=16384、Q heads=8、KV heads=1、D=128、TopK=16 的输入上，Direct 中位延迟 **2.3431 ms**，全链 **3.8770 ms**。同轮固定 TopK 16 行，对原 `ahead_alpha_vector` 的 Direct 和整链配对中位收益分别为 **146.6 µs** 和 **149.3 µs**。见 [三臂原始日志](./k-prefetch/maintainable/board_topk16.log)。

运行在 ZIXIAOC200 GCU 5（PCI `0000:83:00.0`），容器内的 Triton 为 3.6.0，后端目标 gcu300。源码工作树为 `26368f05f4c93d574597f5c47b039fabd7add726`。使用 packed K、page-major Score 和随机物理页表。共享前缀为 3 页，Direct 处理剩余 13 页。原先的 Direct 指令、搬运时间线与其他平台对照仍见 [C200 profiling](../MSA-C200-prefill-profile-2026-11-27.md) 和 [跨平台 profiling](../MSA-cross-platform-profile-2026-11-27.md)。

## 上板结果

| 方向 | 实测结果 | 证据 |
|---|---|---|
| 去除 alpha 广播 | 两轮相对 `ahead_vector`，Direct 配对节省约 208–209 µs，整链约 207–208 µs。保留向量路径作为后续对照 | [首轮](./alpha-vector/run.log)、[复测](./alpha-vector/repeat.log) |
| A 的 K 显式预取 | LLIR 原型两轮 Direct 分别省 153.8、151.1 µs。GCU IR 版保留独立 DTE slot 和 32 KiB K 缓冲，编译器分配片上空间。固定 TopK 16 行时相对 LLIR 预取又省 8.8 µs Direct，25/36 对更快 | [调度实现及矩阵测试](./k-prefetch/README.md)、[单项及复测](./parallel/README.md) |
| TopK 的 query tile | 8→16 行让 TopK 0.6343→0.5595 ms，配对省 74.8 µs，40/40 更快。4 行、32 行均更慢 | [底层原始样本](./parallel/topk/repaired-run.log) |
| 独立组合验证 | LLIR A-K + TopK16 相对同轮起点，全链中位数 4.0718→3.8771 ms，配对省 197.2 µs，38/40 更快。此数字来自 LLIR 组合轮次 | [组合实验](./parallel/index-combined/root-combined.log) |
| P 向量直传 | 单独 Direct 两轮各省 16.6、14.5 µs。叠加到 LLIR A-K 后，Direct 和整链配对分别慢 8.3、10.4 µs | [四臂对照](./parallel/direct-combined/root-run.log) |
| Direct 分组 | 两组相对同样导出及合并状态的单组对照，主核增加 639 µs。两组相对当前最佳路径，整链增加 1.139 ms | [分组实验与独立 FP32 校验](./page-groups/README.md) |
| 一次排序或 TopK 组合归约 | 逐轮 tile16 约 0.557 ms。全量 bitonic tile4/8 分别约 2.881/1.972 ms，组合 argmax tile16 约 0.692 ms。截断 bitonic 的布局降低失败 | [三轮样本与离线日志](./topk-select/README.md) |

Triton 源码尝试把 K 预取搬入现有流水，生成的 LLIR 在发起后立即等待，循环回边还生成额外拷贝和等待。该方向只有离线编译证据。见 [离线日志](./parallel/a-k-triton/offline.log) 和 [生成 LLIR](./parallel/a-k-triton/offline-ahead_alpha_kpipe.llir)。

A-K 与 TopK tile 的组合在默认输入及代表性随机种子上核对了全部 TopK ID、有效 Score 和 BF16 输出字节。GCU IR 的回归矩阵另外覆盖 Q=4096、有序物理页及不进入改写的形状。页分组改变在线 softmax 的浮点归约顺序，因此另外与独立 FP32 参考比较。以上实验仍为研究路径，正式接入还需在 FlagTree 流水线中处理动态前缀与有效页数，并完成更广泛的数值和性能回归。

## 复现

在有已配套 FlagTree 和 Torch GCU 的容器内，从基准源码的根目录运行以下命令。证据分支中的本目录可以位于独立检出。使用已经为作业独占分配的 GCU 5 并核对对应 PCI 与进程。整链和阶段使用独立计时边界，以同轮交替配对为准。

```bash
test "$(git rev-parse HEAD)" = 26368f05f4c93d574597f5c47b039fabd7add726
export PYTHONPATH="$PWD/src:$PWD:/opt/flagtree"
export TOPS_VISIBLE_DEVICES=0,1,2,3,4,5
PY=/flagos/bin/python
ARCHIVE=/path/to/agent-results/msa-c200-optimization-2026-11-27
LAB="$(mktemp -d)/msa"
"$PY" "$ARCHIVE/stage_repro.py" "$LAB"
export TRITON_CACHE_DIR="$LAB/cache"

taskset -c 160-191 "$PY" -u "$LAB/alpha-vector/ab.py" plain
taskset -c 160-191 "$PY" -u "$LAB/parallel/direct-combined/ab.py" plain
taskset -c 160-191 "$PY" -u "$LAB/parallel/topk/index_ab.py" 4 16 32
taskset -c 160-191 "$PY" -u "$LAB/parallel/index-combined/combined_ab.py" ak
taskset -c 160-191 "$PY" -u "$LAB/k-prefetch/maintainable/board_topk16.py" plain
taskset -c 160-191 "$PY" -u "$LAB/k-prefetch/maintainable/matrix.py" plain
taskset -c 160-191 "$PY" -u "$LAB/topk-select/full-sort/bench_cached.py" sort4 sort8 pair16

"$PY" "$LAB/page-groups/build.py"
TOPS_VISIBLE_DEVICES= "$PY" "$LAB/page-groups/offline.py"
taskset -c 160-191 "$PY" -u "$LAB/page-groups/ab.py"
```

首次全量排序编译接近或超过 240 秒。原始日志保留初次超时和复用缓存后的完整三轮样本。指令相关文本、原始日志和脚本随提交归档。可用各 runner 重新生成设备二进制和编译缓存。