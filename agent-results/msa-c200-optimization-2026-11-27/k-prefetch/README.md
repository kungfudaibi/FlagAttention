# 燧原 MSA K 预取的 GCU IR 实现

把 A 的下一页 K 预取从手写 LLIR 移到 GCU IR。改写沿 A 的 QK 输入追溯 packed-K 搬运和物理页，跨整个循环保留独立 K 缓冲，使用循环体未占用且进入循环前已等待的 DTE slot 4。首搬在循环前发起，后续在 B 的 QK 前发起。仅在下一轮 A 的 QK 前等待，最后一轮跳过预取。FlagTree 根据缓冲生命周期分配片上空间。源码见 [gcu_prefetch.py](./gcu_prefetch.py)。

本次在 ZIXIAOC200 GCU 5（0000:83:00.0）、源码 26368f05f4c93d574597f5c47b039fabd7add726 上验证。Q=1024、KV=16384、B=1、Q heads=8、KV heads=1、D=128、BF16、TopK=16。整机锁内核对空闲后在同一设备交替测试 36 组。每行先列各 arm 的中位数，正文配对差为每组差值的中位数。

## 板测

| TopK tile | 方案 | Direct（ms） | 整链（ms） |
|---:|---|---:|---:|
| 8 | 原 Direct | 2.4994 | 4.1132 |
| 8 | 手写 LLIR K 预取 | 2.3505 | 3.9703 |
| 8 | GCU IR K 预取 | 2.3371 | 3.9501 |
| 16 | 原 Direct | 2.4907 | 4.0297 |
| 16 | 手写 LLIR K 预取 | 2.3580 | 3.8926 |
| 16 | **GCU IR K 预取** | **2.3431** | **3.8770** |

固定 TopK 16 行时，GCU IR 版相对原 Direct 的配对中位数节省 146.6 µs（36/36）和整链 149.3 µs（34/36）。相对同轮 LLIR 预取，节省 Direct 8.8 µs、整链 11.5 µs，各 25/36 组更快。TopK 8 行时跑出的相对 LLIR 配对差为 Direct −10.4 µs、整链 −16.0 µs，各 23/36 组更快。 [8 行配对](./maintainable/board.log) · [16 行配对](./maintainable/board_topk16.log)

## 指令和正确性

- [最终 LLIR](./maintainable/ahead_alpha_akgcu.llir) 1026–1029 行使用 DTE #4 等待后进入 A QK，1659–1670 行先用 #4 发起下一页，然后只等 B 自己的 #3 并进入 B QK。片上 K tile 处于 [108032, 140800)。
- 片上分配声明从原 Direct 的 153088 B 提高到 166912 B，比旧预取 188416 B 少 21504 B（21 KiB）。实际本地工作集由编译器分配。
- Q=1024 两次板测覆盖默认与随机种子 17、73、127，以及种子 17 的顺序物理页，BF16 输出均逐位一致。
- Q=4096、KV=16384、TopK=16 走了新预取，随机物理页和顺序物理页均与配对对照逐位一致，与原公开入口输出的最大绝对差为 0。Q=512、TopK=8/32 等不满足当前预取条件的四个测试保持原路径，最大绝对差为 0。 [矩阵测试日志](./maintainable/matrix.log)
- 离线重放与板测实际 GCU IR 完全匹配。给数值 SSA 整体改编号仍得到同一变换。把页循环改为空时拒绝变换。

## 复现和集成状态

将 gcu_prefetch.py 放进 maintainable 目录，在上述容器的固定源码工作树中运行。矩阵脚本做逐位回归，计时脚本固定 TopK 16 行并计时三臂。

~~~bash
export TOPS_VISIBLE_DEVICES=0,1,2,3,4,5
export PYTHONPATH="$PWD/src:$PWD:/opt/flagtree"
taskset -c 160-191 /flagos/bin/python /path/to/maintainable/board_topk16.py plain
taskset -c 160-191 /flagos/bin/python /path/to/maintainable/matrix.py plain
~~~

容器的 TLE copy 未提供显式 async commit/wait，核对本地较新的 TLE 实现时，其显式异步 copy 支持限于 NVIDIA。FlagTree 的自动流水参数试了 3 和 4 阶段，在这个 paired Direct 上出现依赖调度诊断并产生显著扩大的片上分配。当前采用独立的 GCU IR 变换与测试入口，基于 packed K、完整 TopK=16、每组 3 页公共前缀的前提。合入运行路径前仍需将该变换接入 FlagTree 正式流水线，处理运行时共享前缀计数与可变有效页数，并做完整回归。
