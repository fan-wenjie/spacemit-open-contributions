# load 指令诊断与 footprint 曲线拐点分析

> 数据来源：`ref/load_bench/REPORT.md`、`ref/load_bench/summary.csv`（3 个独立 session 中位，每 case `--rounds 61`）与本轮 ISA 探针轨复测。环境：K3 A100 `cpu8`，1.8 GHz，VLEN=128 B，IME2，`CLOCK_MONOTONIC_RAW`，`sched_setaffinity` 绑核并校验 `freq_mhz=1800.0`，共用 `~/gemm-bench/board.lock`，`/proc/set_ai_thread` 迁移到 A100 线程组 8–15。
> 标注：**【实测】** 板端日志；【推导】由实测推导；【待验证】尚无直接测量。

## 1. 实验方法与正确性

- 指令探针主工作集固定在 **128 KB 内**（cache 内），另有 8 KB–32 MB ring 探针检查 cache/DRAM 边界。
- 正确性：`vl4re16.v` / `vl8re16.v` 在 `vtype=e16,m1` 下加载，再用 `vse16.v` 写回逐字节比对通过（`m4_m1=PASS m8_m1=PASS`）。
- 计时单位：`cyc_unit` 按迭代内 load 条数或 kc 数归一；`B/cyc` 由字节数/周期，GB/s 按 1.8 GHz 折算。

## 2. 单流 load：整寄存器 load 与普通 `vle16` 完全同速【实测】

| 探针 | 每迭代 cyc | 有效 B/cyc |
|---|---:|---:|
| `vle16.v` m1 128 B | 19.19 | 6.7 |
| `vle16.v` m2 256 B | 19.34 | 13.2 |
| `vle16.v` m4 512 B | 21.68 | 23.6 |
| `vle16.v` m8 1024 B | 22.85 | 44.8 |
| `vl2re16.v` 256 B | 19.34 | 13.2 |
| `vl4re16.v` 512 B | 21.68 | 23.6 |
| `vl8re16.v` 1024 B | 22.85 | 44.8 |
| `vl4re8/32/64.v` 512 B | 21.68 | 23.6 |
| `vl8re16` 同地址 | 22.71 | 45.1 |
| `vl4re16` 同地址 | 22.58 | 22.7 |

**结论【实测】**：`vl4re16`/`vl8re16` 与同字节宽度 `vle16` 无性能差异；EEW=8/16/32/64 提示也无差异。

## 3. 多流 load 与依赖【实测】

| 探针 | 总 cyc/iter | 每 load cyc | 有效 B/cyc |
|---|---:|---:|---:|
| `vl4re16` ×2 同目的 `v8` | 43.35 | 21.68 | 23.6 |
| `vl4re16` ×2 不同目的 `v8,v12` | 22.85 | 11.43 | 44.8 |
| `vl4re16` ×4 同目的 `v8` | 83.19 | 20.80 | 24.6 |
| `vl4re16` ×4 不同目的 `v8,v12,v16,v20` | 51.58 | 12.90 | 39.7 |
| `vl8re16` ×2 同目的 `v0` | 45.70 | 22.85 | 44.8 |
| `vl8re16` ×2 不同目的 `v0,v8` | 41.01 | 20.50 | 49.9 |
| `vl8re16` ×4 不同目的 `v0,v8,v16,v24` | 84.38 | 21.09 | 48.5 |

**结论【实测】**：同目的寄存器 WAW 串行（两条 512 B 同目的≈两条串行 43.35 cyc），不同目的可重叠；本轮 ISA 轨进一步给出深在飞上限 **43.7 B/cyc（≈78.7 GB/s）**（16×m1=2048 B/46.86 cyc、8×m4=4096 B/93.71 cyc；8×m1=41.6 B/cyc），`m8+m4` 双流 42.3 B/cyc，官方 `m2+m4` 交错 34.5 B/cyc（89.0 cyc/4kc），`m1` 逐条仅 9.78 B/cyc。

## 4. `vsetvli` / vtype 与交错重叠【实测】

| 探针 | 结果 |
|---|---:|
| `vl4re16` 全程 `e16,m1` | 21.68 cyc/load |
| `vl4re16` 全程 `e16,m4` | 21.68 cyc/load |
| 每 load 前后切换 m4/m1（2 次 `vsetvli`） | 21.09 cyc/load |
| 7 次 `vsetvli` 连续执行（无 load） | 23.03 cyc/group |
| `wide4` load-only 无切换 | 67.95 cyc/4kc = 16.99 cyc/kc（45.2 B/cyc） |
| `wide4` load-only 含 7 次切换 | 70.31 cyc/4kc = 17.58 cyc/kc |
| `wide4` load+compute 无切换 | 105.47 cyc/4kc = 26.37 cyc/kc |
| `wide4` load+compute 含 7 次切换 | 105.47 cyc/4kc = 26.37 cyc/kc |
| `smt32` compute-only | 42.92 cyc/4kc = 10.73 cyc/kc |

- `vsetvli` 单独 7 次需 23 cyc，但在真实 4kc 循环中被完全隐藏【实测】。
- 纯 load 与纯 compute 几乎串行：67.95+42.92=110.87，实测 105.47，只重叠约 5.4 cyc（≈5%）【实测】。
- 1×512 B `m4` + 8 条 smt 的独立探针实测 21.39 cyc（计算 10.73 cyc 完全隐藏），说明“1 kc 计算可藏 512 B load”成立；但宽 load/多 load 并存时重叠显著下降（见 `01_dataflow_model.md` §3.2）【实测】。
- 本轮 ISA 轨：`+2B` 非对齐仅 **3.2 B/cyc**（958.6 cyc/4kc，相对对齐慢约 **13×**），`+32B` 降到 25.7 B/cyc；64 B/128 B 对齐差 ≤3%【实测】。WAR 同址覆盖 23.44 vs 异址 19.34 cyc/kc（+4.1）【实测】。

## 5. footprint 拐点曲线【实测】

![footprint 曲线](../assets/footprint_curve.svg)

原始数值见 [`../assets/footprint.csv`](../assets/footprint.csv)：

| footprint | `vl8re16` ring（1024 B） | `vl4re16` ring（512 B） |
|---|---:|---:|
| 8 KB | 22.96 cyc（80.3 GB/s） | 22.14 cyc（41.6 GB/s） |
| 32 KB | 22.85 cyc（80.7 GB/s） | 20.83 cyc（44.2 GB/s） |
| 128 KB | 22.96 cyc（80.3 GB/s） | 21.38 cyc（43.1 GB/s） |
| 512 KB | **107.05 cyc（17.2 GB/s）** | **43.79 cyc（21.0 GB/s）** |
| 2 MB | 101.76 cyc（18.1 GB/s） | 42.04 cyc（21.9 GB/s） |
| 8 MB | 108.02 cyc（17.1 GB/s） | 43.52 cyc（21.2 GB/s） |
| 32 MB | 110.92 cyc（16.6 GB/s） | 44.32 cyc（20.8 GB/s） |

### 5.1 拐点分析

1. **cache 内平台区（8 KB–128 KB）【实测】**：`vl8re16` 22.85–22.96 cyc/load，稳定在 80.3–80.7 GB/s；`vl4re16` 20.83–22.14 cyc/load，稳定在 41.6–44.2 GB/s。两者周期接近（都约 21–23 cyc/load），但 m8 字节数翻倍所以带宽翻倍——说明 cache 内瓶颈是**单条 load 的延迟/发射窗口约 22 cyc**，而非字节吞吐上限。
2. **拐点位于 128 KB 与 512 KB 之间【实测+待验证】**：到 512 KB，`vl8re16` 由 22.96→107.05 cyc（**4.66× 变慢**，带宽 80.3→17.2 GB/s，−79%）；`vl4re16` 由 21.38→43.79 cyc（**2.05× 变慢**，43.1→21.0 GB/s，−51%）。128 KB 与 512 KB 之间没有更细采样点，精确拐点（如 192/256/384 KB）与 cache 层级归属（L1 容量/相联冲突）【待验证】；可确认 128 KB 仍完全在 cache 内，512 KB 已进入下一层（L2/DRAM）延迟主导区间。
3. **超过 512 KB 的平台区（512 KB–32 MB）【实测】**：m8 101.76–110.92 cyc/load（16.6–18.1 GB/s），m4 42.04–44.32 cyc/load（20.8–21.9 GB/s），不再随 footprint 增大而继续恶化（32 MB 与 512 KB 同量级）。这是**单流串行依赖的 DRAM/L2 延迟受限**（每轮仅一条 load 在飞，延迟被完全暴露），不是峰值带宽墙；等效 GB/s 仅 17–22，远低于 LPDDR5 峰值 51.2 GB/s【推导】。m4 在 DRAM 区反而比 m8 的 GB/s 略高（20.8–21.9 vs 16.6–18.1），因为 m8 1024 B 的延迟更长（~102–111 cyc）而 m4 仅 ~42–44 cyc，字节/周期略优。
4. **对齐与依赖敏感性【实测】**：非对齐 +2B 会把带宽打到 3.2 B/cyc（约 13× 惩罚）；同一目的寄存器 WAW 也串行（见 §3）。cache 内 80 GB/s 平台依赖“对齐 + 独立目的寄存器 + 足够在飞深度”三者同时成立。

### 5.2 对 GEMM 工作集与分块的含义

- **单 tile 活跃输入在 cache 内区【实测/推导】**：208×128×1152 的 16×32 tile：A 片段 36 KiB + B 片段 72 KiB = **108 KiB**，小于 128 KB 平台，按单 tile 热工作集看处于 cache 内；这解释了探针/单 tile 的 lead 13.2 cyc/kc 与单 tile V1 32.8 cyc/kc 仍可工作【实测】。
- **全形状流式工作集超过拐点【实测+推导】**：`mi_outer` 下 B 四个 N panel 共 288 KiB，且整个 B 面板跨 M tile 流式访问（208×128：读取总字节约 4–5.75 MB 量级），远超 128 KB；global_tile 的 perf 实测 **L1 load-miss≈92.7%**、backend stall 56–66%，与全形状比单 tile 多出的斜率（full 35.45 vs single 28.76 cyc/kc，+6.68）一致【实测】。
- **分块设计推论【推导/待验证】**：
  - 16×32 分块下，单 tile 108 KiB 只是勉强进 cache；若把 tile 增大到 24×32（单 tile A 54 KiB + B 72 KiB=126 KiB）或更大，多 panel/多 tile 复用下更容易越过 128 KB 拐点，触发 DRAM 延迟平台（17–22 GB/s），需要在分块设计中显式计算“同时活跃 A/B panel 总字节”；
  - 减小 B panel 同时活跃数（如 K 分块、调整 mi_outer/ni_outer/分块顺序）可能降低越过拐点的概率，但 `ni_outer` 实测反而从 400–410 降到 329 GOPS【实测】，说明相联冲突/写回也参与，不能仅凭容量推断；具体最优分块需逐形状实测【待验证】；
  - 任何 repack 缓冲必须 128 B 整寄存器对齐（本实现 A16/B16/A/B 均 4096 B 对齐分配），避免 +2B 类错位导致 13× 带宽损失【实测+工程约束】。

## 6. 结论（可直接引用的数字）

1. cache 内对齐单流 m8 约 **80 GB/s**、m4 约 **42–44 GB/s**；深在飞可达 **43.7 B/cyc（78.7 GB/s）** 整机载荷，`m8+m4` 42.3 B/cyc。
2. footprint 拐点在 **128 KB–512 KB** 之间：512 KB 时 m8 降到 17.2 GB/s（−79%），m4 降到 21.0 GB/s（−51%）；512 KB–32 MB 平台为 16.6–21.9 GB/s 的延迟受限区。
3. 非对齐 +2B 仅 **3.2 B/cyc**（约 13× 惩罚）；同目的 WAW 串行；`vsetvli` 在真实循环中可隐藏。
4. 208×128×1152 的单 tile 108 KiB 在 cache 内，但全形状流式 B 面板远超 128 KB，perf L1 load-miss≈92.7%，是 V1 单 tile（28.8 cyc/kc slope）与全形状（35.4 cyc/kc slope）差距的主要来源。
