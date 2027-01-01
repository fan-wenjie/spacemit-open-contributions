# K3 A100 上手写 RVV 汇编 fp32 GEMM 微内核：8×64×8 布局 shuffle 与小形状 k-slice 打包

> 所有数字均来自 K3 云真机板端日志，中文；原始日志、JSONL 与复算脚本随 `support/` 提供。
>
> 在 K3 **A100 簇**（cpu8–15，VLEN=1024 bit）上手写 RVV 汇编 fp32 微内核，与官方 SpineKernel
> `spe_mmt4d_v2` 在**同板、同形状、同精度、同 harness、同进程同轮交错**口径下对照：四主形状相对官方
> 提升 **+38.35% / +38.22% / +39.22% / +143.37%**。

---

## 一、性能结果汇总

**口径**：同一进程、同一输入/打包缓冲、同一 harness 中，官方与自研背靠背交错计时（每轮交替先后），
先对拍后计时；pack 在计时外一次性完成（不计入 kernel 时间）；每个结论跑 3 个独立 session，报各 session
及跨 session 中位（`median_ns`、GOPS = 2MNK / median_ns）。绑 K3 A100 `cpu8`（1.8 GHz 锁频）。
`bytes` 为最小算法字节 4(MK+KN+MN)，算术强度 = 2MNK/bytes，有效带宽 = bytes/median_ns，括号内为占全芯
LPDDR5-6400 理论峰值 51.2 GB/s 的百分比。

### fp32 主形状（官方 `8×32×8 EPILOGUE_ADD_BIAS_MINMAXCLIP` vs 自研）

| 形状 M×N×K | 官方 GOPS（同轮） | 自研 GOPS | 提升 | 加速比 | 自研 kernel | bytes | 算术强度 FLOP/Byte | 自研有效带宽 GB/s（占 51.2） | Roofline GOPS | 自研占 roof |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 784×512×128 | 24.440 | **33.813** | **+38.35%** | 1.38× | `lm2c` | 2,269,184 | 45.29 | 0.747（1.46%） | 57.6 | 58.7% |
| 208×128×1152 | 27.242 | **37.653** | **+38.22%** | 1.38× | `lm2c` | 1,654,784 | 37.07 | 1.016（1.98%） | 57.6 | 65.4% |
| 1472×64×256 | 26.626 | **37.067** | **+39.22%** | 1.39× | `lm2c` | 1,949,696 | 24.74 | 1.498（2.93%） | 57.6 | 64.4% |
| 8×8×128 | 6.492 | **15.799** | **+143.37%** | 2.43× | `f32s_small` | 8,448 | 1.94 | 8.147（15.91%） | 57.6 | 27.4% |

- fp32 算力屋顶 57.6 GOPS/核 = 1.8 GHz × 32 FLOP/cycle（微基准 `vfmacc` m1 2.00 / m2 4.01 cyc/条），
  脊点 57.6 / 51.2 = 1.125 FLOP/Byte；四主形状逐 session 相对增益均 ≥ +10%。
- `lm2c` 与官方**逐位一致**；`f32s_small` 容差通过（max_abs ≤ 6.68e-06）。
- 主形状算术强度均高于脊点，属算力/发射/load 受限而非 DRAM 带宽受限；最小算法字节口径的有效带宽仅占
  51.2 GB/s 的 1.5%–3%（8×8×128 为 15.9%，形状过小、固定开销占比高）。

### fp32 `f32_wide4`（不重排 B、直接使用官方 n32 pack；要求 `N%64==0`、`K%8==0`，8×8×128 不适用）

| 形状 M×N×K | 官方 GOPS（同轮） | 自研 GOPS | 提升 | 加速比 | bytes | 算术强度 FLOP/Byte | 自研有效带宽 GB/s（占 51.2） | Roofline GOPS | 自研占 roof | 逐 session 相对增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 784×512×128 | 24.440 | **32.173** | **+31.64%** | 1.32× | 2,269,184 | 45.29 | 0.710（1.39%） | 57.6 | 55.9% | +30.98/+31.64/+32.07% |
| 208×128×1152 | 27.242 | **34.371** | **+26.17%** | 1.26× | 1,654,784 | 37.07 | 0.927（1.81%） | 57.6 | 59.7% | +26.27/+25.58/+26.20% |
| 1472×64×256 | 26.626 | **33.337** | **+25.20%** | 1.25× | 1,949,696 | 24.74 | 1.348（2.63%） | 57.6 | 57.9% | +25.20/+25.25/+24.88% |
| 8×64×64（补充） | 23.424 | **33.110** | **+41.35%** | 1.41× | 20,480 | 3.20 | 10.347（20.21%） | 57.6 | 57.5% | +37.20/+41.83/+41.35% |

- `f32_wide4` 与官方输出**逐位一致**（`exact_bits` = 401,408 / 26,624 / 94,208 / 512，max_abs=0），对标量 fp32 参考通过（max_abs ≤ 1.53e-05）；不引入自定义 pack（`pack_ns=0`）。8×64×64 同时列入下方补充形状表。

### fp32 补充形状（canonical 同轮）

| 形状 | 官方 GOPS | 自研 GOPS（kernel） | 提升 | 算术强度 FLOP/Byte | Roofline GOPS | 自研有效带宽 GB/s（占 51.2） |
|---|---:|---:|---:|---:|---:|---:|
| 8×64×64 | 23.424 | **35.145（`lm2c`）** | +50.04% | 3.20 | 57.6 | 10.983（21.45%） |
| 8×64×64 | 23.424 | **33.110（`f32_wide4`）** | +41.35% | 3.20 | 57.6 | 10.347（20.21%） |
| 8×8×64 | 6.045 | **12.193（`f32s_small`）** | +101.70% | 1.88 | 57.6 | 6.477（12.65%） |
| 8×8×256 | 6.819 | **17.780（`f32s_small`）** | +160.72% | 1.97 | 57.6 | 9.029（17.63%） |
| 16×8×128 | 6.601 | **18.975（`f32s_small`）** | +187.45% | 2.56 | 57.6 | 7.412（14.48%） |
| 8×16×128 | 12.844 | **19.301（`f32s_small`）** | +50.27% | 2.56 | 57.6 | 7.540（14.73%） |
| 16×16×128 | 13.172 | **18.570（`f32s_small`）** | +40.99% | 3.76 | 57.6 | 4.933（9.63%） |

- 8×64×64 同时列出 `lm2c` 与 `f32_wide4` 两个适用内核；`f32_wide4` 要求 `N%64==0` 且 `K%8==0`，其余 5 个补充形状 N=8/16 不适用（skip）。
- 正确性：`lm2c` / `f32_wide4` 与官方逐位一致（`exact_bits` = 512 / 64 / 64 / 128 / 128 / 256）；`f32s_small` 容差通过，max_abs ≤ 6.68e-06。

---

## 二、本次贡献与创新点

1. **`lm2c`（8×64×8 手写 RVV 汇编）**：把官方 `[nc32][kc][8][32]` 的 B 在 pack 阶段重排为
   `[n64][kc][8k][64n]`（一次性、计时外），相邻两个 n32 panel 拼成连续 64 列；内层 16 个 m2 累加器
   （v0–v15）+ B m8 宽 load 双缓冲（v16–v23/v24–v31，每 4 个 k-slice 一条 `vle32` m8 1024 B）+ A 标量
   双 bank，每 k 8 条 `vfmacc.vf`。相对官方把每 k 的 A 标量 load 摊薄一半、B load 降到每 4 k 一条，
   四主形状 +38.22%~+39.22%、8×64×64 +50.04%，与官方逐位一致。
2. **`f32s_small`（8×8 块，小形状专用）**：4 个 k-slice 打入 1 个 32-lane 向量，A 预复制为
   per-8-lane 广播向量，`vfmacc.vv` 一次完成 4 个 k-slice 的 8 行累加，末尾 `vslide`+`vfadd` 归约；
   8×8×128 +143.37%，补充小形状 +40.99%~+187.45%。
3. **`f32_wide4`（不重排 B，直接使用官方 pack）**：直接吃两个官方 n32 panel，每 4 k 一条 m4 load，
   A 标量同时驱动左右 panel；三主形状 +31.64% / +26.17% / +25.20%，8×64×64 +41.35%，与官方逐位一致，
   pack 成本为 0。
4. **形式化模型与证明**：`FORMAL_MODEL.md` / `PIPELINE_PROOF.md` 给出数值语义等价与误差界、寄存器账与
   周期模型/下界、Roofline 对照，以及板端微基准与端到端实测对照。
5. **单一公平口径**：全部收益来自同一二进制、同进程同轮交错、3 个独立 session 的板端实测；对拍、
   绑核（`/proc/set_ai_thread` + `sched_setaffinity(cpu8)`）、`march`/`VLEN` 校验与共享锁串行。

---

## 三、方法

| kernel | 精度 | 基础块 | 核心手段 | 正确性 |
|---|---|---|---|---|
| `lm2c` | fp32 | 8×64×8 | B 64 列连续 pack + 16 m2 累加器 + B m8 双缓冲 + A 标量双 bank | 与官方逐位一致 |
| `f32_wide4` | fp32 | 8×64×8 | 两个官方 n32 panel + 每 4 k 一条 m4 load + A 标量驱动左右 panel（`N%64==0`, `K%8==0`） | 与官方逐位一致 |
| `f32s_small` | fp32 | 8×8 | 4 k-slice 打包进 32-lane 向量 + A 广播预复制 + `vfmacc.vv` + `vfadd` 归约 | 容差通过（max_abs ≤ 6.68e-06） |

- **`lm2c` 寄存器分配**：向量 v0–v15 = 16 个 m2 累加器（左右两个 n32 panel × 8 行），v16–v23 /
  v24–v31 = B m8 双缓冲；标量 `f0–f7` / `f12–f19` = A 双 bank，`lo/hi` 两个常量 FPR。B 每个 kc 块
  8 个 k-slice 连续存放，一个 m8 `vle32` 覆盖 4 个 k-slice（1024 B），两条 m8 覆盖 8 个 k-slice 并与
  FMA 窗口（8×4.01 = 32.08 cyc/k）重叠；pack 布局与流水证明见 §五。
- **`f32s_small` 结构**：每 8×8 输出块把 4 个 k-slice 放进一个 32-lane fp32 向量（lane =
  [k0..k3]×8 列），A 按 8-lane 段复制广播、B 按列打包，`vfmacc.vv` 累加后做两级 `vslide`+`vfadd`
  水平归约，再写回 8×8 块；无需 B shuffle，适合 M,N≤16 的低算术强度形状。
- **板端微基准**：`vfmacc` m1 2.00 / m2 4.01 cyc/条 → 57.6 GOPS/核（1.8 GHz 折算）。
- **计时与对拍**：`CLOCK_MONOTONIC_RAW` 墙钟；大形状 `iters=30 warmup=5 rounds=5`，小形状
  `iters=20000 warmup=10 rounds=7`；每轮交替官方/自研先后；先对拍（scalar 参考 + official 输出）再计时；
  harness 校验 `sched_getcpu()==8`、`march==0x2018080a064`、`vector_info=128`，否则退出。

---

## 四、复现命令与文件说明

在性能项目根目录 `ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/` 执行：

```bash
bash support/bench/build_fp32.sh /tmp/fin_bench_final \
    support/bench/bench_final.cc support/kernels/kernels_lm8.s \
    support/kernels/kernels_f32_wide.s support/kernels/kernels_f32_small.s
# 上传 /tmp/fin_bench_final 到板端 ~/gemm-bench/fin_bench_final 后：
flock ~/gemm-bench/board.lock bash -c '
  cd ~/gemm-bench && export LD_LIBRARY_PATH=$HOME/gemm-bench
  echo $$ > /proc/set_ai_thread || exit 9
  ./fin_bench_final --session s1 --cpu 8 > fin_s1.log 2>&1
'
# 独立重复 3 个 session（s1/s2/s3）后：
cd support/fp32 && python3 fin_aggregate.py     # 读取 fin_s*.log，重算 fin_summary.json / fin_tables_generated.md
```

- 工具链：SpacemiT GCC 1.1.2（`riscv64-unknown-linux-gnu-g++` 14.3），`-march=rv64gcv -O3`；链接
  `libspekernel.a` 与 `stage/libspert.so.1`（路径见 `support/bench/build_fp32.sh`）。
- 详细结果与逐轮日志：`support/fp32/FINAL_BENCH.md`、`fin_s{1,2,3}.log`、`fin_results.jsonl`、
  `fin_summary.json`、`fin_checks.jsonl`、`fin_rounds.jsonl`，哈希见 `FINAL_BENCH.md` §8。
- 文件树：

```
support/
├── kernels/  kernels_lm8.s  kernels_f32_wide.s  kernels_f32_small.s
├── bench/    bench_final.cc  build_fp32.sh
├── fp32/     FINAL_BENCH.md  FORMAL_MODEL.md  PIPELINE_PROOF.md  fin_aggregate.py
│             fin_s1.log fin_s2.log fin_s3.log  fin_results.jsonl  fin_rounds.jsonl
│             fin_checks.jsonl  fin_summary.json
```

---

## 五、形式化文档索引

| 文档 | 内容 |
|---|---|
| `support/fp32/FORMAL_MODEL.md` | fp32 微内核形式化模型：寄存器/发射/访存约束、`lm2c` 紧约束与 FMA 上界证明、`f32_wide4`/`f32s_small` 结构与指令账、Roofline 与实测对照 |
| `support/fp32/PIPELINE_PROOF.md` | fp32 `lm2c` 8×64 双缓冲软件流水重叠模型、充分/必要条件（WAR、缓冲深度、不可隐藏条件）与实测校准 |
| `support/fp32/FINAL_BENCH.md` | 最终实测结果、对拍、逐 session 明细、微基准、边界与复现 |

---
