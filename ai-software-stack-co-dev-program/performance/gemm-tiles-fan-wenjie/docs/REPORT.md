# K3 A100 上手写 RVV / IME2 汇编 GEMM 微内核：fp32 8×64×8 布局 shuffle 与小形状 k-slice 打包、fp16 IME2 宽 load 与 V1 单缓冲变体

> 所有数字均来自 K3 云真机板端日志，中文；原始日志、JSONL 与复算脚本见仓库 `logs/`、`results/`、`scripts/`、`src/`；文档总索引见 `docs/README.md`。
>
> 在 K3 **A100 簇**（cpu8–15，VLEN=1024 bit，含 IME2 矩阵扩展）上手写 RVV / IME2 汇编微内核，与官方
> SpineKernel `spe_mmt4d_v2` 在**同板、同形状、同精度、同 harness、同进程同轮交错**口径下对照：
> fp32 四主形状相对官方提升 **+38.35% / +38.22% / +39.22% / +143.37%**，fp16 四主形状提升
> **+51.84% / +127.06% / +17.30% / +103.90%**；fp16 另提供 V1 B 单缓冲变体，相对 wide4
> **+3.34%~+13.08%**，与官方输出逐位一致。

---

## 一、性能结果汇总

**口径**：同一进程、同一输入/打包缓冲、同一 harness 中，官方与自研背靠背交错计时（每轮交替先后），
先对拍后计时；pack 在计时外一次性完成（不计入 kernel 时间）；每个结论跑 3 个独立 session，报各 session
及跨 session 中位（`median_ns`、GOPS = 2MNK / median_ns）。绑 K3 A100 `cpu8`（1.8 GHz 锁频）。
`bytes` 为最小算法字节（fp32：4(MK+KN+MN)；fp16：2(MK+KN+MN)），算术强度 = 2MNK/bytes，
有效带宽 = bytes/median_ns，括号内为占全芯 LPDDR5-6400 理论峰值 51.2 GB/s 的百分比。

> 说明：文末附 TCM 扩展说明（存在赛题规则争议，仅可行性探索，非提交路线）。

### fp16（IME2，fp16 输入 / fp32 累加 / fp16 输出；官方 `16×32×8 EPILOGUE_NONE` vs 自研 `p2b_ime2_wide4`）

| 形状 M×N×K | 官方 GOPS（同轮） | 自研 GOPS | 提升 | 加速比 | bytes | 算术强度 FLOP/Byte | 自研有效带宽 GB/s（占 51.2） | Roofline GOPS | ×1.10 目标 | 达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 784×512×128 | 99.036 | **150.378** | **+51.84%** | 1.52× | 1,134,592 | 90.57 | 1.660（3.24%） | 937.5 | 107.1 | 是 |
| 208×128×1152 | 165.604 | **376.015** | **+127.06%** | 2.27× | 827,392 | 74.14 | 5.072（9.91%） | 937.5 | 181.9 | 是 |
| 1472×64×256 | 235.327 | **276.040** | **+17.30%** | 1.17× | 974,848 | 49.48 | 5.579（10.90%） | 937.5 | 273.9 | 是（注） |
| 8×8×128 | 17.039 | **34.742** | **+103.90%** | 2.04× | 4,224 | 3.88 | 8.957（17.49%） | 198.6 | 17.3 | 是 |

- 逐 session 相对增益：784 **+48.67/+53.55/+51.64%**，208 **+128.11/+111.17/+127.06%**，
  1472 **+29.60/+16.31/+17.30%**，8×8×128 **+103.90/+104.49/+97.71%**——每个形状全部 session 均 ≥ +10%。
- 相对官方批跑基线 97.39 / 165.34 / 248.99 / 15.73 GOPS（`results/fp16/fp16_ime2_none.jsonl`）的中位提升为
  **+54.40% / +127.42% / +10.87% / +120.81%**，同样全部 ≥ +10%。
- 注：1472×64×256 跨 session 中位 276.040 ≥ 273.9（S1/S3 为 310.909/276.040）；S2 单 session 自研 269.755，该 session 同轮官方 231.924，同轮相对仍 +16.31%。
- 正确性：四形状与官方输出**逐位一致**（`exact_bits` = 401,408 / 26,624 / 94,208 / 64），对标量 fp32 参考
  `bad=0`（max_abs 0.0078125 / 0.015625 / 0.0078125 / 0）。
- Roofline 算力屋顶取官方口径整芯 7.5 TFLOPS ÷ 8 个 A100 核 = 937.5 GOPS/核（推算口径；微基准
  `smt.vfwmadot` 1.334 cyc/条 × 1024 FLOP/条 × 1.8 GHz ≈ 1381 GOPS/核 为发射上限参考）。

### fp16 补充形状（同轮；官方 `16×32×8 EPILOGUE_NONE` vs 自研 `p2b_ime2_wide4`，`iters=20000 warmup=10 rounds=7`）

| 形状 M×N×K | 官方 GOPS（同轮） | 自研 GOPS | 提升 | 加速比 | bytes | 算术强度 FLOP/Byte | 自研有效带宽 GB/s（占 51.2） | Roofline GOPS | 逐 session 相对增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8×64×64 | 119.750 | 124.310 | +3.81% | 1.04× | 10,240 | 6.40 | 19.423（37.94%） | 327.7 | +1.66/+3.81/+4.06% |
| 8×8×64 | 26.749 | 30.216 | +12.96% | 1.13× | 2,176 | 3.76 | 8.026（15.68%） | 192.8 | +2.53/+12.96/+8.58% |
| 8×8×256 | 19.627 | **43.002** | **+119.10%** | 2.19× | 8,320 | 3.94 | 10.919（21.33%） | 201.6 | +120.08/+119.10/+107.81% |
| 16×8×128 | 35.056 | **68.114** | **+94.30%** | 1.94× | 6,400 | 5.12 | 13.303（25.98%） | 262.1 | +89.79/+95.37/+93.64% |
| 8×16×128 | 34.552 | **69.603** | **+101.45%** | 2.01× | 6,400 | 5.12 | 13.594（26.55%） | 262.1 | +92.05/+99.96/+103.82% |
| 16×16×128 | 70.201 | **137.599** | **+96.01%** | 1.96× | 8,704 | 7.53 | 18.275（35.69%） | 385.5 | +65.90/+100.74/+97.79% |

- 六形状 Roofline 均由访存屋顶（51.2 × 算术强度 = 192.8–385.5 GOPS）决定，自研占 roof 15.68%–37.94%。
- 8×8×256 / 16×8×128 / 8×16×128 / 16×16×128 三个 session 全部 ≥ +10%（+65.90%~+120.08%）；8×8×64 中位 +12.96%（逐 session +2.53/+12.96/+8.58%）；8×64×64 中位 +3.81%（官方本身已 119.750 GOPS）。
- 正确性：六形状与官方输出**逐位一致**（`exact_bits` = 512 / 64 / 64 / 128 / 128 / 256，max_abs=0），对标量 fp32 参考 `bad=0`。
- 原始日志 `logs/fp16/p2b_ime2_supp_s{1,2,3}.log`；汇总 `results/fp16/fp16_supp_summary.json`、`p2b_ime2_supp.jsonl`。

### fp16 V1 变体（`p2b_ime2_v1`，同轮对照；与官方输出逐位一致）

| 形状 M×N×K | 官方 GOPS（同轮） | wide4 GOPS（同轮） | V1 GOPS | V1 相对 wide4 | V1 相对官方 | bytes | 算术强度 FLOP/Byte | V1 有效带宽 GB/s（占 51.2） | Roofline GOPS | 逐 session V1/wide4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 784×512×128 | 98.006 | 138.775 | **156.923** | **+13.08%** | +60.12% | 1,134,592 | 90.57 | 1.733（3.38%） | 937.5 | +13.80/+7.71/+12.91% |
| 208×128×1152 | 164.687 | 397.166 | **410.434** | **+3.34%** | +149.22% | 827,392 | 74.14 | 5.536（10.81%） | 937.5 | +3.12/+3.34/+2.34% |
| 1472×64×256 | 138.404 | 243.146 | **270.577** | **+11.28%** | +95.50% | 974,848 | 49.48 | 5.469（10.68%） | 937.5 | +8.55/+11.28/+14.47% |
| 8×8×128 | 15.425 | 34.291 | **36.046** | **+5.12%** | +133.68% | 4,224 | 3.88 | 9.293（18.15%） | 198.6 | +6.54/+10.69/+4.05% |
| 8×64×64（补充） | 55.567 | 108.411 | **117.642** | **+8.52%** | +111.71% | 10,240 | 6.40 | 18.382（35.90%） | 327.7 | +11.23/+11.58/+8.52% |

- **做法**：同一 packed B tile 中相邻 kc 连续（每 kc 512 B），每 2 kc 共 1024 B 用一条 `vl8re16.v` 装入
  `v8–v15`（m8 目标按 8 寄存器对齐）；取消 B 4+4 双缓冲，改为单 8 寄存器组按“load 2 kc → compute 2 kc →
  load 下一组”推进。A 仍每 4 kc 一条 `vl8re16.v` 装入 `v0–v7`，累加器仍为 `v16–v31`（`acc16+A8+B8=32`）；
  `kc%4` 尾块退回每 kc 一条 `vl2re16`+`vl4re16`。
- **收益与机理**：V1 相对 wide4 提升 **+3.34%~+13.08%**（补充 8×64×64 +8.52%），主要来自 B load 指令数、
  地址更新与循环开销减少；去掉 B 双缓冲后收益有限，长 K 形状 208×128×1152 仅 +3.34%，接近噪声边界。
- **正确性**：五形状对官方 `max_abs=0`、逐位一致（`exact_bits` = 401,408 / 26,624 / 94,208 / 64 / 512），
  对标量 fp32 参考 `bad=0`（max_abs 0.0078125 / 0.015625 / 0.0078125 / 0 / 0）。
- 表内 official / wide4 为 V1 同轮 3 session 实测值；原始日志 `logs/fp16/p2b_ime2_v1_{shape}_s{1,2,3}.log`，
  汇总 `results/fp16/p2b_v1_summary.json`、`p2b_ime2_v1.jsonl`。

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
- fp16/fp32 三主形状算术强度均远高于各自脊点，属算力/发射/load 受限而非 DRAM 带宽受限；最小算法字节
  口径的有效带宽仅占 51.2 GB/s 的 1.5%–11%（8×8×128 为 15.9%/17.5%，因形状过小、固定开销占比高）。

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

1. **fp32 `lm2c`（8×64×8 手写 RVV 汇编）**：把官方 `[nc32][kc][8][32]` 的 B 在 pack 阶段重排为
   `[n64][kc][8k][64n]`（一次性、计时外），相邻两个 n32 panel 拼成连续 64 列；内层 16 个 m2 累加器
   （v0–v15）+ B m8 宽 load 双缓冲（v16–v23/v24–v31，每 4 个 k-slice 一条 `vle32` m8 1024 B）+ A 标量
   双 bank，每 k 8 条 `vfmacc.vf`。相对官方把每 k 的 A 标量 load 摊薄一半、B load 降到每 4 k 一条，
   四主形状 +38.22%~+39.22%、8×64×64 +50.04%，与官方逐位一致。
2. **fp32 `f32s_small`（8×8 块，小形状专用）**：4 个 k-slice 打入 1 个 32-lane 向量，A 预复制为
   per-8-lane 广播向量，`vfmacc.vv` 一次完成 4 个 k-slice 的 8 行累加，末尾 `vslide`+`vfadd` 归约；
   8×8×128 +143.37%，补充小形状 +40.99%~+187.45%。
3. **fp32 `f32_wide4`（不重排 B，直接使用官方 pack）**：直接吃两个官方 n32 panel，每 4 k 一条 m4 load，
   A 标量同时驱动左右 panel；三主形状 +31.64% / +26.17% / +25.20%，8×64×64 +41.35%，与官方逐位一致，
   pack 成本为 0。
4. **fp16 `p2b_ime2_wide4`（自研 IME2 16×32×8 宽 load 汇编）**：逆向官方 `spe_mmt4d_asm.h`，利用同一
   tile 的 k-slice 在 packed 布局中连续这一性质，把每 k-slice 6 条 128 B 窄 `vle16` + 6 条 `addi` 合并为
   A 每 4 kc 一条 `vl8re16.v`（1024 B 装满 v0–v7）、B 每 kc 一条 `vl4re16.v`（v8–v15 双缓冲，k0/k1→k2/k3
   软件流水）；宽 load 前切 e16,m8/m4，每次 `smt` 前恢复 e16,m1 满足 IME 规范；计算/打包/收窄/存储逐字
   对齐官方。四主形状 +51.84% / +127.06% / +17.30% / +103.90%，补充 6 形状中 8×8×256 / 16×8×128 /
   8×16×128 / 16×16×128 为 +94.30%~+119.10%，8×8×64 为 +12.96%，8×64×64 为 +3.81%，均与官方输出**逐位一致**。
5. **fp16 `p2b_ime2_v1`（B 单缓冲 m8 变体）**：同一 packed B tile 中相邻 kc 连续（每 kc 512 B），每 2 kc
   共 1024 B 用一条 `vl8re16.v` 装入 `v8–v15`（m8 目标 8 寄存器对齐）；去掉 B 4+4 双缓冲，改为单 8 寄存器
   组按“load 2 kc → compute 2 kc → load 下一组”推进。A 仍每 4 kc 一条 `vl8re16.v`，累加器仍为 `v16–v31`
   （`acc16+A8+B8=32`）。相对 wide4 +3.34%~+13.08%（8×64×64 +8.52%），五形状与官方逐位一致、scalar bad=0。
6. **形式化模型与证明**：fp32 `FORMAL_MODEL.md` / `PIPELINE_PROOF.md` 与 fp16 `FORMAL_MODEL_FP16.md`
   给出数值语义等价与误差界、寄存器账与周期模型/下界、Roofline 对照，以及板端微基准与端到端实测对照。
7. **单一公平口径**：全部收益来自同一二进制、同进程同轮交错、3 个独立 session 的板端实测；对拍、
   绑核（`/proc/set_ai_thread` + `sched_setaffinity(cpu8)`）、`march`/`VLEN`/`ime` 校验与共享锁串行。

---

## 三、方法

| kernel | 精度 | 基础块 | 核心手段 | 正确性 |
|---|---|---|---|---|
| `lm2c` | fp32 | 8×64×8 | B 64 列连续 pack + 16 m2 累加器 + B m8 双缓冲 + A 标量双 bank | 与官方逐位一致 |
| `f32_wide4` | fp32 | 8×64×8 | 两个官方 n32 panel + 每 4 k 一条 m4 load + A 标量驱动左右 panel（`N%64==0`, `K%8==0`） | 与官方逐位一致 |
| `f32s_small` | fp32 | 8×8 | 4 k-slice 打包进 32-lane 向量 + A 广播预复制 + `vfmacc.vv` + `vfadd` 归约 | 容差通过（max_abs ≤ 6.68e-06） |
| `p2b_ime2_wide4` | fp16→fp32→fp16 | 16×32×8 | A `vl8re16` 合并 4 kc + B `vl4re16` 双缓冲软件流水 + e16,m1 恢复 | 与官方逐位一致，scalar bad=0 |
| `p2b_ime2_v1` | fp16→fp32→fp16 | 16×32×8 | A `vl8re16` 合并 4 kc + B 相邻 2 kc 一条 `vl8re16` 单缓冲（`acc16+A8+B8`） | 与官方逐位一致，scalar bad=0 |

- **fp32 `lm2c` 寄存器分配**：向量 v0–v15 = 16 个 m2 累加器（左右两个 n32 panel × 8 行），v16–v23 /
  v24–v31 = B m8 双缓冲；标量 `f0–f7` / `f12–f19` = A 双 bank，`lo/hi` 两个常量 FPR。B 每个 kc 块
  8 个 k-slice 连续存放，一个 m8 `vle32` 覆盖 4 个 k-slice（1024 B），两条 m8 覆盖 8 个 k-slice 并与
  FMA 窗口（8×4.01 = 32.08 cyc/k）重叠；pack 布局与流水证明见 §六。
- **fp32 `f32s_small` 结构**：每 8×8 输出块把 4 个 k-slice 放进一个 32-lane fp32 向量（lane =
  [k0..k3]×8 列），A 按 8-lane 段复制广播、B 按列打包，`vfmacc.vv` 累加后做两级 `vslide`+`vfadd`
  水平归约，再写回 8×8 块；无需 B shuffle，适合 M,N≤16 的低算术强度形状。
- **fp16 `p2b_ime2_wide4` 寄存器分配**：v0–v7 = A（4 个 kc × 16×8 fp16 共 1024 B），v8–v11 / v12–v15 =
  B 双缓冲（每 kc 32×8 fp16 共 512 B），v16–v31 = 16 个 fp32 累加器对；宽 load 前切 e16,m8（A）或
  e16,m4（B），每次 `smt.vfwmadot` 前恢复 e16,m1；`kc%4` 尾块退回每 kc 一条 `vl2re16`+`vl4re16`。
  调度与 packed 布局沿用官方（`mi` 外、`ni` 内逐 16×32 tile；A `[kc][16][8]`、B `[kc][32][8]`）。
- **fp16 `p2b_ime2_v1` 寄存器分配**：v0–v7 = A（4 kc），v8–v15 = B 单缓冲（2 kc × 512 B = 1024 B），
  v16–v31 = 16 个 fp32 累加器对；主循环每 4 kc 为 A 一次 m8 + B 两次 m8（各覆盖 2 kc），相邻 kc 在 packed
  B 中连续；`kc%4` 尾块退回每 kc 一条 `vl2re16`+`vl4re16`。
- **板端微基准**（1.8 GHz 折算）：fp32 `vfmacc` m1 2.00 / m2 4.01 cyc/条 → 57.6 GOPS/核；fp16
  `smt.vfwmadot` 独立累加器 1.334 cyc/条、单累加器依赖链 10.01 cyc/条，`vle16` m1/m2/m4/m8 =
  19.12/19.19/21.39/22.27 cyc（m8 带宽 82.8 GB/s），A 4×m8（4096 B）63.28 cyc。
- **计时与对拍**：`CLOCK_MONOTONIC_RAW` 墙钟；大形状 `iters=30 warmup=5 rounds=5`，小形状与 fp16 补充
  6 形状 `iters=20000 warmup=10 rounds=7`；每轮交替官方/自研先后；先对拍（scalar 参考 + official 输出）再计时；
  harness 校验 `sched_getcpu()==8`、`march==0x2018080a064`、`vector_info=128`、`ime=2`，否则退出。

---

## 四、内核选择策略与经验代价函数

选择策略实现为头文件 `src/bench/kernel_select.h`（C++17，只依赖 `M/N/K` 与 pack 是否已缓存，不需要运行时 profile）。总原则是**先用硬件/布局硬约束过滤不可行候选，再在可行候选中最小化经验代价**；例如小 MN 的 `8×8` 形状不能套用 fp32 `lm2c` 的 8×64 shuffle/pack 路径，只能由 `f32s_small` 或 official 承担。三个 bench 会在 `SHAPE`/启动信息后打印 `POLICY {...}` 推荐结果，但**不裁剪**被测候选变体，以保持既有原始日志与同轮交错口径不变。

### 4.1 fp32：硬约束 + 经验代价函数

硬约束：

- `lm2c` / `f32_wide4`：`M % 8 == 0 && N % 64 == 0 && K % 8 == 0`；
- `f32s_small`：`M % 8 == 0 && N % 8 == 0 && M <= 16 && N <= 16`；
- `official`：其余已校准形状（`M/N/K % 8 == 0`）的兜底。

记 `n32 = ceil(M/8)·ceil(N/32)`、`n64 = ceil(M/8)·ceil(N/64)`、`n8 = ceil(M/8)·ceil(N/8)`，经验代价（ns）为：

```text
T_official  = 19.5 * n32 * K
T_lm2c      = 29.0 * n64 * K + (未预打包 ? 1.21 * N * K : 0)
T_f32_wide4 = 31.0 * n64 * K
T_f32s_small= 150 + n8 * (120 + 5.8 * K)
              + (未预打包 ? (32*M*K + 4*N*K) / 4.2 : 0)
```

- `pack_cached=true`（pack 已预打包/可缓存，对应本提交的 kernel-only 计时口径）：三个主形状与 `8×64×64` 选 `lm2c`，六个 `M,N≤16` 小形状选 `f32s_small`。
- `pack_cached=false`（每次重新 pack）：`784×512×128`、`1472×64×256` 仍选 `lm2c`；`208×128×1152` 与 `8×64×64` 改选 `f32_wide4`；六个小形状因 `f32s_small` 自有 A/B pack 成本过大改选 `official`。
- 该代价函数在 10 个已测 fp32 形状上与“实测总耗时最优”一致；`lm2c` 的 8×64 shuffle/pack 只适用于 `N%64==0` 的中大形状，小 MN 不进入该候选集合。

### 4.2 fp16：`wide4` / `V1` / `V2` 选择规则

正式提交的内核是 `p2b_ime2_wide4` 与 `p2b_ime2_v1`；`V2` 是独立实验分支，未包含在本提交的 `src/kernels/` 中。`select_fp16(M,N,K,v2_available)` 默认 `v2_available=false`（仅在提交的 wide4/V1 中选），集成 V2 实验内核后可置 `true` 启用完整三变体规则。记：

```text
nc32 = ceil(N/32),  nc16 = ceil(N/16)
waste32 = nc32*32 - N,  waste16 = nc16*16 - N
```

规则按优先级：

1. 小 N 填充：`nc16 == nc32 && waste16 < waste32 && K <= 128` → `V2`；
2. 大输出/短 K 窄经验区：`M >= 512 && N >= 256 && K <= 256` → `V2`；
3. 小 M、短 K、N=24..96：`M <= 8 && K == 128 && 24 <= N <= 96` → `wide4`；
4. 极短 K 扩展：`K <= 64 && M >= 16 && N >= 64` → `wide4`；
5. 默认 → `V1`。

规则只使用 `M/N/K` 和宏块几何：33 个扫描/冒烟形状严格命中 30 个、按差距 `<3%` 视为 tie 的容差口径 33/33，6 个留出形状 6/6。`784×512×128` 不属于第 1 条小 N 填充规则（`N=512` 可被 32 整除，`nc16=32` 是 `nc32=16` 的 2 倍），而是第 2 条窄经验例外；现有证据把原因指向短 K 下 A 面板仅 4 KiB、V2 的 B m8 双缓冲/load 调度改善了重叠，但尚无独立 load/compute 探针或 PMU stall 分解证明，因此第 2 条只由 `784×512×128` 与 `512×256×256` 两个实测点支撑，应视为低置信度例外而非通用规则。

---

## 五、复现命令与文件说明

**fp32**（在性能项目根目录 `ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/` 执行）：

```bash
bash scripts/build_fp32.sh /tmp/fin_bench_final \
    src/bench/bench_final.cc src/kernels/fp32/kernels_lm8.s \
    src/kernels/fp32/kernels_f32_wide.s src/kernels/fp32/kernels_f32_small.s
# 上传 /tmp/fin_bench_final 到板端 ~/gemm-bench/fin_bench_final 后：
flock ~/gemm-bench/board.lock bash -c '
  cd ~/gemm-bench && export LD_LIBRARY_PATH=$HOME/gemm-bench
  echo $$ > /proc/set_ai_thread || exit 9
  ./fin_bench_final --session s1 --cpu 8 > fin_s1.log 2>&1
'
# 独立重复 3 个 session（s1/s2/s3）后：
python3 scripts/summarize/fp32/fin_aggregate.py     # 读取 logs/fp32/fin_s*.log，重算 results/fp32/fin_summary.json / fin_tables_generated.md
```

**fp16**：

```bash
bash scripts/build_fp16.sh /tmp/p2b_ime2 \
    src/bench/bench_p2b_ime2.cc src/kernels/fp16/p2b_ime2_wide4.s
# 上传 /tmp/p2b_ime2 与 scripts/run/fp16/p2b_run_ime2.sh、p2b_run_all.sh 到板端 ~/gemm-bench/ 后：
ssh k3 "cd ~/gemm-bench && sh p2b_run_all.sh"    # 内部含 flock + /proc/set_ai_thread 重试 + 掩码校验
# 补充 6 形状（每个形状单独调用，脚本内含 flock 与绑核；独立重复 3 个 session 得 supp_s1..s3.log）：
for shp in "8 64 64" "8 8 64" "8 8 256" "16 8 128" "8 16 128" "16 16 128"; do
  set -- $shp; sh p2b_run_ime2.sh $1 $2 $3 20000 10 7 wide4 >> p2b_ime2_supp_s1.log 2>&1
done
# 3 个独立 session 后在 results/fp16/ 内：
python3 build_jsonl.py            # → p2b_summary.json / p2b_ime2.jsonl
python3 build_supp_summary.py     # → fp16_supp_summary.json / p2b_ime2_supp.jsonl（读 logs/p2b_ime2_supp_s*.log）
python3 build_final_summary.py    # → fp16_final_summary.json（主形状 + supplementary_shapes + v1_variant）
```

**fp16 V1 变体**（official / wide4 / v1 同进程同轮交错，独立 3 session）：

```bash
bash scripts/build_fp16.sh /tmp/p2b_ime2_v1 \
    src/bench/bench_p2b_ime2_v1.cc src/kernels/fp16/p2b_ime2_wide4.s src/kernels/fp16/p2b_ime2_v1.s
# 上传 /tmp/p2b_ime2_v1 与 scripts/run/fp16/p2b_run_ime2_v1.sh 到板端 ~/gemm-bench/ 后：
for s in 1 2 3; do
  for spec in "784 512 128 30 5 5" "208 128 1152 30 5 5" "1472 64 256 30 5 5" \
              "8 8 128 20000 10 7" "8 64 64 20000 10 7"; do
    set -- $spec
    sh p2b_run_ime2_v1.sh $1 $2 $3 $4 $5 $6 > p2b_ime2_v1_${1}x${2}x${3}_s${s}.log 2>&1
  done
done
# 3 个 session 后在 results/fp16/ 内：
python3 build_v1_summary.py       # 读 logs/p2b_ime2_v1_*_s*.log → p2b_v1_summary.json / p2b_ime2_v1.jsonl
```

- 工具链：SpacemiT GCC 1.1.2（`riscv64-unknown-linux-gnu-g++` 14.3），fp32 `-march=rv64gcv -O3`，fp16
  `-O3 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`（必须含 `zfh`，否则 `_spe_fp16_` 退化为 struct
  导致 IME2 查表失败）；链接 `libspekernel.a` 与 `stage/libspert.so.1`（路径见 `scripts/build_*.sh`，可用 `K3_ROOT`/`K3_WORK`/`K3_CXX`/`SPINE_KERNEL`/`K3_STAGE` 环境变量覆盖）。
- 详细结果与逐轮日志：fp32 `docs/results/FINAL_BENCH_FP32.md`、`fin_s{1,2,3}.log`、`fin_results.jsonl`、
  `fin_summary.json`、`fin_checks.jsonl`、`fin_rounds.jsonl`，哈希见 `FINAL_BENCH.md` §8；fp16
  `docs/results/RESULTS_FP16.md`、`p2b_summary.json`、`p2b_ime2.jsonl`、`fp16_final_summary.json`、
  `fp16_supp_summary.json`、`p2b_ime2_supp.jsonl`、`p2b_v1_summary.json`、`p2b_ime2_v1.jsonl`、`logs/`。
- 文件树：
```
.
├── README.md                 # 精简入口
├── src/
│   ├── kernels/fp32/         kernels_lm8.s  kernels_f32_wide.s  kernels_f32_small.s
│   ├── kernels/fp16/         p2b_ime2_wide4.s  p2b_ime2_v1.s
│   ├── bench/                bench_final.cc  bench_p2b_ime2.cc  bench_p2b_ime2_v1.cc  kernel_select.h
│   └── microbench/           p2b_micro.s  bench_p2b_micro.cc
├── scripts/
│   ├── build_fp32.sh  build_fp16.sh
│   ├── run/fp16/             p2b_run_ime2.sh  p2b_run_all.sh  p2b_run_ime2_v1.sh  p2b_run_micro.sh
│   └── summarize/fp32/fin_aggregate.py
│       summarize/fp16/       build_jsonl.py  build_supp_summary.py  build_final_summary.py  build_v1_summary.py
├── results/
│   ├── fp32/                 fin_results.jsonl  fin_rounds.jsonl  fin_checks.jsonl  fin_summary.json
│   └── fp16/                 fp16_final_summary.json  fp16_ime2_none.jsonl  fp16_supp_summary.json
│                             p2b_summary.json  p2b_ime2.jsonl  p2b_ime2_supp.jsonl
│                             p2b_v1_summary.json  p2b_ime2_v1.jsonl
├── logs/
│   ├── fp32/                 fin_s1.log  fin_s2.log  fin_s3.log
│   └── fp16/                 p2b_ime2_s{2,3}.log  p2b_micro.log  p2b_ime2_supp_s{1,2,3}.log
│                             p2b_ime2_v1_<shape>_s{1,2,3}.log  p2b_ime2_v1_download.sha256  p2b_ime2_v1_set_ai.log
└── docs/
    ├── README.md             # 文档总索引
    ├── REPORT.md             # 本详细报告
    ├── PR_BODY.md
    ├── formal/               FORMAL_MODEL_FP32.md  FORMAL_MODEL_FP16.md  PIPELINE_PROOF.md
    ├── results/              FINAL_BENCH_FP32.md  RESULTS_FP16.md
    ├── research/             # 本轮破坏性探索定稿报告（模型/load/footprint/分块风险/各实验）
    └── assets/               # footprint 曲线 SVG / CSV
```

---

## 六、形式化文档索引

| 文档 | 内容 |
|---|---|
| `docs/formal/FORMAL_MODEL_FP32.md` | fp32 微内核形式化模型：寄存器/发射/访存约束、`lm2c` 紧约束与 FMA 上界证明、`f32_wide4`/`f32s_small` 结构与指令账、Roofline 与实测对照 |
| `docs/formal/PIPELINE_PROOF.md` | fp32 `lm2c` 8×64 双缓冲软件流水重叠模型、充分/必要条件（WAR、缓冲深度、不可隐藏条件）与实测校准 |
| `docs/formal/FORMAL_MODEL_FP16.md` | fp16 数值语义等价与误差界（`smt.vfwmadot` 规范语义、`vpack`+`vfncvt.f.f.w` 收尾、Higham 型界）、`p2b_ime2_wide4` 性能模型与周期下界、Roofline、实测对照 |
| `docs/results/RESULTS_FP16.md`、`docs/results/FINAL_BENCH_FP32.md` | 两期最终实测结果、对拍、逐 session 明细、微基准、边界与复现 |

---

## 扩展说明 / 附加探索（非提交路线）

### TCM 可行性探索（规则存在争议，非提交路线）

> **声明**：TCM 相关规则在赛题中存在争议。本节仅作为附加题/扩展说明记录 K3 板端接口、容量与微基准可行性探索；**未集成进正式内核，不参与正式性能对比，不替换或修改本提交的正式性能数据、内核与主结果**。以下数字均为探索性实验数据，不属于提交性能声明。

- 接口与容量：板端 `spacemit-tcm-smi 3.0.1`（backend v2，`runtime=available`，`fake=no`），通过 `libspine_tcm.so.3`（`/usr/include/spine_tcm.h`）的 `spine_tcm_runtime_*` API 获取/释放块；实测 8 个 block × 393,216 B（384 KiB），每 cluster 4 块 = 1.5 MiB，总 3 MiB；`cpu8` 可获取 cluster0 id0/id1，`cpu10` 可获取 cluster1 id2/id3，VA/phys 正常，释放后 SMI 恢复 8/8 free。
- 微基准摘要（探索性）：标量顺序有效带宽 TCM 写/读 14.15 / 16.38 GB/s（16 MiB DRAM 写/读 14.22 / 3.53–4.31 GB/s，16 KiB L1 足迹写/读 13.11 / 10.35 GB/s）；指针追逐延迟 TCM 9.35 ns/access、DRAM 166.8 ns/access、L1 1.16 ns/access；TCM↔TCM 拷贝约 11.90 GB/s；DRAM→TCM panel 拷贝约 8.0–8.3 GB/s（`B_N128_K1152` 294,912 B 约 35.4 us，`A_M16_K1152` 约 4.5 us）。
- 收益与拷贝成本：以 `208×128×1152` 为例，完整 B panel 拷贝约 35.4 us，占当前 V1 中位 kernel 时间（约 157.9 us）约 22.8%；小形状拷贝时间与 kernel 同量级甚至更大。仅当 A/B panel 能被跨多个 M/N tile 复用、拷贝与计算/加载重叠且 TCM 命中收益超过拷贝成本时才有收益；目前未做 GEMM 内 TCM 预取/异步拷贝/双缓冲集成，因此仅停留在可行性评估阶段，不进入提交路线。

### CMO / Zihintntl hint 探索（仅探索结论，未设为默认路径）

- K3 U 态实测 `cbo.clean/flush/inval/zero`、`prefetch.r/w/i`、`ntl.p1/pall/s1/all` 均可执行（未触发 SIGILL）；CMO 有效吞吐约 `cbo.zero` 2.44 ns/64B line、`cbo.clean/flush/inval` 4.18–4.32 ns/64B line；顺序读 prefetch 微基准未显示收益。
- NTL 变体与 official 逐位一致（72 run 全部 `bad=0`、`max_abs=0`），但性能强形状依赖：长 K `208×128×1152` 相对 V1 约 +13.0%~+14.9%，`1472×64×256` 约 +11.9%~+15.8%（跨进程基线漂移较大），而 `784×512×128`、`512×256×256` 约为 -39%~-49%，小形状为 tie 或小幅负收益；因此**未设为默认路径，正式内核与正式性能数据均未使用 NTL/CMO/prefetch hint**。

---
