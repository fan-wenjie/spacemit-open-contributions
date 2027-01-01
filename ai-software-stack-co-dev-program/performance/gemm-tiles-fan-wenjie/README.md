# K3 A100 自研 GEMM 微内核：官方 fp16 benchmark 主结果 + 独立 benchmark 补充

> 官方依据：全新克隆的官方上游 `spacemit-com/spine-kernel`，基线提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
> **最终方案**：官方 benchmark 只用于 fp16——在官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 内接入自研 `self_wide4`/`self_v1`/`self_s8c4`，保持官方全部 4 形状 × 2 epilogue、官方 16×32×8 宏块、`AInTCM/BInTCM`、官方输入/TCM/Google Benchmark 计时语义；官方 fork `fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie` 提交 `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`，补丁见 `patches/official_fp16_self_mmt4d.patch`。
> **独立自写 benchmark 作为补充证据**：fp16 补充计时、fp32 唯一来源（26/26 形状）；fp32 官方基线为官方接口在 K3 上实际执行的 **scalar/fallback 路径**（详见下文口径）。
> 官方 fp16 主结果表中的 Time 与 GOPS 全部直接取官方 Google Benchmark 原始打印值，不做任何换算/重算；所有数值均来自 K3 板端原始日志，可用随附脚本复现解析。

## 性能汇总

- 平台与规范：K3 A100，单核 `cpu8`（`/proc/set_ai_thread` 记录 `mask=8-15 ok=1`，`taskset -c 8`，CPU8 `scaling_cur_freq=1800000 kHz`，`OMP_NUM_THREADS=1`），全程持 `/home/bianbu/gemm-bench/board.lock`（`flock`，退出清理 owner 文件）。
- 官方 fp16 运行：3 个独立 session（3 个独立进程，每个 session 运行官方 harness 全部 34 个 fp16 用例：Scalar 8 + Ime2 8 + 自研 18），主表取官方打印值的 3-session **中位数**；原始 `session_1/2/3.log/.json` 均保留。
- 自写 benchmark 运行：3 sessions × 3 rounds，正反轮序，9 个原始样本取 **median**；原始 `TIMING`/`VERIFY` 行全部保留（自写 benchmark 的耗时/GOPS 来自其原始 `TIMING` 记录，公式为 `GOPS=2*M*N*K/per_call_ns`，与官方 fp16 harness 口径分开）。

### 主结果：官方 fp16 benchmark（`bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

- **取值口径（重要）**：主表 Time 直接取官方 Google Benchmark 在原始 `logs/official_fp16/final_3s/session_*.log` 中打印的 Time 字符串（保留官方打印单位 `ns` 与数值）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter；3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**。3 个 session 的逐条原始打印值（含 `raw_result_line`）保留在 `results/official_fp16_raw.csv`，原始日志为 `logs/official_fp16/final_3s/session_*.log`。
- 覆盖：`8×8×128`、`784×512×128`、`208×128×1152`、`1472×64×256` × `ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP`；8/8 组合全部覆盖，无 skip。
- 官方 Ime2 基线与自研候选走同一官方 `run_with_bench_inputs`、同一 `AInTCM/BInTCM` 与输入布局；每个 benchmark case 内实际申请同尺寸 shared buffer，申请失败两边均回退同一 DRAM 路径（逐形状审计见下表）。
- 官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄；这是官方原计时语义，与独立自写 benchmark 的纯内核循环计时数值不同。
- 784×512×128 的 TCM 申请成功（`path=tcm shared_bytes=331776`），无回退；但官方 harness 下自研 `self_wide4`/`self_v1` 的打印 Time 高于官方 Ime2、GOPS 低于官方 Ime2（ADD wide4 1151714 ns / 89.224 vs Ime2 998099 ns / 102.956；HP wide4 1145514 ns / 89.7068 vs Ime2 928342 ns / 110.692），如实保留并分析：该形状官方 Ime2 本身较强，且官方 harness 中不同 case 的自动迭代次数不同，固定开销摊薄不同；两套 harness 的数值不可混用。
- 8×8×128、208×128×1152、1472×64×256 的官方 harness 打印 Time 自研低于官方 Ime2、GOPS 高于官方 Ime2（原始打印数值见下表，不做换算/比值推导）。

#### 表 1：官方 fp16 benchmark 官方 Ime2 vs 自研（3-session 官方打印值中位数；Time 保留官方单位 ns，GOPS 单位 /s）

epilogue: `ADD_BIAS_MINMAXCLIP`

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48069 ns / 0.340845 | 1909 ns / 8.58118 | 854 ns / 19.1883 | 760 ns / 21.565 | 385 ns / 42.5661 |
| 784×512×128 | 1/1 | 585179259 ns / 0.175605 | 998099 ns / 102.956 | 1151714 ns / 89.224 | 1160945 ns / 88.5145 | — |
| 208×128×1152 | 1/1 | 190156741 ns / 0.322585 | 386847 ns / 158.569 | 287679 ns / 213.23 | 306568 ns / 200.091 | — |
| 1472×64×256 | 1/1 | 140224322 ns / 0.343981 | 386284 ns / 124.868 | 307733 ns / 156.741 | 320446 ns / 150.523 | — |

epilogue: `HP_ADD_BIAS_MINMAXCLIP`

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48504 ns / 0.337783 | 1880 ns / 8.71327 | 852 ns / 19.227 | 764 ns / 21.4535 | 383 ns / 42.8044 |
| 784×512×128 | 1/1 | 585396539 ns / 0.17554 | 928342 ns / 110.692 | 1145514 ns / 89.7068 | 1161766 ns / 88.4519 | — |
| 208×128×1152 | 1/1 | 190166668 ns / 0.322568 | 386555 ns / 158.688 | 290272 ns / 211.325 | 307311 ns / 199.608 | — |
| 1472×64×256 | 1/1 | 140295527 ns / 0.343806 | 385227 ns / 125.211 | 320883 ns / 150.318 | 320470 ns / 150.512 | — |

#### 表 2：官方 fp16 TCM/shared-buffer 路径审计（逐形状、官方 Ime2 与全部自研候选一致）

原始日志每条 `TCM_AUDIT` 带 `case_tag=M:...N:...K:...epilogue:...variant:...`；3 sessions/重复调用元组完全一致（`results/official_fp16_tcm_audit.csv`、`official_fp16_tcm_audit_cases.csv`）。

| epilogue | 形状 M×N×K | A/B in TCM | requested B | lhs / rhs requested B | shared B | actual path | fallback | 官方 Ime2 与自研是否一致 |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- | :---: |
| ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |

> 说明：Google Benchmark 将官方 Ime2 与自研作为同进程内独立 case 依次执行，每个 case 内调用官方 `run_with_bench_inputs` 并在其 spert tile 生命周期内申请 shared buffer；两边经过完全相同的申请/拷贝/回退代码路径、相同 requested bytes、相同输入布局与相同实际 `path/fallback` 结果。TCM buffer 生命周期绑定 spert tile，不能跨 benchmark case 持久复用，因此不是跨 case 共享同一物理地址。
> 正确性：官方 fp16 自研 18/18 唯一配置在 3 sessions 全部出现并 `SELF_VERIFY` PASS，`exact_bits=total, bad=0, max_abs=0`（共 300 条原始验证行，去重后 18 配置全 PASS，无 FAIL/skip）。

### 补充：独立自写 benchmark 的 fp16 结果（仅补充，不替代官方 fp16 主表）

- 独立 benchmark `bench/self_bench.cc` 使用 `CLOCK_MONOTONIC_RAW` 固定循环计时（仅内核计算循环，不含官方 Google Benchmark 的 fixed spert invocation 开销），对同一 shape 官方参考/自研交替同轮测量；9 样本 median；`GOPS=2*M*N*K/per_call_ns`。
- 下表为自写 benchmark 的 fp16 补充数据（与表 1 的官方 harness 打印值不同，**不可混用**；官方 fp16 主结论以表 1 为准）。

| 形状 M×N×K | epilogue | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | ADD | 24.132 / 0.68 | 0.786 / 20.85 | 0.457 / 35.83 | 0.470 / 34.86 | 0.198 / 82.87 | 1.719× | 1.672× |
| 8×8×128 | HP ADD | 24.225 / 0.68 | 1.183 / 13.85 | 0.575 / 28.50 | 0.498 / 32.92 | 0.195 / 83.96 | 2.058× | 2.377× |
| 784×512×128 | ADD | 585232.334 / 0.18 | 560.708 / 183.27 | 538.125 / 190.96 | 537.166 / 191.30 | — / — | 1.042× | 1.044× |
| 784×512×128 | HP ADD | 585679.834 / 0.18 | 573.708 / 179.12 | 575.584 / 178.53 | 298.458 / 344.30 | — / — | 0.997× | 1.922× |
| 208×128×1152 | ADD | 190526.042 / 0.32 | 201.542 / 304.36 | 131.292 / 467.22 | 154.417 / 397.25 | — / — | 1.535× | 1.305× |
| 208×128×1152 | HP ADD | 190655.750 / 0.32 | 200.584 / 305.82 | 131.125 / 467.81 | 154.416 / 397.25 | — / — | 1.530× | 1.299× |
| 1472×64×256 | ADD | 141730.708 / 0.34 | 213.875 / 225.53 | 141.458 / 340.98 | 193.916 / 248.74 | — / — | 1.512× | 1.103× |
| 1472×64×256 | HP ADD | 141815.916 / 0.34 | 188.542 / 255.83 | 188.708 / 255.60 | 151.125 / 319.17 | — / — | 0.999× | 1.248× |

- 自研覆盖：`self_wide4`、`self_v1` 覆盖全部 4 形状 × 2 epilogue；`self_s8c4` 仅官方 8×8×128 × 2 epilogue。
- 自写 benchmark TCM_ALLOC：8×8 0/0/`none`；784 331776/331776/`none`（TCM）；208 774144/0/`dram`；1472 786432/0/`dram`，与官方语义一致。
- pack/TCM 计时口径：fp16 无 pack；TCM shared-memory 拷贝在计时外（`tcm_copy_timed=0`）；正确性校验先于计时。

### fp32：独立自写 benchmark 全部 26 形状（唯一来源；官方基线 = 官方接口在 K3 上实际执行的 scalar/fallback 路径）

- 本表全部来自独立自写 benchmark `bench/self_bench.cc`，覆盖 26/26 形状，无 skip。
- **口径（重要）**：官方 `RvvBackend` 在 K3 上因 `vector_info=128` 与官方 32B 向量注册不匹配，实际回退到 scalar 路径；原始 `DISPATCH` 日志：
  `backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。
  下表“官方 fallback”均指该实际执行的 scalar/fallback 路径，**不能写成相对官方优化 RVV 内核的百倍提升**。
- 官方 fallback 基线 median 0.2154–0.2688 GOPS；自研 median 17.56–37.38 GOPS（原始单样本 17.27–37.71 GOPS），相对该 fallback 路径 65.32×–173.51×；26/26 正确性 PASS（`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`）。
- 固定 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 语义；4 个小形状（8×16×128/256/384/512）走 `f32s_small`，其余 22 个走 `lm2c_blocked`。
- **pack 不参与计时**：fp32 自研 pack（`f32s_small` 的 A/B pack、`lm2c_blocked` 的 B 64 列重排）在计时外完成（`pack_timed=0`）；官方输入布局为官方 blocked packed 布局。TCM copy 不计时（`tcm_copy_timed=0`）。

#### 表 3：fp32 官方 26 形状（自写 benchmark median；官方基线 = K3 上实际 scalar/fallback 路径）

| # | M | N | K | 自研路径 | 官方 fallback us | 官方 GOPS | self us | self GOPS | self / 官方 fallback |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 16 | 128 | f32s_small | 122.494 | 0.2675 | 1.718 | 19.07 | 71.30× |
| 2 | 8 | 16 | 256 | f32s_small | 243.767 | 0.2688 | 3.732 | 17.56 | 65.32× |
| 3 | 8 | 16 | 384 | f32s_small | 445.974 | 0.2204 | 5.487 | 17.92 | 81.28× |
| 4 | 8 | 16 | 512 | f32s_small | 566.115 | 0.2315 | 7.138 | 18.36 | 79.31× |
| 5 | 8 | 128 | 128 | lm2c_blocked | 981.974 | 0.2670 | 7.479 | 35.05 | 131.29× |
| 6 | 8 | 256 | 128 | lm2c_blocked | 1967.292 | 0.2665 | 14.969 | 35.03 | 131.43× |
| 7 | 8 | 384 | 128 | lm2c_blocked | 2957.812 | 0.2659 | 22.292 | 35.28 | 132.69× |
| 8 | 8 | 512 | 128 | lm2c_blocked | 3927.416 | 0.2670 | 30.041 | 34.90 | 130.73× |
| 9 | 8 | 640 | 128 | lm2c_blocked | 4909.042 | 0.2670 | 38.833 | 33.75 | 126.41× |
| 10 | 8 | 768 | 128 | lm2c_blocked | 5887.542 | 0.2672 | 46.541 | 33.80 | 126.50× |
| 11 | 8 | 896 | 128 | lm2c_blocked | 6885.459 | 0.2665 | 56.792 | 32.31 | 121.24× |
| 12 | 8 | 1024 | 128 | lm2c_blocked | 7865.541 | 0.2666 | 65.000 | 32.26 | 121.01× |
| 13 | 8 | 64 | 256 | lm2c_blocked | 976.990 | 0.2683 | 7.167 | 36.58 | 136.32× |
| 14 | 8 | 128 | 256 | lm2c_blocked | 1954.521 | 0.2682 | 14.271 | 36.74 | 136.96× |
| 15 | 8 | 256 | 256 | lm2c_blocked | 3908.250 | 0.2683 | 28.584 | 36.68 | 136.73× |
| 16 | 8 | 384 | 256 | lm2c_blocked | 5865.208 | 0.2682 | 43.167 | 36.44 | 135.87× |
| 17 | 8 | 512 | 256 | lm2c_blocked | 7830.375 | 0.2678 | 57.834 | 36.26 | 135.39× |
| 18 | 1024 | 1024 | 128 | lm2c_blocked | 1006302.000 | 0.2668 | 8244.917 | 32.56 | 122.05× |
| 19 | 1024 | 1024 | 256 | lm2c_blocked | 2003566.000 | 0.2680 | 15748.875 | 34.09 | 127.22× |
| 20 | 1024 | 1024 | 512 | lm2c_blocked | 4981201.000 | 0.2156 | 29889.750 | 35.92 | 166.65× |
| 21 | 1024 | 1024 | 1024 | lm2c_blocked | 9635678.000 | 0.2229 | 58897.416 | 36.46 | 163.60× |
| 22 | 512 | 2048 | 128 | lm2c_blocked | 1006972.000 | 0.2666 | 7852.917 | 34.18 | 128.23× |
| 23 | 512 | 2048 | 256 | lm2c_blocked | 2004027.000 | 0.2679 | 14783.833 | 36.31 | 135.56× |
| 24 | 512 | 2048 | 512 | lm2c_blocked | 4984734.000 | 0.2154 | 28728.167 | 37.38 | 173.51× |
| 25 | 512 | 2048 | 1024 | lm2c_blocked | 9001859.000 | 0.2386 | 58616.958 | 36.64 | 153.57× |
| 26 | 256 | 2048 | 2048 | lm2c_blocked | 8508938.000 | 0.2524 | 57639.417 | 37.26 | 147.62× |

### 正确性汇总

| 来源 | 精度 / 变体 | 唯一配置 | 原始行数 | 判定 | 结果 |
| --- | --- | ---: | ---: | --- | --- |
| 官方 fp16 benchmark 接入 | self_wide4/self_v1/self_s8c4 | 18 | 300（3 sessions 重复调用） | 对官方 Ime2 逐位对拍 | 18/18 PASS；`exact_bits=total, bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 self_wide4/self_v1/self_s8c4 | 18 | 54 | 对官方 Ime2 逐位对拍 | 18/18 PASS；`bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 official_scalar（额外对照） | 8 | 24 | 额外官方基线，不参与门控 | 2 PASS + 6 WARN（详见 REPORT） |
| 独立自写 benchmark | fp32 self_fp32 | 26 | 78 | 对官方 fallback 参考，`bad=0, tol=1e-4` | 26/26 PASS；最大 `max_abs=2.098e-05` |
| 独立自写 benchmark | fp32 official_scalar / 官方接口 fallback | 26 | 78 | 官方额外对照 | 26/26 正常输出 |

## 接入与文件

- 官方 fp16 接入（主路径）：
  - 官方 fork：`https://github.com/fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`，基于上游 `ca3f8b07ed1764970353993b1ae415da3ed73c4d` 的干净 fp16-only 提交 `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`；
  - 改动文件：`benchmarks/bench_util.cc`、`benchmarks/include/bench_util.h`、`benchmarks/kernels/bench_mmt4d_f16f16.cc`、`benchmarks/CMakeLists.txt`、`benchmarks/kernels/self_mmt4d_f16_{wide4,v1,s8c4}.s`；
  - patch：`patches/official_fp16_self_mmt4d.patch`。
- 独立自写 benchmark（补充）：
  - 源码：`bench/self_bench.cc`、`bench/asm/self_mmt4d_f16_wide4.s`、`self_mmt4d_f16_v1.s`、`self_mmt4d_f16_s8c4.s`、`self_mmt4d_f32_lm2c_blocked.s`、`self_mmt4d_f32_small.s`；
  - 脚本：`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`；
  - 结果：`results/self_timing_raw.csv`、`self_timing_summary.csv`、`self_fp16_summary.csv`、`self_fp32_summary.csv`、`self_verify.csv`、`self_verify_summary.csv`、`self_summary.json`、`self_summary.md`；
  - 日志：`logs/self_bench/final_3s3r/`、`logs/self_bench/SHA256SUMS`。
- 官方 fp16 结果/日志/脚本：
  - 脚本：`scripts/run_official_fp16.sh`、`scripts/summarize_official_fp16.py`；
  - 结果：`results/official_fp16_raw.csv`（102 条原始打印行，含 `time_printed`、`gops_printed`、`raw_result_line`）、`official_fp16_summary.csv`、`official_fp16_summary.json`、`official_fp16_summary.md`、`official_fp16_tcm_audit.csv`、`official_fp16_tcm_audit_cases.csv`、`official_fp16_verify.csv`、`official_fp16_verify_summary.csv`；
  - 日志：`logs/official_fp16/final_3s/`、`logs/official_fp16/build_spine_bench.log`、`logs/official_fp16/SHA256SUMS`。

## 复现命令（摘要，完整见 `BUILD_RUN.md`）

```bash
# 1) 官方 fp16 接入构建（VM 交叉编译；官方仓库切到提交 e43969c）
export RISCV_ROOT_PATH=/home/user/Doubao/chats/38462875178598402/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2
cd /home/user/Doubao/chats/38462875178598402/official-spine-kernel
cmake -G Ninja -S . -B build/rv64-gcc112 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPINE_KERNEL_BUILD_BENCHMARKS=ON \
  -DSPINE_KERNEL_BUILD_TEST=OFF \
  -DSPINE_KERNEL_BUILD_SHARED_LIB=OFF
cmake --build build/rv64-gcc112 --target spine_bench -j 8

# 2) K3 板端官方 fp16 运行（持 board.lock / set_ai_thread / taskset -c 8 / OMP_NUM_THREADS=1）
cd /home/bianbu/gemm-bench/exp/official_fp16_20270101
LOGDIR=$PWD/logs/final_3s ./run_official_fp16.sh 3

# 3) VM 解析官方 fp16 原始日志（直接提取官方打印 Time/GOPS，不换算/不重算）
python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results

# 4) 独立自写 benchmark 构建/K3 运行/解析
SPINE_KERNEL_ROOT=/home/user/Doubao/chats/38462875178598402/official-spine-kernel \
OFFICIAL_BUILD=/home/user/Doubao/chats/38462875178598402/official-spine-kernel/build/rv64-gcc112 \
BUILD_ROOT=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work/self_bench_20270101/build_final \
bash scripts/build_self_bench.sh
# K3: cd /home/bianbu/gemm-bench/exp/self_bench_20270101 && LOGDIR=$PWD/logs/self_bench/final_3s3r ./run_self_bench.sh 3 3 all
python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results
```

## 结果证据校验

- 官方 fp16 二进制 `spine_bench` SHA256：`e197b2326a6f4f6f1b8bbacf7874d0940de6d10663f27ef140ce2c0e68c8be0c`；`libspert.so.1` SHA256：`6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`；官方提交 `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`；patch SHA256 `2f206a09e3f1991904fa4122ffaaec4fd5ccc28aa8fa6e0e38f9182e40ed53a9`。
- 官方 fp16 日志：3 sessions 均 `OFFICIAL_FP16_SESSION rc=0`，`OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T22:04:48`；每次 34 个用例全部齐全（Scalar 8 + Ime2 8 + self 18），原始 JSON/日志哈希见 `logs/official_fp16/SHA256SUMS`。
- 自写 benchmark：3 sessions 均 `SESSION rc=0`，`SELF_BENCH_ALL_DONE rc=0`；每 session 258 条 TIMING（fp16 102 + fp32 156），共 774 条；原始日志哈希见 `logs/self_bench/SHA256SUMS`。

## LLM 辅助披露与合规

本目录的官方 benchmark 接入代码/补丁、独立 benchmark 源码/脚本、结果解析和中文文档整理使用了 LLM 辅助；全部数值与判定均来自 K3 板端原始日志，并由 `scripts/summarize_official_fp16.py` 与 `scripts/summarize_self_bench.py` 从原始日志提取核对。提交不含任何令牌或凭证。
