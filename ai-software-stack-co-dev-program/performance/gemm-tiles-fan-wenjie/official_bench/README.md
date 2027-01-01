# K3 A100 自研 GEMM 微内核：SpineKernel 官方 benchmark 接入结果（归档参考）

> **归档说明与口径纠正**：本文件是上一轮“直接修改官方 benchmark 文件”方案（旧 fp16 + fp32 official transb）的参考归档，**不是最终主结果/主路径**。最终方案以仓库根目录 `README.md` / `REPORT.md` 为准：**官方 benchmark 只用于 fp16**（当前官方分支 `gemm-tiles-fan-wenjie` 提交 `e43969c`，见 `patches/official_fp16_self_mmt4d.patch`）；fp32 结果只来自独立自写 benchmark，官方 `bench_mmt4d_transb.cc` 接入不在最终主表/卖点中，仅在本归档说明。
> 本目录旧表中的 `official_rvv` 在 K3 上实际执行的是官方接口的 **scalar/fallback 路径**（K3 实测 `__riscv_vlenb()=128` 与官方 32B 向量注册不匹配，RVV factory 为空），因此旧文中“相对 official_rvv 的 60.70×–169.39× 提升”应理解为相对**官方接口在 K3 上实际执行的 scalar/fallback 路径**，不能表述为相对官方优化 RVV 内核的提升；也请勿将本归档旧表与最终主表混用。

> 基准仓库：SpineKernel 官方上游 `spacemit-com/spine-kernel`，基线提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
> 本提交在官方 benchmark 代码内接入自研汇编微内核，**不改自选形状、不另写计时框架**：所有形状/配置、输入生成、TCM/打包、warmup、Google Benchmark 计时与 GOPS 计数均沿用官方 harness；官方默认内核与根 `README.md` 未修改。

## 性能汇总

测试平台：K3 A100，单核 `cpu8`（`taskset -c 8`，scaling_cur_freq 1.8 GHz，`OMP_NUM_THREADS=1`），持 `board.lock` 按既有绑核锁频规范执行。单轮完整运行官方 benchmark 的 **112 个用例**（fp16 34 + fp32 78），同一进程同一轮内完成官方与自研对比。`GOPS = 2*M*N*K / real_time`（官方 fp32 大形状 `GOPS` counter 输出负值，统一按耗时重算）。

### fp16（官方 `bench_mmt4d_f16f16.cc`：4 形状 × 2 epilogue 全覆盖）

- 自研 `self_v1`：ADD epilogue 相对官方 Ime2 为 **2.71× / 0.76× / 2.74× / 1.73×**（按 8×8×128、784×512×128、208×128×1152、1472×64×256 顺序），HP epilogue 为 **2.76× / 0.83× / 2.71× / 1.68×**；`self_wide4` 与 `self_v1` 接近；`self_s8c4` 仅 8×8×128 达 **40.76 / 41.80 GOPS**（相对官方 Ime2 约 **5.24× / 5.38×**）。
- 如实说明：`784×512×128`（A/B in TCM）自研版本慢于官方 Ime2（约 91 GOPS vs 120 GOPS ADD、111 GOPS HP），其余 3 个官方形状自研更快。
- fp16 正确性：18/18 自验配置全部 PASS，全部 **exact bits 逐位一致、bad=0、max_abs=0**。

说明：单轮完整运行（1 个 session，112 用例，同进程同官方 harness/输入/TCM 语义）；GOPS = 2*M*N*K / real_time_ns。
`official_scalar`/`official_ime2` 为官方原有用例；`self_*` 为本轮接入用例。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48.358 / 0.339 | 2.106 / 7.780 | 0.889 / 18.430 | 0.776 / 21.113 | 0.402 / 40.756 | 2.369× | 2.714× |
| 784×512×128 | 1/1 | 585179.467 / 0.176 | 854.067 / 120.319 | 1132.387 / 90.747 | 1122.833 / 91.519 | — | 0.754× | 0.761× |
| 208×128×1152 | 1/1 | 191768.747 / 0.320 | 788.515 / 77.794 | 349.718 / 175.403 | 287.761 / 213.169 | — | 2.255× | 2.740× |
| 1472×64×256 | 1/1 | 139511.632 / 0.346 | 730.917 / 65.992 | 459.281 / 105.022 | 421.763 / 114.364 | — | 1.591× | 1.733× |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48.195 / 0.340 | 2.110 / 7.765 | 0.873 / 18.767 | 0.766 / 21.389 | 0.392 / 41.796 | 2.417× | 2.755× |
| 784×512×128 | 1/1 | 585852.976 / 0.175 | 925.928 / 110.981 | 1124.976 / 91.345 | 1122.433 / 91.552 | — | 0.823× | 0.825× |
| 208×128×1152 | 1/1 | 191821.901 / 0.320 | 782.586 / 78.383 | 357.121 / 171.767 | 289.212 / 212.099 | — | 2.191× | 2.706× |
| 1472×64×256 | 1/1 | 139501.332 / 0.346 | 728.416 / 66.218 | 461.017 / 104.626 | 432.749 / 111.461 | — | 1.580× | 1.683× |

### fp32（官方 `bench_mmt4d_transb.cc`：26 形状全覆盖）

- 自研 fp32 全部 26 个官方形状均相对官方 Scalar/Rvv 大幅加速：**60.70×–169.39×**（相对 official_rvv），自研吞吐 **16.27–37.74 GOPS**，官方基准原有结果约 **0.213–0.270 GOPS**。
- fp32 正确性：26/26 自验配置全部 PASS（`bad=0`，最大 `max_abs = 8.392e-05 ≤ 1e-4`；lm2c 路径多数配置逐位一致，允许 1e-4 数值容差）。
- 官方 `bench_mmt4d_transb.cc` 原始代码的 `rhs_stride[0] = nc*nb*kb*sizeof(float)` 与 RHS 实际布局 `[nc][kc][kb][nb]` 不符（`nc > kc` 时越界读），本提交以最小 1 行修复为 `kc*nb*kb*sizeof(float)`，其余官方生成/计时语义不变；官方 Scalar/Rvv 基准与自研结果均基于该最小修复后的同一布局同轮测得。

说明：固定 8×16×8 配置、官方 blocked 8×16 输出；单轮完整运行（1 个 session）同轮官方与自研对比；GOPS = 2*M*N*K / real_time_ns。
`official_scalar`/`official_rvv` 为官方原有用例（应用最小 `rhs_stride[0]: nc*nb*kb -> kc*nb*kb` 越界 bugfix 后）；`self_fp32` 为本轮接入用例。

| # | M | N | K | 自研路径 | official_scalar us / GOPS | official_rvv us / GOPS | self_fp32 us / GOPS | 相对 official_rvv | 相对 official_scalar |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 16 | 128 | f32s_small | 122.286 / 0.268 | 122.253 / 0.268 | 2.014 / 16.270 | 60.70× | 60.72× |
| 2 | 8 | 16 | 256 | f32s_small | 243.069 / 0.270 | 243.030 / 0.270 | 3.583 / 18.291 | 67.83× | 67.84× |
| 3 | 8 | 16 | 384 | f32s_small | 452.077 / 0.217 | 452.205 / 0.217 | 4.700 / 20.916 | 96.21× | 96.19× |
| 4 | 8 | 16 | 512 | f32s_small | 584.543 / 0.224 | 590.225 / 0.222 | 6.135 / 21.365 | 96.21× | 95.28× |
| 5 | 8 | 128 | 128 | lm2c_blocked | 982.628 / 0.267 | 983.033 / 0.267 | 7.799 / 33.613 | 126.05× | 125.99× |
| 6 | 8 | 256 | 128 | lm2c_blocked | 1964.765 / 0.267 | 1966.006 / 0.267 | 15.503 / 33.818 | 126.81× | 126.73× |
| 7 | 8 | 384 | 128 | lm2c_blocked | 2947.318 / 0.267 | 2948.459 / 0.267 | 22.452 / 35.027 | 131.32× | 131.27× |
| 8 | 8 | 512 | 128 | lm2c_blocked | 3930.626 / 0.267 | 3931.607 / 0.267 | 30.461 / 34.424 | 129.07× | 129.04× |
| 9 | 8 | 640 | 128 | lm2c_blocked | 4912.425 / 0.267 | 4911.324 / 0.267 | 38.169 / 34.340 | 128.67× | 128.70× |
| 10 | 8 | 768 | 128 | lm2c_blocked | 5895.724 / 0.267 | 5895.913 / 0.267 | 45.685 / 34.428 | 129.06× | 129.05× |
| 11 | 8 | 896 | 128 | lm2c_blocked | 6875.972 / 0.267 | 6875.080 / 0.267 | 52.196 / 35.156 | 131.72× | 131.73× |
| 12 | 8 | 1024 | 128 | lm2c_blocked | 7862.295 / 0.267 | 7863.598 / 0.267 | 59.753 / 35.097 | 131.60× | 131.58× |
| 13 | 8 | 64 | 256 | lm2c_blocked | 979.526 / 0.268 | 979.083 / 0.268 | 7.002 / 37.438 | 139.83× | 139.89× |
| 14 | 8 | 128 | 256 | lm2c_blocked | 1956.081 / 0.268 | 1956.125 / 0.268 | 14.749 / 35.547 | 132.63× | 132.62× |
| 15 | 8 | 256 | 256 | lm2c_blocked | 3913.065 / 0.268 | 3911.586 / 0.268 | 29.941 / 35.021 | 130.64× | 130.69× |
| 16 | 8 | 384 | 256 | lm2c_blocked | 5869.268 / 0.268 | 5871.439 / 0.268 | 43.335 / 36.295 | 135.49× | 135.44× |
| 17 | 8 | 512 | 256 | lm2c_blocked | 7819.494 / 0.268 | 7819.892 / 0.268 | 56.878 / 36.871 | 137.49× | 137.48× |
| 18 | 1024 | 1024 | 128 | lm2c_blocked | 1006636.163 / 0.267 | 1006698.535 / 0.267 | 8320.904 / 32.260 | 120.98× | 120.98× |
| 19 | 1024 | 1024 | 256 | lm2c_blocked | 2007521.185 / 0.267 | 2007437.565 / 0.267 | 15379.164 / 34.909 | 130.53× | 130.54× |
| 20 | 1024 | 1024 | 512 | lm2c_blocked | 5030285.955 / 0.213 | 5037475.402 / 0.213 | 32944.949 / 32.592 | 152.91× | 152.69× |
| 21 | 1024 | 1024 | 1024 | lm2c_blocked | 9763351.379 / 0.220 | 9797120.800 / 0.219 | 57969.104 / 37.045 | 169.01× | 168.42× |
| 22 | 512 | 2048 | 128 | lm2c_blocked | 1007136.389 / 0.267 | 1007064.559 / 0.267 | 8378.943 / 32.037 | 120.19× | 120.20× |
| 23 | 512 | 2048 | 256 | lm2c_blocked | 2008176.821 / 0.267 | 2007722.676 / 0.267 | 15288.722 / 35.115 | 131.32× | 131.35× |
| 24 | 512 | 2048 | 512 | lm2c_blocked | 5030425.699 / 0.213 | 5036685.732 / 0.213 | 32118.128 / 33.431 | 156.82× | 156.62× |
| 25 | 512 | 2048 | 1024 | lm2c_blocked | 8556200.669 / 0.251 | 9796368.004 / 0.219 | 57832.382 / 37.133 | 169.39× | 147.95× |
| 26 | 256 | 2048 | 2048 | lm2c_blocked | 8246238.206 / 0.260 | 8927719.386 / 0.241 | 56898.038 / 37.743 | 156.91× | 144.93× |

## 接入方式

1. `benchmarks/CMakeLists.txt`：新增 `kernels/self_mmt4d_*.s` 汇编源收集与 ASM `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d` 编译选项；保持官方原有 benchmark 目标与注册方式。
2. fp16 `benchmarks/kernels/bench_mmt4d_f16f16.cc`：保留官方 `bench_mmt4d` 原函数与官方 4 形状/2 epilogue/2 backend 注册不变；新增 `bench_mmt4d_self` 模板与 `self_wide4`、`self_v1`（覆盖全部 4 形状 × 2 epilogue）和 `self_s8c4`（覆盖 8×8×128 × 2 epilogue）。每个自研 benchmark 先以官方 `generateRandomNumbers` 生成非零 packed 输入，调用官方 Ime2 参考实现与自研实现逐元素对拍，再恢复官方原零初始化计时输入，执行一次 warmup + Google Benchmark 计时循环；TCM 路径仍走官方 `run_with_bench_inputs`。
3. fp32 `benchmarks/kernels/bench_mmt4d_transb.cc`：保留官方 26 形状、`ScalarBackend`/`RvvBackend` 注册与 blocked 8×16 输出布局；新增 `bench_mmt4d_transb_f32_m8n16k128_self`，26 个官方形状全部分派（`N % 64 == 0` 走 `k_fp32_m8n64_lm2c_blocked`，其余官方 N=16 的 4 个形状走 `k_f32_small_m8n8`），不 skip；每个配置先用官方 Rvv 参考实现与非零随机 packed 输入对拍（容差 1e-4），再用官方全 1 输入重新 pack 并计时。
4. 自研汇编：`benchmarks/kernels/self_mmt4d_f16_wide4.s`、`self_mmt4d_f16_v1.s`、`self_mmt4d_f16_s8c4.s`、`self_mmt4d_f32_lm2c_blocked.s`、`self_mmt4d_f32_small.s`。

## 正确性总览

| 精度 | 自研配置数 | 状态 | 说明 |
| --- | ---: | --- | --- |
| fp16 | 18 | 全部 PASS | exact_bits 全量逐位一致，bad=0，max_abs=0 |
| fp32 | 26 | 全部 PASS | bad=0，max_abs 最大值 8.392e-05 ≤ 1e-4；lm2c 绝大多数配置逐位一致 |
| 合计 | 44 | 全部 PASS | 原始 226 条 `SELF_VERIFY` 行全部 PASS，0 FAIL，0 ERROR OCCURRED |

## 文件与证据

- 官方基准形状/配置完整审计（含 fp16/fp32 目标与 int8/int4 量化/repack 其他官方 benchmark）：`OFFICIAL_SHAPES.md`
- 构建与板端运行记录：`BUILD_RUN.md`
- 完整报告与分析：`REPORT.md`
- 结果数据：`results/summary.json`、`results/fp16_results.csv`、`results/fp32_results.csv`、`results/verify.csv`、`results/fp16_summary.md`、`results/fp32_summary.md`
- 原始日志：`logs/session_1.log`、`logs/session_1.json`、`logs/set_ai.log`、`logs/progress.log`、`logs/build_spine_bench.log`
- 原始日志 sha256：`session_1.log=ad77b4cf28dfffd30db18628900b17a984bcf1a52d704202c51f7e05a3c5f19c`，`session_1.json=09525fce6716f8b165defb6589ac499967e85e8bc7ed534ae107b36908437105`，`build_spine_bench.log=5437b349612ddc873fc5204690bcead645ebd0b5f233d80d646679fb3b784b89`，`set_ai.log=0a977e69e0a06ecfc8b3492c0ff2fa7c4b82d1dd9cc914e7e9a9c36143d4e4d6`

## LLM 辅助披露

本提交的代码接入、构建运行脚本、结果解析/汇总与中文文档整理过程中使用了 LLM 辅助（包括代码修改与文档草拟）；所有数值均来自 K3 板端官方 benchmark 原始日志与 JSON，并已通过脚本核对（112 个结果 key、44 个自验配置全 PASS、原始 `SELF_VERIFY` 无 FAIL、无 ERROR OCCURRED）。提交不含任何凭证或 token。
