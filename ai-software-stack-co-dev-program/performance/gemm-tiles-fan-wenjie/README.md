# K3 A100 fp16 GEMM 微内核（官方 benchmark 主结果）

官方上游 `spacemit-com/spine-kernel` 基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`；官方 fp16 benchmark 接入 `bench_mmt4d_f16f16.cc`（4 形状 × 2 epilogue，官方输入/TCM/计时，直接使用官方打印 `Time`/`GOPS`）。详细设计、复现、TCM 审计、正确性明细与实验记录见 `REPORT.md`、`BUILD_RUN.md` 与 `experiments/official_shortk_biaspre/records/`。

## 性能结果

### fp16：官方 benchmark 接入（`bench_mmt4d_f16f16.cc`，官方打印值，4 形状 × 2 epilogue）

直接取官方 Google Benchmark 原始打印的 `Time`（保持官方单位 `ns` 与数值）与 `GOPS=.../s`；仅对 3 个独立 session 的官方打印值取中位数，不做单位换算、不按 `2MNK/time` 重算。原始逐条打印记录见 `results/official_fp16_raw.csv`，日志见 `logs/official_fp16/final_3s/`。表列使用语义化短名（benchmark 注册名为 `self_<列名>`）。

**epilogue `ADD_BIAS_MINMAXCLIP`**

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | m16n32_b_prefetch Time / GOPS (/s) | m16n32_b_pair Time / GOPS (/s) | m8n8_atom Time / GOPS (/s) | m16n32_shortk_biaspre Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 945 ns / 17.3385 | 439 ns / 37.3375 | 395 ns / 41.4337 | 204 ns / 80.1382 | 440 ns / 37.2479 |
| 784×512×128 | 1/1 | 268078 ns / 383.322 | 266886 ns / 385.035 | 272349 ns / 377.311 | — | 252756 ns / 406.56 |
| 208×128×1152 | 1/1 | 186923 ns / 328.166 | 117950 ns / 520.066 | 119735 ns / 512.313 | — | 115908 ns / 529.226 |
| 1472×64×256 | 1/1 | 209427 ns / 230.317 | 140206 ns / 344.026 | 142904 ns / 337.53 | — | 137546 ns / 350.68 |

**epilogue `HP_ADD_BIAS_MINMAXCLIP`**

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | m16n32_b_prefetch Time / GOPS (/s) | m16n32_b_pair Time / GOPS (/s) | m8n8_atom Time / GOPS (/s) | m16n32_shortk_biaspre Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 936 ns / 17.4966 | 438 ns / 37.4314 | 396 ns / 41.3821 | 205 ns / 79.8473 | 440 ns / 37.2442 |
| 784×512×128 | 1/1 | 247148 ns / 415.786 | 267244 ns / 384.52 | 271992 ns / 377.806 | — | 234754 ns / 437.737 |
| 208×128×1152 | 1/1 | 186024 ns / 329.752 | 115282 ns / 532.101 | 120615 ns / 508.575 | — | 114994 ns / 533.436 |
| 1472×64×256 | 1/1 | 204342 ns / 236.048 | 132613 ns / 363.724 | 146241 ns / 329.829 | — | 137246 ns / 351.445 |

- **结论**：784×512×128 使用 `m16n32_shortk_biaspre`，ADD 252756 ns / 406.56 GOPS/s、HP 234754 ns / 437.737 GOPS/s，均稳定快于官方 Ime2（ADD 268078 ns / 383.322、HP 247148 ns / 415.786；3 sessions 稳定，约 −5.7% / −5.0% Time），且 784 ADD/HP 均逐位正确（`exact_bits=401408/401408, bad=0, max_abs=0`）。其基于官方 784 最终编译指令流派生（固定满 tile、外层融合、bias load 提前隐藏延迟，bias==NULL 回退 E6 fallback）；非 784 形状回落既有 `m16n32_b_prefetch` 路径。
- 其他形状：8×8×128 使用 `m8n8_atom`（ADD 204 ns / HP 205 ns，最优）；208×128×1152 与 1472×64×256 由 `m16n32_b_prefetch` 路径胜出（`m16n32_shortk_biaspre` 非 784 回退到同一内核），明显优于官方 Ime2；`m16n32_b_pair` 作为保留候选列于表中对照。
- TCM 路径审计：官方 Ime2 与所有候选走同一官方 `run_with_bench_inputs` 申请路径；784 两边均 `path=tcm shared_bytes=331776`，208/1472 两边均 `dram_fallback alloc_shared_failed`、shared=0，8×8 两边均 `path=none`（逐形状审计见 `REPORT.md`）。
- 正确性：最终 3 sessions 每 session 154 条 `SELF_VERIFY`（共 462 条），去重 26 个唯一自研配置全部 PASS（对官方 Ime2 逐位对比，`bad=0, max_abs=0`；784 `m16n32_shortk_biaspre` 以非零 bias 对拍 `exact_bits=401408/401408`）。

### fp32：独立自写 benchmark（26/26 官方 `bench_mmt4d_transb` 形状，自写 benchmark median）

官方 `RvvBackend` 的 `vector_info=128` 与注册 `vector_bytes=32` 不匹配，在 K3 上实际回退 scalar/fallback（`DISPATCH ... vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 actual_path=scalar_fallback`）。下表“官方 fallback”即该实际执行的 scalar/fallback 路径，**不是官方优化 RVV 内核**；不能表述为相对官方优化 RVV 的提升。官方 fp32 benchmark 已剔除，不在最终提交中保留。

- 固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 语义；4 个小形状走 `f32s_small`，其余 22 个走 `lm2c_blocked`。
- 3 sessions × 3 rounds、正反轮序，同形状同输入同轮交替，每配置 9 样本取 median；先逐位/容差正确性校验再计时；非零随机输入；`CLOCK_MONOTONIC_RAW` 固定循环；fp32 自研 pack 在计时外（`pack_timed=0`）；`GOPS=2MNK/per_call_ns`。
- 正确性 26/26 PASS，`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`（22 个 `lm2c_blocked` 逐位一致，4 个 `f32s_small` 容差内 PASS）。

| # | M×N×K | 自研路径 | 官方 fallback us / GOPS | self_fp32 us / GOPS | self / 官方 fallback |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 8×16×128 | f32s_small | 122.676 / 0.267111 | 1.800 / 18.203180 | 68.148× |
| 2 | 8×16×256 | f32s_small | 243.441 / 0.269206 | 3.669 / 17.860871 | 66.346× |
| 3 | 8×16×384 | f32s_small | 446.555 / 0.220139 | 5.331 / 18.440932 | 83.770× |
| 4 | 8×16×512 | f32s_small | 561.010 / 0.233636 | 7.325 / 17.892567 | 76.583× |
| 5 | 8×128×128 | lm2c_blocked | 981.891 / 0.266979 | 7.375 / 35.544949 | 133.138× |
| 6 | 8×256×128 | lm2c_blocked | 1965.792 / 0.266706 | 14.739 / 35.570270 | 133.369× |
| 7 | 8×384×128 | lm2c_blocked | 2943.646 / 0.267163 | 22.334 / 35.213110 | 131.804× |
| 8 | 8×512×128 | lm2c_blocked | 3934.979 / 0.266476 | 29.896 / 35.074124 | 131.622× |
| 9 | 8×640×128 | lm2c_blocked | 4914.209 / 0.266720 | 37.625 / 34.836412 | 130.610× |
| 10 | 8×768×128 | lm2c_blocked | 5899.833 / 0.266595 | 46.750 / 33.644150 | 126.200× |
| 11 | 8×896×128 | lm2c_blocked | 6888.417 / 0.266390 | 54.125 / 33.903150 | 127.269× |
| 12 | 8×1024×128 | lm2c_blocked | 7863.083 / 0.266709 | 62.167 / 33.734168 | 126.483× |
| 13 | 8×64×256 | lm2c_blocked | 980.167 / 0.267448 | 7.141 / 36.711632 | 137.266× |
| 14 | 8×128×256 | lm2c_blocked | 1958.302 / 0.267726 | 14.042 / 37.337796 | 139.463× |
| 15 | 8×256×256 | lm2c_blocked | 3918.291 / 0.267611 | 28.208 / 37.173001 | 138.907× |
| 16 | 8×384×256 | lm2c_blocked | 5882.458 / 0.267382 | 42.916 / 36.649828 | 137.069× |
| 17 | 8×512×256 | lm2c_blocked | 7852.209 / 0.267078 | 57.500 / 36.472209 | 136.560× |
| 18 | 1024×1024×128 | lm2c_blocked | 1006371 / 0.266736 | 8093.834 / 33.165426 | 124.338× |
| 19 | 1024×1024×256 | lm2c_blocked | 2008549 / 0.267293 | 15067.708 / 35.630563 | 133.302× |
| 20 | 1024×1024×512 | lm2c_blocked | 4704058 / 0.228259 | 28994.792 / 37.032231 | 162.238× |
| 21 | 1024×1024×1024 | lm2c_blocked | 8274014 / 0.259546 | 57865.625 / 37.111561 | 142.987× |
| 22 | 512×2048×128 | lm2c_blocked | 1006782 / 0.266627 | 7761.166 / 34.587001 | 129.720× |
| 23 | 512×2048×256 | lm2c_blocked | 2008628 / 0.267282 | 14762.875 / 36.366284 | 136.059× |
| 24 | 512×2048×512 | lm2c_blocked | 4703249 / 0.228298 | 28851.458 / 37.216207 | 163.016× |
| 25 | 512×2048×1024 | lm2c_blocked | 8617620 / 0.249197 | 57634.500 / 37.260385 | 149.522× |
| 26 | 256×2048×2048 | lm2c_blocked | 8281846 / 0.259300 | 58198.917 / 36.899031 | 142.302× |

## 文件与复现

- 官方 fp16 主方案：官方 fork `fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`（基于上游 `ca3f8b0` 的 fp16-only 提交 `e5a51dc632cf52556a1d379efa5fc85191065527`），patch `patches/official_fp16_self_mmt4d.patch`；主表日志 `logs/official_fp16/final_3s/`，结果 `results/official_fp16_*`；解析脚本 `scripts/summarize_official_fp16.py`，板端运行脚本 `scripts/run_official_fp16.sh`。
- 独立自写 benchmark（fp32 唯一来源，完整说明见 `REPORT.md`）：`bench/self_bench.cc`、`bench/asm/self_mmt4d_f32_*.s`、`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`；结果 `results/self_fp32_summary.csv` 等；日志 `logs/self_bench/`。
- 784 官方指令流派生实验记录、单因素实验（E0–E8）与二进制一致性硬审计见 `experiments/official_shortk_biaspre/records/`。
- 完整构建/运行命令、板端规范（`flock /home/bianbu/gemm-bench/board.lock`、`/proc/set_ai_thread` 后主线程 `taskset -c 9-15`、spert worker CPU8、`OMP_NUM_THREADS=1`、CPU8 1.8GHz）、TCM 审计、正确性明细、计时语义与阶段结论见 `REPORT.md` 与 `BUILD_RUN.md`。
