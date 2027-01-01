# K3 A100 自研 GEMM 微内核：独立自写 benchmark（官方 30 形状同轮对比）

> 官方依据：全新克隆的 `spacemit-com/spine-kernel`，基线提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
> 本目录主结果来自**独立自写 benchmark** `bench/self_bench.cc`：不修改官方 benchmark 源码即可独立构建运行，只链接未修改的官方 `libspekernel.a` 与公开头文件；精确覆盖官方 fp16 `bench_mmt4d_f16f16.cc` 的 **4 形状 × 2 epilogue** 与官方 fp32 `bench_mmt4d_transb.cc` 的 **26 形状**，官方与自研在同一进程、同一轮、同一 shape/config/输入下交替计时。
> 上一轮“直接修改官方 benchmark 文件”的接入方案、Google Benchmark 原始数据和 patch 归档在 `official_bench/`，仅作为参考/补充；其 `official_rvv` 实测同样为官方接口在 K3 上的 scalar/fallback 路径（见下方口径说明），主表以本文件为准。

## 性能汇总

- 平台与规范：K3 A100，单核 `cpu8`（`/proc/set_ai_thread` 记录 `mask=8-15 ok=1`，`taskset -c 8`，CPU8 `scaling_cur_freq=1800000 kHz`，`OMP_NUM_THREADS=1`），全程持 `/home/bianbu/gemm-bench/board.lock`。
- 运行方式：3 个独立 session（3 个独立进程，每个 session 覆盖全部形状）× 每个形状 3 rounds，正反轮序交替（`order=forward/reverse`）；每个变体 `3×3=9` 个原始样本，汇总为 **median**。
- 计时：`CLOCK_MONOTONIC_RAW` 固定迭代循环；`warmup_iters=1`（每个变体每 session 一次）；`GOPS = 2*M*N*K / per_call_ns`；原始 `total_ns/per_call_ns/per_call_us` 全部保留在日志和 CSV。
- 计时输入：`deterministic_nonzero_random`（[-1,1] 非零确定性随机），正确性校验与同轮计时使用同一份输入；官方与自研完全一致。
- **pack / TCM 计时口径**：fp16 无 pack；fp32 自研 pack 在计时外完成（`pack_timed=0`，同轮同 shape 完成）；fp16 TCM shared-memory 拷贝在计时外（`tcm_copy_timed=0`）；正确性校验先于计时。

### fp16（官方 `bench_mmt4d_f16f16.cc`：4 官方形状 × ADD/HP 2 epilogue，全部覆盖）

- 8 个形状×epilogue 组合全部覆盖，无 skip；官方 16×32×8 宏块、官方 `AInTCM/BInTCM` 语义（8×8×128 为 0/0，其余 1/1）、官方 `official_scalar`/`official_ime2` 与自研 `self_wide4`/`self_v1` 同轮对比；8×8×128 另含 `self_s8c4`。
- 自研 `self_v1` 相对官方 Ime2：**1.044×–2.377×**（8 个组合全 ≥1）；`self_wide4`：**0.997×–2.058×**（仅 784×512×128 HP 为 0.997×，基本持平）；`self_s8c4`（仅 8×8×128）：ADD **82.87 GOPS / 3.974×**、HP **83.96 GOPS / 6.063×**。
- 784×512×128：A/B 成功进入 TCM（`requested_bytes=331776 shared_bytes=331776 fallback=none`）；ADD `self_wide4/self_v1` 190.96/191.30 GOPS 对官方 Ime2 183.27 GOPS（1.042×/1.044×）；HP `self_v1` 344.30 GOPS 对 179.12 GOPS（1.922×），`self_wide4` 178.53 GOPS（0.997×，如实保留）；**该形状没有 TCM 回退**。
- 208×128×1152 与 1472×64×256：TCM 申请 774144/786432 B 失败，`shared_bytes=0 fallback=dram`，镜像官方 `bench_util.cc` 的 alloc 失败回退 DRAM 语义，官方与自研均在同一 DRAM 输入下对比；自研仍分别领先 1.53–1.54× / 1.10–1.51×。
- 正确性：自研 18/18 唯一配置（3 session 共 54 条 VERIFY）全部**逐位一致** `exact_bits == total, bad=0, max_abs=0, status=PASS`。`official_scalar` 作为额外官方基线，在 3 个大形状上与非零随机输入下的 `official_ime2` 存在少量数值差异（353/92/96 个元素，`max_abs` 0.0078125–0.015625），如实标记 `WARN`，不参与候选门控也不跳过；8×8×128 的 `official_scalar` 逐位一致。

### fp32（官方 `bench_mmt4d_transb.cc`：26 官方形状全部覆盖，26/26 不 skip）

- 固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 布局语义；4 个小形状（8×16×128/256/384/512）走 `f32s_small`，其余 22 个走 `lm2c_blocked`，全部命中官方 26 个形状。
- **官方基线口径（重要）**：官方接口在 K3 上实际执行的是 **scalar/fallback 路径**。原始日志 `DISPATCH`：`backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。即 K3 实测 `__riscv_vlenb()=128` 与官方 32B 向量注册不匹配，RVV factory 返回空，由官方接口回退到 scalar 实现。下表相对官方接口的加速比为**相对该 scalar/fallback 基线**，不能表述为相对官方优化 RVV 内核的百倍提升。
- 官方 scalar/fallback 基线：median **0.2154–0.2688 GOPS**（原始单样本 0.2126–0.2698 GOPS）；自研 `self_fp32`（median）：**17.56–37.38 GOPS**（原始单样本 17.27–37.71 GOPS），相对该官方 fallback 路径为 **65.32×–173.51×**。
- 正确性：26/26 唯一配置（3 session 共 78 条 VERIFY）全部 `bad=0, status=PASS`，`max_abs` 最大 **2.098e-05 ≤ 1e-4**；22 个 `lm2c_blocked` 形状全部逐位一致（`exact_bits=total, max_abs=0`），4 个 `f32s_small` 形状在 1e-4 容差内通过并保留 `exact_bits`/`bad`/`max_abs`。

### 表 1：fp16 官方 4 形状 × 2 epilogue（median per-call us / GOPS）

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

- 单位：us 为单次调用的 median；GOPS = `2*M*N*K / per_call_ns`。
- 自研覆盖：`self_wide4`、`self_v1` 覆盖全部 4 形状 × 2 epilogue；`self_s8c4` 仅官方 8×8×128 × 2 epilogue。

### 表 2：fp32 官方 26 形状（median per-call us / GOPS；官方基线 = 官方接口实际执行的 scalar/fallback 路径）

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

### 表 3：正确性汇总（原始 `VERIFY` 行全部保留在日志与 `results/self_verify.csv`）

| 精度 / 变体 | 唯一配置数 | 3 sessions 行数 | 判定 | 结果 |
| --- | ---: | ---: | --- | --- |
| fp16 self_wide4 / self_v1 / self_s8c4 | 18 | 54 | 与官方 Ime2 逐位对比 | 全部 PASS，`exact_bits=total, bad=0, max_abs=0` |
| fp16 official_scalar | 8 | 24 | 额外官方基线，不参与候选门控 | 8×8×128 2 配置 PASS；3 大形状 6 配置 WARN（详见下方说明） |
| fp32 self_fp32 | 26 | 78 | 与官方接口 fallback 参考对比，`bad` 计数 + `max_abs` 容差 1e-4 | 全部 PASS，`bad=0`，最大 `max_abs=2.098e-05` |

> 说明：`official_scalar` 的 WARN 分布在 784×512×128（353/401408 元素，max_abs 0.0078125）、208×128×1152（92/26624，max_abs 0.015625）、1472×64×256（96/94208，max_abs 0.0078125），每个形状 ADD/HP 各一次，每个 session 重复同样结果；该变体仅作额外官方对照，不改变官方 `official_ime2` 基线，也不影响任何自研候选的 PASS 判定。

## 接入与文件

- 独立 benchmark 源码：`bench/self_bench.cc`（不修改官方 benchmark 文件；仅链接未修改官方库）。
- 自研汇编微内核：`bench/asm/self_mmt4d_f16_wide4.s`、`self_mmt4d_f16_v1.s`、`self_mmt4d_f16_s8c4.s`、`self_mmt4d_f32_lm2c_blocked.s`、`self_mmt4d_f32_small.s`。
- 构建与运行脚本：`scripts/build_self_bench.sh`（交叉编译）、`scripts/run_self_bench.sh`（K3 持锁/绑核/锁频/3 sessions 运行）、`scripts/summarize_self_bench.py`（解析原始日志生成 CSV/JSON/MD）。
- 结果文件：`results/self_timing_raw.csv`（774 条原始 TIMING 行）、`results/self_timing_summary.csv`、`results/self_fp16_summary.csv`、`results/self_fp32_summary.csv`、`results/self_verify.csv`（156 条原始 VERIFY）、`results/self_verify_summary.csv`（52 条唯一配置）、`results/self_summary.json`、`results/self_summary.md`。
- 原始日志：`logs/self_bench/final_3s3r/session_1.log`、`session_2.log`、`session_3.log`、`set_ai.log`、`progress.log`；校验和：`logs/self_bench/SHA256SUMS`。
- 归档参考（上一轮直接修改官方 benchmark 文件方案）：`official_bench/`（含 `README.md`、`REPORT.md`、`OFFICIAL_SHAPES.md`、`BUILD_RUN.md`、`SOURCE.md`、`patches/`、`results/`、`logs/`；已加归档口径纠正说明）。
- 完整分析与复现细节：`REPORT.md`、`BUILD_RUN.md`。

## 复现命令（摘要，完整见 `BUILD_RUN.md`）

```bash
# VM 交叉编译（SPINE_KERNEL_ROOT 为未修改官方上游 clone；OFFICIAL_BUILD 为官方库构建目录）
SPINE_KERNEL_ROOT=/home/user/Doubao/chats/38462875178598402/official-spine-kernel \
OFFICIAL_BUILD=/home/user/Doubao/chats/38462875178598402/official-spine-kernel/build/rv64-gcc112 \
BUILD_ROOT=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work/self_bench_20270101/build_final \
bash scripts/build_self_bench.sh

# K3 板端（已部署 self_bench + libspert.so.1 + scripts/run_self_bench.sh 到 EXP 目录）
cd /home/bianbu/gemm-bench/exp/self_bench_20270101
LOGDIR=$PWD/logs/final_3s3r ./run_self_bench.sh 3 3 all

# VM 解析原始日志
python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results
```

## 结果证据校验

- 最终二进制 `self_bench` SHA256：`b13b98474a56490cac15f631d0f9562c01297cea502bde93737da5053d2a4330`；`libspert.so.1` SHA256：`6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`。
- 原始日志：3 个 session 均 `SESSION_DONE rc=0`，`SELF_BENCH_ALL_DONE rc=0`；每 session 258 条 TIMING（fp16 4 形状×2 epilogue × 变体 × 3 rounds + fp32 26 形状 × 2 变体 × 3 rounds = 258），合计 774 条；52 条唯一 VERIFY 配置（46 PASS + 6 WARN，无 FAIL）。`logs/self_bench/SHA256SUMS` 保存所有日志、源码与脚本校验和。

## LLM 辅助披露与合规

本目录的独立 benchmark 源码/脚本、结果解析和中文文档整理使用了 LLM 辅助；全部数值与判定均来自 K3 板端原始日志，并由 `scripts/summarize_self_bench.py` 从日志生成核对（774 TIMING、156 VERIFY 行、fp16 8/8 组合、fp32 26/26 形状）。提交不含任何令牌或凭证。
