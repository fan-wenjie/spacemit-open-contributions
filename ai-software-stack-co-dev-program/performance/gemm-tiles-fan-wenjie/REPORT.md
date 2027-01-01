# 报告：官方 SpineKernel fp16 benchmark 主结果与独立 benchmark 补充（K3 A100）

## 1. 目标、依据与最终口径

- 官方依据：全新克隆的官方上游 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，`origin=https://github.com/spacemit-com/spine-kernel.git`，基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
- **最终方案结构**：
  1. **主结果（官方 benchmark，仅 fp16）**：在官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 接入自研 `self_wide4`、`self_v1`、`self_s8c4`，完整保留官方 4 个形状 × 2 epilogue、16×32×8 宏块、`AInTCM/BInTCM`、Scalar/Ime2 后端注册、官方输入生成/TCM/Google Benchmark 计时语义。官方 fork 分支 `gemm-tiles-fan-wenjie` 提交 `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`，patch `patches/official_fp16_self_mmt4d.patch`。
  2. **补充结果（独立自写 benchmark）**：`bench/self_bench.cc` 不修改官方 benchmark 文件即可独立构建运行；fp16 作为补充计时（与官方 harness 计时口径不同，不混用），**fp32 26/26 官方形状唯一来源**。官方基线如实标注为官方接口在 K3 上实际执行的 `scalar/fallback` 路径。
- 覆盖：
  - fp16 官方 4 形状：`8×8×128`（A/B in TCM 0/0）、`784×512×128`、`208×128×1152`、`1472×64×256`（A/B in TCM 1/1），两种 epilogue `ADD_BIAS_MINMAXCLIP` 与 `HP_ADD_BIAS_MINMAXCLIP`；8/8 组合无 skip。
  - fp32 26 个形状全部由独立自写 benchmark 覆盖，26/26 无 skip（4 个 `f32s_small` 小形状 + 22 个 `lm2c_blocked` 形状）。

## 2. 官方 fp16 benchmark 接入设计

### 2.1 改动与官方语义保留

官方仓库分支 `gemm-tiles-fan-wenjie`（从 `ca3f8b0` 拉出，提交 `e43969c`）改动：

- `benchmarks/kernels/bench_mmt4d_f16f16.cc`：新增 `SelfWide4Backend`/`SelfV1Backend`/`SelfS8C4Backend` 与 `bench_mmt4d_self<...>`；覆盖 4 官方形状 × 2 epilogue（`self_wide4`、`self_v1` 全覆盖；`self_s8c4` 覆盖 8×8×128 × 2 epilogue）。官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 都调用同一个官方 `run_with_bench_inputs`，使用同一套官方 `scalar_mmt4d_cases` 参数、相同 `AInTCM/BInTCM`、相同 packed 输入布局与官方 `ScalarBackend`/`Ime2Backend` 注册。
- `benchmarks/CMakeLists.txt`：加入自研 `.s` 汇编与 RVV/Zfh/Zvfh 编译选项。
- `benchmarks/kernels/self_mmt4d_f16_{wide4,v1,s8c4}.s`：自研微内核汇编。
- `benchmarks/include/bench_util.h`、`benchmarks/bench_util.cc`：保留官方 `run_with_bench_inputs` 的输入/TCM/计时语义，补充 TCM 路径**实测审计**：
  - 记录每个 case 实际 `requested_bytes`、`lhs_requested_bytes`、`rhs_requested_bytes`、`actual_shared_bytes`、`path=none|tcm|dram_fallback`、`fallback=none|alloc_shared_failed|stream_invalid|future_invalid|tile_failed`；
  - 增加 counters `tcm_requested_bytes`、`tcm_shared_bytes`、`tcm_fallback`；
  - `BenchInput` 增加 `case_tag`，官方与自研在 fp16 benchmark 中均传入 `M,N,K,MB,NB,KB,AInTCM,BInTCM,epilogue,variant`；`run_with_bench_inputs` 在每条 `TCM_AUDIT` 行打印 `case_tag`，从而可以逐 shape/epilogue/variant 核对官方 Ime2 基线与自研候选的实际 TCM/DRAM 路径，而不是只看配置声明。
- 不改官方默认内核、官方根 `README.md`、官方原有 4 个形状/16×32×8 配置/官方计时框架。

### 2.2 官方 fp16 TCM 路径一致性审计（代码 + 日志）

- 代码路径：官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 均在 `run_with_bench_inputs(state, {lhs, AInTCM, case_tag}, {rhs, BInTCM, case_tag}, run)` 中完成 backend/stream/future 创建与 shared buffer 申请/拷贝；`bytes==0` 时两边均 `path=none`；`alloc_shared` 失败时两边均 `path=dram_fallback fallback=alloc_shared_failed` 并直接跑原 DRAM 输入；成功时两边均在同一 spert tile 内申请同尺寸 shared buffer 并拷贝相同布局输入后执行。每边每个 benchmark case 各自经过该同一函数，因此申请尺寸/路径/回退条件完全一致。
- 实测 `TCM_AUDIT`（3 sessions × 每 session 164 行，共 492 行；去重后 34 个 benchmark case 的唯一审计元组；所有 session/重复调用同一 case 的元组完全一致）：

| epilogue | 形状 M×N×K | A/B | requested B | shared B | path | fallback | official_ime2 / scalar / self_wide4 / self_v1 / self_s8c4 一致 |
| --- | --- | :---: | ---: | ---: | --- | --- | :---: |
| ADD | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| ADD | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| ADD | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP ADD | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| HP ADD | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| HP ADD | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP ADD | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |

- 结果：`results/official_fp16_tcm_audit.csv` 中 `all_official_ime2_and_self_match` 8/8 为 true，`variants_occurrence_consistent` 8/8 为 true。
- 说明：Google Benchmark 在同一进程内依次执行官方 Ime2 case 与各 self case，每个 case 调用一次 `run_with_bench_inputs` 并在其 spert tile 生命周期内申请 shared buffer；两边同路径、同尺寸、同布局、同实际路径结果。TCM/shared buffer 生命周期绑定运行中的 spert tile，无法跨 benchmark case 持久复用同一物理 buffer；本接入在不改官方 harness case 生命周期语义的前提下做到最大程度一致。

### 2.3 官方 fp16 计时与校验语义（直接使用官方打印值）

- **主结果取值口径**：官方 fp16 主表的 Time 直接取官方 Google Benchmark 在 K3 原始 `session_*.log` 中的打印字符串（保留官方打印单位与数值，本批均为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter。**不做 ns/us 换算、不按 2MNK/time 重算**。
- **3-session 汇总**：仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv`（含 `time_printed`、`gops_printed`、`raw_result_line`）与 `logs/official_fp16/final_3s/session_*.log`。
- 输入/计时：官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 使用官方同款全零计时输入（自研在计时前用非零随机输入对官方 Ime2 做逐位对拍，然后恢复计时输入）；均执行官方一次 warmup + `for (auto _ : state)` 的 Google Benchmark 计时循环；主表直接使用官方打印的 `Time` 与 `GOPS=.../s`，不做任何换算/重算。
- **计时口径提醒**：官方 Google Benchmark 的打印 Time 是每个 benchmark function invocation（包含 spert launch/sync 固定开销）的 wall time 除以该次自动选择的 iterations；不同 shape/变体的迭代次数不同，因此官方 harness 数值包含摊薄后的固定开销，与独立自写 benchmark 的纯内核循环计时不同，二者不混用。
- 正确性：自研 `bench_mmt4d_self` 在计时循环前使用非零确定性随机输入（`[-2,2]`）生成与官方一致的 packed 布局，先调用官方 Ime2 参考实现与自研候选，逐元素比较 bit；打印 `SELF_VERIFY fp16 ... exact_bits=... bad=... max_abs=... status=PASS|FAIL`。3 sessions 共 300 条原始 `SELF_VERIFY` 行（Google Benchmark 校准/重复调用会多次进入 benchmark 函数），去重后 18 个唯一自研配置全部出现且全部 PASS（`exact_bits=total, bad=0, max_abs=0`），无 FAIL、无 skip。唯一配置数：8×8×128 为 wide4/v1/s8c4 × 2 epilogue = 6；其余 3 形状为 wide4/v1 × 2 epilogue = 12；合计 18。

## 3. 官方 fp16 benchmark 结果与分析（主结果，官方打印值）

3 个独立 session（`logs/official_fp16/final_3s/session_1/2/3.json/.log`），每个 session 34 个用例如期完成；下表为 3-session 官方打印值中位数（`results/official_fp16_summary.csv` / `official_fp16_summary.md`），Time 保持官方 `ns` 单位与数值，GOPS 单位 `/s`，不做换算/重算。

### 3.1 ADD_BIAS_MINMAXCLIP

| 形状 | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48069 ns / 0.340845 | 1909 ns / 8.58118 | 854 ns / 19.1883 | 760 ns / 21.565 | 385 ns / 42.5661 |
| 784×512×128 | 585179259 ns / 0.175605 | 998099 ns / 102.956 | 1151714 ns / 89.224 | 1160945 ns / 88.5145 | — |
| 208×128×1152 | 190156741 ns / 0.322585 | 386847 ns / 158.569 | 287679 ns / 213.23 | 306568 ns / 200.091 | — |
| 1472×64×256 | 140224322 ns / 0.343981 | 386284 ns / 124.868 | 307733 ns / 156.741 | 320446 ns / 150.523 | — |

### 3.2 HP_ADD_BIAS_MINMAXCLIP

| 形状 | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48504 ns / 0.337783 | 1880 ns / 8.71327 | 852 ns / 19.227 | 764 ns / 21.4535 | 383 ns / 42.8044 |
| 784×512×128 | 585396539 ns / 0.17554 | 928342 ns / 110.692 | 1145514 ns / 89.7068 | 1161766 ns / 88.4519 | — |
| 208×128×1152 | 190166668 ns / 0.322568 | 386555 ns / 158.688 | 290272 ns / 211.325 | 307311 ns / 199.608 | — |
| 1472×64×256 | 140295527 ns / 0.343806 | 385227 ns / 125.211 | 320883 ns / 150.318 | 320470 ns / 150.512 | — |

分析（仅按官方打印值陈述，不做换算/比值推导）：

- 8×8×128：TCM 未请求（`path=none`，官方语义 A/B 不在 TCM）；ADD 官方 Ime2 打印 1909 ns / 8.58118，自研 wide4 854 ns / 19.1883、v1 760 ns / 21.565、s8c4 385 ns / 42.5661；HP 官方 Ime2 1880 ns / 8.71327，自研 wide4 852 ns / 19.227、v1 764 ns / 21.4535、s8c4 383 ns / 42.8044。官方 Scalar 约 48069/48504 ns / 0.340845/0.337783。
- 784×512×128：A/B 实际进入 TCM（`path=tcm shared_bytes=331776 fallback=none`，8 条审计元组全一致，无回退）；官方 harness 下自研 wide4/v1 的打印 Time 高于官方 Ime2、GOPS 低于官方 Ime2（ADD Ime2 998099 ns / 102.956，wide4 1151714 ns / 89.224，v1 1160945 ns / 88.5145；HP Ime2 928342 ns / 110.692，wide4 1145514 ns / 89.7068，v1 1161766 ns / 88.4519），**如实保留**。该形状官方 Ime2 本身较强；官方 harness 中官方 case 的自动迭代次数高于自研，固定 spert 开销摊薄不同放大了差异。
- 208×128×1152：A/B 配置为 1/1，但 K3 上 `alloc_shared(774144)` 失败，官方与自研**都**实际走 `path=dram_fallback fallback=alloc_shared_failed`（`shared_bytes=0`）；ADD 官方 Ime2 386847 ns / 158.569，自研 wide4 287679 ns / 213.23、v1 306568 ns / 200.091；HP 官方 Ime2 386555 ns / 158.688，自研 wide4 290272 ns / 211.325、v1 307311 ns / 199.608。
- 1472×64×256：同样 `alloc_shared(786432)` 失败，官方与自研都走 `path=dram_fallback fallback=alloc_shared_failed`；ADD 官方 Ime2 386284 ns / 124.868，自研 wide4 307733 ns / 156.741、v1 320446 ns / 150.523；HP 官方 Ime2 385227 ns / 125.211，自研 wide4 320883 ns / 150.318、v1 320470 ns / 150.512。
- 所有数字来自官方原始输出：`results/official_fp16_raw.csv` 保留 3 sessions × 34 cases = 102 条原始打印行（`time_printed`、`gops_counter_printed`、`iterations`、`raw_result_line`）；未修改官方计时语义，也未用自写 benchmark 数字替换官方主表。

## 4. 独立自写 benchmark 补充（fp16 补充；fp32 唯一来源）

### 4.1 设计摘要

- 源码 `bench/self_bench.cc` 不修改官方 benchmark 文件，只链接未修改的官方 `libspekernel.a`/公开头文件；支持 fp16 4 形状 × 2 epilogue 与 fp32 26 形状。
- 同进程同轮交替、同 shape/config/输入/精度/线程：每 session 顺序跑完 fp16/fp32；每个形状官方与自研同轮交替，`order=forward/reverse` 随 round/session 交替；3 sessions × 3 rounds = 每配置 9 个原始样本，median 汇总。
- 输入与正确性：确定性非零随机 packed 输入（[-1,1]，剔除接近 0 值）；正确性校验先于计时，校验与计时同输入；fp16 对官方 Ime2 逐位对比；fp32 对官方接口实际 fallback 参考对比，报告 `bad`（`|self-ref| > 1e-4`）与 `max_abs`，容差 `1e-4`。
- 计时：`CLOCK_MONOTONIC_RAW` 固定迭代循环；`warmup_iters=1`；`GOPS=2MNK/per_call_ns`；原始 `total_ns/per_call_ns/per_call_us` 全保留在 `logs/self_bench/final_3s3r` 与 `results/self_timing_raw.csv`。
- pack/TCM 口径：fp16 无 pack；fp32 自研 pack 在计时外完成（`pack_timed=0`）；fp16 TCM shared 拷贝在计时外（`tcm_copy_timed=0`）。

### 4.2 fp16 补充结果（自写 benchmark；与官方主表严格分离）

见 README 补充表与 `results/self_fp16_summary.csv`。自写 benchmark 纯循环口径下：

- 8×8×128：官方 reference ADD 0.786 us / 20.85 GOPS、HP 1.183 us / 13.85 GOPS；self_wide4 0.457/0.575 us（35.83/28.50 GOPS，1.72×/2.06×）；self_v1 0.470/0.498 us（34.86/32.92 GOPS，1.67×/2.38×）；self_s8c4 0.198/0.195 us（82.87/83.96 GOPS，3.97×/6.06×）。
- 784×512×128（TCM，无回退）：官方 reference ADD 560.708 us / 183.27 GOPS、HP 573.708 us / 179.12 GOPS；wide4/v1 ADD 538.125/537.166 us（190.96/191.30 GOPS）；HP v1 298.458 us（344.30 GOPS），wide4 HP 575.584 us（178.53 GOPS，0.997×，如实保留）。
- 208×128×1152（TCM 失败回退 DRAM）：官方 reference ADD/HP 201.542/200.584 us；wide4 131.292/131.125 us（467.22/467.81 GOPS）；v1 154.417/154.416 us（397.25 GOPS）。
- 1472×64×256（TCM 失败回退 DRAM）：官方 reference ADD/HP 213.875/188.542 us；wide4 141.458/188.708 us；v1 193.916/151.125 us。
- 自写 benchmark fp16 自研 18/18 唯一配置 PASS（逐位一致）；`official_scalar` 额外对照 6 配置与 `official_ime2` 在非零随机输入下数值有轻微差异（WARN，不作门控，详见原始 `self_verify.csv`）。

### 4.3 fp32 结果（唯一来源：自写 benchmark，26/26 形状）

- 口径：官方接口在 K3 上实际回退 scalar：
  `backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。
  所有“相对官方”倍数均相对该实际执行的 scalar/fallback 路径，不能写成相对官方优化 RVV 内核的百倍提升。
- 26/26 形状（完整表见 README 表 3 / `results/self_fp32_summary.csv`）：官方 fallback median **0.2154–0.2688 GOPS**；自研 median **17.56–37.38 GOPS**（原始样本 17.27–37.71 GOPS），相对 fallback **65.32×–173.51×**；最低 `8×16×256`（17.56 GOPS），最高 `512×2048×512`（37.38 GOPS / 173.51×）；大形状 `1024×1024×1024` 36.46 GOPS（163.60×）、`256×2048×2048` 37.26 GOPS（147.62×）。
- 正确性：26/26 PASS，`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`；22 个 `lm2c_blocked` 形状逐位一致（`exact_bits=total, max_abs=0`），4 个 `f32s_small` 形状在容差内 PASS（`max_abs` 3.815e-06–2.098e-05）。

## 5. 复现、日志与证据位置

- 官方 fp16：
  - 官方仓库：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，分支 `gemm-tiles-fan-wenjie`，HEAD `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`，基线 `ca3f8b0`；fork `https://github.com/fan-wenjie/spine-kernel`；
  - 构建日志：`logs/official_fp16/build_spine_bench.log`；二进制 `spine_bench` SHA256 `e197b2326a6f4f6f1b8bbacf7874d0940de6d10663f27ef140ce2c0e68c8be0c`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`；
  - K3 运行：`/home/bianbu/gemm-bench/exp/official_fp16_20270101`，`LOGDIR=$PWD/logs/final_3s ./run_official_fp16.sh 3`；runner SHA256 `19839e125ddcb4e3d9cef466106c6a6559eacb68f30912d7a650b19adc9c5728`；`set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、binary/lib SHA 匹配；`progress.log`：`OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T22:04:48`；
  - 原始日志/JSON：`logs/official_fp16/final_3s/`（8 文件，哈希见 `logs/official_fp16/SHA256SUMS`）；解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results`；结果 `results/official_fp16_*`（`official_fp16_raw.csv` 为 102 条官方打印原始行，汇总仅取官方打印 Time/GOPS 中位数）。
- 独立自写 benchmark：
  - 构建/运行/解析脚本与日志：`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`、`logs/self_bench/final_3s3r/`、`results/self_*`；二进制 SHA256 `b13b98474a56490cac15f631d0f9562c01297cea502bde93737da5053d2a4330`；
  - 完整命令见 `BUILD_RUN.md`。

## 6. 限制与说明

- 官方 fp16 主表严格使用官方 Google Benchmark 原始打印 Time/GOPS（保留打印单位与字符串，3-session 仅取打印值中位数），不做换算/重算；官方 harness 的打印 Time 包含 Google Benchmark/spert invocation 的固定开销并受自动迭代次数影响，不把官方 harness 数值与自写 benchmark 纯循环数值混合比较。784×512×128 的官方 harness 慢于 Ime2 的打印结果如实保留；自写 benchmark 的纯循环结果作为补充列示。
- 官方 fp16 的 TCM 审计证明官方 Ime2 与自研在每个 shape/epilogue 上经过完全相同代码路径与相同 requested/shared/path/fallback；因 Google Benchmark 将各 case 独立执行且 shared buffer 生命周期绑定 spert tile，不能跨 case 复用同一物理地址。
- 208×128×1152 与 1472×64×256 在 K3 上 shared 申请失败，官方与自研均按官方语义回退 DRAM；784×512×128 实际走 TCM；8×8×128 无 TCM。
- fp32 官方基线是官方接口在 K3 上实际执行的 scalar/fallback 路径（`vector_info=128` vs 官方 32B 注册不匹配），不是官方优化 RVV 内核；不将 65×–173× 表述为相对官方优化 RVV 内核的性能。
- 性能结论仅限 K3 A100 单核 1.8 GHz、`OMP_NUM_THREADS=1`、本轮官方 fp16 harness 与独立 benchmark 口径。
