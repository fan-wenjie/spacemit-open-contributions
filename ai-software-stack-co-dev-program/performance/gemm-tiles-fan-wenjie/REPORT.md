# 报告：官方 SpineKernel fp16 benchmark 主结果与独立 benchmark 补充（K3 A100）

## 1. 方案定位、口径与候选命名

- 官方上游：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`（`spacemit-com/spine-kernel`，基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`）。
- **方案一（主方案/关键结果）**：官方 fp16 benchmark 接入。在官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 接入自研候选，完整覆盖官方 4 个形状 × `ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP` 两种 epilogue、官方 16×32×8 宏块、`AInTCM/BInTCM`、官方输入生成、官方 `run_with_bench_inputs` TCM 路径与官方 Google Benchmark 计时语义；直接使用官方原始打印的 `Time` 与 `GOPS=.../s`，不做换算/重算。
- **方案二（补充）**：独立自写 benchmark `bench/self_bench.cc`，不修改官方 benchmark 文件即可独立构建运行，覆盖 30 个官方形状（fp16 补充 + fp32 26/26）；**fp32 26/26 只使用该自写 benchmark**。官方 fp32 benchmark 因官方 `RvvBackend` 的 `vector_info=128` 与注册 `vector_bytes=32` 不匹配，在 K3 上实际回退 scalar/fallback，无参考性，已从最终提交剔除。
- **两套 benchmark 计时语义不同，数值不混用**：官方 Google Benchmark 的 `real_time` Time 是每次 benchmark invocation 的 wall time（包含 spert launch/sync 等固定开销，并按自动迭代次数摊薄），主表直接取官方打印值；自写 benchmark 使用 `CLOCK_MONOTONIC_RAW` 固定进度循环，仅内核计算循环，`GOPS=2*M*N*K/per_call_ns`。短 K/TCM 候选内核是接入这两种 benchmark 的候选内核变体，不另算第三套 benchmark 方案。
- **官方 fp16 与自写 fp16 的数值不同，不能混用**：主结论只以官方 fp16 打印值为准；自写 benchmark 的 fp16 数据仅作为统一复现和对照补充列在本报告，不进入主表。
- 覆盖核对：官方 fp16 4 形状 × 2 epilogue = 8 组合，无 skip；自写 benchmark fp16 4 形状 × 2 epilogue = 8 组合，fp32 26/26 形状，无 skip。

**候选内核命名说明**（最终代码、脚本、日志、结果与文档统一使用下列语义化名称）：

| 候选名 | tile / 宏块 | 关键策略 |
| --- | --- | --- |
| `self_m16n32_b_prefetch` | 16×32×8 | A 4-kc 宽载入 + B 双缓冲预取 |
| `self_m16n32_b_pair` | 16×32×8 | A 4-kc 宽载入 + B 两 kc 合并载入 |
| `self_m8n8_atom` | 8×8×8（单原子 IME2） | 4-kc 交替预取；仅 8×8×128 形状注册/使用 |
| `self_m16n32_shortk_tcm` | 16×32×8（短 K/大输出 TCM 持久专用） | 固定 kc=16 软件流水、A 3-kc 提前 + B 1-kc 双缓冲、持久 M/N 循环、专用 ADD/HP epilogue，bias 步进 ADD 128B / HP 64B；仅 784×512×128 走专用 kernel，其余形状回落 `self_m16n32_b_prefetch` |

- 旧内部代号不再出现在最终代码/脚本/结果/主表中；本轮最终原始日志按新名重新生成。

## 2. 官方 fp16 benchmark 接入设计

### 2.1 改动与官方语义保留

官方 fork：`https://github.com/fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`，基于上游 `ca3f8b0` 的 fp16-only 单提交 `bd61a3ec6a7165f7006e1e9e03c33cb31802e292`，patch 见贡献目录 `patches/official_fp16_self_mmt4d.patch`。改动文件：

- `benchmarks/kernels/bench_mmt4d_f16f16.cc`：新增 `SelfM16N32BPrefetchBackend`、`SelfM16N32BPairBackend`、`SelfM8N8AtomBackend`、`SelfM16N32ShortkTcmBackend` 与 `bench_mmt4d_self_*` 注册；`self_m16n32_b_prefetch`/`self_m16n32_b_pair`/`self_m16n32_shortk_tcm` 覆盖 4 官方形状 × 2 epilogue，`self_m8n8_atom` 覆盖 8×8×128 × 2 epilogue；784 时 shortk 走 `p2b_m16n32_shortk_tcm_add/hp`，其他形状 shortk 回落 `p2b_m16n32_b_prefetch_add/hp`；`invoke_self` 传入官方同款 `bias`、clip lo/hi。
- `benchmarks/kernels/self_mmt4d_f16_m16n32_b_prefetch.s`、`self_mmt4d_f16_m16n32_b_pair.s`、`self_mmt4d_f16_m8n8_atom.s`、`self_mmt4d_f16_m16n32_shortk_tcm.s`：导出符号统一为 `p2b_m16n32_b_prefetch_add/hp`、`p2b_m16n32_b_pair_add/hp`、`p2b_m8n8_atom_add/hp`、`p2b_m16n32_shortk_tcm_add/hp`。
- `benchmarks/CMakeLists.txt`：加入自研 `.s` 编译（glob 纳入 4 个 asm）与 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`。
- `benchmarks/include/bench_util.h`、`benchmarks/bench_util.cc`：保留官方 `run_with_bench_inputs` 输入/TCM/计时语义，补充 TCM 路径实测审计：记录 `requested_bytes`、`lhs_requested_bytes`、`rhs_requested_bytes`、`actual_shared_bytes`、`path=none|tcm|dram_fallback`、`fallback=none|alloc_shared_failed|...`；增加 counters；`BenchInput.case_tag` 携带 `M,N,K,MB,NB,KB,AInTCM,BInTCM,epilogue,variant` 并从 `TCM_AUDIT` 行打印，用于逐 shape/epilogue/variant 核对实际 TCM/DRAM 路径。
- 未改官方默认内核、官方根 README、官方 4 形状/16×32×8 配置/官方计时框架；官方 fp32 benchmark 未纳入最终提交。

### 2.2 TCM 路径一致性审计

- 代码路径：官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 均调用同一官方 `run_with_bench_inputs(state, {lhs, AInTCM, case_tag}, {rhs, BInTCM, case_tag}, run)`，在其中完成 backend/stream/future 与 shared buffer 申请/拷贝；`bytes==0` 均 `path=none`；`alloc_shared` 失败均 `path=dram_fallback fallback=alloc_shared_failed` 并回退原 DRAM 输入；成功均在同一 spert tile 内申请同尺寸 shared buffer 并拷贝相同布局输入后执行。
- 3 sessions 审计结果（`results/official_fp16_tcm_audit.csv`、`official_fp16_tcm_audit_cases.csv`）：`tcm_audit_all_match=true`、`tcm_audit_variants_occurrence_consistent=true`；每个 case 的所有 session/重复调用审计元组一致。

| epilogue | 形状 | A/B | requested B | lhs / rhs requested B | shared B | path | fallback | 一致性 |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- | :---: |
| ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |

> 说明：Google Benchmark 在同一进程内独立执行官方 Ime2 case 与各自研 case；每个 case 各自调用 `run_with_bench_inputs` 并在 spert tile 生命周期内申请 shared buffer。两边同代码路径、同 requested bytes、同布局、同实际 `path/fallback/shared` 结果。TCM buffer 生命周期绑定运行中的 spert tile，不能跨 benchmark case 持久复用同一物理地址。

### 2.3 计时与正确性语义

- **直接取官方打印值**：官方 fp16 主表 Time 取 `logs/official_fp16/final_3s/session_*.log` 中的官方打印 Time 字符串（保留官方单位 `ns` 与数值）；GOPS 取官方打印的 `GOPS=<...>/s` counter；3-session 汇总仅取 3 个打印值的中位数（排序中间原始打印值），**不做 ns/us 换算、不按 `2MNK/time` 重算**。原始逐条记录保留在 `results/official_fp16_raw.csv`（126 条原始打印行、42 条汇总行，每 session 42 条打印行）。
- 官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 使用同一官方 Google Benchmark 预热与计时循环（一次 warm-up + `for (auto _ : state)`）；Time 是每次 benchmark invocation 的 wall time，包含 spert launch/sync 固定开销并按自动迭代次数摊薄。
- 正确性先于计时：自研在计时前使用非零确定性随机输入生成与官方一致的 packed 布局，调用官方 Ime2 参考与自研候选逐元素比较 bit，打印 `SELF_VERIFY ... exact_bits=... bad=... max_abs=... status=PASS|FAIL`。3 sessions 共 426 条原始 `SELF_VERIFY` 行（Google Benchmark 校准/重复调用会重复进入），26 个唯一自研配置全部出现且 PASS：`exact_bits=total, bad=0, max_abs=0`，无 FAIL、无 skip（8×8×128 4 候选×2 + 其余 3 形状 3 候选×2 = 26）。

## 3. 官方 fp16 benchmark 结果与分析（主结果，官方打印值）

3 个独立 session（`logs/official_fp16/final_3s/session_1/2/3.log/.json`），每 session 42 个打印用例全部完成；下表为 3-session 官方打印值中位数（`results/official_fp16_summary.csv` / `.md`），Time 保持官方 `ns` 单位，GOPS 单位 `/s`，不做换算/重算。

### 3.1 ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48343 ns / 0.338914 | 1938 ns / 8.45492 | 878 ns / 18.6674 | 761 ns / 21.5307 | 382 ns / 42.8628 | 872 ns / 18.7866 |
| 784×512×128 | 585231797 ns / 0.175589 | 774394 ns / 132.698 | 1177715 ns / 87.2541 | 1185965 ns / 86.6471 | — | 858513 ns / 119.696 |
| 208×128×1152 | 193525205 ns / 0.31697 | 437993 ns / 140.052 | 323784 ns / 189.453 | 297794 ns / 205.987 | — | 341205 ns / 179.779 |
| 1472×64×256 | 139394779 ns / 0.346028 | 487541 ns / 98.9342 | 459461 ns / 104.981 | 341755 ns / 141.138 | — | 474690 ns / 101.613 |

### 3.2 HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48446 ns / 0.338189 | 1931 ns / 8.48406 | 872 ns / 18.7853 | 758 ns / 21.6123 | 383 ns / 42.8112 | 877 ns / 18.6762 |
| 784×512×128 | 585974220 ns / 0.175367 | 884549 ns / 116.173 | 1176234 ns / 87.3639 | 1185170 ns / 86.7053 | — | 1188688 ns / 86.4486 |
| 208×128×1152 | 193512404 ns / 0.316991 | 434103 ns / 141.307 | 335284 ns / 182.954 | 297987 ns / 205.853 | — | 339609 ns / 180.625 |
| 1472×64×256 | 140305452 ns / 0.343782 | 490312 ns / 98.3752 | 461959 ns / 104.413 | 344730 ns / 139.92 | — | 472678 ns / 102.045 |

分析（按官方打印值陈述，不夸大）：

- 8×8×128：`path=none`（官方语义 A/B 不在 TCM）；`self_m8n8_atom` 最优，ADD 382 ns / 42.8628、HP 383 ns / 42.8112，高于官方 Ime2 1938 ns / 8.45492、1931 ns / 8.48406。
- 208×128×1152：A/B 配置 1/1 但 K3 `alloc_shared(774144)` 失败，官方与自研均实际 `dram_fallback alloc_shared_failed`；`self_m16n32_b_pair` 最优，ADD 297794 ns / 205.987、HP 297987 ns / 205.853，高于官方 Ime2 437993 ns / 140.052、434103 ns / 141.307。
- 1472×64×256：同样 `alloc_shared(786432)` 失败，两边均 `dram_fallback`；`self_m16n32_b_pair` 最优，ADD 341755 ns / 141.138、HP 344730 ns / 139.92，高于官方 Ime2 487541 ns / 98.9342、490312 ns / 98.3752。
- **784×512×128（TCM，`path=tcm shared_bytes=331776 fallback=none`）**：官方 Ime2 仍最优（ADD 774394 ns / 132.698、HP 884549 ns / 116.173）。现有主候选 `self_m16n32_b_prefetch` ADD 1177715 ns / 87.2541、HP 1176234 ns / 87.3639，`self_m16n32_b_pair` ADD 1185965 ns / 86.6471、HP 1185170 ns / 86.7053；**如实保留官方 harness 下旧候选慢于官方 Ime2 的结果**。原因分析：该形状 K=128 短 K、大输出，官方 Ime2 harness 本身较强；官方 Google Benchmark 不同 case 的自动迭代次数不同，spert 调用固定开销摊薄不同，放大了打印 Time 差异；两套 harness 数值不可混用。

### 3.3 短 K/TCM 新候选 `self_m16n32_shortk_tcm`（负结果）

针对 784×512×128 全 GEMM 持久 asm kernel（49×16 tile，固定 kc=16 软件流水，A 3-kc 提前 + B 1-kc 双缓冲，持久 M/N 循环，ADD/HP epilogue，bias 步进 ADD 128B/HP 64B），接入官方 fp16 与自写 benchmark，官方 harness 3-session 打印中位数结果：

- ADD：858513 ns / 119.696 GOPS；相比旧最优自研 `self_m16n32_b_prefetch`（1177715 ns / 87.2541）明显改善，但仍慢于官方 Ime2（774394 ns / 132.698）。
- HP：1188688 ns / 86.4486 GOPS；慢于官方 Ime2（884549 ns / 116.173），也略慢于旧最优 `self_m16n32_b_prefetch`（1176234 ns / 87.3639）。
- 正确性：784×512×128 ADD/HP 均对官方 Ime2 `exact_bits=401408/401408, bad=0, max_abs=0, status=PASS`。
- 自写 benchmark 纯循环口径下短 K 候选表现与官方 harness 不一致：该候选 HP 为 283.167 us / 362.896976 GOPS（明显快于官方 Ime2 550.125 us / 186.794725），但 ADD 553.834 us / 185.543769 仅与官方 Ime2 554.458 us / 185.334954 接近；自写单次耗时噪声大，且官方 harness 的 spert launch/sync 固定开销与自动迭代次数摊薄、epilogue 路径交互与纯循环不同，不能据此替换官方主证据结论。
- **结论：`self_m16n32_shortk_tcm` 未在 784×512×128 的 ADD/HP 两种 epilogue 下稳定优于官方 Ime2 与旧候选；按规则如实报告负结果，不将其包装为胜出，不替换主表最优，784 保留官方 Ime2 最优并保留原自研最优 `self_m16n32_b_prefetch` 作为对照。** 仍保留其代码与 benchmark 接入（覆盖 4 形状 × 2 epilogue，其他形状回落 prefetch）以便复现该负结果。

## 4. 独立自写 benchmark 补充（fp16 补充；fp32 唯一来源）

### 4.1 设计摘要

- 源码 `bench/self_bench.cc` 不修改官方 benchmark 文件，只链接未修改官方 `libspekernel.a`/公开头文件；覆盖 fp16 4 形状 × 2 epilogue 与 fp32 26 形状。
- 同进程同轮交替、同 shape/config/输入/精度/线程：每 session 顺序跑 fp16/fp32，每个形状官方与自研同轮交替，`order=forward/reverse` 随 round/session 交替；3 sessions × 3 rounds = 每配置 9 个原始样本，median 汇总。
- 输入与正确性：确定性非零随机 packed 输入（[-1,1]，剔除接近 0 值）；先正确性校验再计时；fp16 对官方 Ime2 逐位对比；fp32 对官方接口实际 fallback 参考对比，报告 `bad`（`|self-ref| > 1e-4`）与 `max_abs`，容差 `1e-4`。
- 计时：`CLOCK_MONOTONIC_RAW` 固定迭代循环；`warmup_iters=1`；`GOPS=2MNK/per_call_ns`；原始 `total_ns/per_call_ns/per_call_us` 全保留在 `logs/self_bench/final_3s3r/` 与 `results/self_timing_raw.csv`。
- pack/TCM 口径：fp16 无 pack；fp32 自研 pack 在计时外完成（`pack_timed=0`）；fp16 TCM shared 拷贝在计时外（`tcm_copy_timed=0`）。
- 自写 TCM_ALLOC 审计与官方语义一致：8×8 0/0 `none`；784 requested 331776、shared 331776、fallback `none`；208 requested 774144、shared 0、fallback `dram`；1472 requested 786432、shared 0、fallback `dram`。

### 4.2 fp16 补充结果（自写 benchmark；与官方主表严格分离）

| 形状 | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 24.146 / 0.678529 | 0.784 / 20.906188 | 0.460 / 35.621967 | 0.480 / 34.101488 | 0.198 / 82.876028 | 0.460 / 35.604655 |
| 784×512×128 | 585342.251 / 0.175556 | 554.458 / 185.334954 | 539.125 / 190.605978 | 541.333 / 189.828531 | — | 553.834 / 185.543769 |
| 208×128×1152 | 192611.750 / 0.318473 | 399.083 / 153.706612 | 179.000 / 342.691039 | 153.500 / 399.620169 | — | 172.917 / 354.746474 |
| 1472×64×256 | 138073.125 / 0.349340 | 453.375 / 106.389845 | 213.375 / 226.055049 | 185.000 / 260.727005 | — | 202.833 / 237.803987 |

| 形状 | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 24.199 / 0.677053 | 1.202 / 13.628473 | 0.568 / 28.828887 | 0.498 / 32.873684 | 0.223 / 73.309691 | 0.575 / 28.475173 |
| 784×512×128 | 585711.250 / 0.175446 | 550.125 / 186.794725 | 546.875 / 187.904819 | 297.917 / 344.929789 | — | 283.167 / 362.896976 |
| 208×128×1152 | 191213.125 / 0.320803 | 402.292 / 152.480527 | 184.708 / 332.100916 | 146.125 / 419.789194 | — | 169.917 / 361.009764 |
| 1472×64×256 | 141910.500 / 0.339894 | 468.334 / 102.991660 | 194.584 / 247.885212 | 199.750 / 241.474323 | — | 216.125 / 223.178698 |

- 每 session 282 条 TIMING（fp16 126 + fp32 156），3 sessions 共 846 条；每 session 60 条 VERIFY，3 sessions 共 180 条（162 PASS + 18 WARN）。
- 自研 fp16 26/26 唯一配置对官方 Ime2 逐位 PASS（`bad=0, max_abs=0`）；`official_scalar` 额外对照 8 个配置中 8×8 2 个 PASS、其余 6 个 WARN（`max_abs` 0.0078125–0.015625，非零随机输入下与 Ime2 有轻微数值差），不作为门控，原文保留在 `results/self_verify.csv`。
- 注意：自写 fp16 纯循环数字与官方 harness 打印值不同，不可替代或混入主表；784 的 shortk ADD/HP 表现差异见 3.3。

### 4.3 fp32 结果（唯一来源：自写 benchmark，26/26 形状）

- 口径：官方接口在 K3 上实际回退 scalar：`backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。所有“相对官方”倍数均相对该实际执行的 scalar/fallback 路径，**不能写成相对官方优化 RVV 内核的百倍提升**。
- 26/26 形状覆盖无 skip；官方 fallback median 0.220139–0.269206 GOPS；自研 median 17.860871–37.337796 GOPS；相对 fallback 66.346×–163.016×。
- 正确性：26/26 PASS，`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`；22 个 `lm2c_blocked` 形状逐位一致（`max_abs=0`），4 个 `f32s_small` 形状在容差内 PASS（`max_abs` 3.81469727e-06–2.0980835e-05）。
- 固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 语义；4 个小形状（8×16×128/256/384/512）走 `f32s_small`，其余 22 个走 `lm2c_blocked`。

| # | M×N×K | 自研路径 | 官方 fallback us | 官方 GOPS | self us | self GOPS | self / 官方 fallback |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8×16×128 | f32s_small | 122.676 | 0.267111 | 1.800 | 18.203180 | 68.148× |
| 2 | 8×16×256 | f32s_small | 243.441 | 0.269206 | 3.669 | 17.860871 | 66.346× |
| 3 | 8×16×384 | f32s_small | 446.555 | 0.220139 | 5.331 | 18.440932 | 83.770× |
| 4 | 8×16×512 | f32s_small | 561.010 | 0.233636 | 7.325 | 17.892567 | 76.583× |
| 5 | 8×128×128 | lm2c_blocked | 981.891 | 0.266979 | 7.375 | 35.544949 | 133.138× |
| 6 | 8×256×128 | lm2c_blocked | 1965.792 | 0.266706 | 14.739 | 35.570270 | 133.369× |
| 7 | 8×384×128 | lm2c_blocked | 2943.646 | 0.267163 | 22.334 | 35.213110 | 131.804× |
| 8 | 8×512×128 | lm2c_blocked | 3934.979 | 0.266476 | 29.896 | 35.074124 | 131.622× |
| 9 | 8×640×128 | lm2c_blocked | 4914.209 | 0.266720 | 37.625 | 34.836412 | 130.610× |
| 10 | 8×768×128 | lm2c_blocked | 5899.833 | 0.266595 | 46.750 | 33.644150 | 126.200× |
| 11 | 8×896×128 | lm2c_blocked | 6888.417 | 0.266390 | 54.125 | 33.903150 | 127.269× |
| 12 | 8×1024×128 | lm2c_blocked | 7863.083 | 0.266709 | 62.167 | 33.734168 | 126.483× |
| 13 | 8×64×256 | lm2c_blocked | 980.167 | 0.267448 | 7.141 | 36.711632 | 137.266× |
| 14 | 8×128×256 | lm2c_blocked | 1958.302 | 0.267726 | 14.042 | 37.337796 | 139.463× |
| 15 | 8×256×256 | lm2c_blocked | 3918.291 | 0.267611 | 28.208 | 37.173001 | 138.907× |
| 16 | 8×384×256 | lm2c_blocked | 5882.458 | 0.267382 | 42.916 | 36.649828 | 137.069× |
| 17 | 8×512×256 | lm2c_blocked | 7852.209 | 0.267078 | 57.500 | 36.472209 | 136.560× |
| 18 | 1024×1024×128 | lm2c_blocked | 1006371 | 0.266736 | 8093.834 | 33.165426 | 124.338× |
| 19 | 1024×1024×256 | lm2c_blocked | 2008549 | 0.267293 | 15067.708 | 35.630563 | 133.302× |
| 20 | 1024×1024×512 | lm2c_blocked | 4704058 | 0.228259 | 28994.792 | 37.032231 | 162.238× |
| 21 | 1024×1024×1024 | lm2c_blocked | 8274014 | 0.259546 | 57865.625 | 37.111561 | 142.987× |
| 22 | 512×2048×128 | lm2c_blocked | 1006782 | 0.266627 | 7761.166 | 34.587001 | 129.720× |
| 23 | 512×2048×256 | lm2c_blocked | 2008628 | 0.267282 | 14762.875 | 36.366284 | 136.059× |
| 24 | 512×2048×512 | lm2c_blocked | 4703249 | 0.228298 | 28851.458 | 37.216207 | 163.016× |
| 25 | 512×2048×1024 | lm2c_blocked | 8617620 | 0.249197 | 57634.500 | 37.260385 | 149.522× |
| 26 | 256×2048×2048 | lm2c_blocked | 8281846 | 0.259300 | 58198.917 | 36.899031 | 142.302× |

## 5. 正确性汇总

| 来源 | 精度 / 变体 | 唯一配置 | 原始行数 | 判定 | 结果 |
| --- | --- | ---: | ---: | --- | --- |
| 官方 fp16 benchmark 接入 | self_m16n32_b_prefetch/self_m16n32_b_pair/self_m8n8_atom/self_m16n32_shortk_tcm | 26 | 426（3 sessions 重复调用） | 对官方 Ime2 逐位对拍 | 26/26 PASS；`exact_bits=total, bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 自研 4 候选（含 shortk） | 26 | 78 | 对官方 Ime2 逐位对拍 | 26/26 PASS；`bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 official_scalar（额外对照） | 8 | 24 | 额外官方基线，不参与门控 | 2 PASS + 6 WARN（非零输入数值轻微差异，详见 `self_verify.csv`） |
| 独立自写 benchmark | fp32 self_fp32 | 26 | 78 | 对官方 fallback 参考，`bad=0, tol=1e-4` | 26/26 PASS；最大 `max_abs=2.098e-05` |
| 独立自写 benchmark | fp32 官方接口 fallback | 26 | 78 | 官方额外对照 | 26/26 正常输出，`scalar_fallback` |

## 6. 证据、日志与复现入口

- 官方 fp16：
  - 官方仓库 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，分支 `gemm-tiles-fan-wenjie`，HEAD `bd61a3ec6a7165f7006e1e9e03c33cb31802e292`，基线 `ca3f8b0`；fork `https://github.com/fan-wenjie/spine-kernel`；patch `patches/official_fp16_self_mmt4d.patch`。
  - 构建日志 `logs/official_fp16/build_spine_bench.log`；二进制 `spine_bench` SHA256 `eff8eee2c984708db8dba4fc171357d0519467ea5407826dcaea1e99a5248cb8`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`。
  - K3 运行目录 `/home/bianbu/gemm-bench/exp/official_fp16_20270101`，`LOGDIR=$PWD/logs/final_3s_shortk ./run_official_fp16.sh 3`；`progress.log`：`OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T23:21:49`；`set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、binary/lib SHA 匹配。
  - 原始日志/JSON：`logs/official_fp16/final_3s/`；解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results`；结果 `results/official_fp16_*`（`official_fp16_raw.csv` 为 126 条官方打印原始行，汇总仅取官方打印 Time/GOPS 中位数）。
- 独立自写 benchmark：
  - 构建 `scripts/build_self_bench.sh`，运行 `scripts/run_self_bench.sh 3 3 all`，解析 `scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results`；二进制 SHA256 `a8464b4737a626a0d6a4e48100d5ef600f7b4aad35e0f5e5304e097e19e42e18`；`libspert.so.1` 同上。
  - K3 运行目录 `/home/bianbu/gemm-bench/exp/self_bench_20270101`，`LOGDIR=$PWD/logs/final_3s3r_shortk ./run_self_bench.sh 3 3 all`（`set_ai.log` start=2027-01-01T23:22:03；`progress.log`：`SELF_BENCH_ALL_DONE rc=0 end=2027-01-01T23:32:59`，`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`）。
  - 原始日志：`logs/self_bench/final_3s3r/`（`progress.log`、`set_ai.log`、`session_1..3.log`），哈希见 `logs/*/SHA256SUMS`；结果 `results/self_*`。
- 完整构建/运行命令见 `BUILD_RUN.md`。

## 7. 限制与说明

- 官方 fp16 主表严格使用官方 Google Benchmark 原始打印 Time/GOPS（保留打印单位与字符串，3-session 仅取打印值中位数），不做换算/重算；官方 harness 打印 Time 包含 Google Benchmark/spert invocation 固定开销并受自动迭代次数影响，不把官方 harness 数值与自写 benchmark 纯循环数值混合比较。
- 784×512×128 的官方 harness 下旧自研候选与 shortk 的负结果/未稳定胜出如实保留；自写纯循环的短 K HP 差异仅作补充，不改变主结论。
- 官方 fp16 TCM 审计证明官方 Ime2 与自研在每个 shape/epilogue 上经过完全相同代码路径与相同 requested/shared/path/fallback；因 Google Benchmark 将各 case 独立执行且 shared buffer 生命周期绑定 spert tile，不能跨 case 复用同一物理地址。
- 208×128×1152 与 1472×64×256 在 K3 上 shared 申请失败，官方与自研均按官方语义回退 DRAM；784×512×128 实际走 TCM；8×8×128 无 TCM。
- fp32 官方基线是官方接口在 K3 上实际执行的 scalar/fallback 路径（`vector_info=128` vs 官方 32B 注册不匹配），不是官方优化 RVV 内核；不将 66×–163× 表述为相对官方优化 RVV 内核的性能。
- 性能结论仅限 K3 A100 单核 1.8 GHz、`OMP_NUM_THREADS=1`、本轮官方 fp16 harness 与独立 benchmark 口径；提交不含任何令牌或凭证。
