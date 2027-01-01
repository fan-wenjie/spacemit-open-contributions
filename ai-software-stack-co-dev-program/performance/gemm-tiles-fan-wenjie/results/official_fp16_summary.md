# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.log`（3 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。
取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。

官方 `bench_mmt4d`（Ime2/Scalar）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48343 ns / 0.338914 | 1938 ns / 8.45492 | 878 ns / 18.6674 | 761 ns / 21.5307 | 382 ns / 42.8628 | 872 ns / 18.7866 |
| 784×512×128 | 1/1 | 585231797 ns / 0.175589 | 774394 ns / 132.698 | 1177715 ns / 87.2541 | 1185965 ns / 86.6471 | — | 858513 ns / 119.696 |
| 208×128×1152 | 1/1 | 193525205 ns / 0.31697 | 437993 ns / 140.052 | 323784 ns / 189.453 | 297794 ns / 205.987 | — | 341205 ns / 179.779 |
| 1472×64×256 | 1/1 | 139394779 ns / 0.346028 | 487541 ns / 98.9342 | 459461 ns / 104.981 | 341755 ns / 141.138 | — | 474690 ns / 101.613 |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48446 ns / 0.338189 | 1931 ns / 8.48406 | 872 ns / 18.7853 | 758 ns / 21.6123 | 383 ns / 42.8112 | 877 ns / 18.6762 |
| 784×512×128 | 1/1 | 585974220 ns / 0.175367 | 884549 ns / 116.173 | 1176234 ns / 87.3639 | 1185170 ns / 86.7053 | — | 1188688 ns / 86.4486 |
| 208×128×1152 | 1/1 | 193512404 ns / 0.316991 | 434103 ns / 141.307 | 335284 ns / 182.954 | 297987 ns / 205.853 | — | 339609 ns / 180.625 |
| 1472×64×256 | 1/1 | 140305452 ns / 0.343782 | 490312 ns / 98.3752 | 461959 ns / 104.413 | 344730 ns / 139.92 | — | 472678 ns / 102.045 |

## TCM/shared-buffer 路径审计（官方 Ime2 与自研候选逐形状对照）

原始 `TCM_AUDIT` 每条均带 `case_tag=M:...N:...K:...epilogue:...variant:...`；所有 session/重复调用审计元组一致。

| epilogue | 形状 M×N×K | A/B in TCM | requested B | shared B | actual path | fallback | 官方 Ime2 与自研是否一致 |
| --- | --- | :---: | ---: | ---: | --- | --- | :---: |
| ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |

## 正确性校验（SELF_VERIFY，先于计时）

- 唯一自研配置：26；3 sessions 全部出现：是；PASS=26，FAIL=0。
- 原始 `SELF_VERIFY` 行：426（Google Benchmark 校准/重复调用会重复打印；去重后 26 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。
- 覆盖：self_m16n32_b_prefetch/self_m16n32_b_pair/self_m16n32_shortk_tcm 覆盖 4 形状 × 2 epilogue；self_m8n8_atom 覆盖 8×8×128 × 2 epilogue。

