# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.log`（3 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。
取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。

官方 `bench_mmt4d`（Ime2/Scalar）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48069 ns / 0.340845 | 1909 ns / 8.58118 | 854 ns / 19.1883 | 760 ns / 21.565 | 385 ns / 42.5661 |
| 784×512×128 | 1/1 | 585179259 ns / 0.175605 | 998099 ns / 102.956 | 1151714 ns / 89.224 | 1160945 ns / 88.5145 | — |
| 208×128×1152 | 1/1 | 190156741 ns / 0.322585 | 386847 ns / 158.569 | 287679 ns / 213.23 | 306568 ns / 200.091 | — |
| 1472×64×256 | 1/1 | 140224322 ns / 0.343981 | 386284 ns / 124.868 | 307733 ns / 156.741 | 320446 ns / 150.523 | — |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_wide4 Time / GOPS (/s) | self_v1 Time / GOPS (/s) | self_s8c4 Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48504 ns / 0.337783 | 1880 ns / 8.71327 | 852 ns / 19.227 | 764 ns / 21.4535 | 383 ns / 42.8044 |
| 784×512×128 | 1/1 | 585396539 ns / 0.17554 | 928342 ns / 110.692 | 1145514 ns / 89.7068 | 1161766 ns / 88.4519 | — |
| 208×128×1152 | 1/1 | 190166668 ns / 0.322568 | 386555 ns / 158.688 | 290272 ns / 211.325 | 307311 ns / 199.608 | — |
| 1472×64×256 | 1/1 | 140295527 ns / 0.343806 | 385227 ns / 125.211 | 320883 ns / 150.318 | 320470 ns / 150.512 | — |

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

- 唯一自研配置：18；3 sessions 全部出现：是；PASS=18，FAIL=0。
- 原始 `SELF_VERIFY` 行：300（Google Benchmark 校准/重复调用会重复打印；去重后 18 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。
- 覆盖：self_wide4/self_v1 覆盖 4 形状 × 2 epilogue；self_s8c4 覆盖 8×8×128 × 2 epilogue。

