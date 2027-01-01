# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.json/.log`（3 个独立 session）；每个数值为 Google Benchmark 原始 `real_time` 的 3-session **median**；`GOPS = 2*M*N*K / real_time_ns`。

官方 `bench_mmt4d`（Ime2/Scalar）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的 `real_time` 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，因此与独立自写 benchmark（仅计内核计算循环）数值不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48.069 / 0.341 | 1.909 / 8.581 | 0.854 / 19.188 | 0.760 / 21.565 | 0.385 / 42.566 | 2.236× | 2.513× |
| 784×512×128 | 1/1 | 585179.259 / 0.176 | 998.099 / 102.956 | 1151.714 / 89.224 | 1160.945 / 88.514 | — / — | 0.867× | 0.860× |
| 208×128×1152 | 1/1 | 190156.741 / 0.323 | 386.847 / 158.569 | 287.679 / 213.230 | 306.568 / 200.091 | — / — | 1.345× | 1.262× |
| 1472×64×256 | 1/1 | 140224.322 / 0.344 | 386.284 / 124.868 | 307.733 / 156.741 | 320.446 / 150.523 | — / — | 1.255× | 1.205× |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 48.504 / 0.338 | 1.880 / 8.713 | 0.852 / 19.227 | 0.764 / 21.453 | 0.383 / 42.804 | 2.207× | 2.462× |
| 784×512×128 | 1/1 | 585396.539 / 0.176 | 928.342 / 110.692 | 1145.514 / 89.707 | 1161.766 / 88.452 | — / — | 0.810× | 0.799× |
| 208×128×1152 | 1/1 | 190166.668 / 0.323 | 386.555 / 158.688 | 290.272 / 211.325 | 307.311 / 199.608 | — / — | 1.332× | 1.258× |
| 1472×64×256 | 1/1 | 140295.527 / 0.344 | 385.227 / 125.211 | 320.883 / 150.318 | 320.470 / 150.512 | — / — | 1.201× | 1.202× |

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

