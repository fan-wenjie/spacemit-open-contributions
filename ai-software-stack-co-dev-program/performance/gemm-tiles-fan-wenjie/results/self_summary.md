# Self-written benchmark summary (auto-generated from raw logs)

- log files: session_1.log, session_2.log, session_3.log
- timing rows: 774, verify rows: 156
- verify status counts: {'PASS': 138, 'WARN': 18}
- fp16 shape x epilogue combos covered: 8/8
- fp32 shape combos covered: 26/26
- aggregate = median over all raw TIMING samples of the variant (3 sessions x 3 rounds = 9 samples; 8x8x128 fp16 variants with 2048 iters each sample).
- GOPS = 2*M*N*K / per_call_ns. Pack and TCM copy are outside the timer (pack_timed=0, tcm_copy_timed=0).

## fp32 dispatch

`DISPATCH group=fp32 backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`

## fp16 (official macro-tile 16x32x8)

| M | N | K | epilogue | official_scalar ns | official_scalar GOPS | official_ime2 ns | official_ime2 GOPS | self_wide4 ns | self_wide4 GOPS | self_v1 ns | self_v1 GOPS | self_s8c4 ns | self_s8c4 GOPS | best self speedup vs ime2 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | 24131.876 | 0.68 | 785.828 | 20.85 | 457.214 | 35.83 | 469.930 | 34.86 | 197.713 | 82.87 | 3.975 self_s8c4 |
| 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | 24225.362 | 0.68 | 1183.146 | 13.85 | 574.910 | 28.50 | 497.701 | 32.92 | 195.149 | 83.96 | 6.063 self_s8c4 |
| 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | 585232334 | 0.18 | 560708.000 | 183.27 | 538125.000 | 190.96 | 537166.000 | 191.30 |  |  | 1.044 self_v1 |
| 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | 585679834 | 0.18 | 573708.000 | 179.12 | 575584.000 | 178.53 | 298458.000 | 344.30 |  |  | 1.922 self_v1 |
| 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | 190526042 | 0.32 | 201542.000 | 304.36 | 131292.000 | 467.22 | 154417.000 | 397.25 |  |  | 1.535 self_wide4 |
| 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | 190655750 | 0.32 | 200584.000 | 305.82 | 131125.000 | 467.81 | 154416.000 | 397.25 |  |  | 1.530 self_wide4 |
| 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | 141730708 | 0.34 | 213875.000 | 225.53 | 141458.000 | 340.98 | 193916.000 | 248.74 |  |  | 1.512 self_wide4 |
| 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | 141815916 | 0.34 | 188542.000 | 255.83 | 188708.000 | 255.60 | 151125.000 | 319.17 |  |  | 1.248 self_v1 |

## fp32 (official macro-tile 8x16x8, official interface executes scalar/fallback path on K3)

| M | N | K | official interface (scalar/fallback) ns | official GOPS | self_fp32 path | self ns | self GOPS | self speedup vs official-fallback |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 8 | 16 | 128 | 122494.141 | 0.267507 | f32s_small | 1718.109 | 19.072127 | 71.296x |
| 8 | 16 | 256 | 243766.938 | 0.268847 | f32s_small | 3731.750 | 17.561734 | 65.322x |
| 8 | 16 | 384 | 445973.938 | 0.220425 | f32s_small | 5487.000 | 17.915801 | 81.278x |
| 8 | 16 | 512 | 566114.562 | 0.231529 | f32s_small | 7138.062 | 18.362406 | 79.309x |
| 8 | 128 | 128 | 981974.000 | 0.266956 | lm2c_blocked | 7479.250 | 35.049504 | 131.293x |
| 8 | 256 | 128 | 1967292 | 0.266502 | lm2c_blocked | 14968.750 | 35.025503 | 131.427x |
| 8 | 384 | 128 | 2957812 | 0.265883 | lm2c_blocked | 22292.000 | 35.278665 | 132.685x |
| 8 | 512 | 128 | 3927416 | 0.266989 | lm2c_blocked | 30041.500 | 34.904249 | 130.733x |
| 8 | 640 | 128 | 4909042 | 0.267001 | lm2c_blocked | 38833.000 | 33.752736 | 126.414x |
| 8 | 768 | 128 | 5887542 | 0.267151 | lm2c_blocked | 46541.000 | 33.795234 | 126.502x |
| 8 | 896 | 128 | 6885459 | 0.266505 | lm2c_blocked | 56792.000 | 32.311030 | 121.240x |
| 8 | 1024 | 128 | 7865541 | 0.266625 | lm2c_blocked | 65000.000 | 32.263877 | 121.008x |
| 8 | 64 | 256 | 976989.625 | 0.268318 | lm2c_blocked | 7166.625 | 36.578445 | 136.325x |
| 8 | 128 | 256 | 1954521 | 0.268244 | lm2c_blocked | 14270.750 | 36.738644 | 136.960x |
| 8 | 256 | 256 | 3908250 | 0.268298 | lm2c_blocked | 28583.500 | 36.684661 | 136.731x |
| 8 | 384 | 256 | 5865208 | 0.268168 | lm2c_blocked | 43167.000 | 36.436722 | 135.872x |
| 8 | 512 | 256 | 7830375 | 0.267823 | lm2c_blocked | 57834.000 | 36.261576 | 135.394x |
| 1024 | 1024 | 128 | 1006302334 | 0.266754 | lm2c_blocked | 8244917 | 32.557691 | 122.051x |
| 1024 | 1024 | 256 | 2003566335 | 0.267958 | lm2c_blocked | 15748875 | 34.089477 | 127.220x |
| 1024 | 1024 | 512 | 4981200794 | 0.215559 | lm2c_blocked | 29889750 | 35.923413 | 166.652x |
| 1024 | 1024 | 1024 | 9635677963 | 0.222868 | lm2c_blocked | 58897416 | 36.461424 | 163.601x |
| 512 | 2048 | 128 | 1006971834 | 0.266577 | lm2c_blocked | 7852917 | 34.182897 | 128.229x |
| 512 | 2048 | 256 | 2004027251 | 0.267896 | lm2c_blocked | 14783833 | 36.314731 | 135.555x |
| 512 | 2048 | 512 | 4984733669 | 0.215406 | lm2c_blocked | 28728167 | 37.375925 | 173.514x |
| 512 | 2048 | 1024 | 9001858837 | 0.238560 | lm2c_blocked | 58616958 | 36.635877 | 153.571x |
| 256 | 2048 | 2048 | 8508937629 | 0.252380 | lm2c_blocked | 57639417 | 37.257206 | 147.624x |

## Verification rows

| group | M | N | K | epilogue | variant | path | exact_bits | bad | max_abs | tol | status |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---|
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_s8c4 |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_wide4 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_v1 |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
