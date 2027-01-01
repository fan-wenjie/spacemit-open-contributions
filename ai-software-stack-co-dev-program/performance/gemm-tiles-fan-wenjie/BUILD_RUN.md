# 构建、部署、板端运行与结果解析记录

本文件按最终主次组织：**1) 官方 fp16 benchmark 接入（主结果）**；**2) 独立自写 benchmark 补充（fp16 补充 + fp32 唯一来源）**。官方 benchmark 仅用于 fp16；fp32 只使用独立自写 benchmark，官方基线为官方接口在 K3 上实际执行的 scalar/fallback 路径。

## 1. 官方 fp16 benchmark 接入（主结果）

### 1.1 源与提交

- 全新官方上游 clone：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，`origin=https://github.com/spacemit-com/spine-kernel.git`，基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
- 当前官方分支：`gemm-tiles-fan-wenjie`，HEAD `e43969c6f729f9c69a7fa4f487acff0e17fc34d5`（`feat(fp16): 在官方 bench_mmt4d_f16f16 接入自研 RVV/IME2 微内核并审计 TCM 路径`），为基于上游的 fp16-only 提交。
- 官方 fork：`https://github.com/fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`。
- 贡献目录 patch：`patches/official_fp16_self_mmt4d.patch`（由 `git format-patch -1 --stdout HEAD` 导出）。
- 修改文件：`benchmarks/bench_util.cc`、`benchmarks/include/bench_util.h`、`benchmarks/kernels/bench_mmt4d_f16f16.cc`、`benchmarks/CMakeLists.txt`，新增 `benchmarks/kernels/self_mmt4d_f16_{wide4,v1,s8c4}.s`；未改官方默认内核、官方根 README 和官方 4 形状/16×32×8/`AInTCM/BInTCM`/epilogue 配置。

### 1.2 交叉编译（VM）

```bash
cd /home/user/Doubao/chats/38462875178598402/official-spine-kernel
export RISCV_ROOT_PATH=/home/user/Doubao/chats/38462875178598402/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2
cmake -G Ninja -S . -B build/rv64-gcc112 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPINE_KERNEL_BUILD_BENCHMARKS=ON \
  -DSPINE_KERNEL_BUILD_TEST=OFF \
  -DSPINE_KERNEL_BUILD_SHARED_LIB=OFF
cmake --build build/rv64-gcc112 --target spine_bench -j 8
```

- CMake 中自研 `.s` 使用 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`；工具链 GCC 14.3.0。
- 本次在已有 `build/rv64-gcc112` 上重新构建（`TCM_AUDIT` 带 `case_tag` 的最终版），完整构建日志：`logs/official_fp16/build_spine_bench.log`（SHA256 `47fd63ce5f3c12b761267515e78628fe5346bd298717683743e2fbd164a5c6be`）。
- 最终二进制与库：

```text
e197b2326a6f4f6f1b8bbacf7874d0940de6d10663f27ef140ce2c0e68c8be0c  build/rv64-gcc112/benchmarks/spine_bench
6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738  build/rv64-gcc112/_deps/spine-runtime-src/lib/libspert.so.0.7.6
```

- 板端运行期依赖：`libspert.so.0.7.6` 重命名为 `libspert.so.1` 放入 `LD_LIBRARY_PATH`。

### 1.3 K3 部署与 3 sessions 运行

- K3 实验目录：`/home/bianbu/gemm-bench/exp/official_fp16_20270101`。
- 已部署：`spine_bench`（sha `e197b232...`）、`libspert.so.1`（sha `6bcfe4b5...`）、`run_official_fp16.sh`（仓库 `scripts/run_official_fp16.sh`，sha `19839e125ddcb4e3d9cef466106c6a6559eacb68f30912d7a650b19adc9c5728`）。
- runner 规范：
  - `exec 9>/home/bianbu/gemm-bench/board.lock; flock -w 1800 9`，写 `board.lock.owner`，退出清理；
  - `echo $$ > /proc/set_ai_thread` 后检查 `Cpus_allowed_list` 含 `8-15`（`set_ai.log`: `mask=8-15 ok=1`）；
  - 记录 `CPU8_FREQ_KHZ=1800000`、二进制与库 SHA256；
  - `OMP_NUM_THREADS=1`；每 session 用 `taskset -c 8 ./spine_bench --benchmark_filter='^(bench_mmt4d<|bench_mmt4d_self_)' --benchmark_color=false --benchmark_out=session_s.json --benchmark_out_format=json`。
- 运行命令（tmux `official_fp16_tagged`，2027-01-01 22:02:53 启动，22:04:48 结束）：

```bash
cd /home/bianbu/gemm-bench/exp/official_fp16_20270101
LOGDIR=/home/bianbu/gemm-bench/exp/official_fp16_20270101/logs/final_3s_tagged \
  ./run_official_fp16.sh 3
```

- `logs/final_3s_tagged/progress.log`：

```text
OFFICIAL_FP16_SESSION session=1 rc=0 log=.../logs/final_3s_tagged/session_1.log json=.../session_1.json
OFFICIAL_FP16_SESSION session=2 rc=0 ...
OFFICIAL_FP16_SESSION session=3 rc=0 ...
OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T22:04:48
```

- `set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、`BIN_SHA256=e197b232...`、`LIB_SHA256=6bcfe4b5...`。
- 每 session `session_s.json` 含 34 个 benchmark 用例：Scalar 8 + Ime2 8 + self 18（wide4 8 + v1 8 + s8c4 2）；每 session 34 条唯一 `TCM_AUDIT` case（日志重复打印，元组一致）；每 session 100 条 `SELF_VERIFY` 行（去重后 18 个唯一配置）。
- 原始日志归档到贡献目录 `logs/official_fp16/final_3s/`（来自 K3 `logs/final_3s_tagged/`）：

```text
39d0290d3132aa33f81dc4d3b95a964c174f0ee1c9df6200b9a8337fe0890f31  session_1.json
a83eb7285574e69a727a6406a8eb768d719327cf00fcd66a48149ca777f504fd  session_1.log
529dbf6d10388035f99a6710e67de38fa2882e2c650ec4d2491f344227e8522c  session_2.json
6af2472b8deda9317ce68d8dcf2269e999b5980c9a144cc2f3bbc951afa86a63  session_2.log
3a76387dc91bcbc8ecf9ac9c73076cf86084e2e33c76673ecd9903b45bdfe7d4  session_3.json
4ce5814579f3a0ea76a310ac6650fca13ad8790b77e2b7af1b4ae362bdd146aa  session_3.log
3a3b8ef0d151036861336552a1b235aa616f927eb112df84f75430862c3e6405  progress.log
a8b82af18ab33eee463817e22509b14450ea985569048157b4880f1a877605a3  set_ai.log
```

完整校验和见 `logs/official_fp16/SHA256SUMS`。

### 1.4 结果解析（官方打印值直取，不换算/不重算）

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results
```

输出：
- `results/official_fp16_raw.csv`：102 条原始结果行（3 sessions × 34 cases）；直接保存官方 Google Benchmark 控制台打印的 `time_printed`、`time_unit`、`gops_printed`、`iterations`、`raw_result_line` 及 JSON 对照字段；
- `results/official_fp16_summary.csv` / `official_fp16_summary.json` / `official_fp16_summary.md`：3-session 官方打印值中位数（`median_time_printed`、`median_gops_printed`）与每 session 原始打印字符串，主表列 `Time / GOPS (/s)`，无 speedup 列；
- `results/official_fp16_tcm_audit_cases.csv`：34 条 case 级 TCM 审计（带 shape/epilogue/variant、requested/lhs/rhs/shared/path/fallback、occurrence 一致性）；
- `results/official_fp16_tcm_audit.csv`：8 条 shape×epilogue 级官方 Ime2 与自研一致性审计（全部 `all_official_ime2_and_self_match=true`）；
- `results/official_fp16_verify.csv`（300 条原始 `SELF_VERIFY`）、`official_fp16_verify_summary.csv`（18 条唯一配置，全部 PASS）。

### 1.5 官方 fp16 解析口径

- **主结果直接取官方打印值**：Time 保持官方 Google Benchmark 打印单位（本批均为 `ns`）与数值；GOPS 直接取官方打印的 `GOPS=<...>/s` counter；脚本不做 `2*M*N*K / time_ns` 重算、不做 ns→us 换算。
- **3-session 汇总**：仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值）；3 个 session 的逐条原始打印记录（含完整 `raw_result_line`）保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。
- 官方 harness 计时包含每次 benchmark invocation 的 spert launch/sync 开销并按 Google Benchmark 自动迭代次数摊薄，不修改官方计时语义；不与独立自写 benchmark 的纯循环计时混用。
- `TCM_AUDIT` 的 `case_tag` 由官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 都通过 `BenchInput.case_tag` 传入 `run_with_bench_inputs` 后打印，因此可按 `M,N,K,epilogue,variant` 精确核对实际 `shared_bytes/path/fallback` 一致。

## 2. 独立自写 benchmark 补充（fp16 补充 + fp32 唯一来源）

### 2.1 构建（VM）

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
SPINE_KERNEL_ROOT=/home/user/Doubao/chats/38462875178598402/official-spine-kernel \
OFFICIAL_BUILD=/home/user/Doubao/chats/38462875178598402/official-spine-kernel/build/rv64-gcc112 \
BUILD_ROOT=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work/self_bench_20270101/build_final \
bash scripts/build_self_bench.sh
```

- 只链接未修改的官方 `libspekernel.a`、`libspert.so.0.7.6` 和公开头文件；不编译、不修改官方 benchmark 文件。
- 最终产物：

```text
b13b98474a56490cac15f631d0f9562c01297cea502bde93737da5053d2a4330  build_final/self_bench
6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738  build_final/libspert.so.1
```

### 2.2 K3 运行与解析

- K3 目录 `/home/bianbu/gemm-bench/exp/self_bench_20270101`；最终运行（tmux `selfbench`，2027-01-01 21:11:04 → 21:22:31）：

```bash
cd /home/bianbu/gemm-bench/exp/self_bench_20270101
LOGDIR=$PWD/logs/final_3s3r ./run_self_bench.sh 3 3 all
```

- 原始日志归档 `logs/self_bench/final_3s3r/`（`session_1/2/3.log`、`set_ai.log`、`progress.log`），校验和 `logs/self_bench/SHA256SUMS`；每 session 258 条 TIMING（fp16 102 + fp32 156），共 774 条；每 session 52 条 VERIFY，52 唯一配置（46 PASS + 6 WARN，无 FAIL）。
- 解析：

```bash
python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results
```

- 输出 `results/self_timing_raw.csv`、`self_timing_summary.csv`、`self_fp16_summary.csv`、`self_fp32_summary.csv`、`self_verify.csv`、`self_verify_summary.csv`、`self_summary.json`、`self_summary.md`。

### 2.3 自写 benchmark 口径

- 3 sessions × 3 rounds，正反轮序；非零随机 packed 输入；先正确性对拍再计时；`CLOCK_MONOTONIC_RAW` 固定迭代；`warmup_iters=1`；`GOPS=2MNK/per_call_ns`；median 汇总。
- fp16 无 pack；fp32 自研 pack 计时外完成（`pack_timed=0`）；fp16 TCM copy 不计时（`tcm_copy_timed=0`）。
- fp32 官方基线为官方接口在 K3 上实际执行的 `scalar_fallback` 路径（日志 `vector_info=128 registered_vector_bytes=32` 不匹配）；不写成相对官方优化 RVV 内核的提升。
