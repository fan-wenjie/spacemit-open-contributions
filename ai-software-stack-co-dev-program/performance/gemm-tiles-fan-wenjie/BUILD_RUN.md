# 构建、部署、板端运行与结果解析记录

本文件按最终主次组织：**1) 官方 fp16 benchmark 接入（主结果）**；**2) 独立自写 benchmark 补充（fp16 补充 + fp32 唯一来源）**。官方 benchmark 仅用于 fp16；官方 fp32 benchmark 已剔除，fp32 只使用独立自写 benchmark，官方基线为官方接口在 K3 上实际执行的 scalar/fallback 路径。

候选内核统一语义化名称：`self_m16n32_b_prefetch`（16×32×8，A 4-kc 宽载入 + B 双缓冲预取）、`self_m16n32_b_pair`（16×32×8，A 4-kc 宽载入 + B 两 kc 合并载入）、`self_m8n8_atom`（8×8×8 单原子 IME2、4-kc 交替预取）、`self_m16n32_shortk_tcm`（16×32×8 短 K/大输出 TCM 持久专用）、`self_m16n32_shortk_official_grid` / `..._official_grid_kc16` / `..._official_grid_kc16_ep`（16×32×8，直接复用官方宏的 784 融合网格派生候选，负结果实验）。其中 `self_m16n32_shortk_tcm` 与 3 个 `..._official_grid*` 候选仅在 784×512×128 走专用 kernel，其余形状回落 `self_m16n32_b_prefetch`；`self_m16n32_b_prefetch`/`self_m16n32_b_pair` 覆盖 4 官方形状，`self_m8n8_atom` 仅用于 8×8×128。

## 1. 官方 fp16 benchmark 接入（主结果）

### 1.1 源与提交

- 官方上游 clone：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，`origin=https://github.com/spacemit-com/spine-kernel.git`，基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
- 当前官方分支：`gemm-tiles-fan-wenjie`，HEAD `5398fea41156dfd9ea5f40f2b3493881cea0fa88`（`feat(fp16): 在官方 bench_mmt4d_f16f16 接入语义化自研 IME2 候选并审计 TCM 路径`，含 784 官方宏派生候选实验文件），为基于上游的 fp16-only 单提交。
- 官方 fork：`https://github.com/fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`。
- 贡献目录 patch：`patches/official_fp16_self_mmt4d.patch`（由 `git format-patch -1 --stdout HEAD` 导出，9 个 diff 文件）。
- 修改文件（9 个）：`benchmarks/bench_util.cc`、`benchmarks/include/bench_util.h`、`benchmarks/kernels/bench_mmt4d_f16f16.cc`、`benchmarks/CMakeLists.txt`，新增 `benchmarks/kernels/self_mmt4d_f16_m16n32_b_prefetch.s`、`self_mmt4d_f16_m16n32_b_pair.s`、`self_mmt4d_f16_m8n8_atom.s`、`self_mmt4d_f16_m16n32_shortk_tcm.s`、`self_mmt4d_f16_m16n32_shortk_official_grid.cc`；未改官方默认内核、官方根 README、官方 4 形状/16×32×8/`AInTCM/BInTCM`/epilogue 配置；不包含任何官方 fp32 benchmark 代码/归档。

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
- 最终为 clean 重建（214 个编译/链接步骤，构建日志无旧名残留）：`logs/official_fp16/build_spine_bench.log`（SHA256 `4a5d491cbc05f9054743a81997b0b83bdeaa07fd56eeb4aecf9f76737c86e735`，688 行）。
- 最终二进制与库：

```text
eff8eee2c984708db8dba4fc171357d0519467ea5407826dcaea1e99a5248cb8  build/rv64-gcc112/benchmarks/spine_bench
6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738  build/rv64-gcc112/_deps/spine-runtime-src/lib/libspert.so.0.7.6
```

- 板端运行期依赖：`libspert.so.0.7.6` 重命名为 `libspert.so.1` 放入 `LD_LIBRARY_PATH`。

### 1.3 K3 部署与 3 sessions 运行

- K3 实验目录：`/home/bianbu/gemm-bench/exp/official_fp16_20270101`。
- 已部署：`spine_bench`（sha `eff8eee2...`）、`libspert.so.1`（sha `6bcfe4b5...`）、`run_official_fp16.sh`（仓库 `scripts/run_official_fp16.sh`，sha `19839e125ddcb4e3d9cef466106c6a6559eacb68f30912d7a650b19adc9c5728`）。
- runner 规范：
  - `exec 9>/home/bianbu/gemm-bench/board.lock; flock -w 1800 9`，写 `board.lock.owner`，退出清理；
  - `echo $$ > /proc/set_ai_thread` 后检查 `Cpus_allowed_list` 含 `8-15`（`set_ai.log`: `mask=8-15 ok=1`）；
  - 记录 `CPU8_FREQ_KHZ=1800000`、二进制与库 SHA256；
  - `OMP_NUM_THREADS=1`；每 session 用 `taskset -c 8 ./spine_bench --benchmark_filter='^(bench_mmt4d<|bench_mmt4d_self_)' --benchmark_color=false --benchmark_out=session_s.json --benchmark_out_format=json`。
- 运行命令（2027-01-01 23:19:24 启动，23:21:49 结束）：

```bash
cd /home/bianbu/gemm-bench/exp/official_fp16_20270101
LOGDIR=/home/bianbu/gemm-bench/exp/official_fp16_20270101/logs/final_3s_shortk \
  ./run_official_fp16.sh 3
```

- `logs/official_fp16/final_3s/progress.log`：

```text
OFFICIAL_FP16_SESSION session=1 rc=0 log=.../logs/final_3s_shortk/session_1.log json=.../session_1.json
OFFICIAL_FP16_SESSION session=2 rc=0 ...
OFFICIAL_FP16_SESSION session=3 rc=0 ...
OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T23:21:49
```

- `set_ai.log`：`OFFICIAL_FP16_SET_AI mask=8-15 ok=1 start=2027-01-01T23:19:24`、`CPU8_FREQ_KHZ=1800000`、`BIN_SHA256=eff8eee2...`、`LIB_SHA256=6bcfe4b5...`。
- 每 session `session_s.json/.log` 含 42 个打印 benchmark 用例：Scalar 8 + Ime2 8 + 自研 26（`self_m16n32_b_prefetch` 8 + `self_m16n32_b_pair` 8 + `self_m16n32_shortk_tcm` 8 + `self_m8n8_atom` 2）；每 session 42 条唯一 `TCM_AUDIT` case（日志重复打印，元组一致）；每 session 142 条 `SELF_VERIFY` 行（3 sessions 共 426 条，去重后 26 个唯一自研配置全 PASS）。
- 原始日志归档到贡献目录 `logs/official_fp16/final_3s/`（来自 K3 `logs/final_3s_shortk/`）；校验和见 `logs/official_fp16/SHA256SUMS`。

### 1.4 结果解析（官方打印值直取，不换算/不重算）

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results
```

输出：
- `results/official_fp16_raw.csv`：126 条原始结果行（3 sessions × 42 cases）；直接保存官方 Google Benchmark 控制台打印的 `time_printed`、`time_unit`、`gops_printed`、`iterations`、`raw_result_line` 及 JSON 对照字段；
- `results/official_fp16_summary.csv` / `official_fp16_summary.json` / `official_fp16_summary.md`：3-session 官方打印值中位数（`median_time_printed`、`median_gops_printed`）与每 session 原始打印字符串，主表列 `Time / GOPS (/s)`，无 speedup 列；42 个形状×epilogue×variant 汇总行；
- `results/official_fp16_tcm_audit_cases.csv`：42 条 case 级 TCM 审计（带 shape/epilogue/variant、requested/lhs/rhs/shared/path/fallback、occurrence 一致性）；
- `results/official_fp16_tcm_audit.csv`：8 条 shape×epilogue 级官方 Ime2 与自研一致性审计（全部 `all_official_ime2_and_self_match=true`）；
- `results/official_fp16_verify.csv`（426 条原始 `SELF_VERIFY`）、`official_fp16_verify_summary.csv`（26 条唯一配置，全部 PASS）。

### 1.5 官方 fp16 解析口径

- **主结果直接取官方打印值**：Time 保持官方 Google Benchmark 打印单位（本批均为 `ns`）与数值；GOPS 直接取官方打印的 `GOPS=<...>/s` counter；脚本不做 `2*M*N*K / time_ns` 重算、不做 ns→us 换算。
- **3-session 汇总**：仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值）；3 个 session 的逐条原始打印记录（含完整 `raw_result_line`）保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。
- 官方 harness 计时包含每次 benchmark invocation 的 spert launch/sync 开销并按 Google Benchmark 自动迭代次数摊薄，不修改官方计时语义；不与独立自写 benchmark 的纯循环计时混用。
- `TCM_AUDIT` 的 `case_tag` 由官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 都通过 `BenchInput.case_tag` 传入 `run_with_bench_inputs` 后打印，因此可按 `M,N,K,epilogue,variant` 精确核对实际 `shared_bytes/path/fallback` 一致。

### 1.6 官方宏派生 784 候选实验（负结果）

- 在官方仓库新增 `benchmarks/kernels/self_mmt4d_f16_m16n32_shortk_official_grid.cc`（直接 include 官方 `spe_mmt4d_asm.h`，复用官方 `MMT4D_FP16_M16N32K8_*` 宏，6 个导出函数：`p2b_m16n32_shortk_official_grid_{add,hp}`、`..._kc16_{add,hp}`、`..._kc16_ep_{add,hp}`），并在 `bench_mmt4d_f16f16.cc` 注册 3 个新变体（仅 784 调新函数，其余形状回落 prefetch；每变体 ADD/HP 各一个 `BENCHMARK`）。构建命令与 1.2 相同，最终实验二进制 SHA256 `89497b89481ebdb955f03698829adc2f326dc634495eac01c184d5ba3d35669d`，`libspert.so.1` SHA256 `6bcfe4b5...`。
- K3 目录 `/home/bianbu/gemm-bench/exp/official_fp16_grid_20270102`；runner `run_grid_final.sh`（与 `run_official_fp16.sh` 同规范：`flock board.lock`、`/proc/set_ai_thread` mask 8-15、`taskset -c 8`、`OMP_NUM_THREADS=1`、CPU8 1.8GHz；`--benchmark_filter='^(bench_mmt4d<Ime2Backend|bench_mmt4d_self_)'`，每 session 58 个打印用例）；3 sessions 均 `rc=0`（`set_ai.log`: `OFFICIAL_FP16_SET_AI mask=8-15 ok=1 start=2027-01-02T00:31:42`、`CPU8_FREQ_KHZ=1800000`；`progress.log` 3 sessions rc=0）。日志归档 `logs/official_fp16/experiment_official_macro_grid/final_3s/`，校验和见 `logs/official_fp16/SHA256SUMS`。
- 解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/experiment_official_macro_grid/final_3s --out-dir results/official_fp16_grid_experiment`；输出 174 条原始打印行、58 条汇总行、50 个唯一自研配置全 PASS、TCM 审计全部一致（784 官方与 6 自研变体均 `path=tcm shared_bytes=331776 fallback=none`）。
- 结论：3 个官方宏派生候选在 784 ADD/HP 均未稳定优于官方 Ime2（ADD 942593–952265 ns vs 官方 778901 ns；HP 1164381–1169662 ns vs 官方 905706 ns），负结果不替换主表；主表仍来自 `logs/official_fp16/final_3s/`（原最终二进制 `eff8eee2...`）。

### 1.7 官方实际指令流 fork 实验（负结果，已回退）

- 官方仓库新增实验源 `self_mmt4d_f16_m16n32_shortk_official_tile.cc`（直接调用官方 `_spe_hpgemm_impl_m16n32k8_bias_minmax` / `_hp_bias_minmax` 原样内联体，固定 49×16 外层循环），bench 注册 `self_m16n32_shortk_official_tile_loop` / `_aligned64` / `_nouter`；实验构建二进制 SHA256 `f28fffd66ce2304a31d0254df9c3c8ebb38883faf3668dff61da0a40b8eb9931`。
- K3 目录 `/home/bianbu/gemm-bench/exp/official_fp16_tile_20270102`，runner `run_tile_final.sh`，3 sessions 全 `rc=0`（每 session 82 个打印用例）；日志 `logs/official_fp16/experiment_official_tile_loop/final_3s/`，解析输出 `results/official_fp16_tile_loop_experiment/`（246 条原始打印行、82 条汇总、74/74 正确性 PASS、TCM 审计一致）。
- 784 结果：官方 Ime2 ADD 1016337 ns / HP 924644 ns；`..._tile_loop` ADD 1234607 ns / HP 1216680 ns；`..._aligned64` ADD 1237911 ns / HP 1223480 ns；`..._nouter` ADD 1179095 ns / HP 1156811 ns——均慢于官方 Ime2，负结果。
- 三项改动无收益，已从官方 fork 回退（HEAD 保持 `5398fea41156dfd9ea5f40f2b3493881cea0fa88`，正式 patch 不变）；实验源码与注册 diff 归档 `experiments/official_tile_loop/`、`patches/experiment_official_tile_loop.patch`。

## 2. 独立自写 benchmark 补充（fp16 补充 + fp32 唯一来源）

### 2.1 构建（VM）

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
SPINE_KERNEL_ROOT=/home/user/Doubao/chats/38462875178598402/official-spine-kernel \
OFFICIAL_BUILD=/home/user/Doubao/chats/38462875178598402/official-spine-kernel/build/rv64-gcc112 \
BUILD_ROOT=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work/self_bench_20270101/build_shortk_test \
bash scripts/build_self_bench.sh
```

- 只链接未修改的官方 `libspekernel.a`、`libspert.so.0.7.6` 和公开头文件；不编译、不修改官方 benchmark 文件。
- 最终产物：

```text
a8464b4737a626a0d6a4e48100d5ef600f7b4aad35e0f5e5304e097e19e42e18  self_bench
6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738  libspert.so.1
```

### 2.2 K3 运行与解析

- K3 目录 `/home/bianbu/gemm-bench/exp/self_bench_20270101`；最终运行（2027-01-01 23:22:03 → 23:32:59）：

```bash
cd /home/bianbu/gemm-bench/exp/self_bench_20270101
LOGDIR=$PWD/logs/final_3s3r_shortk ./run_self_bench.sh 3 3 all
```

- 原始日志归档 `logs/self_bench/final_3s3r/`（`session_1/2/3.log`、`set_ai.log`、`progress.log`），校验和 `logs/self_bench/SHA256SUMS`；每 session 282 条 TIMING（fp16 126 + fp32 156），3 sessions 共 846 条；每 session 60 条 VERIFY（3 sessions 共 180 条：162 PASS + 18 WARN；去重 60 个唯一配置：fp16 自研 26 PASS + fp32 26 PASS + fp16 official_scalar 2 PASS/6 WARN，无 FAIL）。
- `set_ai.log`：`SELF_BENCH_SET_AI mask=8-15 ok=1 start=2027-01-01T23:22:03`、`CPU8_FREQ_KHZ=1800000`、`BIN_SHA256=a8464b47...`、`LIB_SHA256=6bcfe4b5...`；`progress.log`：`SELF_BENCH_ALL_DONE rc=0 end=2027-01-01T23:32:59`。
- 解析：

```bash
python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results
```

- 输出 `results/self_timing_raw.csv`、`self_timing_summary.csv`、`self_fp16_summary.csv`、`self_fp32_summary.csv`、`self_verify.csv`、`self_verify_summary.csv`、`self_summary.json`、`self_summary.md`。

### 2.3 自写 benchmark 口径

- 3 sessions × 3 rounds，正反轮序；非零随机 packed 输入；先正确性对拍再计时；`CLOCK_MONOTONIC_RAW` 固定迭代；`warmup_iters=1`；`GOPS=2MNK/per_call_ns`；median 汇总。
- fp16 无 pack；fp32 自研 pack 计时外完成（`pack_timed=0`）；fp16 TCM copy 不计时（`tcm_copy_timed=0`）。
- fp32 官方基线为官方接口在 K3 上实际执行的 `scalar_fallback` 路径（日志 `vector_info=128 registered_vector_bytes=32` 不匹配）；不写成相对官方优化 RVV 内核的提升。
- 自写 benchmark 的 fp16 自研 4 候选（含 `self_m16n32_shortk_tcm`）覆盖 4 形状 × 2 epilogue；784 的短 K 新候选在官方 harness 3-session 打印值下未稳定胜出（ADD 858513 ns / 119.696，HP 1188688 ns / 86.4486；官方 Ime2 ADD 774394 ns / 132.698，HP 884549 ns / 116.173），按负结果报告，不替换主表最优。
