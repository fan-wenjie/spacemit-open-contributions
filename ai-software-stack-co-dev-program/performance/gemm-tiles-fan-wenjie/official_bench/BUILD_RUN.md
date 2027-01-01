# 构建与 K3 板端运行记录

> **归档说明（最新口径）**：本文件属于旧官方 benchmark 接入（含旧 fp32 official transb）归档，不是最终主路径/主结果。最终方案见根目录 `README.md`/`REPORT.md`：官方 benchmark 只用于 fp16（提交 `e43969c`），fp32 只使用独立自写 benchmark 结果；官方 fp32 benchmark 接入仅归档说明。


## 1. 源与工具链

- 官方源仓库：`https://github.com/spacemit-com/spine-kernel.git`，基线提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
- 工具链：`spacemit-toolchain-linux-glibc-x86_64-v1.1.2`（GCC 14.3.0）。
- 构建主机：Linux x86_64（VM），交叉编译 RISC-V 64 + RVV + Zfh/Zvfh。

## 2. 配置与构建（官方仓库内，源码树外 build）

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

- ASM 源使用 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d` 编译（见 `benchmarks/CMakeLists.txt`）。
- 产物：`build/rv64-gcc112/benchmarks/spine_bench`。
- 运行期依赖：`build/rv64-gcc112/_deps/spine-runtime-src/lib/libspert.so.0.7.6`（板端重命名/软链为 `libspert.so.1` 并放入 `LD_LIBRARY_PATH`）。
- 构建日志：`logs/build_spine_bench.log`。

## 3. K3 板端规范与运行方式

- 板端共享实验目录：`/home/bianbu/gemm-bench/exp/official_bench_20270101`。
- 持锁：`exec 9>/home/bianbu/gemm-bench/board.lock; flock -w 1800 9`；写入 `board.lock.owner` 并在退出时清理。
- 绑核锁频：`echo $$ > /proc/set_ai_thread` 确认 `Cpus_allowed_list` 含 `8-15`；`taskset -c 8`；实测 `cpu8 scaling_cur_freq=1800000`；`OMP_NUM_THREADS=1`。
- 单次运行命令：

```bash
cd /home/bianbu/gemm-bench/exp/official_bench_20270101
export OMP_NUM_THREADS=1
taskset -c 8 ./spine_bench \
  --benchmark_filter='^(bench_mmt4d<|bench_mmt4d_self_|bench_mmt4d_transb_f32_m8n16k128)' \
  --benchmark_color=false \
  --benchmark_out=<out.json> --benchmark_out_format=json \
  > <out.log> 2>&1
```

- 官方 harness 计时保持 Google Benchmark 默认 `real_time` 配置，不修改 `min_time`/`repetitions`/`iterations`；`GOPS` 计数器由官方代码设置。
- 最终同轮完整运行 1 个 session（单进程运行全部 112 个用例，全部正确性校验通过，无 skip），原始文件为 `logs/session_1.log` 与 `logs/session_1.json`；K3 板端目录为 `/home/bianbu/gemm-bench/exp/official_bench_20270101/logs/final_20270101_195415`。

## 4. 结果解析

```bash
python3 scripts/summarize_official.py logs results
```

- 解析 console 日志中 Google Benchmark 行与 `SELF_VERIFY` 行；GOPS 按 `2*M*N*K / time_ns` 重算，避免官方 fp32 大形状计数器负值问题。
- 输出：`results/summary.json`（单轮原始值汇总）、`results/fp16_results.csv`、`results/fp32_results.csv`、`results/verify.csv`、`results/fp16_summary.md`、`results/fp32_summary.md`。

## 5. 原始日志与校验

- 原始日志保存于 `logs/`：`session_1.log`、`session_1.json`、`set_ai.log`、`progress.log`、`build_spine_bench.log`。
- 校验和见 `logs/SHA256SUMS`。
