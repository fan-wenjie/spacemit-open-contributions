# 构建、部署、板端运行与结果解析记录（独立自写 benchmark）

## 1. 源、工具链与构建

- 官方上游：`https://github.com/spacemit-com/spine-kernel.git`，基线提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）；本地官方 clone：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`（未修改官方 benchmark 源码即可构建本独立 benchmark）。
- 交叉工具链：`/home/user/Doubao/chats/38462875178598402/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2`（GCC 14.3.0）。
- 编译选项：`-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d -O3 -DNDEBUG -fno-tree-vectorize -fno-tree-loop-vectorize`；宏 `-DSPINE_KERNEL_ENABLE_IME1 -DSPINE_KERNEL_ENABLE_IME2 -DSPINE_KERNEL_ENABLE_RVV`。
- 最终构建命令（VM，Linux x86_64）：

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
SPINE_KERNEL_ROOT=/home/user/Doubao/chats/38462875178598402/official-spine-kernel \
OFFICIAL_BUILD=/home/user/Doubao/chats/38462875178598402/official-spine-kernel/build/rv64-gcc112 \
BUILD_ROOT=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work/self_bench_20270101/build_final \
bash scripts/build_self_bench.sh
```

`scripts/build_self_bench.sh` 的行为：
1. 若未提供 `OFFICIAL_BUILD`，会用 CMake 配置/构建未修改官方 `spekernel` 静态库与 `libspert.so.0.7.6`；
2. 使用上述工具链编译 `bench/self_bench.cc` 和 `bench/asm/self_mmt4d_*.s`（fp16 ×3、fp32 ×2）；
3. 链接未修改官方 `libspekernel.a`、`libspert.so.0.7.6`、`-latomic -lrt -lpthread`，产出 `$BUILD_ROOT/self_bench` 与 `$BUILD_ROOT/libspert.so.1`。

最终构建产物校验（与 K3 板端实际运行一致）：

```text
b13b98474a56490cac15f631d0f9562c01297cea502bde93737da5053d2a4330  build_final/self_bench
6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738  build_final/libspert.so.1
```

- 源码/脚本校验和也记录在 `logs/self_bench/SHA256SUMS`；`bench/self_bench.cc` 未再做修改（最终二进制构建时间 21:11，晚于源码最后修改 21:10:53）。

## 2. K3 部署与运行

- K3 工作目录：`/home/bianbu/gemm-bench/exp/self_bench_20270101`。
- 已部署文件：`self_bench`（sha `b13b9847...`）、`libspert.so.1`（sha `6bcfe4b5...`）、`run_self_bench.sh`（与仓库 `scripts/run_self_bench.sh` 相同，sha `6674f33f...`）。
- 板端规范（由 `run_self_bench.sh` 执行并记录）：
  - `flock -w 1800` 锁定 `/home/bianbu/gemm-bench/board.lock`，写 `board.lock.owner`（退出清理）；
  - `echo $$ > /proc/set_ai_thread`，重复检查 `Cpus_allowed_list` 含 `8-15`，记录 `mask=8-15 ok=1`；
  - 记录 `CPU8_FREQ_KHZ=1800000`、二进制与库 SHA256 到 `set_ai.log`；
  - `OMP_NUM_THREADS=1`；每个 session 用 `taskset -c 8 ./self_bench --session <s> --rounds 3 --filter all`。
- 最终 3 sessions × 3 rounds 全形状运行命令（tmux `selfbench`，2027-01-01 21:11:04 启动）：

```bash
cd /home/bianbu/gemm-bench/exp/self_bench_20270101
LOGDIR=$PWD/logs/final_3s3r ./run_self_bench.sh 3 3 all > logs/final_3s3r.out 2>&1
```

- 结束状态（`logs/final_3s3r/progress.log`）：

```text
SESSION 1 rc=0 log=/home/bianbu/gemm-bench/exp/self_bench_20270101/logs/final_3s3r/session_1.log
SESSION 2 rc=0 log=/home/bianbu/gemm-bench/exp/self_bench_20270101/logs/final_3s3r/session_2.log
SESSION 3 rc=0 log=/home/bianbu/gemm-bench/exp/self_bench_20270101/logs/final_3s3r/session_3.log
SELF_BENCH_ALL_DONE rc=0 end=2027-01-01T21:22:31
```

- 每个 session 258 条 TIMING（fp16 102 + fp32 156），3 sessions 共 774 条；每个 session 52 条 VERIFY（共 156 条，52 个唯一配置，46 PASS + 6 WARN，0 FAIL）。原始日志归档到 `logs/self_bench/final_3s3r/`：
  - `session_1.log` sha256 `c9d2ed1c663ad07e0519d44adcb89ef19caca6069b1f2d6bd703f16213822a68`
  - `session_2.log` sha256 `2d20840f7dc21a3c311cacb4be7ce712fc426090120c74b7b1024a5e474283e5`
  - `session_3.log` sha256 `d259659d22edd1525e3adf9650d00c088c21b4c2caaf5ac50f1ce014bfa62216`
  - `set_ai.log` sha256 `5d85a23a7afe61877322f4238992c6dc5c1e656ea00d3c1a0f1100af43d08ce5`
  - `progress.log` sha256 `6fdf9e3e84cffe6bb9cd48df29917c29c00f62728bd9b9143378050af076e294`

## 3. 结果解析

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results
```

输出：
- `results/self_timing_raw.csv`：774 条原始 TIMING 行（`session/round/order/group/M/N/K/epilogue/variant/role/path/pack_timed/tcm_copy_timed/warmup_iters/iters/total_ns/per_call_ns/per_call_us/gops`）；
- `results/self_timing_summary.csv`：按 `(group, M, N, K, epilogue, variant)` 汇总 9 个样本的 `median_total_ns/median_per_call_ns/median_per_call_us/median_gops/min_gops/max_gops`；
- `results/self_fp16_summary.csv`、`results/self_fp32_summary.csv`：README 表 1/表 2 的数据源；
- `results/self_verify.csv`（156 条原始 VERIFY）、`results/self_verify_summary.csv`（52 条唯一配置，`bad_max/max_abs_max/worst_status/sessions`）；
- `results/self_summary.json`、`results/self_summary.md`（自动生成摘要与表）。

## 4. 复现口径要点

- 编译目标只需未修改的官方 `libspekernel.a`、`libspert.so` 和公开头文件；不编译、不修改官方 benchmark 文件。
- 要复现性能主表，保持 `bench/self_bench.cc` 与 `bench/asm/*.s` 源码哈希一致（见 `logs/self_bench/SHA256SUMS`），在 K3 上按上面命令重新运行 3 sessions × 3 rounds，并用同一解析脚本生成结果（任何新运行会因板端状态产生正常测量波动，主表数值对应归档的 `final_3s3r` 日志）。
- `official_bench/` 下为上一轮修改官方 benchmark 文件的归档记录，其构建/运行命令见 `official_bench/BUILD_RUN.md`，与本独立 benchmark 命令不混用。
