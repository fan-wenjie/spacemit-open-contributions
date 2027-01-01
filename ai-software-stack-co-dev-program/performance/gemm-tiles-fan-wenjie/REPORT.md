# 报告：独立自写 benchmark 覆盖 SpineKernel 官方 30 形状并同轮对比自研 GEMM 微内核

## 1. 目标、依据与范围

- 官方依据：全新克隆的官方上游 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，基线上游 `https://github.com/spacemit-com/spine-kernel.git`，HEAD `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
- 本轮主方案：在贡献目录内新增独立、可复现的自写 benchmark `bench/self_bench.cc` 与构建/运行/解析脚本，**不修改官方 benchmark 源文件即可独立构建运行**，只链接未修改的官方 `libspekernel.a` 和公开头文件；基准复用原 PR #12 的 fork/贡献仓库上下文。
- 覆盖范围（官方 30 个形状，不 skip）：
  - **fp16**：官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 的全部 4 个形状 × 2 种 epilogue（`ADD_BIAS_MINMAXCLIP`、`HP_ADD_BIAS_MINMAXCLIP`），共 8 个形状×epilogue 组合：
    - `8×8×128`（官方 `AInTCM=0, BInTCM=0`）
    - `784×512×128`（官方 `AInTCM=1, BInTCM=1`）
    - `208×128×1152`（官方 `AInTCM=1, BInTCM=1`）
    - `1472×64×256`（官方 `AInTCM=1, BInTCM=1`）
    - 保持官方 16×32×8 宏块；官方 `official_scalar`、`official_ime2` 与原注册/对比语义；自研 `self_wide4`、`self_v1` 覆盖全部 4 形状×2 epilogue，`self_s8c4` 覆盖 8×8×128×2 epilogue（与归档官方 benchmark 接入覆盖一致）。
  - **fp32**：官方 `benchmarks/kernels/bench_mmt4d_transb.cc` 的全部 26 个形状，固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 布局语义：
    - 4 个小形状走 `f32s_small`：`8×16×128`、`8×16×256`、`8×16×384`、`8×16×512`；
    - 其余 22 个走 `lm2c_blocked`：`8×128×128`、`8×256×128`、`8×384×128`、`8×512×128`、`8×640×128`、`8×768×128`、`8×896×128`、`8×1024×128`、`8×64×256`、`8×128×256`、`8×256×256`、`8×384×256`、`8×512×256`、`1024×1024×128`、`1024×1024×256`、`1024×1024×512`、`1024×1024×1024`、`512×2048×128`、`512×2048×256`、`512×2048×512`、`512×2048×1024`、`256×2048×2048`（与官方 `gemm_cases` 顺序一致）。
  - 官方 `bench_mmt4d_quantize*.cc`、`bench_mmt4d_repack*.cc` 属于 int8/int4 量化/repack 路径，不在本轮 fp16→fp16 / fp32→fp32 的 30 个形状范围；其官方配置审计保留在 `official_bench/OFFICIAL_SHAPES.md`。

## 2. 独立 benchmark 设计（严格对齐比赛规则）

### 2.1 同进程同轮交替、同 shape/config/输入/精度/线程

- 每次运行一个 session 一个进程，顺序跑完 fp16 与 fp32 全部形状；每个形状内官方与自研在同一轮交替调用，`order=forward/reverse` 随 round 与 session 交替（`forward = ((r + (session - 1)) % 2 == 0)`）。
- 输入：确定性非零随机 packed 输入（`seed=deterministic_nonzero_random`，范围 [-1,1] 并剔除接近 0 的值）；正确性校验与计时使用**同一份输入**，官方与自研共享同一输入和同一输出布局。
- 线程/频率/锁：K3 板端持 `/home/bianbu/gemm-bench/board.lock`（`flock`）；写入 `board.lock.owner`，退出清理；`echo $$ > /proc/set_ai_thread` 后核对 `Cpus_allowed_list: 8-15`（`mask=8-15 ok=1`）；`taskset -c 8`；记录 CPU8 `scaling_cur_freq=1800000`；`OMP_NUM_THREADS=1`；单核单线程执行。

### 2.2 先正确性、后计时；正确性口径

- fp16：先调用官方 Ime2 参考实现与各候选（`official_scalar` 仅额外对照，不参与候选门控；`self_wide4`、`self_v1`、`self_s8c4` 为候选），对完整输出逐元素比较 bit 表示，输出 `exact_bits=... bad=... max_abs=... status=PASS|WARN|FAIL`；自研候选必须 `exact_bits == total && bad == 0` 才 PASS，任一候选失败则本 session 非零退出。
- fp32：先调用官方接口返回的参考实现与 `self_fp32`（分派 `f32s_small` / `lm2c_blocked`），在官方 blocked 8×16 输出布局上逐元素比较，输出 `exact_bits`、`bad`（`|self-ref| > 1e-4` 计数）、`max_abs`、`tol=1e-4`、`status`；`bad == 0` 才 PASS。
- 只有全部形状正确性校验通过后，才对同一形状执行预热与计时；原始 `VERIFY` 输出完整保留在 `logs/self_bench/final_3s3r/session_*.log`。

### 2.3 计时、预热、汇总与 pack/TCM 口径

- 预热：每个形状每个变体每 session 预热 1 次（`warmup_iters=1 warmup_scope=session`），官方与自研相同。
- 计时：`CLOCK_MONOTONIC_RAW`；每形状固定迭代次数（`iters`），每个变体在同一进程、同一轮内计时相同次数；`total_ns` 为计时循环原始耗时，`per_call_ns = total_ns/iters`，`per_call_us = per_call_ns/1000`，`GOPS = 2*M*N*K/per_call_ns`。
- 迭代次数：fp16 8×8×128 为 2048 次（每次样本 ~0.4–24 us 级别）；fp16 其余 3 个形状与 fp32 大形状为 1 次（`iters=1`）；fp32 小/中形状 2–64 次（与 `bench/self_bench.cc` 中 `kF32Shapes` 表一致），所有变体同 shape 使用相同 `iters`。
- 汇总：3 个独立 session × 3 rounds = 每个变体每个 (shape, epilogue) 9 个原始样本；主表取 9 个样本的 **median**（pooled median），`self_timing_raw.csv` 保留每一条原始记录，`self_timing_summary.csv` 保留 `median/min/max` 与样本数。`GOPS` 由 `2MNK/per_call_ns` 计算；`median_gops` 为样本 GOPS 的中位数。
- **pack 是否计时**：fp16 无额外 pack；fp32 自研 pack（`f32s_small` 的 A/B pack、`lm2c_blocked` 的 B 64 列重排）在每个 shape 同轮计时外一次性完成，日志明确 `PACK ... pack_timed=0 pack_scope=same_round_outside_timer`，不计入耗时与 GOPS。官方路径直接使用官方 packed 输入布局，无额外 pack。
- **TCM copy 是否计时**：不计时（`tcm_copy_timed=0`）。fp16 镜像官方 `bench_util.cc` 语义：`AInTCM/BInTCM` 为真时申请 shared bytes 并在计时前拷贝 A/B 到 TCM；若 shared 分配失败（或 stream/backend/alloc 返回空），按官方语义回退到 DRAM 指针执行；本次最终日志的 `TCM_ALLOC` 记录：
  - 8×8×128：`requested_bytes=0 shared_bytes=0 fallback=none`；
  - 784×512×128：`requested_bytes=331776 shared_bytes=331776 fallback=none`（A/B 实际在 TCM）；
  - 208×128×1152：`requested_bytes=774144 shared_bytes=0 fallback=dram`；
  - 1472×64×256：`requested_bytes=786432 shared_bytes=0 fallback=dram`。
- 公平性：上述 alloc 失败回退与官方 benchmark 对 shared 申请失败的处理一致；同一形状官方与自研在同一输入/同一内存路径下同轮计时。

## 3. 正确性结果（3 sessions 全部保留）

| 类别 | 唯一配置 | 3 sessions 原始行 | 结果 |
| --- | ---: | ---: | --- |
| fp16 自研候选（wide4/v1 全 8 组合 + s8c4 2 组合） | 18 | 54 | 全部 PASS；`exact_bits == total`，`bad=0`，`max_abs=0`（与官方 Ime2 逐位一致） |
| fp16 official_scalar（额外官方基线） | 8 | 24 | 8×8×128（ADD/HP）PASS；784×512×128、208×128×1152、1472×64×256 各 ADD/HP 共 6 配置 WARN |
| fp32 self_fp32 | 26 | 78 | 26/26 PASS；`bad=0`；最大 `max_abs=2.098e-05 ≤ 1e-4`（22 个 lm2c 形状逐位一致） |
| 合计 | 52 | 156 | 138 行 PASS、18 行 WARN、0 行 FAIL；无 skip、无 ERROR |

- fp16 自研候选逐位结果示例（每 session 相同）：8×8×128 为 64/64；784×512×128 为 401408/401408；208×128×1152 为 26624/26624；1472×64×256 为 94208/94208；全部 `bad=0 max_abs=0`。
- `official_scalar` WARN 的原始数值（每个 session 重复一致）：
  - 784×512×128 ADD/HP：`exact_bits=401055/401408 bad=353 max_abs=0.0078125`；
  - 208×128×1152 ADD/HP：`exact_bits=26532/26624 bad=92 max_abs=0.015625`；
  - 1472×64×256 ADD/HP：`exact_bits=94112/94208 bad=96 max_abs=0.0078125`。
  这是官方 Scalar 路径与官方 Ime2 路径在非零随机输入下的数值差异，仅作额外官方基线保留，不作为自研候选失败，也不影响 `official_ime2` 主基线。
- fp32：22 个 `lm2c_blocked` 形状全部 `exact_bits=total, bad=0, max_abs=0`；4 个 `f32s_small` 形状 `exact_bits` 分别为 9/128、16/128、6/128、13/128，`bad=0`，`max_abs` 范围 3.815e-06–2.098e-05，全部在 `tol=1e-4` 内 PASS。

## 4. 同轮性能结果与分析

### 4.1 fp16（官方 4 形状 × 2 epilogue）

数据见 `README.md` 表 1 与 `results/self_fp16_summary.csv`；以下为 median per-call：

- **8×8×128**：官方 Ime2 ADD 0.786 us / 20.85 GOPS、HP 1.183 us / 13.85 GOPS；`self_wide4` 0.457/0.575 us（35.83/28.50 GOPS，1.719×/2.058×）；`self_v1` 0.470/0.498 us（34.86/32.92 GOPS，1.672×/2.377×）；`self_s8c4` 0.198/0.195 us（82.87/83.96 GOPS，3.974×/6.063×）。官方 Scalar 24.132/24.225 us（约 0.68 GOPS）。
- **784×512×128**（A/B in TCM，无 fallback）：官方 Ime2 ADD 560.708 us / 183.27 GOPS、HP 573.708 us / 179.12 GOPS；ADD `self_wide4` 538.125 us / 190.96 GOPS（1.042×）、`self_v1` 537.166 us / 191.30 GOPS（1.044×）；HP `self_v1` 298.458 us / 344.30 GOPS（1.922×），`self_wide4` 575.584 us / 178.53 GOPS（**0.997×**，与官方 Ime2 基本持平、略低 0.3%，如实保留不删除）。官方 Scalar 约 585 ms / 0.18 GOPS。
- **208×128×1152**（TCM 申请失败，按官方语义回退 DRAM）：官方 Ime2 ADD/HP 201.542/200.584 us（304.36/305.82 GOPS）；`self_wide4` 131.292/131.125 us（467.22/467.81 GOPS，1.535×/1.530×）；`self_v1` 154.417/154.416 us（397.25 GOPS，1.305×/1.299×）。官方 Scalar 约 190.5 ms / 0.32 GOPS。
- **1472×64×256**（TCM 申请失败，回退 DRAM）：官方 Ime2 ADD/HP 213.875/188.542 us（225.53/255.83 GOPS）；`self_wide4` 141.458/188.708 us（340.98/255.60 GOPS，1.512×/0.999×）；`self_v1` 193.916/151.125 us（248.74/319.17 GOPS，1.103×/1.248×）。官方 Scalar 约 141.7 ms / 0.34 GOPS。
- **稳健性说明**：774 条 TIMING 中有 7 条 fp16 大形状（`iters=1`）样本出现 4.2–4.6 ms 的瞬态长尾（相对同配置 median 约 8–30×），同时影响官方与自研（如官方 Ime2 与自研 v1/wide4 均出现过），判定为单次采样瞬态抖动；主表采用 9 样本 median 以抗离群值，全部原始值与离群值保留在 `results/self_timing_raw.csv` 与原始日志中，未丢弃任何样本。
- 与归档官方 benchmark 接入（`official_bench/`）的关系：归档目录中旧数字来自上一轮修改官方 benchmark 后由 Google Benchmark 计时、官方零/全 1 输入、单 session 的独立 harness，且旧文 `official_rvv` 实际同样是 K3 上的 scalar/fallback 路径；两套 harness 的计时实现与输入不同，**不直接混用**，本报告主表全部来自本轮独立 benchmark 同轮 3×3 样本 median。

### 4.2 fp32（官方 26 形状；官方基线 = 官方接口在 K3 上实际执行的 scalar/fallback 路径）

- **口径**：独立 benchmark 启动时打印并核对：
  `DISPATCH group=fp32 backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。
  K3 上实测 `__riscv_vlenb()=128`，与官方 32B 向量注册不匹配，`sk::rvv::get_spe_mmt4d_function_v2` 返回空，官方统一入口 `get_spe_mmt4d_function_v2` 返回 scalar 非空实现。因此下文对比对象是**官方接口在 K3 上实际执行的 scalar/fallback 路径**，不是官方优化 RVV 内核；旧归档文档中“相对 official_rvv 60.70×–169.39×”已在该目录顶部加注纠正。
- 26/26 形状同轮实测（median，完整表见 `README.md` 表 2 与 `results/self_fp32_summary.csv`）：
  - 官方 fallback 基线：median 0.2154–0.2688 GOPS（原始单样本 0.2126–0.2698 GOPS；与官方接口在该 K3 上回退 scalar 的吞吐一致）；
  - 自研 `self_fp32`：17.56–37.38 GOPS（median；原始样本范围 17.27–37.71 GOPS）；相对官方 fallback 路径 65.32×–173.51×；
  - 最低：`8×16×256` 17.56 GOPS（65.32×）；最高：`512×2048×512` 37.38 GOPS（173.51×）；大形状 `1024×1024×1024` 36.46 GOPS（163.60×）、`256×2048×2048` 37.26 GOPS（147.62×）；
  - 4 个 `f32s_small` 形状（N=16）为 17.56–19.07 GOPS（65.32×–81.28×）；22 个 `lm2c_blocked` 形状为 32.26–37.38 GOPS（121.01×–173.51×）。
- **pack 不参与计时**：`PACK ... pack_timed=0 pack_scope=same_round_outside_timer`；官方输入布局为官方 blocked packed 布局，自研仅做计时外重排，未把 pack 成本计入或隐藏到官方一侧。

## 5. 复现、原始日志与构建证据

- 完整工具链/构建/部署/运行/解析命令见 `BUILD_RUN.md`；关键摘要：
  - 构建主机：VM（Linux x86_64），工具链 `spacemit-toolchain-linux-glibc-x86_64-v1.1.2`（GCC 14.3.0）；`march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`，`mabi=lp64d`；
  - 构建命令：`SPINE_KERNEL_ROOT=.../official-spine-kernel OFFICIAL_BUILD=.../official-spine-kernel/build/rv64-gcc112 BUILD_ROOT=.../self_bench_20270101/build_final bash scripts/build_self_bench.sh`；
  - 最终二进制：`self_bench` SHA256 `b13b98474a56490cac15f631d0f9562c01297cea502bde93737da5053d2a4330`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`；
  - 板端运行：`cd /home/bianbu/gemm-bench/exp/self_bench_20270101 && LOGDIR=$PWD/logs/final_3s3r ./run_self_bench.sh 3 3 all`（tmux `selfbench`，2027-01-01 21:11:04 → 21:22:31，三个 session 均 rc=0，`SELF_BENCH_ALL_DONE rc=0`）；
  - 解析：`python3 scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results`；
  - 原始日志：`logs/self_bench/final_3s3r/session_1.log`（sha256 `c9d2ed1c...`）、`session_2.log`（`2d20840f...`）、`session_3.log`（`d259659d...`）、`set_ai.log`（`5d85a23a...`）、`progress.log`（`6fdf9e3e...`）；完整校验和见 `logs/self_bench/SHA256SUMS`。
- 覆盖核对：每 session 258 条 TIMING：fp16 为 `8×8×128 2 epilogue × 3 rounds × 5 变体 = 30` 加其余 3 形状 `3 形状 × 2 epilogue × 3 rounds × 4 变体 = 72`，共 102 条；fp32 为 `26 形状 × 2 变体 × 3 rounds = 156` 条；合计每 session 258 条，3 sessions 共 774 条。fp16 8/8 形状×epilogue 组合、fp32 26/26 形状全部覆盖，无 skip。
- 结果文件：`results/self_timing_raw.csv`、`self_timing_summary.csv`、`self_fp16_summary.csv`、`self_fp32_summary.csv`、`self_verify.csv`、`self_verify_summary.csv`、`self_summary.json`、`self_summary.md`。

## 6. 限制与说明

- 官方 benchmark 接入方案（修改官方 `bench_mmt4d_f16f16.cc` / `bench_mmt4d_transb.cc` 与官方 `benchmarks/CMakeLists.txt`）保留在 `official_bench/` 作为参考/补充，并保留官方 fork `fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie` 的提交（`11aafae`、`cb6fa08`、`bfcc6ae`）可追溯；主表完全由本轮独立 benchmark 产生。
- 大形状 `iters=1` 的单样本长尾已如实保留并通过 3×3=9 样本 median 汇总；若需更低方差可增大 session/round 数，但本轮已满足 ≥3 独立 session、多 rounds、正反轮序要求且全部样本可核验。
- fp16 TCM 分配行为严格镜像官方 `bench_util.cc`：208×128×1152 与 1472×64×256 在 K3 上申请 shared 失败而回退 DRAM（`fallback=dram`），784×512×128 成功使用 TCM（`fallback=none`），8×8×128 无 TCM；这些均记录在原始日志 `TCM_ALLOC` 行中。
- 性能结论仅限 K3 A100 单核 1.8 GHz、`OMP_NUM_THREADS=1`、本轮独立 benchmark 的固定迭代计时口径；不将 fp32 相对官方 fallback 的加速比表述为相对官方优化 RVV 内核的加速比。
- 提交不含任何令牌/凭证；本次工作使用 LLM 辅助代码、脚本和中文文档整理，全部数字由脚本从 K3 原始日志解析生成。
