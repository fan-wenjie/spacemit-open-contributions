# 报告：SpineKernel 官方 benchmark 接入自研 GEMM 微内核（fp16 / fp32，归档参考）

> **归档说明与口径纠正**：本报告是上一轮“直接修改官方 benchmark 文件”方案（含旧 fp32 official transb 接入）的参考归档，**不是最终主路径/主结果**；最终方案以仓库根目录 `README.md` / `REPORT.md` 为准：官方 benchmark 只用于 fp16（当前官方提交 `e43969c`，patch `patches/official_fp16_self_mmt4d.patch`），fp32 只使用独立自写 benchmark 结果，官方 fp32 benchmark 接入仅在本归档中作历史说明。旧报告中 `official_rvv` 在 K3 上实际执行的是官方接口的 **scalar/fallback 路径**（K3 实测 `__riscv_vlenb()=128` 与官方 32B 向量注册不匹配，RVV factory 为空），旧文“相对 official_rvv 的加速”应理解为相对该 fallback 路径，不能写成相对官方优化 RVV 内核的百倍提升；本归档旧表与最终主表不可混用。

## 1. 范围与依据

- 依据仓库：全新克隆的官方上游 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，HEAD `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31），`origin=https://github.com/spacemit-com/spine-kernel.git`。
- 本轮只接入两个 fp16/fp32 目标 benchmark，覆盖其**全部官方形状/配置，不 skip**：
  - fp16 `benchmarks/kernels/bench_mmt4d_f16f16.cc`：官方 4 形状（8×8×128、784×512×128、208×128×1152、1472×64×256）× 2 epilogue（ADD/HP ADD）×（官方 Scalar/Ime2 + 自研 wide4/v1；8×8×128 另含自研 s8c4）；
  - fp32 `benchmarks/kernels/bench_mmt4d_transb.cc`：官方 26 形状 ×（官方 Scalar/Rvv + 自研 dispatcher）。
- 其余官方 mmt4d 相关 benchmark（`bench_mmt4d_quantize*.cc`、`bench_mmt4d_repack*.cc`）属于 int8/int4 量化/repack 路径，不属本轮 fp16→fp16 / fp32→fp32 接入目标，保持官方原样；其形状/配置清单已审计并记录在 `OFFICIAL_SHAPES.md`。
- 未修改官方默认内核、官方根 `README.md` 或原有 benchmark 形状清单；所有接入改动集中在 `benchmarks/CMakeLists.txt`、`benchmarks/kernels/bench_mmt4d_f16f16.cc`、`benchmarks/kernels/bench_mmt4d_transb.cc` 及新增自研 `.s` 文件。官方仓库保持可追溯（从上游 commit 拉出本地分支）。

## 2. 官方 benchmark 语义保留

### 2.1 fp16 `bench_mmt4d_f16f16.cc`

- 保留官方 `bench_mmt4d<Backend, lhs, rhs, out, epilogue>` 原函数、4 形状 `scalar_mmt4d_cases`、`MB=16/NB=32/KB=8`、`AInTCM/BInTCM`、`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` / `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP` 与官方 `ScalarBackend`/`Ime2Backend` 注册。
- 官方输入生成：`lhs/rhs/out/bias` 全零；`lhs_stride/rhs_stride/out_stride` 与官方 packed 布局一致（A `Tile2D<16,8>`、B `Tile2D<32,8>`、Out dense `Tile2D<1,1>`）。
- 自研 benchmark 复用官方 `run_with_bench_inputs(state, {lhs,AInTCM}, {rhs,BInTCM}, run)` 执行 TCM/shared buffer 拷贝；计时前用 `generateRandomNumbers<float>(-2,2,...)` 生成非零 packed 输入，对官方 Ime2 参考实现与自研实现做逐元素比较，打印 `SELF_VERIFY fp16 ... exact_bits=... bad=... max_abs=... status=PASS|FAIL`；随后恢复官方零输入，执行一次 warmup + `for (auto _ : state)` 计时；GOPS counter 公式与官方相同：`iterations * M*N*K*2 / 1e9`（kIsRate）。
- 自研 `wide4` / `v1` 按官方 16×32×8 tile 循环调用 `p2b_ime2_wide4` / `p2b_ime2_v1`，覆盖全部 4 个官方形状 × 2 epilogue；`s8c4` 针对官方 8×8×128 场景从官方 packed A/B 中提取 8×8 compact 排布后调用 `p2b_s8c4`，覆盖 2 个 epilogue。官方所有 16 个原用例与自研 18 个用例同轮运行，共 34 个 fp16 用例。

### 2.2 fp32 `bench_mmt4d_transb.cc`

- 保留官方 `bench_mmt4d_transb_f32_m8n16k128<Backend>` 原函数、26 形状 `gemm_cases`、固定 `mb=8, nb=16, kb=8`、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / Out blocked `Tile2D<8,16>`、官方 `ScalarBackend`/`RvvBackend` 注册、官方全 1 输入与计时方式。
- **官方 benchmark 最小 bugfix**：原始 `rhs_stride[0] = nc*nb*kb*sizeof(float)` 与 RHS 实际 packed 布局 `[nc][kc][kb][nb]` 及 wrapper 的 canonical stride 判断（`rhs_stride[0] == kc * rhs_type::tile_bytes`）不一致；当 `nc > kc`（例如 1024×1024×128 的 nc=64、kc=16）按 `nc` 步长读第 ni 个 N panel 会越界。本提交仅将该行修正为 `kc*nb*kb*sizeof(float)` 并加注释；官方 Scalar/Rvv 与自研结果均在同一修正后的布局、同一进程同一轮测得。最终报告与结果表明确区分“官方原有用例（修复该 stride 后）”与“自研接入用例”。
- 官方原 benchmark 无正确性校验；自研 benchmark 在不改变计时输入/布局语义前提下，先以非零随机输入对官方 Rvv 参考实现做对拍，打印 `SELF_VERIFY fp32 variant=lm2c|f32s_small M=... N=... K=... exact_bits=... bad=... max_abs=... tol=1e-4 status=PASS|FAIL`，容差为 `max_abs <= 1e-4`（`bad=0` 判定）；随后用官方全 1 输入重新 pack，按官方一次 warmup + Google Benchmark 循环计时（pack 在计时循环外一次性完成）。
- 自研分派：`N % 64 == 0` 的 22 个官方形状走 `k_fp32_m8n64_lm2c_blocked`（官方 `[nc][kc][kb][nb]` RHS 重排为 `[n64][kc][8k][64n]`，A 直接使用官方 `[mc][kc][8m][8k]`，输出按官方 blocked 8×16 基址写入）；其余 4 个官方 N=16 形状（8×16×128/256/384/512）走 `k_f32_small_m8n8`（每个官方 8×16 block 调两次，写两半 8×8）。26 个官方形状全部命中，无 skip，无异常形状路径触发。
- 官方 fp32 `GOPS` counter 在部分大形状输出负值（counter 原样 `uint64_t(iterations) * M*N*K*2 / 1e9` 结果异常），结果表与报告统一按 `GOPS = 2*M*N*K / real_time_ns` 重算；原始 counter 字符串保留在原始日志中。

## 3. 正确性结果

- 自验配置总数 44（fp16 18 + fp32 26），全部 PASS：`results/verify.csv`、`results/summary.json.verify`。
- 原始日志 `logs/session_1.log` 中共 226 条 `SELF_VERIFY` 行（Google Benchmark 对部分用例多次调用 benchmark 函数进行重复校验），全部 `status=PASS`，0 条 `status=FAIL`，0 条 `ERROR OCCURRED`；112 个 benchmark 结果 key 全部齐全（fp16 34 + fp32 78）。
- fp16：所有自验配置 `bad=0 max_abs=0`，`exact_bits == total`（例如 8×8×128=64/64、208×128×1152=26624/26624、784×512×128=401408/401408、1472×64×256=188416/188416）。
- fp32：所有配置 `bad=0`，最大 `max_abs = 8.392e-05 <= 1e-4`；`lm2c` 路径绝大多数配置逐位一致（`exact_bits == total`），个别大形状/取值下出现 ≤1e-4 的浮点累加顺序差异；`f32s_small` 路径在 1e-4 容差内通过。TCM/无 TCM、官方零输入计时路径均正常运行。

## 4. 同轮性能结果（K3 A100 单核，1.8 GHz）

环境与规范：K3 板端 `taskset -c 8`，`/proc/set_ai_thread` 返回 `Cpus_allowed_list: 8-15`，`scaling_cur_freq=1800000`，`OMP_NUM_THREADS=1`；运行期间持有 `/home/bianbu/gemm-bench/board.lock`，`set_ai.log` 记录二进制 sha256 `52ef77e3...` 与 libspert sha256 `6bcfe4b5...`。单轮完整运行全部 112 个用例，原始日志 `logs/session_1.log`（58,973 B）与 Google Benchmark JSON `logs/session_1.json`（65,559 B）。

- **fp16 完整表**见 `results/fp16_summary.md`（同时嵌入 `README.md`）。关键汇总：
  - 官方 Scalar：约 0.175–0.346 GOPS；官方 Ime2：8×8×128 约 7.78/7.77 GOPS，3 个 TCM 形状 ADD 为 65.99–120.32 GOPS、HP 为 66.22–110.98 GOPS。
  - 自研 `self_v1`：8×8×128 为 21.11/21.39 GOPS（ADD/HP），208×128×1152 为 213.17/212.10 GOPS，1472×64×256 为 114.36/111.46 GOPS，784×512×128 为 91.52/91.55 GOPS；`self_wide4` 类似（8×8×128 18.43/18.77，208×128×1152 175.40/171.77，1472×64×256 105.02/104.63，784×512×128 90.75/91.35）。
  - `self_s8c4` 仅覆盖官方 8×8×128：ADD 40.76 GOPS、HP 41.80 GOPS，相对官方 Ime2（7.78/7.77 GOPS）约 5.24×/5.38×。
  - **如实披露**：官方形状 784×512×128 上自研 wide4/v1 低于官方 Ime2（ADD 约 91 vs 120 GOPS，HP 约 91 vs 111 GOPS），其余 3 个形状自研更快；没有为追求好看而删除该官方形状或挑形状。
- **fp32 完整表**见 `results/fp32_summary.md`（同时嵌入 `README.md`）。关键汇总：
  - 官方 Scalar/Rvv 26 个形状实测均为约 0.213–0.270 GOPS（官方 benchmark 原有结果，修复 `rhs_stride[0]` 后同轮结果仅列在 `official_*` 列，不与自研接入结果混淆）。
  - 自研 `self_fp32` 26 个形状全部加速，吞吐 16.27–37.74 GOPS，相对 official_rvv 为 60.70×–169.39×，相对 official_scalar 为 60.72×–168.42×；最低 8×16×128（16.27 GOPS，60.70×），最高 256×2048×2048（37.74 GOPS，156.91×）与 512×2048×1024（37.13 GOPS，169.39×）等大形状。
- 官方基准原有结果（`official_scalar`/`official_ime2`/`official_rvv`）与自研接入结果（`self_*`）在 CSV/Markdown/README 中严格分列，原始日志逐行保留。
- 关于重复性：本轮为单轮完整运行（112 个用例在同一进程同一 harness 下全部执行，校验与计时均无跳过）；未使用此前自选形状的旧数据，所有数值均来自本轮官方 benchmark 原始输出。

## 5. 构建/运行与证据文件

- 完整构建命令、工具链路径、K3 板锁/绑核/锁频命令见 `BUILD_RUN.md`。
- 原始日志与校验：
  - `logs/session_1.log` sha256 `ad77b4cf28dfffd30db18628900b17a984bcf1a52d704202c51f7e05a3c5f19c`（console 输出含 `FINAL_SESSION_START/DONE rc=0`、`SELF_VERIFY` 与 112 条 benchmark 行）
  - `logs/session_1.json` sha256 `09525fce6716f8b165defb6589ac499967e85e8bc7ed534ae107b36908437105`（Google Benchmark JSON）
  - `logs/set_ai.log` sha256 `0a977e69e0a06ecfc8b3492c0ff2fa7c4b82d1dd9cc914e7e9a9c36143d4e4d6`（绑核/频率/二进制 sha256）
  - `logs/progress.log`（session 完成记录）
  - `logs/build_spine_bench.log` sha256 `5437b349612ddc873fc5204690bcead645ebd0b5f233d80d646679fb3b784b89`（最终源码构建日志，EXIT 0）
- 结果文件：`results/summary.json`（112 keys、44 verify）、`results/fp16_results.csv`、`results/fp32_results.csv`、`results/verify.csv`、`results/fp16_summary.md`、`results/fp32_summary.md`。
- 脚本：`scripts/summarize_official.py`（解析原始日志/校验/重算 GOPS）、`scripts/build_tables.py`（生成 CSV/Markdown 表）。

## 6. 说明与限制

- 官方 `bench_mmt4d_transb.cc` 的 `rhs_stride[0]` 是上游代码 bug；本提交保留最小修复并在代码/文档中显式标注，便于评审区分“官方基准修复后的 baseline”与“自研接入结果”。
- 官方原 fp16/fp32 benchmark 没有正确性校验代码；自研 benchmark 增加的 `SELF_VERIFY` 位于计时循环外（非零输入对拍后恢复官方输入），不改变官方输入生成与计时循环语义。
- 自研 fp32 `lm2c` 采用 1e-4 数值容差判定（最大实测 max_abs 8.392e-05），fp16 采用逐位一致判定（max_abs=0）。
- 本轮只接入 fp16/fp32 两个目标 benchmark；`bench_mmt4d_quantize*.cc` 与 `bench_mmt4d_repack*.cc` 的官方形状已审计但未接入自研 kernel。
- 性能结论限于 K3 A100 单核 1.8 GHz、本轮官方 harness 默认 Google Benchmark 计时配置；不改变官方默认内核，不声称超越官方所有形状（fp16 784×512×128 明确 slower）。
- 提交不含凭证/token；本次工作使用 LLM 辅助代码接入、脚本与文档整理，所有表格数字由 `scripts/summarize_official.py` 与 `scripts/build_tables.py` 从原始日志生成。
