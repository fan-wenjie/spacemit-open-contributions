# SpineKernel 官方 mmt4d benchmark 形状与配置审计

> **归档说明（最新口径）**：本文件属于旧官方 benchmark 接入（含旧 fp32 official transb）归档，不是最终主路径/主结果。最终方案见根目录 `README.md`/`REPORT.md`：官方 benchmark 只用于 fp16（提交 `e43969c`），fp32 只使用独立自写 benchmark 结果；官方 fp32 benchmark 接入仅归档说明。


基准源：官方上游仓库 `spacemit-com/spine-kernel`，提交 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）。
审计目录：`benchmarks/kernels/`。本轮只接入 fp16→fp16 与 fp32→fp32 两个 GEMM 目标 benchmark，未修改任何官方默认内核、
官方 README 或原有 benchmark 形状清单。

## 1. 本轮目标官方 benchmark：完整覆盖、无 skip

### 1.1 fp16 `benchmarks/kernels/bench_mmt4d_f16f16.cc`

- 模板参数：`M, N, K, MB, NB, KB, AInTCM, BInTCM`
- 固定宏块：`MB=16, NB=32, KB=8`（IME2 16×32×8）
- 官方 backend 注册：`ScalarBackend`（`BENCH_REGISTER_SCALAR`）、`Ime2Backend`（`BENCH_REGISTER_IME2`）
- 官方 epilogue 两种：`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP`、`EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP`
- 官方输入/packed 布局：
  - `Lhs = ConstPackedPtr<_spe_fp16_, Tile2D<16,8>>`
  - `Rhs = ConstPackedPtr<_spe_fp16_, Tile2D<32,8>>`
  - `Out = PackedPtr<_spe_fp16_, Tile2D<1,1>>`（dense 行主序，行 stride `N*2` 字节）
  - `lhs_stride = {kc*16*8*2, 16*8*2}`，`rhs_stride = {kc*32*8*2, 32*8*2}`，`out_stride = {16*nc*32*2, nc*32*2}`
  - `bias` 长度 `nc*nb`，官方计时输入为全零；官方原有 benchmark **没有**正确性校验代码。
- 官方 4 个形状（全部必须运行）：

| # | M | N | K | MB | NB | KB | AInTCM | BInTCM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | 8 | 8 | 128 | 16 | 32 | 8 | false | false |
| 2 | 784 | 512 | 128 | 16 | 32 | 8 | true | true |
| 3 | 208 | 128 | 1152 | 16 | 32 | 8 | true | true |
| 4 | 1472 | 64 | 256 | 16 | 32 | 8 | true | true |

- 官方用例总数：4 形状 × 2 epilogue × 2 backend = 16 个官方 benchmark 用例；本轮自研接入也覆盖全部 4 形状 × 2 epilogue（`self_wide4`、`self_v1` 各 8 个用例；`self_s8c4` 按官方 8×8×128 对应 2 个 epilogue 用例），共 18 个自研用例。F16 目标总用例 34 个/进程。

### 1.2 fp32 `benchmarks/kernels/bench_mmt4d_transb.cc`

- 固定配置：`mb=8, nb=16, kb=8`（8×16×8）
- 官方 backend 注册：`ScalarBackend`（`BENCH_REGISTER_SCALAR`）、`RvvBackend`（`BENCH_REGISTER_RVV`）
- 官方 epilogue：`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP`
- 官方 packed 布局：
  - `Lhs = ConstPackedPtr<float, Tile2D<8,8>>`，`Rhs = ConstPackedPtr<float, Tile2D_T<16,8>>`
  - `Out = PackedPtr<float, Tile2D<8,16>>`（blocked 8×16 输出；每 block 8×16 floats = 512 B 连续）
  - 逻辑元素 `(m,n)` 的 blocked 索引：`block = (m/8)*nc + (n/16)`，block 内偏移 `(m%8)*16 + (n%16)`
  - 官方 `lhs_stride = {kc*8*8*4, 8*8*4}`；`out_stride = {nc*8*16*4, 8*16*4}`
  - **官方 benchmark bugfix（最小 1 行）**：原文件 `rhs_stride[0] = nc*nb*kb*sizeof(float)` 把 RHS panel 步长写成了 `nc`，而 RHS 实际布局/内核寻址按 `[nc][kc][kb][nb]` 应为 `kc*nb*kb*sizeof(float)`。当 `nc > kc`（如 1024×1024×128 的 nc=64,kc=16）原 stride 会越界读。本轮在官方 `bench_mmt4d_transb.cc` 中将该 stride 修正为 `kc*nb*kb*sizeof(float)`，其余生成/计时/校验语义不变；官方 Scalar/Rvv 基准结果与自研结果均基于该最小修复后的同一布局同轮测得，报告与日志中明确区分。
  - 官方计时输入为全 1，bias=0；官方原有 benchmark 没有正确性校验代码。

- 官方 26 个形状（全部必须运行，`M%8==0, N%16==0, K%8==0`）：

| # | M | N | K | 分类 | 自研路径 |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 8 | 16 | 128 | N=16 | `f32s_small` |
| 2 | 8 | 16 | 256 | N=16 | `f32s_small` |
| 3 | 8 | 16 | 384 | N=16 | `f32s_small` |
| 4 | 8 | 16 | 512 | N=16 | `f32s_small` |
| 5 | 8 | 128 | 128 | N%64==0 | `lm2c_blocked` |
| 6 | 8 | 256 | 128 | N%64==0 | `lm2c_blocked` |
| 7 | 8 | 384 | 128 | N%64==0 | `lm2c_blocked` |
| 8 | 8 | 512 | 128 | N%64==0 | `lm2c_blocked` |
| 9 | 8 | 640 | 128 | N%64==0 | `lm2c_blocked` |
| 10 | 8 | 768 | 128 | N%64==0 | `lm2c_blocked` |
| 11 | 8 | 896 | 128 | N%64==0 | `lm2c_blocked` |
| 12 | 8 | 1024 | 128 | N%64==0 | `lm2c_blocked` |
| 13 | 8 | 64 | 256 | N%64==0 | `lm2c_blocked` |
| 14 | 8 | 128 | 256 | N%64==0 | `lm2c_blocked` |
| 15 | 8 | 256 | 256 | N%64==0 | `lm2c_blocked` |
| 16 | 8 | 384 | 256 | N%64==0 | `lm2c_blocked` |
| 17 | 8 | 512 | 256 | N%64==0 | `lm2c_blocked` |
| 18 | 1024 | 1024 | 128 | N%64==0 | `lm2c_blocked` |
| 19 | 1024 | 1024 | 256 | N%64==0 | `lm2c_blocked` |
| 20 | 1024 | 1024 | 512 | N%64==0 | `lm2c_blocked` |
| 21 | 1024 | 1024 | 1024 | N%64==0 | `lm2c_blocked` |
| 22 | 512 | 2048 | 128 | N%64==0 | `lm2c_blocked` |
| 23 | 512 | 2048 | 256 | N%64==0 | `lm2c_blocked` |
| 24 | 512 | 2048 | 512 | N%64==0 | `lm2c_blocked` |
| 25 | 512 | 2048 | 1024 | N%64==0 | `lm2c_blocked` |
| 26 | 256 | 2048 | 2048 | N%64==0 | `lm2c_blocked` |

- 官方用例总数：26 形状 × 2 backend = 52 个官方 benchmark 用例；本轮自研接入 26 形状 × 1 dispatcher = 26 个自研用例。F32 目标总用例 78 个/进程。
- 两种精度合计：`(16+18)+(52+26)=112` 个 benchmark 用例；最终同轮完整运行 1 个 session 共 112 条原始结果；每个自研配置在进程内对官方参考做非零输入对拍（44 个配置：fp16 18 + fp32 26），全部 PASS。

## 2. 其他官方 mmt4d 相关 benchmark（审计但非本轮 fp16/fp32 目标，未接入自研）

以下文件均在 `benchmarks/kernels/`，官方原有代码未改、未注册自研算子；它们属于 int8/int4 量化或 repack 路径，不是 fp16→fp16 / fp32→fp32 GEMM，故未纳入本轮自研接入。

### 2.1 `bench_mmt4d_quantize.cc`
- 类型/配置：`int8_t → int8_t → int8_t`，epilogue `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`（另有 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`），backends `ScalarBackend` / `Ime1Backend` / `Ime2Backend`。
- 支持宏块 `(MB,NB,KB) = (8,16,8)`、`(16,32,16)`、`(32,32,16)`；参数 `M,N,K,MB,NB,KB,AInTCM,BInTCM`。
- `cases1`（8 条，含官方重复 1 条）：`{64,64,1024,8,16,8,false,false}`；`{16,64,1024,8,16,8,true,false}`；`{16,64,1024,8,16,8,false,true}`；`{16,64,1024,8,16,8,true,true}`；`{784,512,128,8,16,8,true,true}` ×2；`{208,128,1152,8,16,8,true,true}`；`{1472,64,256,8,16,8,true,true}`。
- `cases2`（9 条，`16/32/16`）：`{16,32,32,16,32,16,false,false}`；`{64,64,32,16,32,16,false,false}`；`{128,64,32,16,32,16,false,false}`；`{256,64,32,16,32,16,false,false}`；`{81920,64,25,16,32,16,false,false}`；`{8,8,128,16,32,16,false,false}`；`{784,512,128,16,32,16,true,true}`；`{208,128,1152,16,32,16,true,true}`；`{1472,64,256,16,32,16,true,true}`。
- `cases3`（5 条，`32/32/16`）：`{32,32,32,32,32,16,false,false}`；`{64,64,32,32,32,16,false,false}`；`{81920,64,25,32,32,16,false,false}`；`{81920,64,25,32,32,16,false,true}`；`{81920,64,25,32,32,16,true,true}`。
- 注册组合：Scalar 用 `cases1`(ADD/HP)+`cases2`(ADD)；Ime1 同 Scalar；Ime2 用 `cases1`(ADD/HP)+`cases3`(ADD)。

### 2.2 `bench_mmt4d_quantize_x4x4.cc`
- 配置：`mb=16, nb=16, kb=32`，packed int4×2；`Lhs=int4x2_t/uint4x2_t`，`Rhs=int4x2_t`，`Out=int4x2_t`；`ScalarBackend`/`Ime2Backend`；epilogue `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`。
- 28 个 `(M,N,K)` 形状：`{1,1,1}`, `{16,16,32}`, `{15,31,31}`, `{16,32,32}`, `{17,33,33}`, `{16,32,31}`, `{16,32,33}`, `{16,32,63}`, `{16,32,65}`, `{16,32,64}`, `{16,32,128}`, `{16,32,256}`, `{16,32,512}`, `{16,32,1024}`, `{16,32,2048}`, `{64,64,64}`, `{64,64,1024}`, `{32,64,1024}`, `{64,32,1024}`, `{64,128,1024}`, `{128,64,1024}`, `{128,128,1024}`, `{256,256,1024}`, `{784,512,128}`, `{208,128,1152}`, `{1472,64,256}`, `{1,4096,4096}`, `{128,4096,4096}`。

### 2.3 `bench_mmt4d_quantize_x4x4_hp.cc`
- 配置：packed int4×2 HP 路径；`Lhs=int4x2_t/uint4x2_t`，`Rhs=int4x2_t`，`Out=int4x2_t`；`ScalarBackend`/`Ime2Backend`；epilogue `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`。
- 27 个 `(M,N,K)` 形状：`{1,1,1}`, `{31,31,31}`, `{32,32,32}`, `{33,33,33}`, `{32,32,31}`, `{32,32,33}`, `{32,32,63}`, `{32,32,65}`, `{32,32,64}`, `{32,32,128}`, `{32,32,256}`, `{32,32,512}`, `{32,32,1024}`, `{32,32,2048}`, `{64,64,64}`, `{64,64,1024}`, `{32,64,1024}`, `{64,32,1024}`, `{64,128,1024}`, `{128,64,1024}`, `{128,128,1024}`, `{256,256,1024}`, `{784,512,128}`, `{208,128,1152}`, `{1472,64,256}`, `{1,4096,4096}`, `{128,4096,4096}`。

### 2.4 `bench_mmt4d_quantize_x8x4.cc`
- 配置：`a8w4` / `a8w8` 两条变体；`ScalarBackend`/`Ime2Backend`；`ArgNames={M,N,K}`。
- 18 个 `(M,N,K)` 形状：K sweep `{16,32,16}`, `{16,32,32}`, `{16,32,64}`, `{16,32,128}`, `{16,32,256}`, `{16,32,512}`, `{16,32,1024}`, `{16,32,2048}`, `{16,32,4096}`, `{16,32,8192}`, `{16,32,16384}`, `{16,32,32768}`, `{16,32,65536}`；balanced `{32,64,32}`, `{64,128,64}`, `{128,256,128}`, `{256,512,256}`, `{512,1024,512}`。

### 2.5 `bench_mmt4d_repack.cc`
- 配置：`int8_t → int8_t → int8_t`；`Args={M,N,K,MB,NB,KB}`；`mb=16,nb=32,kb=16`；`ScalarBackend`/`Ime2Backend`；epilogue `ADD_BIAS_MINMAXCLIP_REQUANT` 与 `HP_ADD_BIAS_MINMAXCLIP_REQUANT`。
- 4 个配置：`{8,8,128,16,32,16}`、`{784,512,128,16,32,16}`、`{208,128,1152,16,32,16}`、`{1472,64,256,16,32,16}`。

### 2.6 `bench_mmt4d_repack_quantize.cc`
- 配置：`int8_t` repack+quantize；`Args={M,N,K,MB,NB,KB,AInTCM,BInTCM}`；官方当前所有 `BENCHMARK_TEMPLATE` 注册均被注释/空 guard，无实际注册用例。
- 形状：`{8,8,128,16,32,16,false,false}`、`{784,512,128,16,32,16,true,true}`、`{208,128,1152,16,32,16,true,true}`、`{1472,64,256,16,32,16,true,true}`。

## 3. 结论

- 本轮唯一接入目标为 fp16 `bench_mmt4d_f16f16.cc`（4 形状）与 fp32 `bench_mmt4d_transb.cc`（26 形状），全部官方形状/配置均已注册运行，无 `SkipWithError` 跳过。
- 其余 mmt4d 量化/repack benchmark 保持官方原样，未纳入自研接入；清单见上，供后续按需扩展。
