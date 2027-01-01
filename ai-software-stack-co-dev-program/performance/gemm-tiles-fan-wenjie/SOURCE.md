# 源仓库与提交位置

本目录的代码、文档、结果与日志源自全新克隆的官方上游 SpineKernel 仓库，不依赖旧的 `spine-kernel-gitee`、旧 `spine-kernel` 或历史上自选形状的 benchmark 代码：

- 官方上游：`https://github.com/spacemit-com/spine-kernel.git`
- 基线提交：`ca3f8b07ed1764970353993b1ae415da3ed73c4d`（2026-12-31）
- 接入分支：`gemm-tiles-fan-wenjie`（本地官方仓库 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`）
- 提交列表：
  - `11aafae` feat(fp16): 在官方 bench_mmt4d_f16f16 接入自研 RVV/IME2 微内核
  - `cb6fa08` feat(fp32): 在官方 bench_mmt4d_transb 接入自研 RVV 微内核并修复 RHS stride
  - `bfcc6ae` docs(bench): 记录官方 benchmark 形状审计、K3 实测结果与原始日志
- 完整 patch：`patches/official_spine_kernel_self_mmt4d.patch`；分精度 patch 位于 `patches/commits/`。
- 官方仓库的 `benchmarks/kernels/bench_mmt4d_f16f16.cc`、`bench_mmt4d_transb.cc`、`benchmarks/CMakeLists.txt` 及新增 `benchmarks/kernels/self_mmt4d_*.s` 为唯一实现来源；官方根 `README.md` 与默认内核未修改。
