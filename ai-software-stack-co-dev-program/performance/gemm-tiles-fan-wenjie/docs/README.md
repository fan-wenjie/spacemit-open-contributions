# 文档索引

> 所有实验均在 K3 云真机 A100 簇（cpu8–15，1.8 GHz，RVV VLEN=1024 bit，IME2）完成；文中标注【实测】= 板端日志实测，【推导】= 由实测或规格推导（未直接测量），【待验证】= 假设或尚无板端证据。代码标识符、指令名、JSON 字段名保留原文。

## 正式交付（提交内容）

| 文档 | 内容 |
|---|---|
| [`REPORT.md`](REPORT.md) | 主报告（完整版）：fp32/fp16 性能汇总、内核设计、对拍、内核选择策略、复现命令、TCM/CMO 扩展说明 |
| [`PR_BODY.md`](PR_BODY.md) | PR 正文（含性能汇总、改动、验证方式、研究文档入口） |
| [`results/RESULTS_FP16.md`](results/RESULTS_FP16.md) | fp16 最终实测结果、补充 6 形状、V1 变体、微基准与复现 |
| [`results/FINAL_BENCH_FP32.md`](results/FINAL_BENCH_FP32.md) | fp32 canonical 10 形状最终实测、对拍、哈希与复现 |
| [`formal/FORMAL_MODEL_FP32.md`](formal/FORMAL_MODEL_FP32.md) | fp32 微内核形式化模型（寄存器/发射/访存、`lm2c` 紧约束、FMA 上界、Roofline） |
| [`formal/PIPELINE_PROOF.md`](formal/PIPELINE_PROOF.md) | fp32 `lm2c` 8×64 双缓冲软件流水充分/必要条件与实测校准 |
| [`formal/FORMAL_MODEL_FP16.md`](formal/FORMAL_MODEL_FP16.md) | fp16 数值语义等价与误差界、`p2b_ime2_wide4` 性能模型与周期下界 |

## 本轮破坏性探索（研究定稿，未改动正式默认内核）

| 文档 | 内容 |
|---|---|
| [`research/00_overview.md`](research/00_overview.md) | 本轮总报告：目标、5 条实验轨方法、定稿结论与数字汇总、对默认内核的决策 |
| [`research/01_dataflow_model.md`](research/01_dataflow_model.md) | 数据流形式化模型：16×32×8 原子、寄存器约束、三个屋顶、load–计算重叠耦合规律、扩展微块枚举、策略优先级 |
| [`research/02_load_footprint.md`](research/02_load_footprint.md) | load 指令诊断与 footprint 曲线：单流/多流/对齐/vsetvli 实测、8 KB–32 MB 拐点分析、缓存/DRAM 区间判定 |
| [`research/03_microtile_risk.md`](research/03_microtile_risk.md) | 16×32 与 24×32 等分块风险分析：寄存器压力、WAR/RAW、load 粒度/对齐、epilogue 摊销与形状风险 |
| [`research/experiments/isa_probe.md`](research/experiments/isa_probe.md) | ISA 指令面极限探针定稿：smt 依赖链/发射天花板、load 天花板、lead/WAR、epilogue 与 `vfwmadot1/2/3` 语义 |
| [`research/experiments/a2db_ab16.md`](research/experiments/a2db_ab16.md) | A2DB 交错微基准（负结果）+ ab16 16×16 深环内核两轮定稿（探针成立、全形状仍负收益，含根因） |
| [`research/experiments/m24x32.md`](research/experiments/m24x32.md) | 24×32×8 微块定稿：104 CHECK 全过 exact、全量板端表、寄存器/延迟归因 |
| [`research/experiments/global_tile.md`](research/experiments/global_tile.md) | 全 tile 融合/调度/固定开销/PMU 定稿：斜率拆分、K 拟合、g_epi_full、fused 长 K 收益与 784×512×128 异常 |
| [`assets/footprint_curve.svg`](assets/footprint_curve.svg) | footprint 曲线图（`vl8re16` 与 `vl4re16` ring：cyc/load 与 GB/s，含 128 KB→512 KB 拐点） |
| [`assets/footprint.csv`](assets/footprint.csv) | footprint 实测原始数值（3 session 中位） |
