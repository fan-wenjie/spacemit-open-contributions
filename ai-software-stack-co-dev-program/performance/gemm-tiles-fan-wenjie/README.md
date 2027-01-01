# K3 A100 手写 RVV / IME2 GEMM 微内核（fp32 / fp16）

> 平台：K3 云真机 A100 簇 `cpu8`（1.8 GHz 锁频，RVV VLEN=1024 bit，含 IME2 矩阵扩展）。
> 对照口径：同一进程、同一输入/打包缓冲、同轮交错、先对拍后计时；3 个独立 session 取中位；pack 在计时外一次性完成。
> 全部数字来自板端日志，详见 `docs/REPORT.md` 与 `docs/results/`。

## 性能结果汇总

### fp16（IME2 16×32×8 EPILOGUE_NONE，自研 `p2b_ime2_wide4`，与官方逐位一致）

| 形状 M×N×K | 同轮官方 GOPS | 自研 GOPS | 提升 | 加速比 | 算术强度 FLOP/Byte |
| --- | ---: | ---: | ---: | ---: | ---: |
| 784×512×128 | 99.036 | **150.378** | +51.84% | 1.52× | 90.57 |
| 208×128×1152 | 165.604 | **376.015** | +127.06% | 2.27× | 74.14 |
| 1472×64×256 | 235.327 | **276.040** | +17.30% | 1.17× | 49.48 |
| 8×8×128 | 17.039 | **34.742** | +103.90% | 2.04× | 3.88 |

- 另提供 `p2b_ime2_v1` B 单缓冲变体（相对 wide4 +3.34%~+13.08%，与官方逐位一致）。详细结果与逐 session 明细见 `docs/results/RESULTS_FP16.md`。
- 本轮破坏性探索新增 4 条实验轨（ISA 探针、A2DB/ab16 深环、24×32、global tile）定稿结论见 `docs/research/`；**V1 仍是综合最优默认内核，正式提交内核未改**。

### fp32（官方 8×64×8 vs 自研 `lm2c` 8×64×8，与官方逐位一致）

| 形状 M×N×K | 同轮官方 GOPS | 自研 GOPS | 提升 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| 784×512×128 | 24.440 | **33.813** | +38.35% | 1.38× |
| 208×128×1152 | 27.242 | **37.653** | +38.22% | 1.38× |
| 1472×64×256 | 26.626 | **37.067** | +39.22% | 1.39× |
| 8×8×128 | 6.492 | **15.799** | +143.37% | 2.43× |

- 完整 10 形状结果、对拍与复算见 `docs/results/FINAL_BENCH_FP32.md`。

## 仓库结构

根目录仅保留本 README；源码、脚本、结果、日志、文档分类存放：

```
.
├── README.md            # 本文件
├── src/
│   ├── kernels/fp32/    kernels_lm8.s  kernels_f32_wide.s  kernels_f32_small.s
│   ├── kernels/fp16/    p2b_ime2_wide4.s  p2b_ime2_v1.s
│   ├── bench/           bench_final.cc  bench_p2b_ime2.cc  bench_p2b_ime2_v1.cc  kernel_select.h
│   └── microbench/      p2b_micro.s  bench_p2b_micro.cc
├── scripts/
│   ├── build_fp32.sh  build_fp16.sh
│   ├── run/fp16/        p2b_run_ime2.sh  p2b_run_all.sh  p2b_run_ime2_v1.sh  p2b_run_micro.sh
│   └── summarize/fp32/fin_aggregate.py
│       summarize/fp16/  build_jsonl.py  build_supp_summary.py  build_final_summary.py  build_v1_summary.py
├── results/fp32/        fin_{results,rounds,checks}.jsonl  fin_summary.json
├── results/fp16/        fp16_final_summary.json  fp16_supp_summary.json  fp16_ime2_none.jsonl
│                        p2b_{summary,ime2}.json(l)  p2b_ime2_supp.jsonl  p2b_v1_summary.json  p2b_ime2_v1.jsonl
├── logs/fp32/           fin_s1.log  fin_s2.log  fin_s3.log
├── logs/fp16/           p2b_ime2_s{2,3}.log  p2b_micro.log  p2b_ime2_supp_s{1,2,3}.log
│                        p2b_ime2_v1_<shape>_s{1,2,3}.log  p2b_ime2_v1_download.sha256  p2b_ime2_v1_set_ai.log
└── docs/
    ├── README.md        # 文档总索引
    ├── REPORT.md        # 主报告（完整版）
    ├── PR_BODY.md       # PR 正文
    ├── formal/          # fp32/fp16 形式化模型与流水证明
    ├── results/         # 正式结果报告
    ├── research/        # 本轮破坏性探索定稿报告与总报告
    └── assets/          # footprint 曲线 SVG / CSV
```

## 快速开始

构建（在仓库根目录；默认沿用原构建机路径，可用 `K3_ROOT` / `K3_WORK` / `K3_CXX` / `SPINE_KERNEL` / `K3_STAGE` 覆盖）：

```bash
# fp32
bash scripts/build_fp32.sh /tmp/fin_bench_final \
    src/bench/bench_final.cc src/kernels/fp32/kernels_lm8.s \
    src/kernels/fp32/kernels_f32_wide.s src/kernels/fp32/kernels_f32_small.s
# fp16（必须带 zfh/zvfh，构建脚本已内置）
bash scripts/build_fp16.sh /tmp/p2b_ime2 \
    src/bench/bench_p2b_ime2.cc src/kernels/fp16/p2b_ime2_wide4.s
```

板端运行与汇总见 `docs/REPORT.md` §五；汇总脚本从仓库根目录执行，统一读 `logs/<arch>/`、写 `results/<arch>/`：

```bash
python3 scripts/summarize/fp32/fin_aggregate.py
python3 scripts/summarize/fp16/build_jsonl.py
python3 scripts/summarize/fp16/build_supp_summary.py
python3 scripts/summarize/fp16/build_final_summary.py
python3 scripts/summarize/fp16/build_v1_summary.py
```

## 文档入口

- 文档总索引：`docs/README.md`
- 主报告：`docs/REPORT.md`
- 正式结果：`docs/results/RESULTS_FP16.md`、`docs/results/FINAL_BENCH_FP32.md`
- 形式化：`docs/formal/FORMAL_MODEL_FP32.md`、`docs/formal/FORMAL_MODEL_FP16.md`、`docs/formal/PIPELINE_PROOF.md`
- 本轮破坏性探索：`docs/research/`（数据流形式化模型、load_bench/footprint 拐点、16×32/24×32 分块风险、ISA 探针、A2DB/ab16、24×32、global tile、总报告）
- PR 正文：`docs/PR_BODY.md`
