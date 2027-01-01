# ISA 指令面极限探针 — 定稿报告

> 来源：`disruptive_20270101/isa_probe/REPORT.md`（v2 定稿，第二轮板端 run `run_20270101_141307`，3 session 全 OK，无 SIGILL/segfault；第一轮指针复位/单位换算 bug 已修）。标注：【实测】/【推导】/【待验证】。
> 环境：K3 A100 `cpu8`，1.8 GHz 锁频，`march=0x2018080a064`，`vlen=128`，`ime=2`，`CLOCK_MONOTONIC_RAW`，61 rounds，3 独立 session。口径：cycle 为每外层迭代，计算 `cyc/条`、load `B/cyc` 与 `cyc/kc`、epilogue `cyc/tile`。

## 1. 核心数字（中位数；稳定项三 session 完全一致）

| 主题 | 实测 | 说明 |
|---|---:|---|
| smt 同 dest 依赖链 | **10.00 cyc/条** | 累加 RAW 延迟完全暴露 |
| 4 独立 acc 对（16×16 量级） | 2.50 cyc/条 | 16×16 每 kc 4 条 smt → 计算下限≈**10 cyc/kc**（ab16 独立探针 `smt24=10.11` 印证） |
| **8 独立 acc 对（16×32 现状）** | **1.334 cyc/条**（≈10.7 cyc/8 条） | 复现历史天花板；8 对累加 RAW/写回限制 |
| 12 / 15 独立对（24×32/更大） | **1.001 cyc/条** | 拉远 RAW 距离后达发射吞吐；但 24+ 个 f32 acc 寄存器压力与真实 load 穿插使其不可直接外推 |
| 热 L1 整寄存器深在飞 | **43.7 B/cyc（≈78.7 GB/s）** | 16×m1=2048 B/46.86 cyc、8×m4=4096 B/93.71 cyc；8×m1=41.6 B/cyc |
| m8A+m4B 双流 4kc | 42.3 B/cyc | 72.6 cyc/4kc |
| 官方 m2A+m4B 交错 4kc | 34.5 B/cyc | 89.0 cyc/4kc；m1 逐条仅 9.78 B/cyc |
| **非对齐 +2B** | **3.2 B/cyc**（958.6 cyc/4kc） | 相对对齐慢约 **13×**；+32B 也降到 25.7 B/cyc；64/128 B 对齐差 ≤3% |
| 512 B m4 单流 load（ab16 干净 session） | load-only **10.30 cyc/kc**（49.7 B/cyc） | 6 条独立目的 m4 |
| 16×16 深环 lead=1/2/3 | **16.55 / 13.43 / 13.33 cyc/kc** | lead2 与 lead3、最大重叠原语 ovl6=13.14 无差别；lead1 慢约 24% |
| WAR：先读后覆盖同目的 vs 异寄存器 | **23.44 vs 19.34 cyc/kc（≈+4.1）** | 同一 kc 内 load 目的不要与刚消费的 smt 源别名；用环槽轮换 |
| epilogue 完整 16 行 | **173.14 cyc/tile** | 三 session 恒定；pack+cvt 145.2 |
| store 与独立 load 交错（热工作集） | **94.34 cyc/tile**（2048 B load 39.84） | 单独 store 基准受缓存态影响在 ~32–152 双峰；交错序列本身三 session 恒定 |
| `vse` 跨步（vsse） | **512.18 cyc/tile** | 连续地址也走慢路径，约 3.7× |
| `vfwmadot1/2/3` 滑窗 | offset=o 有效行 **8−o**（7/6/5） | **M 空间滑窗，不是 K 偏移、不扩 K 覆盖**；off3 板端合法 |

## 2. 三条天花板的最终判定

1. **1.334 cyc/条是“8 对累加 RAW/写回”的约束，不是发射硬顶【实测】**：依赖距离拉到 12/15 对后合成循环达 1.001 cyc/条，同 dest 链 10 cyc/条。但真实内核每 kc 穿插 load/指针更新，且 24×32 需 24 个 f32 acc 寄存器；是否在真实微块复现 1.0 必须以真实 kernel 计时为准（m24x32 实测 6.98–14.67 cyc/smt 反而更差，见 `m24x32.md`）。
2. **热 L1 load 上限约 43–45 B/cyc 成立【实测】**：宽寄存器、深在飞、对齐、顺序流条件下可达 43.7 B/cyc；非对齐（尤其 +2B）是数量级惩罚（3.2 B/cyc，13×）；m1 逐条与 m2/m4 混合交错明显低于纯 m4/m8。
3. **epilogue 173 cyc/tile 是转换+存储串行链，`vnpack`/先 cvt 后 pack 替代被正确性否定【实测】**：两种候选对拍均 `mismatches=908`、输出全 0（`vnpack` 是整数窄化语义，不产生 f32→f16 交织），其 90–150 cyc 是错误数据路径，不能算加速。`epi_store_m2` 的 36/140 cyc 也作废：探针 e16,m2 每 store 写 256 B 却只 +128 B 地址（重叠写），**不是有效 m2 收益**。`vsse` 跨步约 512 cyc/tile，极贵。唯一稳定的结构性收益是跨 tile 把独立 load 与 store 交错（热工作集 94.34 vs 约 140–152），但冷数据下收益可能变小【待验证】。

## 3. 对微块/流水设计的可操作推论

- **16×16 小 tile 被计算与 load 双地板夹住【实测+推导】**：计算下限约 10 cyc/kc（4×2.50），512 B m4 load 下限约 10.3 cyc/kc；深环 lead≥2 kc 即可藏住 512 B load（lead1 16.55 / lead2 13.43 / lead3 13.33），稳态约 13 cyc/kc。环槽须保证当前计算 smt 源与正在载入目的寄存器不别名，避免 WAR 同址覆盖（约 +4 cyc/kc）。
- **增大 M/N 块的价值在算术强度、epilogue/pack 摊销与 B 复用，而非单条 smt 吞吐【推导】**：16×32 为 8 对（1.334）；16×16 仅 4 对；24×32 虽 12 对（合成 1.0）但 acc24 寄存器压力让真实 6.98–14.67 cyc/smt。
- **对齐是硬约束【实测】**：A/B 基址与 128 B 整寄存器访问必须对齐；杜绝 +2B/+32B 错位；非对齐场景带宽可掉到 3–26 B/cyc。
- **epilogue 保留已验证的两级 pack+cvt（173 cyc/tile）【实测】**：不要采用未通过逐字节对拍的 `vnpack`/调换顺序/m2 合并/`vsse`；可在跨 tile 软件流水中把下一块 A/B 载入与当前 tile 写回交错，并用真实冷工作集复核节省幅度【待验证】。
- **`vfwmadot1/2/3` 仅对卷积/im2col 有空间滑窗意义【实测】**：稠密连续 GEMM 的 K 维不偏移、不减少 load；若做卷积，需像官方 direct-conv 用相邻 A 寄存器补齐滑窗末端行。`MCPM.BF16` 是 bf16 模式位，不是 fp16 开关，不写该 CSR。

## 4. 口径与限制（随数字一起引用）

- **ISA 探针的 `raw_g−ctl_g` 不能当干净 load 延迟差【实测/方法】**：`ctl_g` 随 g 增加 g×8 条 smt，且累加 RAW 距离/吞吐随之改变（ctl 从 10.18 升到 43.21 cyc/kc），同 g 相减会混入计算指令、指针 addi 与 load 发射占用；解析器已加口径警告。load 隐藏结论采用独立深环 ab16 探针的 lead1/2/3 与 ovl6/loadonly/smt24 对照（干净 session）。
- **ab16 探针跨 session 限制**：ab16 s2 所有含 load 用例约 2× 变慢而纯 compute `smt24` 三 session 恒定 10.107，判定为 load 侧竞争/节流（非代码差异）；s3 是 ab16 自身 segfault（rc=139，属 sibling track）。lead 的相对排序与 lead2≥lead3 在 s1/s2 一致，绝对值优先引用干净 s1。
- **纯 store 微基准跨 session 双峰**（约 32 与 140–152）：受写回缓存态影响；端到端 `epi_full64=173.14` 与 `epi_store_load=94.34` 三 session 稳定，优先使用。
- 本轮未改正式内核/默认策略；所有结论来自真实 K3 板端。
