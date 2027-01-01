# SPDX-License-Identifier: MIT
# p2b_micro.s — K3 A100 IME2 fp16 微基准：smt.vfwmadot 延迟/吞吐、
# 整寄存器 load（vl1re/vl2re/vl4re/vl8re）吞吐、双路 A/B 混合 load。
#
# 注意：该板用户态 rdcycle 触发 SIGILL（mcounteren.CY=0），故计时统一在
# C 驱动用 clock_gettime(CLOCK_MONOTONIC_RAW) 完成；本文件只负责跑固定
# 指令流，返回值无意义（a0 被循环计数消耗）。
#
# 所有函数：a0 = 迭代次数 n，a1 = 主数据指针，a2 = 第二路指针。

.text
.option push
.option arch, +v

# ---------------------------------------------------------------------------
# p2b_smt_chain: 单累加器依赖链，每条 smt 都写同一个 v16（测延迟上限）。
# ---------------------------------------------------------------------------
.globl p2b_smt_chain
p2b_smt_chain:
    vsetvli t0, zero, e16, m1, tu, mu
    vle16.v v0, (a1)
    vle16.v v8, (a1)
1:
    smt.vfwmadot v16, v0, v8
    addi    a0, a0, -1
    bnez    a0, 1b
    ret

# ---------------------------------------------------------------------------
# p2b_smt_indep8: 每迭代 8 条 smt，8 个不同累加器（官方 M 宏真实形状）。
# 同累加器相邻两次写入间隔 8 条指令。
# ---------------------------------------------------------------------------
.globl p2b_smt_indep8
p2b_smt_indep8:
    vsetvli t0, zero, e16, m1, tu, mu
    vle16.v v0, (a1)
    vle16.v v8, (a1)
1:
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    smt.vfwmadot v30, v1, v11
    addi    a0, a0, -1
    bnez    a0, 1b
    ret

# ---------------------------------------------------------------------------
# p2b_smt_indep16: 每迭代 16 条 smt，写完 v16..v31，同累加器间隔 16 条。
# ---------------------------------------------------------------------------
.globl p2b_smt_indep16
p2b_smt_indep16:
    vsetvli t0, zero, e16, m1, tu, mu
    vle16.v v0, (a1)
    vle16.v v8, (a1)
1:
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    smt.vfwmadot v30, v1, v11
    smt.vfwmadot v16, v2, v12
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    smt.vfwmadot v30, v3, v15
    addi    a0, a0, -1
    bnez    a0, 1b
    ret

# ---------------------------------------------------------------------------
# 纯标量 addi 循环基线（无 load），测分支/指针更新开销。
# ---------------------------------------------------------------------------
.globl p2b_addi_loop
p2b_addi_loop:
1:
    addi    a1, a1, 256
    addi    a2, a2, 512
    addi    a0, a0, -1
    bnez    a0, 1b
    ret

# ---------------------------------------------------------------------------
# 单路 load：每迭代一次，宽度由函数名决定，指针前进对应字节。
# 末尾把 v 寄存器写回，防止被判定为死代码。
# ---------------------------------------------------------------------------
.macro DEF_LOAD name, insn, step, vreg
.globl \name
\name:
    vsetvli t0, zero, e16, m1, tu, mu
1:
    \insn \vreg, (a1)
    addi    a1, a1, \step
    addi    a0, a0, -1
    bnez    a0, 1b
    vse16.v \vreg, (a1)
    ret
.endm

DEF_LOAD p2b_load_m1,  vle16.v,   128, v0
DEF_LOAD p2b_load_m2,  vl2re16.v, 256, v0
DEF_LOAD p2b_load_m4,  vl4re16.v, 512, v4
DEF_LOAD p2b_load_m8,  vl8re16.v,1024, v8

# ---------------------------------------------------------------------------
# 双路 A/B 混合 load（每 k-slice 真实字节：A 256B=m2，B 512B=m4）。
# 每迭代：1 条 m2(A) + 1 条 m4(B) + 2 addi。n 个 k-slice。
# ---------------------------------------------------------------------------
.globl p2b_load_ab_m2m4
p2b_load_ab_m2m4:
    vsetvli t0, zero, e16, m1, tu, mu
1:
    vl2re16.v v0, (a1)
    addi      a1, a1, 256
    vl4re16.v v4, (a2)
    addi      a2, a2, 512
    addi      a0, a0, -1
    bnez      a0, 1b
    vse16.v   v0, (a1)
    vse16.v   v4, (a2)
    ret

# 双路 m8 宽 load（A 一次 4 个 k-slice=1024B，B 一次 2 个 k-slice=1024B）。
# 每迭代处理 4 个 k-slice（A m8 + B 两次 m8），共 3 条宽 load。
.globl p2b_load_ab_m8x4
p2b_load_ab_m8x4:
    vsetvli t0, zero, e16, m1, tu, mu
1:
    vl8re16.v v0, (a1)
    addi      a1, a1, 1024
    vl8re16.v v8, (a2)
    addi      a2, a2, 1024
    vl8re16.v v16, (a2)
    addi      a2, a2, 1024
    addi      a0, a0, -1
    bnez      a0, 1b
    vse16.v   v0, (a1)
    vse16.v   v8, (a2)
    ret

.option pop
