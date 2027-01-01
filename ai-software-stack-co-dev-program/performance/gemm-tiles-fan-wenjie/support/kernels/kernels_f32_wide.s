# SPDX-License-Identifier: MIT
# kernels_f32_wide.s - A100 fp32 m8n64k8 wide-K microkernel variants.
#
# f32_wide4:
#   B 直接使用官方 [n32][kc][8][32] 布局。每个 kc=8 块中，两个 n32 panel
#   的前 4 个 k 各用一条 m4 load（512B），后 4 个 k 再用两条 m4 load；
#   计算时保持 m1（vl=32），每个 A 标量同时驱动左右两个 n32 panel 的 FMA。
#   16 个累加器为 v0..v15；B 双缓冲为 v16..v31。
#
# 函数参数：
#   a0=m, a1=kc, a2=A, a3=B0, a4=B1, a5=C, a6=out_stride_bytes,
#   a7=bias, fa0=lo, fa1=hi, a8=mode
#
# mode:
#   0 = 标准单次 GEMM：累加器清零，可选 bias/clip，最后写回 C；
#   1 = K 分块的中间块：从 C 载入累加器，不做 bias/clip，最后写回 C；
#   2 = K 分块的最后一块：从 C 载入累加器，做 bias/clip，最后写回 C。
#
# 当 lo/hi 分别为 -inf/+inf 时，min/max 对有限且不会溢出的输入是恒等操作；
# 这里在运行时检查位模式并跳过，避免小形状上的额外向量指令。
# 若不是无界 clip，则仍执行完整 bias/min/max 语义。

    .text
    .option push
    .option arch, +v

.macro LOADA_E off
    flw ft0, \off(s1)
    flw ft1, \off(s2)
    flw ft2, \off(s3)
    flw ft3, \off(s4)
    flw ft4, \off(s5)
    flw ft5, \off(s6)
    flw ft6, \off(s7)
    flw ft7, \off(s8)
.endm

.macro LOADA_O off
    flw fa2, \off(s1)
    flw fa3, \off(s2)
    flw fa4, \off(s3)
    flw fa5, \off(s4)
    flw ft8, \off(s5)
    flw ft9, \off(s6)
    flw ft10, \off(s7)
    flw ft11, \off(s8)
.endm

# b0/b1 为左右两个 n32 panel 在当前 k 的单个 m1 向量寄存器。
.macro FMAK b0 b1 f0 f1 f2 f3 f4 f5 f6 f7
    vfmacc.vf v0,  \f0, \b0
    vfmacc.vf v1,  \f1, \b0
    vfmacc.vf v2,  \f2, \b0
    vfmacc.vf v3,  \f3, \b0
    vfmacc.vf v4,  \f4, \b0
    vfmacc.vf v5,  \f5, \b0
    vfmacc.vf v6,  \f6, \b0
    vfmacc.vf v7,  \f7, \b0
    vfmacc.vf v8,  \f0, \b1
    vfmacc.vf v9,  \f1, \b1
    vfmacc.vf v10, \f2, \b1
    vfmacc.vf v11, \f3, \b1
    vfmacc.vf v12, \f4, \b1
    vfmacc.vf v13, \f5, \b1
    vfmacc.vf v14, \f6, \b1
    vfmacc.vf v15, \f7, \b1
.endm

    .globl f32_m8n64_wide4
    .type f32_m8n64_wide4, @function
    .align 2
f32_m8n64_wide4:
    addi sp, sp, -112
    sd ra, 0(sp)
    sd s0, 8(sp)
    sd s1, 16(sp)
    sd s2, 24(sp)
    sd s3, 32(sp)
    sd s4, 40(sp)
    sd s5, 48(sp)
    sd s6, 56(sp)
    sd s7, 64(sp)
    sd s8, 72(sp)
    sd s9, 80(sp)
    sd s10, 88(sp)
    sd s11, 96(sp)

    mv  s0, a0
    mv  t0, a1
    mv  s1, a2
    addi s2, s1, 32
    addi s3, s1, 64
    addi s4, s1, 96
    addi s5, s1, 128
    addi s6, s1, 160
    addi s7, s1, 192
    addi s8, s1, 224
    mv  s9, a3
    mv  s10, a4
    mv  s11, a5

    vsetvli t1, zero, e32, m1, tu, mu
    # 第 9 个整数参数 mode 经调用者栈参数传入；本帧为 112B，因此位于 112(sp)。
    ld t3, 112(sp)
    beqz t3, .L_f32_wide4_zero_init
    # mode=1/2：把上一 K 块写回的 C 载入累加器。每行先载左 32 列，再载右 32 列，
    # 行之间必须按输出 stride（a6，字节）推进；N>64 时不能连续加 128B。
    mv t1, s11
    vle32.v v0, 0(t1)
    addi t2, t1, 128
    vle32.v v8, 0(t2)
    add t1, t1, a6
    vle32.v v1, 0(t1)
    addi t2, t1, 128
    vle32.v v9, 0(t2)
    add t1, t1, a6
    vle32.v v2, 0(t1)
    addi t2, t1, 128
    vle32.v v10, 0(t2)
    add t1, t1, a6
    vle32.v v3, 0(t1)
    addi t2, t1, 128
    vle32.v v11, 0(t2)
    add t1, t1, a6
    vle32.v v4, 0(t1)
    addi t2, t1, 128
    vle32.v v12, 0(t2)
    add t1, t1, a6
    vle32.v v5, 0(t1)
    addi t2, t1, 128
    vle32.v v13, 0(t2)
    add t1, t1, a6
    vle32.v v6, 0(t1)
    addi t2, t1, 128
    vle32.v v14, 0(t2)
    add t1, t1, a6
    vle32.v v7, 0(t1)
    addi t2, t1, 128
    vle32.v v15, 0(t2)
    j .L_f32_wide4_init_done

.L_f32_wide4_zero_init:
    vmv.v.i v0, 0
    vmv.v.i v1, 0
    vmv.v.i v2, 0
    vmv.v.i v3, 0
    vmv.v.i v4, 0
    vmv.v.i v5, 0
    vmv.v.i v6, 0
    vmv.v.i v7, 0
    vmv.v.i v8, 0
    vmv.v.i v9, 0
    vmv.v.i v10, 0
    vmv.v.i v11, 0
    vmv.v.i v12, 0
    vmv.v.i v13, 0
    vmv.v.i v14, 0
    vmv.v.i v15, 0
.L_f32_wide4_init_done:

.L_f32_wide4_kblock:
    # 每个 n32 panel 的前 4 个 k：4*32*4=512B，m4。
    vsetvli t1, zero, e32, m4, tu, mu
    vle32.v v16, (s9)
    addi s9, s9, 512
    vle32.v v20, (s10)
    addi s10, s10, 512
    # 后 4 个 k。
    vle32.v v24, (s9)
    addi s9, s9, 512
    vle32.v v28, (s10)
    addi s10, s10, 512

    vsetvli t1, zero, e32, m1, tu, mu
    LOADA_E 0

    LOADA_O 4
    FMAK v16, v20, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E 8
    FMAK v17, v21, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11
    LOADA_O 12
    FMAK v18, v22, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E 16
    FMAK v19, v23, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11

    LOADA_O 20
    FMAK v24, v28, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E 24
    FMAK v25, v29, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11
    LOADA_O 28
    FMAK v26, v30, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E 256
    FMAK v27, v31, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11

    addi s1, s1, 256
    addi s2, s2, 256
    addi s3, s3, 256
    addi s4, s4, 256
    addi s5, s5, 256
    addi s6, s6, 256
    addi s7, s7, 256
    addi s8, s8, 256
    addi t0, t0, -1
    bnez t0, .L_f32_wide4_kblock

    ld t3, 112(sp)
    li t4, 1
    beq t3, t4, .L_f32_wide4_clip
    beqz a7, .L_f32_wide4_clip
    vle32.v v16, 0(a7)
    vfadd.vv v0, v0, v16
    vfadd.vv v1, v1, v16
    vfadd.vv v2, v2, v16
    vfadd.vv v3, v3, v16
    vfadd.vv v4, v4, v16
    vfadd.vv v5, v5, v16
    vfadd.vv v6, v6, v16
    vfadd.vv v7, v7, v16
    addi t2, a7, 128
    vle32.v v24, 0(t2)
    vfadd.vv v8, v8, v24
    vfadd.vv v9, v9, v24
    vfadd.vv v10, v10, v24
    vfadd.vv v11, v11, v24
    vfadd.vv v12, v12, v24
    vfadd.vv v13, v13, v24
    vfadd.vv v14, v14, v24
    vfadd.vv v15, v15, v24

.L_f32_wide4_clip:
    # 中间 K 块只负责累加并写回，不做 bias/clip。
    beq t3, t4, .L_f32_wide4_store
    # fa0=lo, fa1=hi；无界 clip 位模式为 lo=-inf、hi=+inf。
    fmv.x.w t1, fa0
    li t2, 0xff800000
    bne t1, t2, .L_f32_wide4_do_clip
    fmv.x.w t1, fa1
    li t2, 0x7f800000
    beq t1, t2, .L_f32_wide4_store

.L_f32_wide4_do_clip:
    vfmin.vf v0, v0, fa1
    vfmax.vf v0, v0, fa0
    vfmin.vf v1, v1, fa1
    vfmax.vf v1, v1, fa0
    vfmin.vf v2, v2, fa1
    vfmax.vf v2, v2, fa0
    vfmin.vf v3, v3, fa1
    vfmax.vf v3, v3, fa0
    vfmin.vf v4, v4, fa1
    vfmax.vf v4, v4, fa0
    vfmin.vf v5, v5, fa1
    vfmax.vf v5, v5, fa0
    vfmin.vf v6, v6, fa1
    vfmax.vf v6, v6, fa0
    vfmin.vf v7, v7, fa1
    vfmax.vf v7, v7, fa0
    vfmin.vf v8, v8, fa1
    vfmax.vf v8, v8, fa0
    vfmin.vf v9, v9, fa1
    vfmax.vf v9, v9, fa0
    vfmin.vf v10, v10, fa1
    vfmax.vf v10, v10, fa0
    vfmin.vf v11, v11, fa1
    vfmax.vf v11, v11, fa0
    vfmin.vf v12, v12, fa1
    vfmax.vf v12, v12, fa0
    vfmin.vf v13, v13, fa1
    vfmax.vf v13, v13, fa0
    vfmin.vf v14, v14, fa1
    vfmax.vf v14, v14, fa0
    vfmin.vf v15, v15, fa1
    vfmax.vf v15, v15, fa0

.L_f32_wide4_store:
    mv t1, s11
    vse32.v v0, 0(t1)
    addi t2, t1, 128
    vse32.v v8, 0(t2)
    add t1, t1, a6

    vse32.v v1, 0(t1)
    addi t2, t1, 128
    vse32.v v9, 0(t2)
    add t1, t1, a6

    vse32.v v2, 0(t1)
    addi t2, t1, 128
    vse32.v v10, 0(t2)
    add t1, t1, a6

    vse32.v v3, 0(t1)
    addi t2, t1, 128
    vse32.v v11, 0(t2)
    add t1, t1, a6

    vse32.v v4, 0(t1)
    addi t2, t1, 128
    vse32.v v12, 0(t2)
    add t1, t1, a6

    vse32.v v5, 0(t1)
    addi t2, t1, 128
    vse32.v v13, 0(t2)
    add t1, t1, a6

    vse32.v v6, 0(t1)
    addi t2, t1, 128
    vse32.v v14, 0(t2)
    add t1, t1, a6

    vse32.v v7, 0(t1)
    addi t2, t1, 128
    vse32.v v15, 0(t2)

    ld ra, 0(sp)
    ld s0, 8(sp)
    ld s1, 16(sp)
    ld s2, 24(sp)
    ld s3, 32(sp)
    ld s4, 40(sp)
    ld s5, 48(sp)
    ld s6, 56(sp)
    ld s7, 64(sp)
    ld s8, 72(sp)
    ld s9, 80(sp)
    ld s10, 88(sp)
    ld s11, 96(sp)
    addi sp, sp, 112
    ret
    .size f32_m8n64_wide4, .-f32_m8n64_wide4

    .option pop
    .section .note.GNU-stack,"",@progbits
