#!/bin/bash
# build_fp32.sh — 交叉编译 fp32 canonical benchmark（K3 rv64, SpacemiT GCC 1.1.2）
# 用法（在仓库根目录执行）:
#   bash scripts/build_fp32.sh <out_bin> <main.cc> [kernel.s ...]
# 例:
#   bash scripts/build_fp32.sh /tmp/fin_bench_final \
#       src/bench/bench_final.cc src/kernels/fp32/kernels_lm8.s \
#       src/kernels/fp32/kernels_f32_wide.s src/kernels/fp32/kernels_f32_small.s
# 环境变量（均可覆盖；默认沿用原 K3 构建机绝对路径）:
#   K3_ROOT      K3 工作根目录，默认 /home/user/Doubao/chats/38462875178598402
#   K3_WORK      运行时 libspert.so.1（stage/）所在目录，默认 $K3_ROOT/gemm-tiles-work
#   K3_CXX       RISC-V 交叉编译器，默认 $K3_ROOT/k3-toolchain/.../riscv64-unknown-linux-gnu-g++
#   SPINE_KERNEL spine-kernel 仓库路径，默认 $K3_ROOT/spine-kernel-gitee
set -e
ROOT=${K3_ROOT:-/home/user/Doubao/chats/38462875178598402}
WORK=${K3_WORK:-$ROOT/gemm-tiles-work}
TOOL=${K3_CXX:-$ROOT/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-g++}
R=${SPINE_KERNEL:-$ROOT/spine-kernel-gitee}
STAGE=${K3_STAGE:-$WORK/stage}
INC="-I$R/inc -I$R/src -I$R/utils -I$R/build/rv64-gcc112/_deps/spine-tensor-types-src/include -I$R/build/rv64-gcc112/_deps/spine-runtime-src/include"
OUT=$1; shift
SRC=$1; shift
TMP=$(mktemp -d)
OBJS=()
$TOOL -O3 -march=rv64gcv -mabi=lp64d -std=c++17 $INC -c "$SRC" -o "$TMP/main.o"
OBJS+=("$TMP/main.o")
i=0
for f in "$@"; do
  i=$((i+1))
  case "$f" in
    *.s|*.S) $TOOL -march=rv64gcv -mabi=lp64d $INC -c "$f" -o "$TMP/k$i.o" ;;
    *.cc)    $TOOL -O3 -march=rv64gcv -mabi=lp64d -std=c++17 $INC -c "$f" -o "$TMP/k$i.o" ;;
    *)       cp "$f" "$TMP/k$i.o" ;;
  esac
  OBJS+=("$TMP/k$i.o")
done
$TOOL "${OBJS[@]}" -o "$OUT" "$R/build/rv64-gcc112/src/libspekernel.a" -L"$STAGE" -l:libspert.so.1
rm -rf "$TMP"
ls -la "$OUT"