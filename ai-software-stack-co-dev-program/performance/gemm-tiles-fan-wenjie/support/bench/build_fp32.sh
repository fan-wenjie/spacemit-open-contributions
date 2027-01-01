#!/bin/bash
# build_fp32.sh — 交叉编译 fp32 canonical benchmark（K3 rv64, SpacemiT GCC 1.1.2）
# 用法:
#   bash build_fp32.sh <out_bin> <main.cc> [kernel.s ...]
# 例（从性能项目根目录执行）:
#   bash support/bench/build_fp32.sh /tmp/fin_bench_final \
#       support/bench/bench_final.cc support/kernels/kernels_lm8.s \
#       support/kernels/kernels_f32_wide.s support/kernels/kernels_f32_small.s
# 说明: 总是链接官方 libspekernel.a 与 stage/libspert.so.1；工具链与仓库路径为构建机绝对路径。
set -e
WORK=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work
ROOT=/home/user/Doubao/chats/38462875178598402
TOOL=$ROOT/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-g++
R=$ROOT/spine-kernel-gitee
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
$TOOL "${OBJS[@]}" -o "$OUT" "$R/build/rv64-gcc112/src/libspekernel.a" -L"$WORK/stage" -l:libspert.so.1
rm -rf "$TMP"
ls -la "$OUT"
