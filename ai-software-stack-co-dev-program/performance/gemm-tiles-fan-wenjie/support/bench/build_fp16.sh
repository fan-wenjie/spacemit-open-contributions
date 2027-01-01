#!/bin/bash
# build_fp16.sh — 交叉编译 fp16 IME2 benchmark（K3 rv64, SpacemiT GCC 1.1.2）
# 关键：必须与官方 libspekernel.a 相同的 -march（含 zfh/zvfh），否则
# data_types.hpp 中 _spe_fp16_ 在无 zfh 时退化为软件 struct，
# 与 archive 内原生 _Float16 的 typeid 不同，get_spe_mmt4d_function_v2 永远查空。
# 用法:
#   bash build_fp16.sh <out_bin> <main.cc> [kernel.s ...]
# 例:
#   bash support/bench/build_fp16.sh /tmp/p2b_ime2 support/bench/bench_p2b_ime2.cc support/kernels/p2b_ime2_wide4.s
set -e
WORK=/home/user/Doubao/chats/38462875178598402/gemm-tiles-work
ROOT=/home/user/Doubao/chats/38462875178598402
TOOL=$ROOT/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-g++
R=$ROOT/spine-kernel-gitee
INC="-I$R/inc -I$R/src -I$R/utils -I$R/build/rv64-gcc112/_deps/spine-tensor-types-src/include -I$R/build/rv64-gcc112/_deps/spine-runtime-src/include"
MARCH="-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause"
OUT=$1; shift
SRC=$1; shift
TMP=$(mktemp -d)
OBJS=()
$TOOL -O3 $MARCH -mabi=lp64d -std=c++17 $INC -c "$SRC" -o "$TMP/main.o"
OBJS+=("$TMP/main.o")
i=0
for f in "$@"; do
  i=$((i+1))
  case "$f" in
    *.s|*.S) $TOOL $MARCH -mabi=lp64d $INC -c "$f" -o "$TMP/k$i.o" ;;
    *.cc)    $TOOL -O3 $MARCH -mabi=lp64d -std=c++17 $INC -c "$f" -o "$TMP/k$i.o" ;;
    *)       cp "$f" "$TMP/k$i.o" ;;
  esac
  OBJS+=("$TMP/k$i.o")
done
$TOOL "${OBJS[@]}" -o "$OUT" "$R/build/rv64-gcc112/src/libspekernel.a" -L"$WORK/stage" -l:libspert.so.1
rm -rf "$TMP"
ls -la "$OUT"
