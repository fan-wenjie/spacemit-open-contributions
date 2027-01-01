#!/bin/bash
# p2b_run_all.sh — p2b_ime2_wide4 四形状同进程交错计时（大形状 + 8x8 小形状）。
# 每个形状独立 flock/set_ai（见 p2b_run_ime2.sh），全部追加到 p2b_ime2_all.log。
set -u
cd "$HOME/gemm-bench" || exit 2
LOG=p2b_ime2_all.log
: > "$LOG"
run() {
  echo "############################################################" >> "$LOG"
  echo "### SHAPE $1 x $2 x $3 iters=$4 warmup=$5 rounds=$6 $(date +%T)" >> "$LOG"
  sh p2b_run_ime2.sh "$1" "$2" "$3" "$4" "$5" "$6" wide4 >> "$LOG" 2>&1
  echo "### END $1 x $2 x $3 rc=$? $(date +%T)" >> "$LOG"
}
run 784  512  128  30 5 5
run 208  128  1152 30 5 5
run 1472 64   256  30 5 5
run 8    8    128  20000 10 7
echo "ALL_DONE $(date +%T)" >> "$LOG"
tail -n 3 "$LOG"
