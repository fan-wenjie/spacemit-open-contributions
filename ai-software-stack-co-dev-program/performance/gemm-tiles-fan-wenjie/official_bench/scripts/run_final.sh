#!/bin/bash
# K3 板端单轮完整运行官方 benchmark（持 board.lock、绑核锁频、单线程）。
set -u
EXP=/home/bianbu/gemm-bench/exp/official_bench_20270101
cd "$EXP" || exit 2
STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="$EXP/logs/final_${STAMP}"
mkdir -p "$LOGDIR"
echo "$LOGDIR" > "$EXP/logs/latest_final_dir.txt"
exec 9>/home/bianbu/gemm-bench/board.lock
if ! flock -w 1800 9; then echo "FINAL_LOCK_TIMEOUT" > "$LOGDIR/outer.log"; exit 7; fi
printf '%s official_final %s\n' "$$" "$(date +%FT%T)" > /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true
trap 'rm -f /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true' EXIT
ok=0
for i in $(seq 1 60); do
  echo $$ > /proc/set_ai_thread 2>/dev/null || true
  sleep 0.2
  mask=$(grep '^Cpus_allowed_list:' /proc/self/status 2>/dev/null | awk '{print $2}')
  case "$mask" in *8-15*) ok=1; break ;; esac
done
echo "FINAL_SET_AI mask=$(grep '^Cpus_allowed_list:' /proc/self/status | awk '{print $2}') ok=$ok start=$(date +%FT%T)" > "$LOGDIR/set_ai.log"
[ "$ok" = "1" ] || exit 8
echo "CPU8_FREQ_KHZ=$(cat /sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq 2>/dev/null || echo unknown)" >> "$LOGDIR/set_ai.log"
echo "BIN_SHA256=$(sha256sum ./spine_bench | awk '{print $1}')" >> "$LOGDIR/set_ai.log"
echo "LIB_SHA256=$(sha256sum ./libspert.so.1 | awk '{print $1}')" >> "$LOGDIR/set_ai.log"
export LD_LIBRARY_PATH="$EXP:$HOME/gemm-bench${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
FILTER='^(bench_mmt4d<|bench_mmt4d_self_|bench_mmt4d_transb_f32_m8n16k128)'
log="$LOGDIR/session_1.log"
json="$LOGDIR/session_1.json"
{
  echo "FINAL_SESSION_START session=1 start=$(date +%FT%T) filter=$FILTER"
  taskset -c 8 ./spine_bench --benchmark_filter="$FILTER" --benchmark_color=false \
    --benchmark_out="$json" --benchmark_out_format=json
  rc=$?
  echo "FINAL_SESSION_DONE session=1 rc=$rc end=$(date +%FT%T)"
} > "$log" 2>&1
echo "FINAL_LOG session=1 $log rc=$?" >> "$LOGDIR/progress.log"
echo "FINAL_ALL_DONE end=$(date +%FT%T)" > "$LOGDIR/done.flag"
