#!/bin/bash
# p2b_run_micro.sh — p2b_ime2_wide4 微基准板端运行（A100 cpu8，共享锁，set_ai 重试）。
# 用法: bash p2b_run_micro.sh [rounds]
set -u
cd "$HOME/gemm-bench" || exit 2
export LD_LIBRARY_PATH="$HOME/gemm-bench${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ROUNDS="${1:-300}"

exec 9>"$HOME/gemm-bench/board.lock"
flock -w 1800 9 || { echo "P2B_LOCK_TIMEOUT"; exit 7; }

ai_ok=0
for i in $(seq 1 25); do
    echo $$ > /proc/set_ai_thread 2>/dev/null || true
    sleep 0.2
    if grep -Fq '8-15' /proc/self/status 2>/dev/null; then ai_ok=1; break; fi
done
echo "P2B_AI allowed=$(grep Cpus_allowed_list /proc/self/status) ai_ok=$ai_ok"
[ "$ai_ok" = "1" ] || { echo "P2B_AI_NOT_READY"; exit 9; }

echo "=== $(date +%T) p2b_micro rounds=$ROUNDS ==="
grep -m1 -E 'MHz|cpu MHz' /proc/cpuinfo 2>/dev/null || true
./p2b_micro --rounds "$ROUNDS" --cpu 8 > p2b_micro.log 2>&1
rc=$?
tail -n 40 p2b_micro.log
echo "P2B_MICRO_EXIT=$rc"
exit $rc
