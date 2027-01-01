#!/bin/bash
# p2b_run_ime2_v1.sh — p2b_ime2_v1 单形状交错计时（official / wide4 / v1，板端 A100 cpu8）。
# 用法: sh p2b_run_ime2_v1.sh <M> <N> <K> [iters] [warmup] [rounds]
# 输出: stdout（由外层重定向到 p2b_ime2_v1_<M>x<N>x<K>_s<session>.log）
set -u
M=${1:-784}; N=${2:-512}; K=${3:-128}
IT=${4:-30}; WU=${5:-5}; RD=${6:-5}

cd "$HOME/gemm-bench" || exit 2

exec 9> "$HOME/gemm-bench/board.lock"
if ! flock -w 1800 9; then echo "P2B_V1_LOCK_TIMEOUT"; exit 7; fi

# 迁移到 A100 cpu8-15（瞬时 EINVAL 重试），并校验掩码。
ok=0
for i in $(seq 1 60); do
  echo $$ > /proc/set_ai_thread 2>/dev/null || true
  sleep 0.2
  mask=$(grep '^Cpus_allowed_list:' /proc/self/status 2>/dev/null | awk '{print $2}')
  case "$mask" in
    *8-15*) ok=1; break;;
  esac
done
echo "P2B_V1_SET_AI mask=$(grep '^Cpus_allowed_list:' /proc/self/status | awk '{print $2}') ok=$ok"
if [ "$ok" != "1" ]; then echo "P2B_V1_SET_AI_FAILED"; exit 8; fi

echo "P2B_V1_RUN M=$M N=$N K=$K iters=$IT warmup=$WU rounds=$RD start=$(date +%T)"
./p2b_ime2_v1 "$M" "$N" "$K" --iters "$IT" --warmup "$WU" --rounds "$RD" \
  --cpu 8 --order mi_outer --variants official,wide4,v1
rc=$?
echo "P2B_V1_DONE rc=$rc end=$(date +%T)"
exit $rc
