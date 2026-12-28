#!/bin/bash
# Original engine and merged MoE. "other" = average number of cores used by other processes. Usage: compare_speed.sh THREADS RUNS TOKENS
export LD_LIBRARY_PATH=$(dirname "$(realpath "$0")")/../engine/lib
cd "$(dirname "$0")"; Q=../models/Qwen4-35B-A3B; t=$1; TIMEFORMAT='%U %S'
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
for r in $(seq $2); do for c in baseline merged; do
  [ $c = baseline ] && x=../engine/dee_baseline || x=../engine/dee
  b0=$(st); t0=$(date +%s%N)
  { time OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $x $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads $t --no-igpu --temp 0 --gen $3 \
    --prompt "Explain how the Linux page cache works, from read to writeback." > /tmp/$c.$t.$r 2>&1; } 2> .t.$t
  k=$(awk -v b=$(( $(st)-b0 )) -v n=$(( $(date +%s%N)-t0 )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' .t.$t)
  echo "$c $t threads run $r [other $k] $(grep -a BEST /tmp/$c.$t.$r | cut -c1-175)"
done; done; rm -f .t.$t
