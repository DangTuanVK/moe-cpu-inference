#!/bin/bash
# Measure when the machine is idle; "other" = average number of cores used by other processes during the run. Output: results-moe-block.txt
cd "$(dirname "$0")"; M=$(ls ../models/Qwen4-35B-A3B/UD-Q4_K_M/*-00001-of-00002.gguf); : > results-moe-block.txt
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
for r in 1 2 3; do for t in 4 8 16 24; do
  b0=$(st); t0=$(date +%s%N); TIMEFORMAT='%U %S'
  { time OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 ./moe_block $M $t 60 > .o 2>&1; } 2> .t
  b1=$(st); t1=$(date +%s%N)
  k=$(awk -v b=$((b1-b0)) -v n=$((t1-t0)) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' .t)
  echo "run $r [other $k cores] $(cat .o)" >> results-moe-block.txt
done; done; rm -f .o .t
