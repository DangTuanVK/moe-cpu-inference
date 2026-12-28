#!/bin/bash
# Q8_0 kernels alone and in the engine; if other processes use more than 2 cores, wait and repeat the run.
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/../engine/lib; Q=../models/Qwen4-35B-A3B; M=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); T=$(mktemp -d); TIMEFORMAT='%U %S'
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
clean_run() { local label=$1 t=$2; shift 2
  while :; do ./wait_idle.sh 3600 || exit 1; b=$(st); n=$(date +%s%N)
    { time OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 "$@" > $T/o 2>&1; } 2> $T/t
    k=$(awk -v b=$(( $(st)-b )) -v n=$(( $(date +%s%N)-n )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' $T/t)
    awk -v k=$k 'BEGIN{exit !(k<=2)}' && break; echo "rejected: $label [other $k]"; done
  echo "$label [other $k] $(grep -aE 'BEST|matrices' $T/o | cut -c1-420)"; }
for t in 1 4 8 16 24; do clean_run kernel $t ./q8_kernels $M $t 15; done
for r in 1 2 3; do for q in 0 1 4; do clean_run "engine DEE_Q8=$q run $r" 24 env DEE_Q8=$q ../engine/dee_q8 $M --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 100 --prompt "Explain how the Linux page cache works, from read to writeback."; cp $T/o output-q8.$q; done; done
for k in 1 4; do cmp <(grep -avE 'BEST|Startup' output-q8.0) <(grep -avE 'BEST|Startup' output-q8.$k) && echo "text with DEE_Q8=$k identical"; done; rm -r $T; echo DONE
