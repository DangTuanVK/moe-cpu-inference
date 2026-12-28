#!/bin/bash
# Pages: 0 = file mapping, 1 = copy with 4 KB pages, 2 = copy with 2 MB pages; also 24 and 48 threads on the same 24 cores.
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/../engine/lib; Q=../models/Qwen4-35B-A3B; M=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); T=$(mktemp -d); TIMEFORMAT='%U %S'
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
clean_run() { # pages, threads, speculation, run
  while :; do ./wait_idle.sh 20000 || exit 1; b=$(st); n=$(date +%s%N)
    { time env DEE_PAGES=$1 DEE_DRAFT=$3 OMP_PROC_BIND=close OMP_PLACES="{0}:$2:2" taskset -c 0-94:2 ../engine/dee_pages $M --engram $Q/engram/*.gguf_file --native --threads $2 --no-igpu --temp 0 --gen 120 --prompt-file prompt_short.txt > $T/o 2> $T/e; } 2> $T/t
    other_cores=$(awk -v b=$(( $(st)-b )) -v n=$(( $(date +%s%N)-n )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' $T/t)
    awk -v k=$other_cores 'BEGIN{exit !(k<=2)}' && break; echo "rejected: pages $1 thread $2 [other $other_cores]"; done
  grep -avE 'BEST|Startup' $T/o > $T/v; [ -f $T/baseline ] || cp $T/v $T/baseline; cmp -s $T/baseline $T/v && g=identical || g=DIFFERENT
  echo "pages=$1 threads=$2 speculation=$3 run $4 [other $other_cores] text $g | prompt $(grep -a 'BATCHED PROMPT' $T/e | grep -oE '[0-9.]+ tok/s.*') | generation $(grep -a BEST $T/o | grep -oE '^.[0-9.]+ tok/s|dense.*lm [0-9.]+ ms' | tr '\n' ' ') $(grep -a '^\[PAGES' $T/e)"; }
for r in 1 2 3; do for m in 0 1 2; do clean_run $m 24 0 $r; done; done
for r in 1 2; do clean_run 0 48 0 $r; done
clean_run 2 24 auto 1; rm -r $T; echo DONE
