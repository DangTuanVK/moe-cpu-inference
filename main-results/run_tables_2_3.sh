#!/bin/bash
# Tables 2 and 3: same prompts, three runs, rotated order. A run is accepted only if other processes use at most 2 cores.
cd "$(dirname "$0")"; G=$PWD/../engine; B=$PWD/../component-tests; export LD_LIBRARY_PATH=$G/lib; Q=../models/Qwen4-35B-A3B; M=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); E=$(ls $Q/engram/*.gguf_file); V=outputs; mkdir -p $V; TIMEFORMAT='%U %S'
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
clean_run() { # name, prompt file, tokens to generate, program, variables...
  local name=$1 p=$2 g=$3 x=$4; shift 4; local i=0 b n k
  while :; do i=$((i+1)); [ $i -gt 8 ] && { echo "GAVE UP $name"; return; }; $B/wait_idle.sh 3600 || { echo "MACHINE BUSY $name"; return; }; b=$(st); n=$(date +%s%N)
    { time env "$@" OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $G/$x $M --engram $E --native --threads 24 --no-igpu --temp 0 --gen $g --prompt-file $B/$p > $V/$name.out 2> $V/$name.err; } 2> $V/t
    k=$(awk -v b=$(( $(st)-b )) -v n=$(( $(date +%s%N)-n )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' $V/t); awk -v k=$k 'BEGIN{exit !(k<=2)}' && break; echo "rejected: $name [other $k]"; done
  echo "$name [other $k] $(grep -a BEST $V/$name.out | grep -oE '^.[0-9.]+ tok/s|[0-9]+ tok |prefill [^|]*|dense.*lm [0-9.]+ ms' | tr '\n' ' ') $(grep -a 'BATCHED PROMPT' $V/$name.err)"; }
clean_run warmup prompt_short.txt 8 dee_speculative DEE_BATCH=64 DEE_DRAFT=0   # warms up the page cache; not used
for r in 1 2 3; do
  D=(baseline merged batch16 batch64 batch128); for i in 0 1 2 3 4; do c=${D[$(( (i+r)%5 ))]}; case $c in baseline) clean_run prompt.baseline.$r prompt_short.txt 8 dee_baseline X=1;; merged) clean_run prompt.merged.$r prompt_short.txt 8 dee_speculative DEE_BATCH=0 DEE_DRAFT=0;; batch*) clean_run prompt.$c.$r prompt_short.txt 8 dee_speculative DEE_BATCH=${c#batch} DEE_DRAFT=0;; esac; done
  for v in english vietnamese source; do D=(baseline 0 1 3 auto); for i in 0 1 2 3 4; do c=${D[$(( (i+r)%5 ))]}; [ $c = baseline ] && clean_run generation.$v.baseline.$r spec_$v.txt 200 dee_baseline X=1 || clean_run generation.$v.$c.$r spec_$v.txt 200 dee_speculative DEE_DRAFT=$c; done; done
done; echo DONE
