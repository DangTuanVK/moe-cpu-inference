#!/bin/bash
# Prompt processing speed of --native, token by token and batched. Waits for the Q8 test to finish; disturbed runs are repeated.
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/../engine/lib; Q=../models/Qwen4-35B-A3B; M=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); T=$(mktemp -d); TIMEFORMAT='%U %S'
until grep -qE "DONE|XONG" results-q8-kernels.txt || ! pgrep -f '^/bin/bash ./test_q8_kernels.sh' > /dev/null; do sleep 3; done
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
clean_run() { # text, batch size, kernel
  while :; do ./wait_idle.sh 7200 || exit 1; b=$(st); n=$(date +%s%N)
    { time env DEE_BATCH=$2 DEE_Q8=$3 OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 ../engine/dee_batched $M --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 8 --prompt-file $1 > $T/o 2>&1; } 2> $T/t
    k=$(awk -v b=$(( $(st)-b )) -v n=$(( $(date +%s%N)-n )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' $T/t)
    awk -v k=$k 'BEGIN{exit !(k<=2)}' && break; echo "rejected: $1 batch $2 [other $k]"; done
  echo "$1 batch $2 kernel $3 [other $k] $(grep -a 'BATCHED PROMPT' $T/o) $(grep -a BEST $T/o | grep -oE 'prefill [^|]*|ctx [0-9]+' | tr '\n' ' ')"; }
clean_run prompt_short.txt 0 0
for r in 1 2; do for k in 0 1 4; do clean_run prompt_short.txt 64 $k; done; done
clean_run prompt_short.txt 16 4; clean_run prompt_short.txt 128 4
for r in 1 2 3; do clean_run prompt_long.txt 64 4; done
clean_run prompt_long.txt 128 4; rm -r $T; echo DONE
