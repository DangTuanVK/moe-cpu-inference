#!/bin/bash
# Generate 200 tokens: ordinary (0), fixed draft length 1 and 3, adaptive (auto). Waits for the batching test to finish.
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/../engine/lib; Q=../models/Qwen4-35B-A3B; M=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); T=$(mktemp -d); TIMEFORMAT='%U %S'
until grep -qE "DONE|XONG" results-batched-prompt.txt; do pgrep -f 'bash ./test_batched_prompt.sh' > /dev/null || break; sleep 3; done
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
for v in english vietnamese source; do for c in 0 1 auto 3; do
  while :; do ./wait_idle.sh 7200 || exit 1; b=$(st); n=$(date +%s%N)
    { time env DEE_DRAFT=$c OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 ../engine/dee_speculative $M --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 200 --prompt-file spec_$v.txt > $T/$v.$c 2> $T/e; } 2> $T/t
    k=$(awk -v b=$(( $(st)-b )) -v n=$(( $(date +%s%N)-n )) '{printf "%.1f", (b/100-$1-$2)/(n/1e9)}' $T/t)
    awk -v k=$k 'BEGIN{exit !(k<=2)}' && break; echo "rejected: $v $c [other $k]"; done
  g=""; [ $c != 0 ] && { cmp -s <(grep -avE 'BEST|Startup|SPECULATIVE' $T/$v.0) <(grep -avE 'BEST|Startup' $T/$v.$c) && g="[text identical]" || g="[TEXT DIFFERENT]"; }
  echo "$v speculation=$c [other $k] $(grep -aoE '[0-9.]+ tok/s \| BEST [0-9.]+ \| [0-9]+ tok' $T/$v.$c) $g"; grep -aA3 'SPECULATIVE' $T/e
done; done; rm -r $T; echo DONE
