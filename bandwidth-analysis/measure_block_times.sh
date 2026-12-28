#!/bin/bash
# Time per block of dee --native for different thread counts. Usage: measure_block_times.sh DEE MODEL_DIRECTORY
cd "$(dirname "$0")"; Q=$2; : > results/block_times.txt
for r in 1 2 3; do for t in 1 2 4 8 16 24; do
  g=200; [ $t -le 2 ] && g=60
  echo -n "t=$t run $r: " >> results/block_times.txt
  OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $1 $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads $t --no-igpu --temp 0 --gen $g \
    --prompt "Explain how the Linux page cache works, from read to writeback." 2>&1 | grep -a 'BEST' >> results/block_times.txt
done; done
