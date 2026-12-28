#!/bin/bash
# Build, wait until the machine is idle, then measure. Output: results-moe-block.txt. Runs disturbed by other heavy processes are marked "BUSY".
cd "$(dirname "$0")"
M=$(ls ../models/Qwen4-35B-A3B/UD-Q4_K_M/*-00001-of-00002.gguf)
g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I../dynamic-engram-engine/src -o moe_block moe_block.cpp -ldl -lpthread || exit 1
[ "$1" = build ] && exit
# number of busy cores over 3 seconds
busy() { read -r _ a b c i w r < <(grep '^cpu ' /proc/stat); sleep 3; read -r _ A B C I W R < <(grep '^cpu ' /proc/stat); echo $(( (A+B+C-a-b-c) / 300 )); }
: > results-moe-block.txt
quiet=0; until [ $quiet -ge 5 ]; do [ "$(busy)" -le 3 ] && quiet=$((quiet+1)) || { quiet=0; sleep 10; }; done
for r in 1 2 3; do for t in 1 4 8 16 24; do
  n=60; [ $t = 1 ] && n=10
  tr=$(busy); [ $tr -gt 3 ] && tr="BUSY($tr)"
  o=$(OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 ./moe_block $M $t $n 2>&1)
  s=$(busy); [ $s -gt 3 ] && s="BUSY($s)"
  echo "run $r [before $tr, after $s] $o" >> results-moe-block.txt
done; done
echo DONE >> results-moe-block.txt
