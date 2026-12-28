#!/bin/bash
# Build the baseline (dee_baseline) and the modified engine. Usage: ./build.sh   (set CXX to change the compiler)
set -e; cd "$(dirname "$0")"; CXX=${CXX:-g++}; C="-std=c++20 -O3 -march=icelake-server -fopenmp"
[ -d dynamic-engram-engine ] || git clone -q https://github.com/marcin-titkin/dynamic-engram-engine
git -C dynamic-engram-engine checkout -q -f 3fc6f56
git -C dynamic-engram-engine apply ../vietnamese-letters.patch   # the baseline also needs Vietnamese letters
$CXX $C -Idynamic-engram-engine/src -o engine/dee_baseline dynamic-engram-engine/tools/dynamic_engram_cli.cpp -ldl -lpthread &
$CXX $C -Iengine/src -o engine/dee_pages engine/tools/dynamic_engram_cli.cpp -ldl -lpthread &
wait %1; wait %2
for t in dee dee_q8 dee_trace dee_batched dee_speculative; do ln -sf dee_pages engine/$t; done
$CXX $C -Idynamic-engram-engine/src -o component-tests/moe_block component-tests/moe_block.cpp -ldl -lpthread
$CXX $C -Iengine/src -o component-tests/q8_kernels component-tests/q8_kernels.cpp -ldl -lpthread
echo done
