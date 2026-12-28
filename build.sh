#!/bin/bash
# Build the baseline (dee_baseline) and the modified engine. Usage: ./build.sh
# Set CXX to change the compiler and ARCH to change the -march value. By default ARCH is icelake-server (used in the paper)
# on CPUs with AVX-512 VNNI, and native on CPUs with AVX-VNNI only (needs GCC 11 or later).
set -e; cd "$(dirname "$0")"; CXX=${CXX:-g++}
if [ -z "$ARCH" ]; then
  if grep -qw avx512_vnni /proc/cpuinfo; then ARCH=icelake-server
  elif grep -qw avx_vnni /proc/cpuinfo && grep -qw gfni /proc/cpuinfo; then ARCH=native
  else echo "This CPU has neither AVX-512 VNNI nor AVX-VNNI with GFNI; the engine does not support it."; exit 1; fi
fi
C="-std=c++20 -O3 -march=$ARCH -fopenmp"; echo "compiler $($CXX -dumpfullversion), -march=$ARCH"
[ -d dynamic-engram-engine ] || git clone -q https://github.com/marcin-titkin/dynamic-engram-engine
git -C dynamic-engram-engine checkout -q -f 3fc6f56
git -C dynamic-engram-engine apply ../vietnamese-letters.patch   # the baseline also needs Vietnamese letters
$CXX $C -Idynamic-engram-engine/src -o engine/dee_baseline dynamic-engram-engine/tools/dynamic_engram_cli.cpp -ldl -lpthread &
$CXX $C -Iengine/src -o engine/dee_pages engine/tools/dynamic_engram_cli.cpp -ldl -lpthread &
wait %1; wait %2
for t in dee dee_q8 dee_trace dee_batched dee_speculative; do ln -sf dee_pages engine/$t; done
$CXX $C -Idynamic-engram-engine/src -o component-tests/moe_block component-tests/moe_block.cpp -ldl -lpthread
if $CXX $C -dM -E -x c++ /dev/null | grep -q __AVX512VNNI__; then   # this test compares the AVX-512 kernels
  $CXX $C -Iengine/src -o component-tests/q8_kernels component-tests/q8_kernels.cpp -ldl -lpthread
fi
echo done
