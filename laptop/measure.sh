#!/bin/bash
# Compare the baseline and the modified engine on a laptop (Linux or WSL2). Run ../build.sh first.
#   ./measure.sh          full measurement (about 30 to 60 minutes)
#   QUICK=1 ./measure.sh  short check that everything works; not for publication
# Variables: MODEL, ENGRAM (paths; ENGRAM=none runs without the Engram file, for technical tests only), THREADS (thread counts to try), ROUNDS (3), PAUSE (seconds between runs, 20), OUT (result folder).
# A stopped measurement continues when it is started again with the same OUT.
cd "$(dirname "$0")" || exit 1; G=../engine; P=../component-tests; Q=../models/Qwen4-35B-A3B
MODEL=${MODEL:-$(ls $Q/UD-Q4_K_M/*.gguf 2>/dev/null | head -1)}; ENGRAM=${ENGRAM:-$(ls $Q/engram/*.gguf_file 2>/dev/null | head -1)}
EN=(--engram "$ENGRAM"); [ "$ENGRAM" = none ] && EN=()
for f in "$MODEL" "${EN[@]:1}" $G/dee_baseline $G/dee_speculative; do [ -f "$f" ] || { echo "missing file: ${f:-model or Engram file, see README.md}"; exit 1; }; done
N=$(nproc); ROUNDS=${ROUNDS:-3}; PAUSE=${PAUSE:-20}; GEN=200; SWEEP_GEN=48
[ "$QUICK" = 1 ] && { ROUNDS=1; PAUSE=${QUICK_PAUSE:-2}; GEN=32; SWEEP_GEN=16; THREADS=${THREADS:-"4 8"}; }
THREADS=${THREADS:-"4 6 8 10 12 14 16"}; OUT=${OUT:-results$([ "$QUICK" = 1 ] && echo -quick)}; mkdir -p "$OUT"
export HOME=$(mktemp -d); trap 'rm -rf "$HOME"' EXIT   # the engine writes small cache files to $HOME

mem=$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo); need=$(( $(stat -Lc %s "$MODEL") / 1073741824 + 3 ))
echo "memory $mem GB, needed about $need GB"
[ "$mem" -ge "$need" ] || [ "$FORCE" = 1 ] || { echo "Not enough memory: the weights would be read from disk again and again. In WSL2 raise 'memory' in .wslconfig, or set FORCE=1."; exit 1; }
case "$(readlink -f "$MODEL")" in /mnt/[a-z]/*) echo "warning: the model is on a Windows drive (/mnt/...); copy it to the Linux file system";; esac
{ date +%F; uname -r; grep -m1 'model name' /proc/cpuinfo; echo "logical CPUs $N, memory $mem GB"
  for f in /sys/class/power_supply/*/{online,status,capacity}; do [ -r "$f" ] && echo "$(basename "$(dirname "$f")") $(basename "$f") $(cat "$f")"; done
  sha256sum $G/dee_baseline $G/dee_pages | cut -c1-16; stat -Lc '%s bytes' "$MODEL"; } > "$OUT/system.txt"; cat "$OUT/system.txt"

if [ ! -s "$OUT/bandwidth.txt" ]; then
  gcc -O3 -march=native -fopenmp ../bandwidth-analysis/memory_bandwidth.c -o "$HOME/bw" && for t in $THREADS; do [ "$t" -le "$N" ] && "$HOME/bw" "$t"; done | tee "$OUT/bandwidth.tmp"; mv "$OUT/bandwidth.tmp" "$OUT/bandwidth.txt"
fi
echo "reading the weights into memory"; cat "$MODEL" > /dev/null

cpu() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }; disk() { awk '/^pgpgin/{print $2}' /proc/vmstat; }
run() { # name, prompt file, tokens, threads, program, variables...
  local name=$1 p=$2 g=$3 t=$4 x=$5; shift 5; grep -qs '^done' "$OUT/$name.info" && return
  sleep "$PAUSE"; local c0 d0 n0; c0=$(cpu); d0=$(disk); n0=$(date +%s%N); local TIMEFORMAT='%U %S'
  { time env "$@" OMP_NUM_THREADS="$t" $G/$x "$MODEL" "${EN[@]}" --native --threads "$t" --no-igpu --temp 0 --gen "$g" --prompt-file $P/$p > "$OUT/$name.out" 2> "$OUT/$name.err"; } 2> "$HOME/t" || { echo "FAILED: $name"; tail -3 "$OUT/$name.err" "$HOME/t"; return 1; }
  awk -v c=$(( $(cpu)-c0 )) -v d=$(( $(disk)-d0 )) -v n=$(( $(date +%s%N)-n0 )) -v t="$t" 'END{o=(c/100-$1-$2)/(n/1e9); printf "done threads %d other_cores %.1f disk_GB %.2f\n", t, o<0?0:o, d/1048576}' "$HOME/t" > "$OUT/$name.info"
  echo "$name | $(cut -c6- "$OUT/$name.info") | $(grep -a BEST "$OUT/$name.out" | grep -oE '^.[0-9.]+ tok/s|prefill [^|]*' | tr '\n' ' ')"; }

# 1. Thread count: each program is later used with its own fastest count.
for t in $THREADS; do [ "$t" -le "$N" ] || continue
  run sweep.baseline.$t spec_english.txt $SWEEP_GEN "$t" dee_baseline X=1 || exit 1; run sweep.merged.$t spec_english.txt $SWEEP_GEN "$t" dee_speculative DEE_DRAFT=0 || exit 1; done
fastest() { for f in "$OUT"/sweep.$1.*.out; do echo "$(grep -a BEST "$f" | grep -oE '^.[0-9.]+' | tr -d '[') $(basename "$f" .out | sed 's/.*\.//')"; done | sort -rn | head -1 | cut -d' ' -f2; }
[ -s "$OUT/threads.txt" ] || echo "$(fastest baseline) $(fastest merged)" > "$OUT/threads.txt"; read -r TB TM < "$OUT/threads.txt"; echo "fastest thread count: baseline $TB, modified $TM"

# 2. Main measurement, order rotated in every round.
D=(prompt:baseline prompt:merged prompt:batch64 english:baseline english:merged english:auto vietnamese:baseline vietnamese:merged vietnamese:auto source:baseline source:merged source:auto)
for r in $(seq "$ROUNDS"); do for i in "${!D[@]}"; do
  c=${D[$(( (i + 5 * (r - 1)) % ${#D[@]} ))]}; k=${c%:*}; v=${c#*:}; f=spec_$k.txt; g=$GEN; [ $k = prompt ] && { f=prompt_short.txt; g=8; }
  case $v in baseline) run $k.$v.$r $f $g "$TB" dee_baseline X=1;; merged) run $k.$v.$r $f $g "$TM" dee_speculative DEE_DRAFT=0 DEE_BATCH=$([ $k = prompt ] && echo 0 || echo 64);;
    batch64) run $k.$v.$r $f $g "$TM" dee_speculative DEE_DRAFT=0 DEE_BATCH=64;; auto) run $k.$v.$r $f $g "$TM" dee_speculative DEE_DRAFT=auto;; esac || exit 1
done; done
python3 summarize.py "$OUT" | tee "$OUT/summary.txt"
