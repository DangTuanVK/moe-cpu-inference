#!/bin/bash
# Prompt processing and generation speed of dee --native and llama.cpp, 24 threads, one socket.
# Usage: compare_llama_cpp.sh DEE LLAMA_SERVER MODEL_DIRECTORY
cd "$(dirname "$0")"; Q=$3; T=$(mktemp -d); python3 make_long_prompt.py 2000 > $T/p.txt; O=results/compare_llama_cpp.txt; : > $O
for r in 1 2 3; do echo -n "dee run $r: " >> $O
  OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $1 $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 100 --prompt-file $T/p.txt 2>&1 | grep -a BEST >> $O; done
OMP_PROC_BIND=close taskset -c 0-94:2 $2 -m $Q/UD-Q4_K_M/*-00001-of-00002.gguf --ple $Q/engram/*.gguf_file --host 127.0.0.1 --port 18441 -t 24 -tb 24 -np 1 -c 4096 > $T/s.log 2>&1 & P=$!
for i in $(seq 90); do curl -sf 127.0.0.1:18441/health > /dev/null && break; kill -0 $P || exit 1; sleep 1; done
python3 - $T/p.txt >> $O <<'P'
import json, sys, urllib.request
def query(p, n): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18441/completion", json.dumps(dict(prompt=p, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False)).encode(), {"Content-Type": "application/json"})))["timings"]
query("Hello", 8); p = open(sys.argv[1]).read()
for r in 1, 2, 3:
    t = query(p, 100); print(f"llama.cpp run {r}: prompt {t['prompt_n']} tokens {t['prompt_ms']:.0f} ms ({t['prompt_per_second']:.1f} token/s), generation {t['predicted_per_second']:.2f} token/s")
P
kill $P; wait $P 2>/dev/null; rm -r $T; cat $O
