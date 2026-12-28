"""Read the header of a GGUF file, sum parameters and bytes per block, and compute the bytes read per token."""
import collections, re, struct, sys
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 20: ("IQ4_NL", 32, 18), 30: ("BF16", 1, 2), 11: ("Q3_K", 256, 110), 26: ("I32", 1, 4), 27: ("I64", 1, 8)}
f = open(sys.argv[1], "rb"); d = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
read_string = lambda: f.read(d("Q")).decode("utf8", "replace")
def read_value(t):
    if t == 8: return read_string()
    if t == 9: k = d("I"); n = d("Q"); return [read_value(k) for _ in range(n)]
    return d("BbHhIif?_Q"[t] if t < 8 else {10: "Q", 11: "q", 12: "d"}[t])
assert f.read(4) == b"GGUF"; d("I"); nt = d("Q"); nk = d("Q")
kv = {}
for _ in range(nk): k = read_string(); kv[k] = read_value(d("I"))
def block_of(n):
    if re.match(r"blk\.40\.", n): return "MTP (layer 40)"
    if "ple" in n or "engram" in n: return "Engram"
    if "hc" in n: return "Gated Residual"
    if "exps" in n: return "MoE, 256 experts"
    if "shexp" in n or "gate_inp" in n: return "MoE, router and shared expert"
    if n.startswith("token_embd"): return "Embedding"
    if n.startswith("output"): return "Output"
    m = re.match(r"blk\.(\d+)\.", n)
    return ("QSA" if int(m[1]) % 4 == 3 else "Gated DeltaNet") if m else "Other: " + n
P, B, K, T = (collections.defaultdict(collections.Counter) for _ in range(4)); names = collections.defaultdict(list)
for _ in range(nt):
    n = read_string(); sh = [d("Q") for _ in range(d("I"))]; t = d("I"); d("Q")
    n_params = 1
    for x in sh: n_params *= x
    k = block_of(n); ki, a, b = TYPES[t]; P[k][""] += n_params; B[k][""] += n_params // a * b; K[k][ki] += n_params
    names[re.sub(r"blk\.\d+\.", "blk.N.", n) + (" [40]" if n.startswith("blk.40.") else "")].append((sh, ki))
if "-v" in sys.argv:
    for n, l in names.items(): print(f"{n:42} x{len(l):3} {l[0][0]} {sorted({k for _, k in l})}")
tp = tb = td = 0
print(f"{'block':40}{'parameters (M)':>18}{'MB':>10}{'MB read/token':>14}  type")
for k in sorted(P, key=lambda k: -B[k][""]):
    p, b = P[k][""], B[k][""]
    n_read = b / 32 if "256" in k else 0 if "MTP" in k else b / sh[0] * 0 if k == "Embedding" else b
    tp += p; tb += b; td += n_read
    print(f"{k:40}{p / 1e6:18.2f}{b / 1e6:10.1f}{n_read / 1e6:14.1f}  " + ", ".join(f"{a} {100 * c / p:.0f}%" for a, c in K[k].most_common(4)))
print(f"{'total':40}{tp / 1e6:18.2f}{tb / 1e6:10.1f}{td / 1e6:14.1f}")
