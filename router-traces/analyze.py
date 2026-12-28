# Expert skew and cache hit rate as a function of capacity. Each record: 40 layers x 8 experts.
import glob, os, numpy as np
from collections import OrderedDict
R = {}
for f in sorted(glob.glob("*.bin")):
    b = np.fromfile(f, np.uint8); n = len(b) // 320
    if n > 20: R[f[:-4]] = b[:n * 320].reshape(n, 40, 8)
print("token:", {k: len(v) for k, v in R.items()})
def count_calls(a): return np.stack([np.bincount(a[:, l].ravel(), minlength=256) for l in range(40)])
C = {k: count_calls(v) for k, v in R.items()}
P = [32, 64, 96, 128, 160, 192]
row = lambda label, v: print(f"{label:44}" + "".join(f"{100*x:7.1f}" for x in v))
print(f"\n{'% of experts kept in cache per layer':44}" + "".join(f"{100*p/256:7.1f}" for p in P))
def hit_rate(train, test):   # keep the p experts with the most calls in train
    o = np.argsort(-train, 1, kind="stable"); s = np.take_along_axis(test, o, 1)
    return [s[:, :p].sum() / test.sum() for p in P]
def mean_of(l): return np.mean(l, 0)
row("random selection", [p / 256 for p in P])
row("oracle (same text)", mean_of([hit_rate(C[k], C[k]) for k in R]))
row("counts from the 5 other texts", mean_of([hit_rate(sum(C[j] for j in R if j != k), C[k]) for k in R]))
text_type = lambda k: k[:-1]
if len({text_type(k) for k in R}) > 1:
    row("counts from other text types", mean_of([hit_rate(sum(C[j] for j in R if text_type(j) != text_type(k)), C[k]) for k in R]))
    if len(R) == 6: row("counts from the same text type", mean_of([hit_rate(C[text_type(k) + "21"[int(k[-1]) - 1]], C[k]) for k in R]))
def lru(seq, p):   # texts concatenated; the first 300 tokens are not counted
    h = t = 0
    for l in range(40):
        c = OrderedDict()
        for i, r in enumerate(seq[:, l]):
            for e in r:
                x = e in c
                if x: c.move_to_end(e)
                else:
                    c[e] = 1
                    if len(c) > p: c.popitem(False)
                if i >= 300: h += x; t += 1
    return h / t
def lfu(seq, p, d=0.998):   # decaying counts starting from 0; keep the p experts with the highest score
    h = t = 0
    for l in range(40):
        s = np.zeros(256); inn = np.zeros(256, bool)
        for i, r in enumerate(seq[:, l]):
            if i >= 300: h += inn[r].sum(); t += 8
            s *= d; s[r] += 1
            for e in r:
                if not inn[e]:
                    if inn.sum() < p: inn[e] = True
                    else:
                        c = np.where(inn)[0]; m = c[np.argmin(s[c])]
                        if s[m] < s[e]: inn[m] = False; inn[e] = True
    return h / t
S = np.concatenate([R[k] for k in sorted(R, key=lambda k: (k[-1], k))])
if len(S) > 400:
    row("LRU, alternating texts", [lru(S, p) for p in P]); row("decaying counts, alternating texts", [lfu(S, p) for p in P])
T = sum(C.values()); s = -np.sort(-T, 1)
print(f"\nPer layer: 10% of experts (26) receive {100*(s[:, :26].sum(1)/s.sum(1)).mean():.0f}% of calls; most skewed layer {100*(s[:, :26].sum(1)/s.sum(1)).max():.0f}%, least skewed {100*(s[:, :26].sum(1)/s.sum(1)).min():.0f}%")
print(f"Never called: {100*(T==0).mean():.1f}%")
print("Overlap with the previous token: %.1f%%" % (100*np.mean([np.mean([len(np.intersect1d(v[i,l], v[i-1,l]))/8 for i in range(1,len(v),4) for l in range(0,40,3)]) for v in R.values()])))
names = list(R); print("Overlap of the 25% most used experts between texts (%):")
top = {k: np.argsort(-C[k], 1)[:, :64] for k in names}
for a in names: print(f"  {a:7}" + "".join(f"{100*np.mean([len(np.intersect1d(top[a][l], top[b][l]))/64 for l in range(40)]):6.0f}" for b in names))
