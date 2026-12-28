# Summary of measure.sh: median speeds, spread, speedup over the baseline, and whether the generated text is identical.
import glob, os, re, sys, statistics as st
d = sys.argv[1]; R = {}; T = {}; warn = []
for f in sorted(glob.glob(d + '/*.out')):
    n = os.path.basename(f)[:-4]; s = open(f, errors='replace').read(); m = re.search(r'\[([\d.]+) tok/s \| BEST.*?prefill \d+ ms \(([\d.]+) tok/s\)', s)
    if not m or not os.path.exists(f[:-4] + '.info'): warn.append(f'{n}: incomplete'); continue
    k, v, r = n.split('.')
    if k == 'sweep': R.setdefault((k, v), {})[int(r)] = float(m[1]); continue
    i = open(f[:-4] + '.info').read().split(); other, disk = float(i[4]), float(i[6])
    if other > 0.5: warn.append(f'{n}: other programs used {other} cores')
    if disk > 1: warn.append(f'{n}: read {disk} GB from disk; memory may be too small')
    R.setdefault((k, v), []).append(float(m[2] if k == 'prompt' else m[1]))
    T.setdefault(k, {})[n] = s[s.index('OUTPUT START ---') + 16:m.start()]
print(open(d + '/system.txt').read()); print(open(d + '/bandwidth.txt').read())
print('Thread count (tok/s):'); [print(f'  {v:9}', '  '.join(f'{t}: {x:.1f}' for t, x in sorted(R[k, v].items()))) for k, v in R if k == 'sweep']
b, m = open(d + '/threads.txt').read().split(); print(f'Used below: baseline {b} threads, modified {m} threads\n')
print(f'{"test":11}{"variant":10}{"tok/s":>8}{"spread %":>10}{"vs baseline":>13}{"runs":>6}')
for k in 'prompt', 'english', 'vietnamese', 'source':
    for v in 'baseline', 'merged', 'batch64', 'auto':
        x = R.get((k, v))
        if x: y = st.median(x); print(f'{k:11}{v:10}{y:8.2f}{100 * (max(x) - min(x)) / y:10.1f}{y / st.median(R[k, "baseline"]):12.2f}x{len(x):6}'); 
        if x and 100 * (max(x) - min(x)) / st.median(x) > 5: warn.append(f'{k} {v}: spread above 5%')
print()
for k, t in T.items(): u = set(t.values()); print(f'{k}: {len(t)} runs, text', 'identical' if len(u) == 1 else f'DIFFERENT ({len(u)} versions)')
print('\nwarnings:' if warn else '\nno warnings', *warn, sep='\n  ')
