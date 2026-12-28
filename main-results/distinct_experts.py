# Distinct experts in B consecutive tokens, and MB of expert weights to load per token.
import glob,numpy as np
R=[np.fromfile(f,np.uint8) for f in sorted(glob.glob('../router-traces/*.bin'))]; R=[b[:len(b)//320*320].reshape(-1,40,8) for b in R]; R=[r for r in R if len(r)>20]
M=20.7e9/40/256/1e6   # average MB per expert (20.7 GB for 40 layers)
print('tokens',sum(map(len,R)),'MB/expert %.2f'%M)
for B in (1,2,3,4,8,16,32,64,128):
    u=[len(np.unique(r[i:i+B,l])) for r in R for i in range(0,len(r)-B+1,max(B,4)) for l in range(0,40)]
    m=np.mean(u); print(f'B={B:3d} distinct experts/layer {m:6.1f}  calls {8*B:4d}  loads/token {m/B:5.2f} = {100*m/B/8:5.1f}%  uniform random {256*(1-(1-8/256)**B):6.1f}  MB/token {40*m/B*M:6.0f}')
