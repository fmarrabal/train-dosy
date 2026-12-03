from pathlib import Path
import numpy as np, json, hashlib, sys, os, time
from itertools import product
from scipy.signal import find_peaks
from scipy.stats import skewnorm
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get("DOSY_RUN", ROOT/"run"))
OUT.mkdir(parents=True,exist_ok=True)
B=np.linspace(0,.8e9,30)
BH=np.r_[(B[:-1]+B[1:])/2,[.9e9,1e9,1.1e9]]
L=np.linspace(np.log(.05),np.log(14),768)
D=np.exp(L)*1e-9
PPM=np.linspace(2,8,96)
SNR=[30,80,200,500]
NAMES=['narrow','wide','skew','shoulder']
K=np.exp(-np.outer(B,D))
KH=np.exp(-np.outer(BH,D))
def geom(part, typ, j):
    rng=np.random.default_rng(np.random.SeedSequence(202612021,spawn_key=(9,part,typ,j)))
    for _ in range(500):
        mu=np.log(rng.uniform(2.4,4.0))
        w=rng.uniform(.09,.17) if typ==0 else rng.uniform(.26,.43)
        frac=rng.uniform(.16,.27)
        shift=rng.uniform(.32,.54)
        def shape(m):
            if typ<2: v=np.exp(-.5*((L-m)/w)**2)
            elif typ==2: v=skewnorm.pdf((L-m)/w, a=5 if j%2 else -5)
            else:
                q=np.exp(-.5*((L-m)/.15)**2); r=np.exp(-.5*((L-m-shift)/.105)**2)
                v=(1-frac)*q/q.sum()+frac*r/r.sum()
            if v[0]+v[-1]>=.002*v.max(): return None
            return v/v.sum()
        c=rng.uniform(3.8,5.1)
        a=np.exp(-.5*((PPM-c)/rng.uniform(.32,.54))**2)
        p=shape(mu)
        if p is None: continue
        x=p[:,None]*a
        if j%2:
            q=np.exp(-.5*((PPM-c-rng.uniform(.38,.66))/rng.uniform(.35,.52))**2)
            z=shape(mu+rng.uniform(-.075,.075))
            if z is None: continue
            x+=z[:,None]*q*rng.uniform(.45,.82)
        x/=x.sum(0).max()
        agg=x.sum(1)
        peaks,_=find_peaks(agg,prominence=.015*agg.max())
        if typ!=3 and len(peaks)==1: return x
        if typ==3 and len(peaks)==2:
            lo,hi=peaks
            ratio=agg[hi]/agg[lo]
            valley=agg[lo:hi+1].min()/agg[hi]
            if .20<ratio<.65 and .60<valley<.95:
                return x
    raise RuntimeError(f'no validated geometry {part} {typ} {j}')
def build():
    meta=[]; truths=[]; seen=set()
    with (OUT/'continuous_inputs.bin').open('wb') as f:
        for part,k in [(0,4),(1,8)]:
            for typ,j in product(range(4),range(k)):
                x=geom(part,typ,j); xhash=hashlib.sha256(x.tobytes()).hexdigest()
                assert xhash not in seen; seen.add(xhash)
                g=len(truths);truths.append(x)
                clean=K@x
                for n,r in product(range(4),range(4)):
                    seed=np.random.SeedSequence(202612021,spawn_key=(2,part,typ*k+j,n,r))
                    y=clean+np.random.default_rng(seed).standard_normal(clean.shape)/SNR[n]
                    y.astype('<f8').ravel(order='F').tofile(f)
                    meta.append(dict(case=len(meta),geom=g,part=part,profile=NAMES[typ],snr=SNR[n],rep=r))
    assert len(meta)==768
    np.save(OUT/'truth.npy',truths)
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(hashlib.sha256((OUT/'continuous_inputs.bin').read_bytes()).hexdigest())
if __name__=='__main__': build()
