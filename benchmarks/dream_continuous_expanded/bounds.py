from run_python import *
from scipy.optimize import linprog
from scipy.stats import norm
# Simultaneous Bonferroni envelope for 30 aggregate observations. No mask:
# a fixed all-channel average preserves known Gaussian variance.
with (OUT/'bounds_rows.jsonl').open('w') as f:
    for m in meta[256:]:
        y=raw[m['case']].mean(0)
        e=norm.ppf(1-.05/(2*30))/(m['snr']*np.sqrt(96))
        lo=y-e; hi=y+e
        A=np.vstack((np.c_[K,-hi],np.c_[-K,lo]))
        Eq=np.r_[np.ones(len(D)),0][None,:]
        d=dict(m)
        for tag,w in [('fast4',4e-9),('fast5',5e-9)]:
            obj=np.r_[(D>=w).astype(float),0]
            vals=[linprog(sign*obj,A_ub=A,b_ub=np.zeros(60),A_eq=Eq,b_eq=[1],bounds=(0,None),method='highs') for sign in [1,-1]]
            if all(a.success for a in vals):
                lower,upper=vals[0].fun,-vals[1].fun
                t=truth[m['geom']].sum(1);actual=t[D>=w].sum()/t.sum()
                d[tag]=[lower,upper,actual]
            else: d[tag]=[None,None,None]
        f.write(json.dumps(d)+'\n');f.flush()
