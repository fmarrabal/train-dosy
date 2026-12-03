from generate import *
from statistics import median
from collections import Counter
import csv
rows={}
for name in ['mf','dream','tik']:
    p=OUT/f'{name}_rows.jsonl'
    if not p.exists():continue
    a=[json.loads(s) for s in p.open() if s.strip()]
    v=[r for r in a if r['part']==1]; assert len({r['case'] for r in v})==len(v)
    rows[name]={x['case']:x for x in v}
    if not v: continue
    for group in ['all',*NAMES,*SNR]:
        u=[x for x in v if group=='all' or x['profile']==group or x['snr']==group]
        if not u:continue
        p=[x for x in u if x.get('prediction_available')]
        na=[x for x in u if x.get('shoulder') is not None]
        print(name,group,len(u),'W1',round(np.mean([x['w1'] for x in u]),5),'chan',round(np.mean([x['w1_channel'] for x in u]),5),
              'pred/sigma',round(np.mean([x['pred'] for x in p]),5) if p else None,
              'pred_abs',round(np.mean([x['pred']/x['snr'] for x in p]),6) if p else None,
              'width_mae',round(np.mean([abs(x['width_err']) for x in p]),5) if p else None,
              'physical',len(p),'num',sum(bool(x.get('num')) for x in u) if name=='mf' else None,
              'shoulder_y',sum(bool(x['shoulder']) for x in na) if na else None)
if rows and all(len(r)==512 for r in rows.values()):
    for a,b in [('mf','tik'),('mf','dream'),('tik','dream')]:
        if a not in rows or b not in rows:continue
        rng=np.random.default_rng(202612091)
        banks=[np.array([np.mean([z['w1']-rows[b][i]['w1'] for i,z in rows[a].items() if z['geom']==g]) for g in sorted({z['geom'] for z in rows[a].values() if z['profile']==prof})]) for prof in NAMES]
        bs=np.stack([bb[rng.integers(len(bb),size=(10000,len(bb)))].mean(1) for bb in banks]).mean(0)
        print('PAIRED_W1',a,b,np.mean(banks),np.quantile(bs,[.025,.975]))
f=OUT/'bounds_rows.jsonl'
if f.exists():
    a=[json.loads(s) for s in f.open()]
    for snr in SNR:
        for tag in ['fast4','fast5']:
            nums=[x[tag] for x in a if x['snr']==snr and x['profile']=='shoulder']; valid=[(l,u,t) for l,u,t in nums if l is not None]
            print('BOUNDS',snr,tag,len(nums),len(valid),median([u-l for l,u,t in valid]) if valid else None,sum(l-1e-8<=t<=u+1e-8 for l,u,t in valid))
