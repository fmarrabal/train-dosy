from run_python import *
from scipy.io import loadmat
from scipy.sparse import issparse
arm='mf'
folder=Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'dot_expanded_mf'
files=sorted(folder.glob('mf???.mat'))
if len(files)!=768: raise SystemExit(f'Expected 768 checkpoints, found {len(files)}')
bad=L[-1]-L[0]
processed=[]
for m,f in zip(meta,files):
    item=loadmat(f,simplify_cells=True); j=item['j']
    assert int(j['case'])==m['case'] and f.stem==f"mf{m['case']:03d}"
    j={key:(val.item() if isinstance(val,np.generic) else val) for key,val in j.items() if not isinstance(val,np.ndarray)}
    if 'error' in j:
        r=dict(m,**{k:v for k,v in j.items() if k!='case'},method=arm,w1=bad,w1_channel=bad,prediction_available=False)
        processed.append((r,np.zeros(len(L))));continue
    x=item['X']; x=x.toarray() if issparse(x) else np.asarray(x)
    s,a=score(np.ravel(item['D']),x,truth[m['geom']],m['snr'])
    processed.append((dict(m,**s,**{k:v for k,v in j.items() if k!='case'},method=arm,prediction_available=bool(x.sum()>0)),a))
dev=[(r,a) for r,a in processed if r['part']==0]
def quality(c):
    return tuple(np.mean([shoulder(a,*c) for r,a in dev if (r['profile']=='shoulder')==v]) for v in [True,False])
cfg=list(product([.025,.045,.075],[.015,.03,.06,.10,.15]))
eligible=[c for c in cfg if quality(c)[1]<=.10 and quality(c)[0]>0]
c=max(eligible,key=lambda c:(quality(c)[0],-quality(c)[1],c[1])) if eligible else None
(OUT/'mf_calibration.json').write_text(json.dumps(dict(chosen=c,development=[dict(cfg=c,tpr=quality(c)[0],fpr=quality(c)[1]) for c in cfg]),indent=2))
with (OUT/'mf_rows.jsonl').open('w') as f:
    for r,a in processed:
        r['shoulder']=shoulder(a,*c) if c else None
        f.write(json.dumps(r)+'\n')
print('MF scored',len(processed))
