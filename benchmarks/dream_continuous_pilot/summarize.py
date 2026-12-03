from pathlib import Path
import numpy as np
import csv,json
p=Path(__file__).parent
rows=[]
for method,fn in [('mf','mf_rows'),('dream','dream_metrics'),('tik','tik_metrics')]:
    a=json.loads((p/(fn+'.json')).read_text())
    assert sorted(x['i'] for x in a)==list(range(48))
    for x in a:
        i=x['i'];x.update(method=method,profile=('narrow','broad','shoulder')[i//16],snr=(30,80,200,500)[(i//4)%4],rep=i%4)
        assert not x.get('error') and all(np.isfinite(x[k]) for k in ('w1','width_signed','tail_signed','pred_rmse_sigma'))
    rows.extend(a)
fields=list(dict.fromkeys(k for x in rows for k in x))
with (p/'results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
for m in ('mf','dream','tik'):
    for g in ('all','narrow','broad','shoulder'):
        a=[x for x in rows if x['method']==m and (g=='all' or x['profile']==g)]
        print(m,g,len(a),*[round(np.mean([f(x) for x in a]),5) for f in (lambda x:x['w1'],lambda x:abs(x['width_signed']),lambda x:abs(x['tail_signed']),lambda x:x['tail_signed'],lambda x:x['tail_true'],lambda x:x['pred_rmse_sigma'])])
    for snr in (30,80,200,500):
        a=[x for x in rows if x['method']==m and x['snr']==snr]
        print(m,snr,'conv',sum(bool(x.get('converged')) for x in a) if m=='mf' else 'NA','pred_abs',np.mean([x['pred_rmse_sigma']/snr for x in a]),'pred_sigma',np.mean([x['pred_rmse_sigma'] for x in a]),'w1',np.mean([x['w1'] for x in a]))
a=[x for x in rows if x['method']=='mf' and not x['converged']]
print('mf warned ranges', min(x['w1'] for x in a), max(x['w1'] for x in a), min(x['pred_rmse_sigma'] for x in a),max(x['pred_rmse_sigma'] for x in a))
