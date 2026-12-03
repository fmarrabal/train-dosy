import json,sys,hashlib,os,csv
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.stats import wasserstein_distance

root=Path(__file__).parent
B=np.linspace(0,.8e9,30)
BH=(B[:-1]+B[1:])/2
D=np.geomspace(.05e-9,14e-9,256)
window=3e-9*np.exp(.27)
amp=np.array([.56,.74,.9,1.,.96,.79,.64,.53])
ker=lambda b,d: np.exp(-b[:,None]*d)
def shape(center,width):
    s=np.exp(-.5*(np.log(D/center)/width)**2)
    return s/s.sum()
profiles=[shape(3e-9,.12),shape(3e-9,.38),.83*shape(3e-9,.21)+.17*shape(4.5e-9,.12)]
def get(i):
    g,n,r=i//16,(i//4)%4,i%4
    snr=(30,80,200,500)[n]
    s=profiles[g]
    x=s[:,None]*amp
    y=ker(B,D)@x+np.random.default_rng(np.random.SeedSequence(202612031,spawn_key=(g,n,r))).normal(size=(30,8))/snr
    return ['narrow','broad','shoulder'][g],snr,r,x,y
def score(d,x,truth,snr):
    ref=truth.sum(1); est=x.sum(1)
    if not np.all(np.isfinite(x)) or np.any(x<0) or est.sum()<=0: raise ValueError('invalid mass')
    def stat(d,m):
        l=np.log(d); p=m/m.sum()
        return np.sqrt(np.dot(p,(l-np.dot(p,l))**2)),p[d>=window].sum()
    w,f=stat(d,est); v,t=stat(D,ref)
    return dict(w1=wasserstein_distance(np.log(d),np.log(D),est,ref),width_signed=w-v,tail_signed=f-t,tail_true=t,pred_rmse_sigma=float(np.sqrt(np.mean((ker(BH,d)@x-ker(BH,D)@truth)**2))*snr))
def dream():
    import torch
    torch.set_num_threads(1)
    upstream=Path(os.environ['DREAM_UPSTREAM']).resolve()
    sys.path.insert(0,str(upstream))
    os.environ['TYPE']='DOSY'
    from model import model
    model.DEVICE=torch.device('cpu')
    p=upstream/'Result/DOSY/last.ckpt'
    with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='b52fcf490bd281fac2fce8096bd2e8c26a6097f951dac73c0f1f87bb319f429d'
    z=torch.load(p,map_location='cpu',weights_only=True)
    net=model.DReaM_net(**z.get('hyper_parameters',{}))
    net.load_state_dict(z['state_dict'],strict=True);net.prepare_for_testing()
    d=np.linspace(0,14e-9,140)[1:]
    def fit(y):
        if np.any(y[0]<=0): raise ValueError('invalid b0')
        with torch.inference_mode():
            x=np.maximum(net(torch.tensor((y/y[:1]).T[None],dtype=torch.float32))[0,0].numpy().T[1:],0)
        q=ker(B,d)@x
        x*=np.maximum(0,(q*y).sum(0))/np.maximum(1e-30,(q*q).sum(0))
        return d,x
    return fit
arm=sys.argv[1]
if arm=='inputs':
    # Binary exact doubles, Fortran order, one case at a time; no truth in solver input.
    with (root/'inputs.bin').open('wb') as f:
        for i in range(48): f.write(np.asarray(get(i)[-1],dtype='<f8').tobytes(order='F'))
    print(hashlib.sha256((root/'inputs.bin').read_bytes()).hexdigest())
else:
    if arm=='dream': fit=dream()
    if arm=='tik':
        d=np.geomspace(.05e-9,14e-9,80)
        A=np.vstack((ker(B,d),.1*np.diff(np.eye(80),n=2,axis=0)))
        fit=lambda y:(d,np.column_stack([nnls(A,np.r_[c,np.zeros(78)],maxiter=1600)[0] for c in y.T]))
    rows=[]
    for i in range(48):
        g,snr,r,t,y=get(i)
        row=dict(i=i,profile=g,snr=snr,rep=r,method=arm)
        try:
            if arm=='mf':
                j=json.loads((root/f'mf{i:02}.json').read_text())
                d,x=np.array(j['D_grid']),np.array(j['X'])
                row.update(rank=j['selected_rank'],success=j['success'],converged=j['num'],compatible=j['compat'],exit=j['exit_reason'])
            else: d,x=fit(y)
            row.update(score(d,x,t,snr))
        except Exception as e: row['error']=str(e)
        rows.append(row)
    (root/f'{arm}_metrics.json').write_text(json.dumps(rows,indent=2))
    print(arm,'scored',sum('w1' in x for x in rows))
