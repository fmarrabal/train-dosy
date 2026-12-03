from generate import *
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import importlib.util
import csv
meta=json.loads((OUT/'metadata.json').read_text())
raw=np.memmap(OUT/'continuous_inputs.bin',dtype='<f8',mode='r',shape=(768,96,30))
truth=np.load(OUT/'truth.npy')
dd=np.geomspace(.05e-9,14e-9,80)
maskfor=lambda y,s: y[[0,1,3,4]].mean(0)>2*s
def deposited(d,x):
    lf=np.log(d*1e9); pos=np.clip((lf-L[0])/(L[1]-L[0]),0,len(L)-1)
    lo=np.floor(pos).astype(int); hi=np.minimum(lo+1,len(L)-1)
    z=np.zeros((len(L),x.shape[1]))
    np.add.at(z,lo,(1-(pos-lo))[:,None]*x)
    np.add.at(z,hi,(pos-lo)[:,None]*x)
    return z
def widths(a):
    c=np.cumsum(a/a.sum())
    q=np.interp([.10,.5,.90],c,L)
    return q[2]-q[0],q[1]
def score(d,x,t,snr):
    if not np.all(np.isfinite(x)) or np.any(x<0): raise ValueError('invalid mass')
    z=deposited(d,x); a=z.sum(1); u=t.sum(1); md=float(u.sum())
    width,med=widths(u)
    w=np.nan; m=np.nan
    if a.sum()>0: w,m=widths(a)
    err=np.exp(-np.outer(BH,d))@x-KH@t
    pred=lambda z:np.sqrt(np.mean(z**2))*snr
    mass=t.sum(0); fm=x.sum(0); n=mass>1e-14;
    p=np.cumsum(t[:,n]/mass[n],axis=0)
    q=np.cumsum(z[:,n]/np.maximum(fm[n],1e-300),axis=0)
    wc=np.abs(p-q)[:-1].sum(0)*(L[1]-L[0])
    wc[fm[n]<=0]=L[-1]-L[0]
    wt=L[-1]-L[0] if a.sum()==0 else np.abs(np.cumsum(a/a.sum()-u/md))[:-1].sum()*(L[1]-L[0])
    return dict(w1=float(wt),w1_channel=float(np.average(wc,weights=mass[n])),
                mass_err=float(a.sum()/md-1),width_err=float(w-width),median_err=float(m-med),
                pred=float(pred(err[:29])),extrap=float(pred(err[29:])),coverage=float(mass[fm>0].sum()/md)),a
def shoulder(v,s,prom):
    if v.max()<=0: return False
    v=gaussian_filter1d(v,s/(L[1]-L[0]))
    pk,_=find_peaks(v,prominence=prom*v.max(),distance=int(.17/(L[1]-L[0])))
    if len(pk)<2:return False
    main=pk[np.argmax(v[pk])]
    return any(.15<v[k]/v[main]<.70 and v[main:k+1].min()/v[k]>.40 for k in pk if k>main)
def load_net():
    import torch
    torch.set_num_threads(1)
    upstream=Path(os.environ['DREAM_UPSTREAM'])
    sys.path.insert(0,str(upstream));os.environ['TYPE']='DOSY'
    from model import model
    model.DEVICE=torch.device('cpu')
    f=upstream/'Result/DOSY/last.ckpt'
    with f.open('rb') as h: assert hashlib.file_digest(h,'sha256').hexdigest()=='b52fcf490bd281fac2fce8096bd2e8c26a6097f951dac73c0f1f87bb319f429d'
    z=torch.load(f,map_location='cpu',weights_only=True)
    net=model.DReaM_net(**z['hyper_parameters']);net.load_state_dict(z['state_dict'],strict=True);net.prepare_for_testing()
    return net,torch
def run(arm):
    start=time.monotonic(); dk=np.exp(-np.outer(B,dd))
    if arm=='dream':
        net,torch=load_net(); d=np.linspace(0,14e-9,140)[1:]; Ak=np.exp(-np.outer(B,d))
    bad=L[-1]-L[0]
    def solve(m,lam):
        i=m['case'];t=truth[m['geom']];y=np.asarray(raw[i].T)
        s=1/m['snr']; mask=maskfor(y,s)
        if arm=='dream': mask &= (y[0]>3*s)
        try:
            if arm=='dream':
                x=np.zeros((len(d),96))
                if mask.any():
                    # Preserve original channel positions in CNN; valid channels retain original decays.
                    qin=y.copy(); qin[:,~mask]=np.exp(-B[:,None]*3e-9)
                    with torch.inference_mode(): z=net(torch.tensor(qin.T[None],dtype=torch.float32))[0,0].numpy().T
                    x[:,mask]=np.maximum(z[1:,mask],0)
                    q=Ak@x
                    x[:,mask]*=np.maximum(0,(q[:,mask]*y[:,mask]).sum(0))/np.maximum(1e-30,(q[:,mask]**2).sum(0))
                dout=d
            else:
                M=np.vstack((dk,lam*np.diff(np.eye(len(dd)),n=2,axis=0)));x=np.zeros((len(dd),96))
                for j in np.flatnonzero(mask): x[:,j]=nnls(M,np.r_[y[:,j],np.zeros(len(dd)-2)],maxiter=1600)[0]
                dout=dd
            val,a=score(dout,x,t,m['snr'])
            return dict(m,**val,method=arm,prediction_available=bool(x.sum()>0),masked=int((~mask).sum())),a
        except Exception as e:
            return dict(m,method=arm,error=str(e),w1=bad,w1_channel=bad,prediction_available=False),np.zeros(len(L))
    development=meta[:256];test=meta[256:]
    tried={}
    for lam in ([.03,.1,.3] if arm=='tik' else [None]):
        rr=[solve(m,lam) for m in development]; tried[lam]=rr
        print(arm,'development lambda',lam,'w1',np.mean([r['w1'] for r,a in rr]),flush=True)
    lam=min(tried,key=lambda x:np.mean([r['w1'] for r,a in tried[x]]))
    dev=tried[lam]
    cfgs=list(product([.025,.045,.075],[.015,.03,.06,.10,.15]))
    def quality(c):
        yes=[shoulder(a,*c) for r,a in dev if r['profile']=='shoulder']
        no=[shoulder(a,*c) for r,a in dev if r['profile']!='shoulder']
        return np.mean(yes),np.mean(no)
    acceptable=[c for c in cfgs if quality(c)[1]<=.10 and quality(c)[0]>0]
    c=max(acceptable,key=lambda c:(quality(c)[0],-quality(c)[1],c[1])) if acceptable else None
    (OUT/f'{arm}_calibration.json').write_text(json.dumps(dict(lam=lam,chosen=c,development=[dict(cfg=c,tpr=quality(c)[0],fpr=quality(c)[1]) for c in cfgs]),indent=2))
    print(arm,'calibration locked:',c,flush=True)
    f=(OUT/f'{arm}_rows.jsonl').open('w')
    for r,a in dev:
        r['shoulder']=shoulder(a,*c) if c else None;f.write(json.dumps(r)+'\n')
    for i,m in enumerate(test,1):
        r,a=solve(m,lam);r['shoulder']=shoulder(a,*c) if c else None
        f.write(json.dumps(r)+'\n');f.flush()
        if i%64==0:print(arm,i,'/ 512',round(time.monotonic()-start,1),flush=True)
    f.close()
if __name__=='__main__':run(sys.argv[1])
