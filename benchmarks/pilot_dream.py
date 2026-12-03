"""Exploratory native-grid comparison, separate from the published frozen benchmark."""
import argparse, csv, hashlib, os, sys, time
from pathlib import Path
import numpy as np

from scipy.stats import wasserstein_distance
from reproduce_dream import SHA256
from train_dosy._frozen.support import Config, fit_support

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('upstream', type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
root = a.upstream.resolve()
import torch
torch.set_num_threads(2)
sys.path.insert(0, str(root))
os.environ['TYPE'] = 'DOSY'
from model import model
model.DEVICE = torch.device('cpu')
ckpt = root / 'Result/DOSY/last.ckpt'
with ckpt.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
        raise SystemExit('Checkpoint SHA256 mismatch')
w = torch.load(ckpt, map_location='cpu', weights_only=True)
net = model.DReaM_net(**w.get('hyper_parameters', {}))
net.load_state_dict(w['state_dict'], strict=True)
del w
net.prepare_for_testing()

# Physical SI conversion preserves the native dimensionless product bD.
b = np.linspace(0, .8, 30) * 1e9
bh = (b[:-1] + b[1:]) / 2
ppm = np.linspace(1, 9, 64)
grid = np.linspace(0, 14, 140) * 1e-9
sigma = .01
rows = []
for k, case in enumerate(('separated', 'weak', 'blank', 'broad')):
    rng = np.random.default_rng(90730 + k)
    if case == 'broad':
        nodes, weights = np.polynomial.hermite.hermgauss(40)
        dt = 3e-9 * np.exp(.35 * np.sqrt(2) * nodes)
        at = weights[:, None] / np.sqrt(np.pi) * np.exp(-.5*((ppm-5)/.6)**2)
    elif case == 'blank':
        dt, at = np.array([]), np.empty((0, len(ppm)))
    else:
        dt = np.array([2., 6.])*1e-9
        at = np.exp(-.5*((ppm[None,:]-np.array([[4.5],[5.3]]))/.55)**2)
        if case == 'weak':
            at[1] *= .06
    clean = np.exp(-b[:,None]*dt)@at
    holdout = np.exp(-bh[:,None]*dt)@at
    y = clean + rng.normal(0,sigma,clean.shape)
    for method in ('DREAM-raw', 'RAI-S', 'DOME-S'):
        start=time.perf_counter()
        if method == 'DREAM-raw':
            with torch.inference_mode():
                out = net(torch.as_tensor(y.T[None], dtype=torch.float32))[0,0].numpy().T
            # Explicit mass rule; no upstream sample-specific plotting thresholds.
            # Remove the nonphysical zero bin; estimate nonnegative channel mass
            # via forward least squares without changing the predicted shape.
            d = grid[1:]
            amp = np.maximum(out[1:], 0)
            q = np.exp(-b[:,None]*d) @ amp
            scale = np.maximum(np.sum(y*q, axis=0),0)/np.maximum(np.sum(q*q,axis=0),1e-30)
            amp *= scale
            rank = None
        else:
            out=fit_support(b,y,sigma,ppm,(.05e-9,14e-9),method=method.split('-')[0],config=Config(max_components=3))
            d, amp = out['D'], out['A']
            rank = len(d)
        pred = np.exp(-bh[:,None]*d)@amp
        true_mass = at.sum(0)
        if true_mass.sum():
            wd=[]
            for j in np.flatnonzero(true_mass > 0):
                wd.append(wasserstein_distance(np.log(d),np.log(dt),amp[:,j],at[:,j]) if amp[:,j].sum()>0 else np.log(14/.05))
            w1=float(np.average(wd,weights=true_mass[true_mass>0]))
        else:
            w1=None
        rows.append(dict(case=case,method=method,rank=rank,w1_logD=w1,estimated_mass=float(amp.sum()),
                         true_mass=float(at.sum()),holdout_rmse_sigma=float(np.sqrt(np.mean((pred-holdout)**2))/sigma),seconds=time.perf_counter()-start))
        print(rows[-1],flush=True)
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
