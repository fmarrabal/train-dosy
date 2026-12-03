"""Prespecified 90-case expansion of the native-grid DREAM pilot."""
import argparse
import csv
import hashlib
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from scipy.signal import find_peaks
from scipy.stats import wasserstein_distance

from reproduce_dream import SHA256
from train_dosy._frozen.support import Config, fit_support

B = np.linspace(0, .8, 30) * 1e9
BH = (B[:-1] + B[1:]) / 2
PPM = np.linspace(2, 8, 48)
DREAM_D = np.linspace(0, 14, 140)[1:] * 1e-9
TIK_D = np.geomspace(.05e-9, 14e-9, 80)
TK = np.exp(-B[:, None] * TIK_D)
TIK = np.vstack((TK, .1 * np.diff(np.eye(len(TIK_D)), n=2, axis=0)))
GEOMETRIES = [('atomic', *x) for x in product((1.2, 1.6, 2.5), ('full', 'partial'), (.03, .15))]
GEOMETRIES += [('broad', w, '', 0.) for w in (.24, .45)] + [('blank', 0., '', 0.)]
CASES = list(product(range(len(GEOMETRIES)), (30, 80, 200), (0, 1)))
METHODS = ('DREAM-raw', 'RAI-S', 'DOME-S', 'Tikhonov+')
FIELDS = ('geometry', 'kind', 'ratio_or_width', 'overlap', 'weak_amplitude', 'snr',
          'rep', 'method', 'holdout_rmse_sigma', 'w1_logd', 'blank_mass_per_channel',
          'peaks_or_order', 'all_rates_matched', 'weak_matched', 'estimated_total_mass',
          'true_total_mass', 'success', 'seconds', 'error')


def load_dream(root):
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(root))
    os.environ['TYPE'] = 'DOSY'
    from model import model
    model.DEVICE = torch.device('cpu')
    checkpoint = root / 'Result/DOSY/last.ckpt'
    with checkpoint.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
            raise RuntimeError('Checkpoint SHA256 mismatch')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net = model.DReaM_net(**saved.get('hyper_parameters', {}))
    net.load_state_dict(saved['state_dict'], strict=True)
    net.prepare_for_testing()

    def predict(y):
        with torch.inference_mode():
            raw = net(torch.as_tensor(y.T[None], dtype=torch.float32))[0, 0].numpy().T
        a = np.maximum(raw[1:], 0)
        q = np.exp(-B[:, None] * DREAM_D) @ a
        a *= np.maximum(np.sum(y * q, axis=0), 0) / np.maximum(np.sum(q*q, axis=0), 1e-30)
        return DREAM_D, a
    return predict


def target(geometry):
    kind, ratio, overlap, weak = geometry
    peak = lambda c: np.exp(-.5*((PPM-c)/.44)**2)
    if kind == 'atomic':
        d = np.array([3., 3.*ratio]) * 1e-9
        a = np.vstack((peak(4.65), weak * peak(4.65 if overlap == 'full' else 5.3)))
    elif kind == 'broad':
        nodes, weights = np.polynomial.hermite.hermgauss(40)
        d = 3e-9 * np.exp(ratio * np.sqrt(2) * nodes)
        a = weights[:, None] / np.sqrt(np.pi) * peak(4.65)
    else:
        d, a = np.array([]), np.empty((0, len(PPM)))
    if a.size:
        a /= a.sum(axis=0).max()
    return d, a


def distribution_peaks(d, a):
    v = a.sum(1)
    if not v.size or v.max() <= 0:
        return np.empty(0)
    idx, _ = find_peaks(np.r_[0., v, 0.], prominence=.02*v.max())
    return d[idx-1]


def score(d, a, dt, at, hold, sigma, kind, atomic):
    mass = at.sum(0)
    hp = np.exp(-BH[:, None]*d) @ a
    metrics = dict(holdout_rmse_sigma=float(np.sqrt(np.mean((hp-hold)**2))/sigma),
                   estimated_total_mass=float(a.sum()), true_total_mass=float(at.sum()))
    if kind == 'blank':
        metrics['blank_mass_per_channel'] = a.sum()/len(PPM)
    else:
        channel = mass > 1e-3*mass.max()
        vals = [wasserstein_distance(np.log(d), np.log(dt), a[:, j], at[:, j])
                if a[:, j].sum() > 0 else np.log(14/.05) for j in np.flatnonzero(channel)]
        metrics['w1_logd'] = np.average(vals, weights=mass[channel])
    peaks = d if atomic else distribution_peaks(d, a)
    metrics['peaks_or_order'] = len(peaks)
    if kind == 'atomic':
        dif = abs(np.log(peaks[:, None]/dt))
        # The tolerance is capped so neighboring true rates cannot share a window.
        tol = min(.12, .45*np.log(dt[1]/dt[0]))
        i, j = linear_sum_assignment(dif)
        matched = j[dif[i, j] <= tol]
        metrics['all_rates_matched'] = int(len(matched) == len(dt))
        metrics['weak_matched'] = int(1 in matched)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error('invalid shard')
    dream = load_dream(args.upstream.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        for case_index in range(args.shard, len(CASES), args.shards):
            geom, snr, rep = CASES[case_index]
            kind, ratio, overlap, weak = GEOMETRIES[geom]
            dt, at = target(GEOMETRIES[geom])
            clean = np.exp(-B[:, None]*dt) @ at
            hold = np.exp(-BH[:, None]*dt) @ at
            sigma = 1/snr
            y = clean + np.random.default_rng(202612020+case_index).normal(0, sigma, clean.shape)
            for method in METHODS:
                row = dict(geometry=geom, kind=kind, ratio_or_width=ratio, overlap=overlap,
                           weak_amplitude=weak, snr=snr, rep=rep, method=method)
                start = time.perf_counter()
                try:
                    atomic = method in ('RAI-S', 'DOME-S')
                    ok = True
                    if method == 'DREAM-raw':
                        d, a = dream(y)
                    elif method == 'Tikhonov+':
                        d, a = TIK_D, np.stack([nnls(TIK, np.r_[col, np.zeros(len(TIK_D)-2)],
                                                   maxiter=20*len(TIK_D))[0] for col in y.T], axis=1)
                    else:
                        out = fit_support(B, y, sigma, PPM, (.05e-9,14e-9),
                                          method=method.split('-')[0],config=Config(max_components=3))
                        d, a = out['D'], out['A']
                        ok = bool(out['success'])
                    if not np.isfinite(a).all():
                        raise ValueError('nonfinite estimate')
                    row.update(score(d,a,dt,at,hold,sigma,kind,atomic), success=int(ok))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                    row.update(success=0, error=f'{type(e).__name__}: {e}')
                writer.writerow(dict(row, seconds=time.perf_counter()-start))
                f.flush()


if __name__ == '__main__':
    main()
