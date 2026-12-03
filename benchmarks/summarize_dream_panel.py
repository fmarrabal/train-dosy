"""Combine complete shards and summarize paired performance by synthetic geometry."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from panel_dream import CASES, FIELDS, METHODS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('shards', nargs='+', type=Path)
    args = p.parse_args()
    data = {}
    for path in args.shards:
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (*(int(row[x]) for x in ('geometry', 'snr', 'rep')), row['method'])
                if key in data:
                    raise SystemExit(f'Duplicate {key}')
                data[key] = row
    if set(data) != {(*case, method) for case in CASES for method in METHODS}:
        raise SystemExit('Incomplete or unexpected panel')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'panel.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(data[k] for k in sorted(data))
    summary = {}
    for kind in ('atomic', 'broad', 'blank'):
        entry = {}
        for method in METHODS:
            rows = {k[:3]: v for k,v in data.items() if k[-1] == method and v['kind'] == kind}
            fields = ('holdout_rmse_sigma', 'blank_mass_per_channel') if kind == 'blank' else ('holdout_rmse_sigma','w1_logd')
            if kind == 'atomic':
                fields += ('all_rates_matched','weak_matched')
            stats = dict(cases=len(rows), success=sum(int(row['success']) for row in rows.values()),
                         errors=sum(bool(row['error']) for row in rows.values()))
            if kind == 'atomic':
                stats['exact_two_and_both_matched'] = sum(r['all_rates_matched']=='1' and r['peaks_or_order']=='2' for r in rows.values())
                stats['one_peak_or_rank_one'] = sum(r['peaks_or_order']=='1' for r in rows.values())
                stats['more_than_two_peaks_or_rank'] = sum(int(r['peaks_or_order'])>2 for r in rows.values() if r['peaks_or_order'])
            for field in fields:
                values = [float(row[field]) for row in rows.values() if row[field]]
                stats[field] = dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values))) if values else None
                if method=='DREAM-raw' or 'matched' in field:
                    continue
                groups = {}
                for case, row in rows.items():
                    ref = data[(*case, 'DREAM-raw')]
                    if row[field] and ref[field] and int(row['success']) and int(ref['success']):
                        groups.setdefault(case[0], []).append(float(row[field])-float(ref[field]))
                group_means = np.array([np.mean(group) for group in groups.values()])
                if len(group_means)>1:
                    rng = np.random.default_rng(42)
                    draws = rng.choice(group_means, (10000, len(group_means)), replace=True).mean(1)
                    ci = np.quantile(draws, [.025,.975]).tolist()
                else:
                    ci = None
                stats[field+'_vs_dream'] = dict(n_pairs=sum(map(len,groups.values())), geometries=len(groups),
                                               mean_delta=float(group_means.mean()) if groups else None,
                                               resampling_interval=ci)
            entry[method] = stats
        summary[kind] = entry
    atomic = {}
    for method in METHODS:
        for ratio in (1.2, 1.6, 2.5):
            for overlap in ('full', 'partial'):
                r = [v for k,v in data.items() if k[-1]==method and v['kind']=='atomic'
                     and float(v['ratio_or_width'])==ratio and v['overlap']==overlap]
                atomic[f'{method}/{ratio}/{overlap}'] = {
                    'total':len(r),
                    'both_matched':sum(v['all_rates_matched']=='1' for v in r),
                    'weak_matched':sum(v['weak_matched']=='1' for v in r)}
    summary['atomic_strata'] = atomic
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
