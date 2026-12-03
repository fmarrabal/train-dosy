# DREAM pilot (not the published benchmark)

Base TRAIn-DOSY: a892936a0315d98b57dbfde8a9cd7fdd6abd8991.
Upstream DREAM: Vetor7/Uncertainty-Laplace-NMR at 9913be5b42b355736fb87622b3611723d0408d92.
Fetch only Result/DOSY/last.ckpt using Git LFS. The scripts verify its pinned SHA-256 and load with weights_only=True.

Tested on Python 3.12.16 with torch 2.7.1+cpu, torchvision 0.22.1+cpu,
pytorch-lightning 1.9.3, torchmetrics 0.11.4, setuptools 80.9.0,
NumPy 2.2.6 and SciPy 1.17.0. Use an isolated environment.

From the TRAIn-DOSY root:
```bash
PYTHONPATH=src python benchmarks/reproduce_dream.py ../upstream-dream --out results/m6.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/pilot_dream.py ../upstream-dream --out results/pilot.csv
```

M6 reproduces the upstream notebook with the released input and saved MATLAB result.
Its official preprocessing interpolates the 32 measured samples to 30 b values.
The synthetic pilot instead generates observations directly on the native 30-point grid.
Its 29 interleaved holdouts are never used by inversion or amplitude scaling.
The exploratory DREAM adapter uses clipped nonnegative shape and fits a scalar
per channel on the 30 input rows; it does not apply the official sample-specific
plotting thresholds. Null is evaluated by estimated signal mass and holdout
error, not by W1. RAI-S and DOME-S report selected order; DREAM does not.
The synthetic panel has one realization per scenario and is not confirmatory.
It does not cover the planned MF-AUTO/Tikhonov controls, 23-point transfer or
the Monash SEC pilot.

## Expanded 30-point panel

Run `PYTHONPATH=src python benchmarks/panel_dream.py ../upstream-dream --out results/full.csv`
and `PYTHONPATH=src python benchmarks/summarize_dream_panel.py --out results/expanded results/full.csv`.
Use one process, or explicitly partition with `--shards` and `--shard`; the
summarizer refuses missing or duplicate rows. Limit BLAS threads as above.
The 90 cases are 72 two-rate cases, 12 broad unimodal profiles, and six blanks.
They cross three SNRs and two noise seeds per geometry. All four adapters see
the same input; 29 midpoints between observed b values are reserved for scoring
against the noiseless forward model (interior, not extrapolative, validation).
Tikhonov+ uses positive NNLS with a fixed second-difference penalty
(coefficient 0.01 in the squared objective), not CONTIN or a tuned oracle.
The MATLAB-dependent MF-AUTO was not run; MATLAB was unavailable.
Raw distribution peaks use a 2% prominence threshold on the summed output,
distinct from native atomic order. Both rates matched is not a two-component
recovery unless no other peak/rate survives the same rule.

| Method | Discrete W1 in log D | Discrete held-out RMSE / sigma | Both rates matched | Both rates matched with exactly two |
| --- | ---: | ---: | ---: | ---: |
| DREAM-raw | 0.4164 | 0.9151 | 32/72 | 0/72 |
| RAI-S | 0.0565 | 0.1742 | 7/72 | 6/72 |
| DOME-S | 0.0565 | 0.1742 | 7/72 | 6/72 |
| Tikhonov+ | 0.1929 | 0.2284 | 2/72 | 0/72 |

RAI-S and DOME-S selected a single rate in 56/72; their results were effectively
identical. DREAM-raw had more than two peaks in all 72 under the exploratory
peak readout. This is not a test of DREAM's calibrated uncertainty or
sample-specific official plotting filters. In the 12 broad profiles, mean W1
was 0.2016 for Tikhonov+, 0.2444 for each atomic method, and 0.4380 for DREAM-raw.
Atomic methods returned rank zero on the six blanks. No execution failures in
the completed panel. Geometry-cluster resampling describes this designed
panel; two broad geometries cannot support a population inference.
No 23-point transfer or experimental SEC claim follows. Before transferring,
test a common peak readout with thresholds locked on an independent development
panel, score false peaks as well as weak recall, and include a validated
continuous multivariate control where MATLAB is available.
