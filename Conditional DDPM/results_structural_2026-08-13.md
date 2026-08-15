# Canonical probabilistic-skill comparison (40 frames x 20 draws, seed 0)

Metrics — CRPS m/s (proper score, deterministic==MAE; ranked by this), RMSE m/s, angle deg, near_% (per-draw obs consistency), SSR (spread-skill ratio, 1=calibrated), rankOut (rank-histogram outlier rate, 1=flat/ideal, >1=under-dispersed), rawECE (native miscalibration), width90 m/s (interval width AFTER conformal at matched 90% — sharpness-when-honest). SSR/rankOut/rawECE are RAW (pre-conformal); conformal drives SSR→1, rank→flat, ECE→0 for all. rank_ri also in CSV.

```
method              CRPS_m/s  RMSE_m/s   angle  near_%    SSR rankOut  rawECE  width90
hybrid                0.0198    0.0370    25.0    17.4   0.89    1.81   0.112   0.1249
corrdiff              0.0199    0.0370    25.0    16.3   0.76    2.38   0.157   0.1209
corrdiff_sigma        0.0201    0.0380    24.5    17.5   0.94    1.45   0.089   0.1207
direct                0.0209    0.0392    25.4    18.1   0.85    1.98   0.128   0.1311
vcnn                  0.0367    0.0500    32.9    15.1     --      --     nan       --
kernel_analog         0.0421    0.0747    49.5   114.5   1.25    0.68   0.028   0.2445
som                   0.0434    0.0561    34.8    39.4     --      --     nan       --
gp                    0.0580    0.0930    54.2    21.8   0.43    4.56   0.242   0.4168
```

STRUCTURAL (mean field; no double penalty) — SAL on |vorticity| objects (Wernli 2008): S>0 = too blurry/flat, S<0 = too peaked, A = amplitude bias, L = normalized eddy-displacement (0=perfect). S_drw = per-draw SAL S (realistic draws stay ≈0 where the mean must blur). eddyHit = Okubo-Weiss eddy recall; modeDisp = eddy-core displacement (cells); EMD = optimal-transport feature distance; vecCorr = pointwise baseline for contrast.

```
method               SAL_S   SAL_A   SAL_L   S_drw  eddyHit  modeDisp  mode_iou     EMD  vecCorr
hybrid              -0.127  -0.476   0.161   0.022    0.455     20.79     0.256   14.92    0.857
corrdiff            -0.127  -0.476   0.161  -0.008    0.455     20.79     0.256   14.92    0.857
corrdiff_sigma      -0.084  -0.524   0.172   0.011    0.364     21.26     0.210   16.26    0.858
direct              -0.071  -0.542   0.171   0.008    0.273     23.21     0.216   13.68    0.851
vcnn                 0.180  -0.506   0.187   0.180    0.364     24.76     0.178   22.33    0.741
kernel_analog        0.257  -0.695   0.198   0.028    0.091     25.05     0.145   23.84    0.547
som                 -0.130  -0.672   0.285  -0.130    0.091     20.51     0.174   19.84    0.720
gp                   0.728  -0.169   0.176   0.685    0.000     30.63     0.063   25.34    0.325
```

ENSEMBLE EDDY RECALL — A_drw = per-draw SAL amplitude (vs mean-field sal_A: gap = averaging artifact, not model bias). eddyProb = mean probability the ensemble assigns to true eddies; rec_any/maj = truth eddies matched in >=1 / >=50% of draws; rec_near/far = any-draw recall for eddies within/beyond 10 cells of the observation path (far eddies are data-unconstrained — low far recall with high far uncertainty is the honest, desired behavior).

```
method               A_drw  eddyProb  rec_any  rec_maj  rec_near  rec_far
hybrid              -0.204     0.373    0.818    0.455     1.000    0.750
corrdiff            -0.231     0.391    0.818    0.455     1.000    0.750
corrdiff_sigma      -0.159     0.323    1.000    0.364     1.000    1.000
direct              -0.264     0.264    0.727    0.182     0.667    0.750
vcnn                -0.506     0.364    0.364    0.364     0.333    0.375
kernel_analog       -0.029     0.050    0.545    0.000     0.667    0.500
som                 -0.672     0.091    0.091    0.091     0.000    0.125
gp                   1.015     0.000    0.000    0.000     0.000    0.000
```

Reliability diagram (raw | post-conformal): /workspace/ocean/Conditional DDPM/results/structural/reliability_diagram.png
