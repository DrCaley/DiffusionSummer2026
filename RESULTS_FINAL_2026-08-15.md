# Canonical probabilistic-skill comparison (40 frames x 20 draws, seed 0)

Metrics — CRPS m/s (proper score, deterministic==MAE; ranked by this), RMSE m/s, angle deg, near_% (per-draw obs consistency), SSR (spread-skill ratio, 1=calibrated), rankOut (rank-histogram outlier rate, 1=flat/ideal, >1=under-dispersed), rawECE (native miscalibration), width90 m/s (interval width AFTER conformal at matched 90% — sharpness-when-honest). SSR/rankOut/rawECE are RAW (pre-conformal); conformal drives SSR→1, rank→flat, ECE→0 for all. rank_ri also in CSV.

```
method              fCRPS    RMSE  RMSEobs  RMSEun  angle   SSR  cov90  width90
hybrid             0.0190  0.0370   0.0098  0.0387   25.0  0.89  0.899   0.1249
corrdiff           0.0192  0.0370   0.0098  0.0387   25.0  0.76  0.900   0.1209
corrdiff_sigma     0.0193  0.0375   0.0107  0.0391   24.7  0.84  0.900   0.1222
direct             0.0202  0.0392   0.0106  0.0409   25.4  0.85  0.894   0.1311
vcnn               0.0367  0.0500   0.0112  0.0523   32.9    --     --       --
kernel_analog      0.0398  0.0747   0.0563  0.0758   49.5  1.25  0.900   0.2445
coupled_ff         0.0399  0.0666   0.0360  0.0688   43.1  0.49  0.900   0.2694
som                0.0434  0.0561   0.0301  0.0578   34.8    --     --       --
gp                 0.0570  0.0930   0.0116  0.0973   54.2  0.43  0.896   0.4168
```

STRUCTURAL (mean field; no double penalty) — SAL on |vorticity| objects (Wernli 2008): S>0 = too blurry/flat, S<0 = too peaked, A = amplitude bias, L = normalized eddy-displacement (0=perfect). S_drw = per-draw SAL S (realistic draws stay ≈0 where the mean must blur). eddyHit = Okubo-Weiss eddy recall; modeDisp = eddy-core displacement (cells); EMD = optimal-transport feature distance; vecCorr = pointwise baseline for contrast.

```
method            KEratio  KEsmall  specErr  FSSskil  FSS_9  eddyHit  recAny   SAL_S   S_drw
hybrid              1.061    0.802    0.223      4.5  0.565    0.455   0.818  -0.127   0.022
corrdiff            1.061    0.802    0.223      4.5  0.565    0.455   0.818  -0.127  -0.008
corrdiff_sigma      1.020    0.765    0.235      4.5  0.554    0.455   0.818  -0.077   0.002
direct              0.797    0.632    0.253      3.5  0.536    0.273   0.727  -0.071   0.008
vcnn                1.038    0.650    0.341      7.0  0.450    0.364   0.364   0.180   0.180
kernel_analog       0.844    0.555    0.419     17.7  0.131    0.091   0.545   0.257   0.028
coupled_ff          1.106    0.922    0.215      7.3  0.543    0.000   0.273  -0.075   0.108
som                 1.670    0.799    0.379      9.4  0.471    0.091   0.091  -0.130  -0.130
gp                  1.374    1.061    0.452      7.0  0.214    0.000   0.000   0.728   0.685
```

ENSEMBLE EDDY RECALL — A_drw = per-draw SAL amplitude (vs mean-field sal_A: gap = averaging artifact, not model bias). eddyProb = mean probability the ensemble assigns to true eddies; rec_any/maj = truth eddies matched in >=1 / >=50% of draws; rec_near/far = any-draw recall for eddies within/beyond 10 cells of the observation path (far eddies are data-unconstrained — low far recall with high far uncertainty is the honest, desired behavior).

```
method             SSIM  anomCC  poolC4  poolC8  SAL_A  A_drw recNear  recFar    EMD vecCorr
hybrid            0.587   0.844  0.0176  0.0168 -0.476 -0.204   1.000   0.750  14.92   0.857
corrdiff          0.587   0.844  0.0178  0.0170 -0.476 -0.231   1.000   0.750  14.92   0.857
corrdiff_sigma    0.582   0.844  0.0179  0.0171 -0.505 -0.218   1.000   0.750  14.81   0.858
direct            0.575   0.834  0.0188  0.0180 -0.542 -0.264   0.667   0.750  13.68   0.851
vcnn              0.486   0.731  0.0342  0.0328 -0.506 -0.506   0.333   0.375  22.33   0.741
kernel_analog     0.365   0.382  0.0378  0.0379 -0.695 -0.029   0.667   0.500  23.84   0.547
coupled_ff        0.346   0.592  0.0377  0.0352  0.419  0.948   0.333   0.250  24.82   0.670
som               0.469   0.684  0.0411  0.0408 -0.672 -0.672   0.000   0.125  19.84   0.720
gp                0.292   0.273  0.0644  0.0653 -0.169  1.015   0.000   0.000  25.34   0.325
```

WEIGHTED-CATALOG REFERENCE (empirical posterior over ALL catalog fields, likelihood weights with sigma=0.05 — the sigma-dial pins the bandwidth). r_refG/r_refL = corr(model spread map, reference spread map) for the tempered-GLOBAL / LOCALIZED build (localized is the principled one). ESS diagnostics — raw ESS median 1.0 (of ~16840 fields; collapse if ~1), temper T median 512, min local ESS median 20.6.

```
method               r_refG   r_refL
hybrid                0.853    0.744
corrdiff              0.856    0.751
corrdiff_sigma        0.865    0.759
direct                0.853    0.744
vcnn                    nan      nan
kernel_analog         0.638    0.635
coupled_ff            0.512    0.410
som                     nan      nan
gp                    0.436    0.456
```

Reliability diagram (raw | post-conformal): /workspace/ocean/Conditional DDPM/results/final_comparison/reliability_diagram.png
