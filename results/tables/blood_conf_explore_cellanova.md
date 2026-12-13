# EXPLORATORY: CellANOVA on the Amendment 15 subsamples (not pre-registered)

Dropped from the primary analysis (section 9.1). Same settings, except that folds failing with ARPACK error 3 were retried with a new random start. Paired bootstrap against scVI uses its own resamples (seed 15), so its CIs are not the primary ones. Supplement only.

Folds needing a retry: 1 of 150.

| Level | Sex | Probe | AUC [95 % CI] | CellANOVA - scVI [95 % CI] | Passes selection rule |
|---|---|---|---|---|---|
| balanced | female | linear | 0.887 [0.862, 0.911] | -0.009 [-0.033, +0.019] | False |
| balanced | female | knn | 0.890 [0.865, 0.912] | -0.023 [-0.041, -0.004] | False |
| balanced | male | linear | 0.860 [0.822, 0.894] | -0.028 [-0.057, +0.002] | False |
| balanced | male | knn | 0.888 [0.853, 0.919] | -0.024 [-0.048, -0.001] | False |
| partial | female | linear | 0.882 [0.851, 0.911] | -0.025 [-0.051, +0.000] | False |
| partial | female | knn | 0.891 [0.860, 0.919] | -0.023 [-0.043, -0.005] | False |
| partial | male | linear | 0.845 [0.789, 0.897] | -0.032 [-0.077, +0.012] | False |
| partial | male | knn | 0.894 [0.860, 0.926] | -0.028 [-0.054, -0.002] | False |
| strong | female | linear | 0.881 [0.837, 0.920] | -0.028 [-0.066, +0.010] | False |
| strong | female | knn | 0.901 [0.850, 0.938] | -0.016 [-0.060, +0.020] | False |
| strong | male | linear | 0.781 [0.687, 0.866] | -0.014 [-0.086, +0.044] | False |
| strong | male | knn | 0.851 [0.801, 0.899] | -0.022 [-0.063, +0.024] | False |
