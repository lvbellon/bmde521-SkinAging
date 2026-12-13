# EXPLORATORY: Amendment 15 AUC by dataset (not pre-registered)

Asked on 2026-12-13 after the primary results were seen. Linear probe, cached out-of-fold scores, 4,000 bootstraps (draws and people). Supplement only.

| Sex | Dataset | Method | Old / young people | AUC balanced [95 % CI] | AUC strong [95 % CI] | Strong - balanced [95 % CI] |
|---|---|---|---|---|---|---|
| female | OneK1K | Each dataset alone (PCA 50) | bal 30.0/60.0, strong 54.0/36.0 | 0.928 [0.891, 0.958] | 0.937 [0.915, 0.958] | +0.009 [-0.029, +0.052] |
| female | OneK1K | No integration (PCA) | bal 30.0/60.0, strong 54.0/36.0 | 0.897 [0.861, 0.930] | 0.915 [0.882, 0.943] | +0.018 [-0.028, +0.065] |
| female | OneK1K | Harmony | bal 30.0/60.0, strong 54.0/36.0 | 0.912 [0.879, 0.941] | 0.806 [0.748, 0.857] | -0.107 [-0.171, -0.046] |
| female | OneK1K | scVI | bal 30.0/60.0, strong 54.0/36.0 | 0.886 [0.831, 0.929] | 0.897 [0.863, 0.927] | +0.011 [-0.043, +0.072] |
| female | OneK1K | scCobra | bal 30.0/60.0, strong 54.0/36.0 | 0.918 [0.886, 0.946] | 0.908 [0.877, 0.937] | -0.010 [-0.052, +0.033] |
| female | OneK1K | scVI-Age v2 | bal 30.0/60.0, strong 54.0/36.0 | 0.933 [0.905, 0.958] | 0.918 [0.892, 0.942] | -0.015 [-0.051, +0.023] |
| female | OneK1K | scVI-Age v2, shuffled ages | bal 30.0/60.0, strong 54.0/36.0 | 0.873 [0.829, 0.913] | 0.882 [0.846, 0.915] | +0.009 [-0.044, +0.065] |
| female | AIDA | Each dataset alone (PCA 50) | bal 30.0/60.0, strong 6.0/84.0 | 0.895 [0.857, 0.929] | 0.888 [0.800, 0.956] | -0.007 [-0.100, +0.070] |
| female | AIDA | No integration (PCA) | bal 30.0/60.0, strong 6.0/84.0 | 0.883 [0.845, 0.916] | 0.901 [0.800, 0.964] | +0.018 [-0.087, +0.096] |
| female | AIDA | Harmony | bal 30.0/60.0, strong 6.0/84.0 | 0.913 [0.884, 0.938] | 0.830 [0.731, 0.911] | -0.083 [-0.188, +0.005] |
| female | AIDA | scVI | bal 30.0/60.0, strong 6.0/84.0 | 0.905 [0.871, 0.936] | 0.921 [0.849, 0.968] | +0.015 [-0.061, +0.075] |
| female | AIDA | scCobra | bal 30.0/60.0, strong 6.0/84.0 | 0.922 [0.893, 0.947] | 0.883 [0.815, 0.942] | -0.039 [-0.112, +0.028] |
| female | AIDA | scVI-Age v2 | bal 30.0/60.0, strong 6.0/84.0 | 0.911 [0.872, 0.943] | 0.940 [0.908, 0.969] | +0.029 [-0.017, +0.078] |
| female | AIDA | scVI-Age v2, shuffled ages | bal 30.0/60.0, strong 6.0/84.0 | 0.915 [0.878, 0.944] | 0.908 [0.838, 0.963] | -0.006 [-0.083, +0.059] |
| male | OneK1K | Each dataset alone (PCA 50) | bal 20.0/48.0, strong 36.0/32.0 | 0.880 [0.823, 0.929] | 0.881 [0.836, 0.923] | +0.001 [-0.067, +0.074] |
| male | OneK1K | No integration (PCA) | bal 20.0/48.0, strong 36.0/32.0 | 0.880 [0.830, 0.924] | 0.855 [0.808, 0.899] | -0.025 [-0.091, +0.041] |
| male | OneK1K | Harmony | bal 20.0/48.0, strong 36.0/32.0 | 0.888 [0.841, 0.931] | 0.687 [0.612, 0.760] | -0.202 [-0.290, -0.113] |
| male | OneK1K | scVI | bal 20.0/48.0, strong 36.0/32.0 | 0.866 [0.813, 0.913] | 0.829 [0.775, 0.879] | -0.037 [-0.109, +0.037] |
| male | OneK1K | scCobra | bal 20.0/48.0, strong 36.0/32.0 | 0.888 [0.836, 0.935] | 0.851 [0.800, 0.898] | -0.037 [-0.106, +0.034] |
| male | OneK1K | scVI-Age v2 | bal 20.0/48.0, strong 36.0/32.0 | 0.914 [0.864, 0.954] | 0.869 [0.825, 0.910] | -0.045 [-0.105, +0.020] |
| male | OneK1K | scVI-Age v2, shuffled ages | bal 20.0/48.0, strong 36.0/32.0 | 0.819 [0.761, 0.871] | 0.813 [0.759, 0.862] | -0.006 [-0.082, +0.071] |
| male | AIDA | Each dataset alone (PCA 50) | bal 20.0/48.0, strong 4.0/64.0 | 0.894 [0.843, 0.939] | 0.887 [0.820, 0.945] | -0.007 [-0.090, +0.071] |
| male | AIDA | No integration (PCA) | bal 20.0/48.0, strong 4.0/64.0 | 0.904 [0.862, 0.943] | 0.872 [0.780, 0.945] | -0.032 [-0.127, +0.053] |
| male | AIDA | Harmony | bal 20.0/48.0, strong 4.0/64.0 | 0.918 [0.877, 0.954] | 0.651 [0.502, 0.787] | -0.268 [-0.419, -0.126] |
| male | AIDA | scVI | bal 20.0/48.0, strong 4.0/64.0 | 0.910 [0.862, 0.950] | 0.761 [0.610, 0.886] | -0.149 [-0.304, -0.015] |
| male | AIDA | scCobra | bal 20.0/48.0, strong 4.0/64.0 | 0.908 [0.869, 0.944] | 0.766 [0.630, 0.882] | -0.142 [-0.282, -0.020] |
| male | AIDA | scVI-Age v2 | bal 20.0/48.0, strong 4.0/64.0 | 0.930 [0.894, 0.960] | 0.870 [0.757, 0.951] | -0.060 [-0.178, +0.031] |
| male | AIDA | scVI-Age v2, shuffled ages | bal 20.0/48.0, strong 4.0/64.0 | 0.914 [0.871, 0.952] | 0.779 [0.642, 0.896] | -0.135 [-0.279, -0.008] |
