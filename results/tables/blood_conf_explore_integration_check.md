# EXPLORATORY: integration check by dataset (not pre-registered)

Within each dataset: age AUC (old vs young, linear probe, out-of-fold) after integration minus the AUC of the same dataset analysed alone (PCA 50, no integration). Negative with a CI below 0 = integration removed age in that dataset (**flagged**). Paired bootstrap (4,000; draws and people). Asked on 2026-12-13 after the primary results were seen. Supplement only.

| Level | Sex | Dataset | Old / young | Method | AUC integrated | AUC alone | Integrated - alone [95 % CI] |
|---|---|---|---|---|---|---|---|
| balanced | female | OneK1K | 30/60 | No integration (PCA) | 0.897 | 0.928 | -0.031 [-0.060, -0.005] **flagged** |
| balanced | female | OneK1K | 30/60 | Harmony | 0.912 | 0.928 | -0.016 [-0.042, +0.009] |
| balanced | female | OneK1K | 30/60 | scVI | 0.886 | 0.928 | -0.042 [-0.100, +0.003] |
| balanced | female | OneK1K | 30/60 | scCobra | 0.918 | 0.928 | -0.010 [-0.037, +0.018] |
| balanced | female | OneK1K | 30/60 | scVI-Age v2 | 0.933 | 0.928 | +0.005 [-0.017, +0.028] |
| balanced | female | AIDA | 30/60 | No integration (PCA) | 0.883 | 0.895 | -0.012 [-0.033, +0.005] |
| balanced | female | AIDA | 30/60 | Harmony | 0.913 | 0.895 | +0.018 [-0.004, +0.039] |
| balanced | female | AIDA | 30/60 | scVI | 0.905 | 0.895 | +0.010 [-0.020, +0.044] |
| balanced | female | AIDA | 30/60 | scCobra | 0.922 | 0.895 | +0.027 [+0.002, +0.053] |
| balanced | female | AIDA | 30/60 | scVI-Age v2 | 0.911 | 0.895 | +0.015 [-0.001, +0.033] |
| balanced | male | OneK1K | 20/48 | No integration (PCA) | 0.880 | 0.880 | -0.000 [-0.031, +0.031] |
| balanced | male | OneK1K | 20/48 | Harmony | 0.888 | 0.880 | +0.008 [-0.019, +0.038] |
| balanced | male | OneK1K | 20/48 | scVI | 0.866 | 0.880 | -0.014 [-0.059, +0.034] |
| balanced | male | OneK1K | 20/48 | scCobra | 0.888 | 0.880 | +0.008 [-0.020, +0.039] |
| balanced | male | OneK1K | 20/48 | scVI-Age v2 | 0.914 | 0.880 | +0.034 [-0.000, +0.073] |
| balanced | male | AIDA | 20/48 | No integration (PCA) | 0.904 | 0.894 | +0.010 [-0.010, +0.032] |
| balanced | male | AIDA | 20/48 | Harmony | 0.918 | 0.894 | +0.024 [+0.003, +0.050] |
| balanced | male | AIDA | 20/48 | scVI | 0.910 | 0.894 | +0.015 [-0.009, +0.042] |
| balanced | male | AIDA | 20/48 | scCobra | 0.908 | 0.894 | +0.014 [-0.016, +0.049] |
| balanced | male | AIDA | 20/48 | scVI-Age v2 | 0.930 | 0.894 | +0.036 [+0.008, +0.066] |
| balanced | both | OneK1K | 50/108 | No integration (PCA) | 0.890 | 0.909 | -0.019 [-0.039, +0.003] |
| balanced | both | OneK1K | 50/108 | Harmony | 0.901 | 0.909 | -0.008 [-0.028, +0.014] |
| balanced | both | OneK1K | 50/108 | scVI | 0.875 | 0.909 | -0.035 [-0.072, +0.001] |
| balanced | both | OneK1K | 50/108 | scCobra | 0.907 | 0.909 | -0.003 [-0.023, +0.020] |
| balanced | both | OneK1K | 50/108 | scVI-Age v2 | 0.925 | 0.909 | +0.016 [-0.003, +0.036] |
| balanced | both | AIDA | 50/108 | No integration (PCA) | 0.891 | 0.896 | -0.005 [-0.022, +0.010] |
| balanced | both | AIDA | 50/108 | Harmony | 0.914 | 0.896 | +0.017 [+0.002, +0.033] |
| balanced | both | AIDA | 50/108 | scVI | 0.907 | 0.896 | +0.011 [-0.012, +0.033] |
| balanced | both | AIDA | 50/108 | scCobra | 0.916 | 0.896 | +0.020 [+0.002, +0.037] |
| balanced | both | AIDA | 50/108 | scVI-Age v2 | 0.916 | 0.896 | +0.020 [+0.006, +0.035] |
| partial | female | OneK1K | 45/45 | No integration (PCA) | 0.895 | 0.933 | -0.038 [-0.062, -0.017] **flagged** |
| partial | female | OneK1K | 45/45 | Harmony | 0.857 | 0.933 | -0.076 [-0.104, -0.050] **flagged** |
| partial | female | OneK1K | 45/45 | scVI | 0.884 | 0.933 | -0.049 [-0.081, -0.023] **flagged** |
| partial | female | OneK1K | 45/45 | scCobra | 0.903 | 0.933 | -0.030 [-0.056, -0.008] **flagged** |
| partial | female | OneK1K | 45/45 | scVI-Age v2 | 0.923 | 0.933 | -0.010 [-0.039, +0.021] |
| partial | female | AIDA | 15/75 | No integration (PCA) | 0.908 | 0.915 | -0.007 [-0.029, +0.011] |
| partial | female | AIDA | 15/75 | Harmony | 0.899 | 0.915 | -0.016 [-0.059, +0.023] |
| partial | female | AIDA | 15/75 | scVI | 0.931 | 0.915 | +0.016 [-0.018, +0.050] |
| partial | female | AIDA | 15/75 | scCobra | 0.918 | 0.915 | +0.004 [-0.033, +0.039] |
| partial | female | AIDA | 15/75 | scVI-Age v2 | 0.935 | 0.915 | +0.020 [+0.004, +0.039] |
| partial | male | OneK1K | 30/38 | No integration (PCA) | 0.899 | 0.918 | -0.019 [-0.055, +0.011] |
| partial | male | OneK1K | 30/38 | Harmony | 0.816 | 0.918 | -0.102 [-0.158, -0.052] **flagged** |
| partial | male | OneK1K | 30/38 | scVI | 0.873 | 0.918 | -0.045 [-0.091, -0.005] **flagged** |
| partial | male | OneK1K | 30/38 | scCobra | 0.893 | 0.918 | -0.025 [-0.064, +0.005] |
| partial | male | OneK1K | 30/38 | scVI-Age v2 | 0.911 | 0.918 | -0.007 [-0.031, +0.017] |
| partial | male | AIDA | 10/58 | No integration (PCA) | 0.909 | 0.865 | +0.044 [+0.020, +0.074] |
| partial | male | AIDA | 10/58 | Harmony | 0.848 | 0.865 | -0.017 [-0.087, +0.044] |
| partial | male | AIDA | 10/58 | scVI | 0.881 | 0.865 | +0.016 [-0.040, +0.065] |
| partial | male | AIDA | 10/58 | scCobra | 0.878 | 0.865 | +0.013 [-0.049, +0.071] |
| partial | male | AIDA | 10/58 | scVI-Age v2 | 0.891 | 0.865 | +0.026 [-0.000, +0.055] |
| partial | both | OneK1K | 75/83 | No integration (PCA) | 0.895 | 0.926 | -0.032 [-0.051, -0.014] **flagged** |
| partial | both | OneK1K | 75/83 | Harmony | 0.835 | 0.926 | -0.091 [-0.117, -0.068] **flagged** |
| partial | both | OneK1K | 75/83 | scVI | 0.877 | 0.926 | -0.049 [-0.075, -0.025] **flagged** |
| partial | both | OneK1K | 75/83 | scCobra | 0.898 | 0.926 | -0.028 [-0.053, -0.010] **flagged** |
| partial | both | OneK1K | 75/83 | scVI-Age v2 | 0.916 | 0.926 | -0.010 [-0.029, +0.010] |
| partial | both | AIDA | 25/133 | No integration (PCA) | 0.906 | 0.899 | +0.007 [-0.008, +0.020] |
| partial | both | AIDA | 25/133 | Harmony | 0.879 | 0.899 | -0.021 [-0.057, +0.013] |
| partial | both | AIDA | 25/133 | scVI | 0.911 | 0.899 | +0.012 [-0.018, +0.038] |
| partial | both | AIDA | 25/133 | scCobra | 0.902 | 0.899 | +0.003 [-0.029, +0.031] |
| partial | both | AIDA | 25/133 | scVI-Age v2 | 0.916 | 0.899 | +0.017 [+0.002, +0.032] |
| strong | female | OneK1K | 54/36 | No integration (PCA) | 0.915 | 0.937 | -0.022 [-0.048, +0.001] |
| strong | female | OneK1K | 54/36 | Harmony | 0.806 | 0.937 | -0.132 [-0.189, -0.080] **flagged** |
| strong | female | OneK1K | 54/36 | scVI | 0.897 | 0.937 | -0.041 [-0.066, -0.017] **flagged** |
| strong | female | OneK1K | 54/36 | scCobra | 0.908 | 0.937 | -0.029 [-0.052, -0.008] **flagged** |
| strong | female | OneK1K | 54/36 | scVI-Age v2 | 0.918 | 0.937 | -0.019 [-0.038, -0.001] **flagged** |
| strong | female | AIDA | 6/84 | No integration (PCA) | 0.901 | 0.888 | +0.013 [-0.034, +0.075] |
| strong | female | AIDA | 6/84 | Harmony | 0.830 | 0.888 | -0.058 [-0.163, +0.048] |
| strong | female | AIDA | 6/84 | scVI | 0.921 | 0.888 | +0.033 [-0.048, +0.129] |
| strong | female | AIDA | 6/84 | scCobra | 0.883 | 0.888 | -0.005 [-0.107, +0.100] |
| strong | female | AIDA | 6/84 | scVI-Age v2 | 0.940 | 0.888 | +0.052 [-0.004, +0.125] |
| strong | male | OneK1K | 36/32 | No integration (PCA) | 0.855 | 0.881 | -0.026 [-0.053, +0.002] |
| strong | male | OneK1K | 36/32 | Harmony | 0.687 | 0.881 | -0.194 [-0.263, -0.132] **flagged** |
| strong | male | OneK1K | 36/32 | scVI | 0.829 | 0.881 | -0.052 [-0.094, -0.013] **flagged** |
| strong | male | OneK1K | 36/32 | scCobra | 0.851 | 0.881 | -0.030 [-0.063, -0.002] **flagged** |
| strong | male | OneK1K | 36/32 | scVI-Age v2 | 0.869 | 0.881 | -0.012 [-0.043, +0.020] |
| strong | male | AIDA | 4/64 | No integration (PCA) | 0.872 | 0.887 | -0.016 [-0.088, +0.059] |
| strong | male | AIDA | 4/64 | Harmony | 0.651 | 0.887 | -0.237 [-0.409, -0.077] **flagged** |
| strong | male | AIDA | 4/64 | scVI | 0.761 | 0.887 | -0.127 [-0.269, +0.004] |
| strong | male | AIDA | 4/64 | scCobra | 0.766 | 0.887 | -0.121 [-0.266, +0.016] |
| strong | male | AIDA | 4/64 | scVI-Age v2 | 0.870 | 0.887 | -0.017 [-0.097, +0.037] |
| strong | both | OneK1K | 90/68 | No integration (PCA) | 0.889 | 0.914 | -0.025 [-0.042, -0.009] **flagged** |
| strong | both | OneK1K | 90/68 | Harmony | 0.752 | 0.914 | -0.162 [-0.215, -0.120] **flagged** |
| strong | both | OneK1K | 90/68 | scVI | 0.868 | 0.914 | -0.047 [-0.069, -0.025] **flagged** |
| strong | both | OneK1K | 90/68 | scCobra | 0.881 | 0.914 | -0.033 [-0.053, -0.015] **flagged** |
| strong | both | OneK1K | 90/68 | scVI-Age v2 | 0.900 | 0.914 | -0.014 [-0.031, +0.002] |
| strong | both | AIDA | 10/148 | No integration (PCA) | 0.890 | 0.895 | -0.005 [-0.045, +0.036] |
| strong | both | AIDA | 10/148 | Harmony | 0.759 | 0.895 | -0.136 [-0.215, -0.061] **flagged** |
| strong | both | AIDA | 10/148 | scVI | 0.860 | 0.895 | -0.035 [-0.108, +0.039] |
| strong | both | AIDA | 10/148 | scCobra | 0.841 | 0.895 | -0.054 [-0.137, +0.024] |
| strong | both | AIDA | 10/148 | scVI-Age v2 | 0.920 | 0.895 | +0.025 [-0.018, +0.071] |
