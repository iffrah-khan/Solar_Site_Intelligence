# ML results (Phase 10B)

Preliminary reconstruction of native 1° NASA POWER monthly means. Not a 5 km irradiance measurement, climate forecast, engineering feasibility class, or power-generation estimate.

The regressors predict native 1° monthly `ALLSKY_SFC_SW_DWN`. They do not predict MCDA suitability and they were not fit on 5 km candidate rows.

## Environment and data

Python runtime packages: numpy 2.5.4, pandas 3.1.1, matplotlib 3.11.2, scikit-learn 1.9.1. Random state 42. Primary features: latitude, longitude, month_sin, month_cos. Raw month is not a feature.

Monthly rows 42924. Cells 84. Complete years 1984–2025: 42336 rows. 2026 January–July: 588 rows, excluded from primary fitting.

Source fingerprints: monthly MD5 4d80a591492fcbeac2e7d45c4276dd5e; inventory MD5 cc25db3e9909c6f8218edc90875e65ed.

## Split

Cell ids were sorted, then permuted with `numpy.random.RandomState(42)`. The first 18 are the locked E2 holdout. The remaining 66 form six consecutive folds of 11.

E1 cells 66. E2 cells 18.

E1 band counts: south 21, central 28, north 17.

E2 band counts: south 6, central 7, north 5.

## Model settings

Linear regression has no regularisation and implements B2. Decision tree: `max_depth=8`, `min_samples_leaf=20`, `random_state=42`. Random forest: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=5`, `random_state=42`, `n_jobs=1`. No search was run.

B0 is the training-set mean. B1 is the training-set mean by calendar month. B3, used only in E4, is the training mean by cell and month. B4, used only in E4, is the observed previous month. January of the first E4 test year uses December of the last training year for that cell.

## E0 leakage control

Random forest monthly MAE on the 80/20 row split of the 66 cells: 0.2487. E1 pooled monthly MAE for the same model: 0.2941. E0 is not the generalization result.

## E1 grouped cells

Headline monthly metrics are the six fold scores, their mean and sample standard deviation, and the pooled out-of-fold score. Neighbours of a test cell may remain in training.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | fold | 1 | 5544 | 11 | 1.1468 | 1.7536 | 1.3242 | -0.0452 |
| b0_global_mean | fold | 2 | 5544 | 11 | 1.1355 | 1.7738 | 1.3318 | -0.0012 |
| b0_global_mean | fold | 3 | 5544 | 11 | 1.1165 | 1.7671 | 1.3293 | -0.0004 |
| b0_global_mean | fold | 4 | 5544 | 11 | 1.1920 | 1.9121 | 1.3828 | -0.0063 |
| b0_global_mean | fold | 5 | 5544 | 11 | 1.3019 | 2.3937 | 1.5472 | -0.0242 |
| b0_global_mean | fold | 6 | 5544 | 11 | 1.2086 | 2.1288 | 1.4590 | -0.0078 |
| b0_global_mean | fold_mean |  | 6 |  | 1.1836 | 1.9548 | 1.3957 | -0.0142 |
| b0_global_mean | fold_sample_sd |  | 6 |  | 0.0676 | 0.2582 | 0.0902 | 0.0175 |
| b0_global_mean | pooled |  | 33264 | 66 | 1.1836 | 1.9548 | 1.3982 | -0.0043 |
| b1_month_climatology | fold | 1 | 5544 | 11 | 0.4672 | 0.3152 | 0.5614 | 0.8121 |
| b1_month_climatology | fold | 2 | 5544 | 11 | 0.3997 | 0.2566 | 0.5065 | 0.8552 |
| b1_month_climatology | fold | 3 | 5544 | 11 | 0.5056 | 0.4125 | 0.6423 | 0.7664 |
| b1_month_climatology | fold | 4 | 5544 | 11 | 0.4387 | 0.3094 | 0.5562 | 0.8372 |
| b1_month_climatology | fold | 5 | 5544 | 11 | 0.5838 | 0.5583 | 0.7472 | 0.7611 |
| b1_month_climatology | fold | 6 | 5544 | 11 | 0.6219 | 0.5959 | 0.7719 | 0.7179 |
| b1_month_climatology | fold_mean |  | 6 |  | 0.5028 | 0.4080 | 0.6309 | 0.7917 |
| b1_month_climatology | fold_sample_sd |  | 6 |  | 0.0858 | 0.1408 | 0.1090 | 0.0520 |
| b1_month_climatology | pooled |  | 33264 | 66 | 0.5028 | 0.4080 | 0.6387 | 0.7904 |
| linear_regression | fold | 1 | 5544 | 11 | 0.4263 | 0.2926 | 0.5410 | 0.8256 |
| linear_regression | fold | 2 | 5544 | 11 | 0.4294 | 0.2940 | 0.5422 | 0.8341 |
| linear_regression | fold | 3 | 5544 | 11 | 0.4715 | 0.3790 | 0.6156 | 0.7855 |
| linear_regression | fold | 4 | 5544 | 11 | 0.4238 | 0.2856 | 0.5344 | 0.8497 |
| linear_regression | fold | 5 | 5544 | 11 | 0.5037 | 0.4259 | 0.6526 | 0.8178 |
| linear_regression | fold | 6 | 5544 | 11 | 0.4655 | 0.3754 | 0.6127 | 0.8223 |
| linear_regression | fold_mean |  | 6 |  | 0.4534 | 0.3421 | 0.5831 | 0.8225 |
| linear_regression | fold_sample_sd |  | 6 |  | 0.0322 | 0.0591 | 0.0502 | 0.0213 |
| linear_regression | pooled |  | 33264 | 66 | 0.4534 | 0.3421 | 0.5849 | 0.8243 |
| decision_tree | fold | 1 | 5544 | 11 | 0.2705 | 0.1309 | 0.3619 | 0.9219 |
| decision_tree | fold | 2 | 5544 | 11 | 0.2906 | 0.1664 | 0.4079 | 0.9061 |
| decision_tree | fold | 3 | 5544 | 11 | 0.2795 | 0.1355 | 0.3681 | 0.9233 |
| decision_tree | fold | 4 | 5544 | 11 | 0.3007 | 0.1626 | 0.4032 | 0.9144 |
| decision_tree | fold | 5 | 5544 | 11 | 0.3660 | 0.2671 | 0.5168 | 0.8857 |
| decision_tree | fold | 6 | 5544 | 11 | 0.3605 | 0.2498 | 0.4998 | 0.8818 |
| decision_tree | fold_mean |  | 6 |  | 0.3113 | 0.1854 | 0.4263 | 0.9055 |
| decision_tree | fold_sample_sd |  | 6 |  | 0.0416 | 0.0586 | 0.0663 | 0.0180 |
| decision_tree | pooled |  | 33264 | 66 | 0.3113 | 0.1854 | 0.4306 | 0.9048 |
| random_forest | fold | 1 | 5544 | 11 | 0.2592 | 0.1156 | 0.3400 | 0.9311 |
| random_forest | fold | 2 | 5544 | 11 | 0.2721 | 0.1481 | 0.3848 | 0.9164 |
| random_forest | fold | 3 | 5544 | 11 | 0.2703 | 0.1266 | 0.3558 | 0.9283 |
| random_forest | fold | 4 | 5544 | 11 | 0.2753 | 0.1304 | 0.3611 | 0.9314 |
| random_forest | fold | 5 | 5544 | 11 | 0.3530 | 0.2535 | 0.5035 | 0.8915 |
| random_forest | fold | 6 | 5544 | 11 | 0.3346 | 0.2201 | 0.4692 | 0.8958 |
| random_forest | fold_mean |  | 6 |  | 0.2941 | 0.1657 | 0.4024 | 0.9157 |
| random_forest | fold_sample_sd |  | 6 |  | 0.0393 | 0.0570 | 0.0675 | 0.0180 |
| random_forest | pooled |  | 33264 | 66 | 0.2941 | 0.1657 | 0.4071 | 0.9149 |

On E1 pooled monthly MAE, the lowest value is 0.2941 for `random_forest`. That comparison uses E1 only. E2 was not used to select or rank a model.

Decision tree minus B1: -0.1915 kWh/m²/day. Random forest minus B1: -0.2087. Random forest minus linear/B2: -0.1593. A gap near 0.01 is not a practical win against a seasonal amplitude of about 3.7.

E1 cell-mean diagnostic. Each pair averages the same complete-year out-of-fold months. These 66 pairs are not new solar measurements.

| model | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| b0_global_mean | 66 | 0.3792 | 0.1911 | 0.4371 | -0.0457 |
| b1_month_climatology | 66 | 0.3792 | 0.1911 | 0.4371 | -0.0457 |
| linear_regression | 66 | 0.1552 | 0.0375 | 0.1936 | 0.7948 |
| decision_tree | 66 | 0.1287 | 0.0402 | 0.2005 | 0.7800 |
| random_forest | 66 | 0.1090 | 0.0315 | 0.1774 | 0.8277 |

## E2 locked holdout

Scored once with the four primary features. This table is not a model ranking. E3 and E6 did not change this fit.

E2 monthly metrics:

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 9072 | 18 | 1.2144 | 2.0732 | 1.4399 | -0.0000 |
| b1_month_climatology | pooled |  | 9072 | 18 | 0.5265 | 0.4660 | 0.6826 | 0.7752 |
| linear_regression | pooled |  | 9072 | 18 | 0.4875 | 0.3933 | 0.6272 | 0.8103 |
| decision_tree | pooled |  | 9072 | 18 | 0.3046 | 0.1724 | 0.4152 | 0.9168 |
| random_forest | pooled |  | 9072 | 18 | 0.2779 | 0.1420 | 0.3769 | 0.9315 |

E2 cell-mean diagnostic (18 pairs):

| model | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| b0_global_mean | 18 | 0.3931 | 0.2154 | 0.4641 | -0.0003 |
| b1_month_climatology | 18 | 0.3931 | 0.2154 | 0.4641 | -0.0003 |
| linear_regression | 18 | 0.1981 | 0.0596 | 0.2442 | 0.7230 |
| decision_tree | 18 | 0.1200 | 0.0276 | 0.1661 | 0.8719 |
| random_forest | 18 | 0.0982 | 0.0197 | 0.1403 | 0.9086 |

## E3 regional stress test

E3 did not select features, settings, or the E2 result.

South and North are outer-band spatial extrapolation. Central is interpolation across an omitted interior band, not strict extrapolation. North is the weakest regional transfer result: its pooled monthly errors are larger than the South and Central holdouts for every model in the tables below.

Cell-mean R² in these rotations should not be compared directly with the monthly R² in the table above each cell-mean table. Averaging the months inside each cell changes the target variance, so the two R² values are not on the same scale.

### South holdout: outer-band spatial extrapolation

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 13608 | 27 | 1.0219 | 1.4074 | 1.1863 | -0.1705 |
| b1_month_climatology | pooled |  | 13608 | 27 | 0.6464 | 0.5676 | 0.7534 | 0.5280 |
| linear_regression | pooled |  | 13608 | 27 | 0.5216 | 0.5281 | 0.7267 | 0.5608 |
| decision_tree | pooled |  | 13608 | 27 | 0.3643 | 0.2269 | 0.4763 | 0.8113 |
| random_forest | pooled |  | 13608 | 27 | 0.3504 | 0.2146 | 0.4633 | 0.8215 |

| model | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| b0_global_mean | 27 | 0.4527 | 0.2295 | 0.4790 | -8.3704 |
| b1_month_climatology | 27 | 0.4527 | 0.2295 | 0.4790 | -8.3704 |
| linear_regression | 27 | 0.2108 | 0.0675 | 0.2598 | -1.7564 |
| decision_tree | 27 | 0.0811 | 0.0114 | 0.1067 | 0.5352 |
| random_forest | 27 | 0.0887 | 0.0129 | 0.1134 | 0.4752 |

### Central holdout: interpolation across an omitted interior band

This rotation is not strict extrapolation. Training cells remain on both sides of the held-out band.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 17640 | 35 | 1.2005 | 1.9314 | 1.3897 | -0.0104 |
| b1_month_climatology | pooled |  | 17640 | 35 | 0.4289 | 0.2870 | 0.5357 | 0.8499 |
| linear_regression | pooled |  | 17640 | 35 | 0.4201 | 0.2732 | 0.5227 | 0.8571 |
| decision_tree | pooled |  | 17640 | 35 | 0.3341 | 0.1896 | 0.4354 | 0.9008 |
| random_forest | pooled |  | 17640 | 35 | 0.3200 | 0.1701 | 0.4124 | 0.9110 |

| model | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| b0_global_mean | 35 | 0.3632 | 0.1621 | 0.4026 | -0.1405 |
| b1_month_climatology | 35 | 0.3632 | 0.1621 | 0.4026 | -0.1405 |
| linear_regression | 35 | 0.2010 | 0.0583 | 0.2415 | 0.5895 |
| decision_tree | 35 | 0.1859 | 0.0591 | 0.2432 | 0.5839 |
| random_forest | 35 | 0.1684 | 0.0487 | 0.2207 | 0.6572 |

### North holdout: outer-band spatial extrapolation

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 11088 | 22 | 1.4631 | 3.1082 | 1.7630 | -0.1799 |
| b1_month_climatology | pooled |  | 11088 | 22 | 0.8175 | 1.0428 | 1.0212 | 0.6041 |
| linear_regression | pooled |  | 11088 | 22 | 0.6015 | 0.5726 | 0.7567 | 0.7826 |
| decision_tree | pooled |  | 11088 | 22 | 0.5413 | 0.5311 | 0.7287 | 0.7984 |
| random_forest | pooled |  | 11088 | 22 | 0.5431 | 0.5319 | 0.7293 | 0.7981 |

| model | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| b0_global_mean | 22 | 0.6885 | 0.5573 | 0.7465 | -5.6918 |
| b1_month_climatology | 22 | 0.6885 | 0.5573 | 0.7465 | -5.6918 |
| linear_regression | 22 | 0.1992 | 0.0736 | 0.2713 | 0.1162 |
| decision_tree | 22 | 0.1976 | 0.0710 | 0.2665 | 0.1473 |
| random_forest | 22 | 0.1962 | 0.0694 | 0.2635 | 0.1664 |

## E4 chronological diagnostics

B3 cell-month climatology marginally outperforms Random Forest on pooled monthly MAE in both chronological cuts. The differences are approximately 0.0001 kWh/m²/day and are practically negligible. Random Forest does not beat every baseline in E4.

### Cut 1, train 1984–2000 and test 2001–2025

Combined archive-and-period transfer. A change in error is not attributed to the SRB/SYN1DEG join alone and is not a climate-change estimate. B3 and B4 are included. In this cut, B3 pooled monthly MAE is 0.2928 and Random Forest is 0.2929.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 25200 | 84 | 1.1946 | 2.0119 | 1.4184 | -0.0008 |
| b1_month_climatology | pooled |  | 25200 | 84 | 0.5215 | 0.4289 | 0.6549 | 0.7867 |
| linear_regression | pooled |  | 25200 | 84 | 0.4662 | 0.3700 | 0.6083 | 0.8159 |
| decision_tree | pooled |  | 25200 | 84 | 0.3124 | 0.1792 | 0.4233 | 0.9108 |
| random_forest | pooled |  | 25200 | 84 | 0.2929 | 0.1578 | 0.3972 | 0.9215 |
| b3_cell_month_climatology | pooled |  | 25200 | 84 | 0.2928 | 0.1577 | 0.3971 | 0.9216 |
| b4_persistence | pooled |  | 25200 | 84 | 0.7141 | 0.7401 | 0.8603 | 0.6318 |

### Cut 2, train 1984–2015 and test 2016–2025

Period transfer. The test window is SYN1DEG and the training window mixes archives. B3 and B4 are included. January 2016 uses the observed December 2015 value for B4. In this cut, B3 pooled monthly MAE is 0.3109 and Random Forest is 0.3110.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 10080 | 84 | 1.1620 | 1.9356 | 1.3913 | -0.0041 |
| b1_month_climatology | pooled |  | 10080 | 84 | 0.5203 | 0.4280 | 0.6542 | 0.7780 |
| linear_regression | pooled |  | 10080 | 84 | 0.4736 | 0.4059 | 0.6371 | 0.7894 |
| decision_tree | pooled |  | 10080 | 84 | 0.3254 | 0.1969 | 0.4437 | 0.8979 |
| random_forest | pooled |  | 10080 | 84 | 0.3110 | 0.1828 | 0.4276 | 0.9052 |
| b3_cell_month_climatology | pooled |  | 10080 | 84 | 0.3109 | 0.1827 | 0.4274 | 0.9052 |
| b4_persistence | pooled |  | 10080 | 84 | 0.7316 | 0.7837 | 0.8853 | 0.5935 |

## E5 January–July 2026

The models fitted for E2, trained on the 66 cells and complete years 1984–2025, are scored without refitting. Results are not annualized and are not used to choose a model. The 66-cell and 18-cell subsets are separate.

### 2026 January–July, 66 E1 cells

These cells were in the E2 training locations. The 2026 months were not in the training rows.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 462 | 66 | 1.1712 | 1.8657 | 1.3659 | -0.0273 |
| b1_month_climatology | pooled |  | 462 | 66 | 0.4783 | 0.3677 | 0.6064 | 0.7975 |
| linear_regression | pooled |  | 462 | 66 | 0.4217 | 0.3254 | 0.5704 | 0.8208 |
| decision_tree | pooled |  | 462 | 66 | 0.2851 | 0.1506 | 0.3880 | 0.9171 |
| random_forest | pooled |  | 462 | 66 | 0.2820 | 0.1458 | 0.3818 | 0.9197 |

### 2026 January–July, 18 E2 cells

These cells were not in the E2 training fit.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 126 | 18 | 1.1911 | 1.9785 | 1.4066 | -0.0297 |
| b1_month_climatology | pooled |  | 126 | 18 | 0.4936 | 0.4086 | 0.6392 | 0.7874 |
| linear_regression | pooled |  | 126 | 18 | 0.4566 | 0.3842 | 0.6199 | 0.8000 |
| decision_tree | pooled |  | 126 | 18 | 0.3262 | 0.1820 | 0.4266 | 0.9053 |
| random_forest | pooled |  | 126 | 18 | 0.3086 | 0.1714 | 0.4140 | 0.9108 |

### January–July 2016–2025 comparison, 66 E1 cells

Same calendar months as the 2026 diagnostic. For these 66 cells the months fall inside the E2 training years, so this block is an in-sample comparison, not a holdout.

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 4620 | 66 | 1.2287 | 2.0405 | 1.4284 | -0.0456 |
| b1_month_climatology | pooled |  | 4620 | 66 | 0.5163 | 0.4283 | 0.6544 | 0.7805 |
| linear_regression | pooled |  | 4620 | 66 | 0.4939 | 0.4343 | 0.6590 | 0.7775 |
| decision_tree | pooled |  | 4620 | 66 | 0.3274 | 0.1844 | 0.4294 | 0.9055 |
| random_forest | pooled |  | 4620 | 66 | 0.3151 | 0.1738 | 0.4169 | 0.9110 |

### January–July 2016–2025 comparison, 18 E2 cells

| model | scope | fold | n_rows | n_cells | mae | mse | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| b0_global_mean | pooled |  | 1260 | 18 | 1.2790 | 2.2046 | 1.4848 | -0.0458 |
| b1_month_climatology | pooled |  | 1260 | 18 | 0.5436 | 0.4825 | 0.6946 | 0.7711 |
| linear_regression | pooled |  | 1260 | 18 | 0.5320 | 0.4835 | 0.6954 | 0.7706 |
| decision_tree | pooled |  | 1260 | 18 | 0.3607 | 0.2238 | 0.4730 | 0.8939 |
| random_forest | pooled |  | 1260 | 18 | 0.3352 | 0.1972 | 0.4441 | 0.9065 |

## E6 elevation

Elevation is not in the primary feature set. The difference is the elevation-model score minus the primary four-feature score on the same E1 folds. This comparison does not change E2.

| model | scope | fold | mae_primary | mae_elevation | mae_difference | rmse_primary | rmse_elevation | r2_primary | r2_elevation |
|---|---|---|---|---|---|---|---|---|---|
| linear_regression | fold | 1 | 0.4263 | 0.4239 | -0.0025 | 0.5410 | 0.5386 | 0.8256 | 0.8271 |
| linear_regression | fold | 2 | 0.4294 | 0.4294 | -0.0000 | 0.5422 | 0.5415 | 0.8341 | 0.8345 |
| linear_regression | fold | 3 | 0.4715 | 0.4741 | 0.0026 | 0.6156 | 0.6227 | 0.7855 | 0.7805 |
| linear_regression | fold | 4 | 0.4238 | 0.4225 | -0.0014 | 0.5344 | 0.5320 | 0.8497 | 0.8510 |
| linear_regression | fold | 5 | 0.5037 | 0.5007 | -0.0030 | 0.6526 | 0.6495 | 0.8178 | 0.8195 |
| linear_regression | fold | 6 | 0.4655 | 0.4611 | -0.0044 | 0.6127 | 0.6131 | 0.8223 | 0.8221 |
| linear_regression | fold_mean |  | 0.4534 | 0.4519 | -0.0015 | 0.5831 | 0.5829 | 0.8225 | 0.8224 |
| linear_regression | fold_sample_sd |  | 0.0322 | 0.0320 | -0.0002 | 0.0502 | 0.0514 | 0.0213 | 0.0235 |
| linear_regression | pooled |  | 0.4534 | 0.4519 | -0.0015 | 0.5849 | 0.5848 | 0.8243 | 0.8243 |
| decision_tree | fold | 1 | 0.2705 | 0.2638 | -0.0067 | 0.3619 | 0.3451 | 0.9219 | 0.9290 |
| decision_tree | fold | 2 | 0.2906 | 0.2641 | -0.0265 | 0.4079 | 0.3474 | 0.9061 | 0.9319 |
| decision_tree | fold | 3 | 0.2795 | 0.2904 | 0.0110 | 0.3681 | 0.3866 | 0.9233 | 0.9154 |
| decision_tree | fold | 4 | 0.3007 | 0.3089 | 0.0082 | 0.4032 | 0.4037 | 0.9144 | 0.9142 |
| decision_tree | fold | 5 | 0.3660 | 0.3331 | -0.0329 | 0.5168 | 0.4628 | 0.8857 | 0.9084 |
| decision_tree | fold | 6 | 0.3605 | 0.3426 | -0.0179 | 0.4998 | 0.4506 | 0.8818 | 0.9039 |
| decision_tree | fold_mean |  | 0.3113 | 0.3005 | -0.0108 | 0.4263 | 0.3993 | 0.9055 | 0.9171 |
| decision_tree | fold_sample_sd |  | 0.0416 | 0.0337 | -0.0078 | 0.0663 | 0.0500 | 0.0180 | 0.0112 |
| decision_tree | pooled |  | 0.3113 | 0.3005 | -0.0108 | 0.4306 | 0.4019 | 0.9048 | 0.9170 |
| random_forest | fold | 1 | 0.2592 | 0.2568 | -0.0025 | 0.3400 | 0.3329 | 0.9311 | 0.9339 |
| random_forest | fold | 2 | 0.2721 | 0.2495 | -0.0226 | 0.3848 | 0.3305 | 0.9164 | 0.9384 |
| random_forest | fold | 3 | 0.2703 | 0.2727 | 0.0024 | 0.3558 | 0.3616 | 0.9283 | 0.9260 |
| random_forest | fold | 4 | 0.2753 | 0.2831 | 0.0078 | 0.3611 | 0.3686 | 0.9314 | 0.9285 |
| random_forest | fold | 5 | 0.3530 | 0.3179 | -0.0351 | 0.5035 | 0.4304 | 0.8915 | 0.9207 |
| random_forest | fold | 6 | 0.3346 | 0.3233 | -0.0113 | 0.4692 | 0.4324 | 0.8958 | 0.9115 |
| random_forest | fold_mean |  | 0.2941 | 0.2839 | -0.0102 | 0.4024 | 0.3761 | 0.9157 | 0.9265 |
| random_forest | fold_sample_sd |  | 0.0393 | 0.0308 | -0.0085 | 0.0675 | 0.0454 | 0.0180 | 0.0096 |
| random_forest | pooled |  | 0.2941 | 0.2839 | -0.0102 | 0.4071 | 0.3783 | 0.9149 | 0.9265 |

## Permutation importance

The required importance experiment is E1 only. It is the increase in held-out E1 MAE after 10 permutations. Latitude and longitude are permuted at `power_cell_id` level. `month_sin` and `month_cos` are permuted by row. E6 does not add a second importance run. This is model reliance under E1, not a physical cause. Correlated latitude and longitude can move importance between those two columns.

| model | feature | mae_increase_mean | mae_increase_sample_sd |
|---|---|---|---|
| linear_regression | latitude | 0.0291 | 0.0158 |
| linear_regression | longitude | 0.0865 | 0.0383 |
| linear_regression | month_sin | 0.0075 | 0.0030 |
| linear_regression | month_cos | 1.0195 | 0.0272 |
| decision_tree | latitude | 0.1855 | 0.0479 |
| decision_tree | longitude | 0.1026 | 0.0446 |
| decision_tree | month_sin | 0.2018 | 0.0264 |
| decision_tree | month_cos | 1.0938 | 0.0619 |
| random_forest | latitude | 0.2202 | 0.0505 |
| random_forest | longitude | 0.1097 | 0.0277 |
| random_forest | month_sin | 0.1876 | 0.0141 |
| random_forest | month_cos | 1.1090 | 0.0546 |

## Limits

There are 84 native POWER cells, not 42,924 independent sites. Grouped folds can still train on a neighbour of a test cell. SRB and SYN1DEG are different archives. No meteorological predictor is in the feature set, so a monsoon-year anomaly remains in the residual. High monthly R² can mean the model learned the seasonal cycle.

Outputs: `outputs/ml/`.
