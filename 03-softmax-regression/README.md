# 03 · Softmax Regression with L1 / L2 / Elastic-Net Regularisation and Solver Comparison

## Objective
Classify aerial-image segments into **9 urban land-cover classes** (asphalt, building, car, concrete, grass, pool, shadow, soil, tree) with multinomial logistic (softmax) regression. The study measures how regularisation and the choice of optimiser affect overfitting, sparsity and accuracy.

## Approach
1. **Data processing**: load the train/test CSVs (507 / 168 rows, 147 features), drop missing values, and fit `StandardScaler` on the training set only to avoid leakage.
2. **Baseline**: unregularised softmax (`penalty=None`, `lbfgs`).
3. **L2 (Ridge) softmax**: `GridSearchCV` over 20 values of `C` in [1e-3, 1e2] with stratified 5-fold CV.
4. **L1 (Lasso) softmax**: the same grid with the `saga` solver, followed by a sparsity analysis.
5. **Elastic Net**: grid over `C` × `l1_ratio` ∈ {0.1, 0.3, 0.5, 0.7, 0.9}.
6. **Solver comparison**: `lbfgs` vs `saga` vs `sag` at L2, C = 1.0, comparing accuracy and wall-clock time.
7. **Conceptual questions** and a regularisation-path plot (coefficient magnitude vs `C`).

## Results (from notebook outputs)

| Model | Best hyper-params | CV acc. | Train acc. | **Test acc.** |
|---|---|---|---|---|
| Baseline (no penalty) | — | — | 1.000 | 0.762 |
| L2 softmax | C ≈ 0.0695 | 0.803 | 0.931 | 0.798 |
| **L1 softmax** | C ≈ 0.234 | 0.819 | — | **0.821** |
| Elastic Net | C ≈ 0.167, l1_ratio = 0.9 | 0.821 | — | 0.810 |

- **Overfitting:** the baseline has a train-test gap of 0.238. L2 cuts it to 0.133.
- **Sparsity:** the best L1 model zeroes **1,193 of 1,323 coefficients (90.2 %)**, and 59 of the 147 features are removed for every class.
- **Solvers (L2, C = 1):** `lbfgs` reaches 0.827 in 0.19 s, `sag` reaches 0.827 in 3.14 s, and `saga` reaches 0.810 in 4.74 s. On this small, dense problem the deterministic quasi-Newton solver is both the fastest and the most accurate.

## Data
UCI **Urban Land Cover** dataset (Johnson & Xie, 2013): https://archive.ics.uci.edu/dataset/295/urban+land+cover
Included in `data/` (`training.csv` 412 KB, `testing.csv` 137 KB). Column `class` is the target. The other 147 columns are spectral (`Mean_NIR`, `Mean_R`, `Mean_G`, `NDVI`, ...), size/shape (`Area`, `Round`, `Compact`, `ShpIndx`, ...) and texture (`GLCM*`) features, each computed at several scales (suffixes `_40` ... `_140`).

## How to run
```bash
jupyter notebook softmax_regression_urban_land_cover.ipynb
```
