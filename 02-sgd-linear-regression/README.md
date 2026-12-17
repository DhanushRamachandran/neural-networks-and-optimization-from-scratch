# 02 · Linear Regression with Mini-Batch SGD: Regularisation, Feature Selection and Generalisation

## Objective
Fit a linear model `y = X @ w` on a high-dimensional dataset (500 samples × 231 features) using **mini-batch stochastic gradient descent implemented from scratch in NumPy**. The goal is to minimise MSE on hidden "live" data scored by a class leaderboard server. The problem is deliberately set up to expose the gap between train, validation and deployment performance, and some features are noise.

## Approach
- **Standardisation that keeps the bias.** Features are z-scored, but the constant column (`x99`, all ones) is left untouched so it still works as the intercept. Learned weights are mapped back to raw-feature space (`to_raw_weights`) for submission. A sanity check confirms that raw-space and standardised-space MSE match.
- **Custom SGD optimiser**: mini-batch updates with
  - an **L2** penalty (weight-decay gradient),
  - **L1** via proximal soft-thresholding after each step, which zeroes weak features,
  - the bias excluded from both penalties.
- **Hyperparameter search with Optuna**: 300 trials tuning learning rate, epochs, batch size, L1/L2 strength and init scale, each scored by 5-fold CV MSE with pruning.
- **Feature selection**:
  - *Sparsity-based*: keep weights with |w| > 1e-4, giving 177 features kept and 54 zeroed.
  - *Correlation-based*: drop one of each pair with |ρ| > 0.95, removing 22 features (231 → 209).
- **K-fold ensembling**: train 5 fold models and average their weights.

## Results (from notebook outputs)

| Step | Metric | Value |
|---|---|---|
| Optuna best trial | 5-fold CV MSE | **2.275** |
| Best params | lr ≈ 0.0061, epochs 300, batch 32, L1 ≈ 0.268, L2 ≈ 1.3e-5 | |
| Model on 80 % split | Train MSE | 1.952 |
| After sparsity-based selection (177 features) | Train MSE | 1.936 |
| 5-fold CV (final params) | Mean ± std validation MSE | **2.373 ± 0.326** |
| Final model, full data | MSE (raw-space check) | 2.014 |

For reference, the target has standard deviation 4.85 (variance about 23.5), so a CV MSE of about 2.3 explains roughly 90 % of the variance.

> Note: in two cells the line labelled `Test MSE` prints the *training* MSE variable. Validation performance should be read from the k-fold CV numbers above.

## Repository contents
```
02-sgd-linear-regression/
├── sgd_linear_regression.ipynb   # full workflow
├── data/train.csv                # 500 × (231 features + y), course-provided (2.2 MB)
└── results/weights/*.npy         # leaderboard submissions (231-dim raw-space weight vectors)
```
The intermediate artefacts `X_preprocessed.npy` and `X_reduced.csv` are not committed; the notebook writes them to `results/` when run.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook sgd_linear_regression.ipynb
```

> The notebook was developed iteratively, so some cells (for example the Optuna search, which uses the standardised matrix `X_n` and the `mse` helper) depend on cells that appear later. When re-running, execute the *Evaluation* and *full training* sections before the Optuna cell.
