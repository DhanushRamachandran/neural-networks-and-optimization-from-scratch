# 01 · Ocean Water Temperature Prediction: Normal Equation vs. scikit-learn

## Objective
Predict seawater temperature (`T_degC`) from salinity (`Salnty`) and potential density (`STheta`) using ordinary least squares. The model is solved twice: once by hand with the **Normal Equation** in NumPy and once with **scikit-learn's `LinearRegression`**. The two should agree.

## Approach
1. **Load** the CalCOFI `bottle.csv` file (864,863 rows × 74 columns).
2. **Subset and clean**: keep `T_degC`, `Salnty`, `STheta` and drop rows with missing values, leaving 812,174 rows.
3. **EDA**: scatter plots of each feature against temperature, plus a histogram/KDE of the target (mean 10.85 °C, median 10.10 °C, std 4.22 °C).
4. **Outlier removal**: apply a 3×IQR fence on `STheta`, which removes 6 physically implausible rows (812,168 remain).
5. **Train/test split**: 80/20 with `random_state=42` (649,734 train / 162,434 test).
6. **Normal Equation**: θ = (XᵀX)⁻¹Xᵀy with an explicit bias column.
7. **scikit-learn**: `LinearRegression` on the same split, compared on MSE, R² and explained variance.
8. **Conceptual questions**: why a test set matters, and when the Normal Equation is not the right tool.

## Results

| Model | Intercept | Salnty coef | STheta coef | Test MSE | Test R² | Explained Var. |
|---|---|---|---|---|---|---|
| Normal Equation (NumPy) | 35.6445 | 3.1115 | −5.0391 | 0.2338 | 0.9869 | 0.9869 |
| scikit-learn `LinearRegression` | 35.6445 | 3.1115 | −5.0391 | 0.2338 | 0.9869 | 0.9869 |

The predictions from the two methods differ by at most 1.8 × 10⁻⁸. Salinity and density together explain about **98.7 %** of the variance in water temperature.

## Data
`bottle.csv` (about **257 MB**) is **not included** in this repository. See [`data/README.md`](data/README.md) for how to download it.

## How to run
```bash
# from this folder, after placing bottle.csv in data/
jupyter notebook ocean_temperature_regression.ipynb
```
