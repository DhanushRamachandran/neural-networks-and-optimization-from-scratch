# 04 · Credit Card Fraud Detection: Data Wrangling and XGBoost

## Objective
Build an end-to-end fraud-detection pipeline on **786,363 credit card transactions** (line-delimited JSON):
1. load the data and profile it,
2. explore its distributions,
3. identify **reversed** and **multi-swipe** duplicate transactions,
4. train a classifier for `isFraud` under heavy class imbalance (1.58 % fraud).

## Approach
- **Loading:** a robust parser splits concatenated JSON objects and builds a DataFrame with 29 fields. Columns that are entirely empty (`echoBuffer`, `merchantCity`, `merchantState`, `merchantZip`, `posOnPremises`, `recurringAuthInd`) are dropped.
- **Data-quality checks:** null counts (for example `acqCountry` 4,562, `posEntryMode` 4,054); `merchantCountryCode` vs `acqCountry` agreement (99.41 %, 67 true mismatches such as US↔MEX, US↔PR).
- **Duplicate detection:**
  - *Reversals*: transactions with `transactionType == "REVERSAL"`.
  - *Multi-swipes*: a `PURCHASE` repeating the same customer, merchant and amount within **3 minutes** of the previous one. The first swipe is treated as legitimate.
- **Feature engineering:** CVV match flag, card-present flag, amount relative to the customer's average spend, account age, days since address change, first-time-merchant flag, and label-encoded categorical fields.
- **Model:** `XGBClassifier` (`tree_method="hist"`) tuned with `RandomizedSearchCV` (10 candidates × 3-fold `StratifiedKFold`, ROC-AUC scoring). `scale_pos_weight` is searched over {15, 63.3}, where 63.3 is the inverse fraud ratio. A decision threshold of 0.25 is used to favour recall.

## Results (from notebook outputs)

**Duplicate transactions**

| Type | Count | Total amount |
|---|---|---|
| Reversed | 20,303 | $2,821,792.50 |
| Multi-swipe (excluding first swipe) | 7,449 | $1,102,920.99 |

Fraud rate: 1.58 % overall, 1.66 % among reversals, 1.73 % among multi-swipes. The merchants with the most multi-swipes are Uber (283), Lyft (227) and apple.com (191).

**Model**

| Metric | Value |
|---|---|
| Best params | `n_estimators=200, max_depth=6, learning_rate=0.1, gamma=5, subsample=1.0, colsample_bytree=1.0, scale_pos_weight=15` |
| **3-fold CV ROC-AUC** | **0.7925** |
| ROC-AUC on 20 % stratified split | 0.8522 |
| Fraud-class recall / precision at threshold 0.25 (same split) | 0.71 / 0.06 |

> **Caveat:** `RandomizedSearchCV` refits the best model on the full dataset before the 20 % split is scored, so the 0.85 figure is optimistic. The cross-validated **0.79 ROC-AUC** is the honest estimate of generalisation. The stored outputs also come from an earlier feature set (`transactionAmount, availableMoney, currentBalance, merchantCategoryCode, transactionType, hour, cvvMatch`). The current feature-engineering cell builds a richer 14-feature set, so a fresh run will give somewhat different numbers. The slide deck summarises an earlier run, and its figures (for example 88 % recall) differ slightly from the notebook.

## Repository contents
```
04-fraud-detection-xgboost/
├── fraud_detection_xgboost.ipynb
├── models/model_best.pkl                # tuned XGBoost model (joblib, 0.7 MB)
├── slides/fraud_detection_summary.pptx  # 5-slide summary deck
└── data/README.md                       # how to obtain transactions.txt (not committed)
```

## Data
`transactions.txt` (about **610 MB**) and the derived `transactions_df.csv` (about **150 MB**) are **not included**. See [`data/README.md`](data/README.md).

## How to run
```bash
# place transactions.txt in data/ first
jupyter notebook fraud_detection_xgboost.ipynb
```
