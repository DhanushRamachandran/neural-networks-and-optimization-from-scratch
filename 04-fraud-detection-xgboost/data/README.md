# Data: Credit Card Transactions

The notebook expects `data/transactions.txt`. The file is about **610 MB**, which is too large for GitHub. On first run the notebook also writes `data/transactions_df.csv` (about 150 MB) as a faster-loading cache.

- **Source:** synthetic credit card transaction log provided with the ML II assignment. The same schema is used in the publicly circulated Capital One data-science challenge `transactions.txt`.
- **Format:** line-delimited JSON, one transaction per record
- **Size:** 786,363 records × 29 fields, 5,000 customer accounts, transactions from 2016
- **Target:** `isFraud` (boolean): 12,417 positives (1.58 %)

| Field group | Fields |
|---|---|
| Account | `accountNumber`, `customerId`, `creditLimit`, `availableMoney`, `currentBalance`, `accountOpenDate`, `dateOfLastAddressChange` |
| Transaction | `transactionDateTime`, `transactionAmount`, `transactionType` (PURCHASE / REVERSAL / ADDRESS_VERIFICATION) |
| Merchant | `merchantName`, `merchantCategoryCode`, `merchantCountryCode`, `acqCountry`, `merchantCity`, `merchantState`, `merchantZip` |
| Card / POS | `cardCVV`, `enteredCVV`, `cardLast4Digits`, `currentExpDate`, `cardPresent`, `posEntryMode`, `posConditionCode`, `posOnPremises`, `recurringAuthInd`, `expirationDateKeyInMatch`, `echoBuffer` |
| Label | `isFraud` |

Place the file at `04-fraud-detection-xgboost/data/transactions.txt`.
