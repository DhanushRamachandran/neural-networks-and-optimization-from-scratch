# Data: CalCOFI Bottle Database

The notebook expects `data/bottle.csv`. The file is about **257 MB**, which is too large for this repository.

- **Source:** California Cooperative Oceanic Fisheries Investigations (CalCOFI) hydrographic bottle data, available on Kaggle as the *CalCOFI* dataset (`bottle.csv`): https://www.kaggle.com/datasets/sohier/calcofi
- **Size:** 864,863 rows × 74 columns
- **Columns used:**

| Column | Meaning | Role |
|---|---|---|
| `T_degC` | Water temperature (°C) | Target |
| `Salnty` | Salinity (practical salinity scale) | Feature |
| `STheta` | Potential density (sigma-theta, kg/m³ − 1000) | Feature |

Download `bottle.csv` and place it in this folder (`01-ocean-temperature-regression/data/bottle.csv`).
