# Neural Networks and Optimization from Scratch

> Assignments from **Machine Learning II** in the MS in Applied Data Science programme at **The University of Chicago**. They range from closed-form regression and SGD written from scratch, through regularised softmax classifiers and gradient-boosted fraud models, to CNN knowledge distillation and LSTM sequence generation.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-DL-red)
![XGBoost](https://img.shields.io/badge/XGBoost-GBDT-green)

---

## Assignments at a Glance

| # | Project | Topic | Key techniques | Headline result |
|---|---|---|---|---|
| 01 | [Ocean Temperature Regression](01-ocean-temperature-regression/) | Linear regression | Normal Equation in NumPy vs scikit-learn, IQR outlier removal | Test **R² = 0.987**, MSE 0.234 on 162K samples |
| 02 | [SGD Linear Regression](02-sgd-linear-regression/) | Optimisation and generalisation | Mini-batch SGD from scratch, L1 proximal + L2, Optuna, k-fold, feature selection | 5-fold CV **MSE 2.37 ± 0.33** (target variance ≈ 23.5) |
| 03 | [Softmax Regression](03-softmax-regression/) | Multiclass classification | L1 / L2 / Elastic-Net, GridSearchCV, solver comparison | **82.1 %** test accuracy (L1), with 90 % of weights zeroed |
| 04 | [Fraud Detection](04-fraud-detection-xgboost/) | Imbalanced classification | JSON wrangling, reversal / multi-swipe detection, XGBoost + RandomizedSearchCV | **0.79 CV ROC-AUC** on 786K transactions (1.6 % fraud) |
| 05 | [CNN Knowledge Distillation](05-cnn-knowledge-distillation/) | Computer vision | EfficientNet-B0 teacher, residual SmallCNN student, temperature sweep | 405K-param student reaches **57.0 %** val accuracy (teacher 81.0 %) |
| 06 | [LSTM Music Generation](06-lstm-music-generation/) | Sequence modelling | pretty_midi, 2-layer LSTM, temperature / top-k sampling | Generates new MIDI melodies (notebook stored without outputs) |

## Repository Structure

```
neural-networks-and-optimization-from-scratch/
├── 01-ocean-temperature-regression/
│   ├── ocean_temperature_regression.ipynb
│   └── data/README.md                 # bottle.csv download instructions
├── 02-sgd-linear-regression/
│   ├── sgd_linear_regression.ipynb
│   ├── data/train.csv
│   └── results/weights/*.npy
├── 03-softmax-regression/
│   ├── softmax_regression_urban_land_cover.ipynb
│   └── data/{training,testing}.csv
├── 04-fraud-detection-xgboost/
│   ├── fraud_detection_xgboost.ipynb
│   ├── models/model_best.pkl
│   ├── slides/fraud_detection_summary.pptx
│   └── data/README.md                 # transactions.txt download instructions
├── 05-cnn-knowledge-distillation/
│   ├── train_student.py · train_teacher.py · distill.py
│   ├── models/ · figures/ · report/
│   └── train/labels.csv
├── 06-lstm-music-generation/
│   └── midi_lstm_music_generation.ipynb
├── requirements.txt
└── README.md
```

Each folder has its own `README.md` covering the objective, approach, results and how to run it.

## Data

Small datasets are committed. Large ones are excluded and documented so the work can still be followed and reproduced.

| Project | Dataset | Size | In repo? | Source |
|---|---|---|---|---|
| 01 | CalCOFI `bottle.csv`: 864,863 × 74 oceanographic bottle samples | ~257 MB | No | [Kaggle: CalCOFI](https://www.kaggle.com/datasets/sohier/calcofi) |
| 02 | `train.csv`: 500 samples × 231 features + target | 2.2 MB | Yes | Course-provided (leaderboard assignment) |
| 03 | Urban Land Cover: 507 train / 168 test × 147 features, 9 classes | 0.5 MB | Yes | [UCI ML Repository](https://archive.ics.uci.edu/dataset/295/urban+land+cover) |
| 04 | `transactions.txt`: 786,363 line-delimited JSON transactions × 29 fields | ~610 MB | No | Course-provided |
| 05 | 399 labelled + 798 unlabelled 256×256 images, 7 classes | ~25 MB | Labels only | Course-provided |
| 06 | Any MIDI corpus (uploaded at run time) | — | No | e.g. Lakh MIDI, MAESTRO |

## Setup

```bash
git clone https://github.com/DhanushRamachandran/neural-networks-and-optimization-from-scratch.git
cd neural-networks-and-optimization-from-scratch

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook                    # open any project notebook
```

Run each notebook from its own folder so that the relative `data/` paths resolve. Project 05 uses plain Python scripts (see its README), and project 06 is designed for Google Colab.

## Skills Demonstrated

- **From-scratch implementations:** Normal Equation, mini-batch SGD with L1 proximal and L2 updates, weight back-transformation from standardised space.
- **Model selection:** grid and random search, Optuna with pruning, stratified k-fold CV, regularisation paths.
- **Imbalanced learning:** `scale_pos_weight`, threshold tuning, ROC-AUC vs precision/recall trade-offs.
- **Deep learning:** transfer learning, knowledge distillation with temperature scaling, TorchScript export, LSTM sequence generation.
- **Data engineering:** parsing a 600 MB JSON log, duplicate-transaction detection, outlier handling, leakage-safe scaling.

## Author

**Dhanush Ramachandran**, MS in Applied Data Science, The University of Chicago
GitHub: [@DhanushRamachandran](https://github.com/DhanushRamachandran)

Assignment briefs, starter code and datasets marked "course-provided" belong to the Machine Learning II teaching staff.
