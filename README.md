# credit-risk-pd

> 🚧 **Work in progress.** First public release planned for **January 2027**. Sections marked _TBD_ will be filled in as the project moves forward.

A **probability of default (PD)** model for retail credit, built on the Kaggle *Home Credit Default Risk* dataset. The model is calibrated and explainable, it is evaluated with the metrics used by Brazilian credit risk teams (**KS, Gini, AUC**), and its output is linked to **expected loss** as defined in **CMN Resolution 4,966**.

---

## The problem

**Question:** *How likely is it that this applicant will not repay?*

| | |
|---|---|
| **Input** | Loan application data: income, credit amount, employment, age, and more |
| **Output** | A PD between 0 and 1 |
| **Target** | `TARGET = 1` means the client had payment difficulties. This is a binary task with **imbalanced** classes |
| **Out of scope** | Credit limits, pricing, collections |

The PD feeds three decision layers:

1. **Explain:** why did this client get this score? (SHAP, globally and per client)
2. **Decide:** approve or reject, using a cutoff chosen by **business cost** rather than a default 0.5 threshold
3. **Provision:** expected loss = **PD × LGD × EAD**, the core idea behind CMN 4,966

## Approach

| Step | What | Why |
|---|---|---|
| Baseline | Logistic regression in a scikit-learn `Pipeline` (imputation, one-hot, scaling, class weights) | An interpretable, industry-standard reference point |
| Challenger | LightGBM with early stopping on the validation set | Handles non-linearities and missing values natively |
| Evaluation | **KS**, **Gini**, and **AUC** on a stratified train/validation/test split, with the test set used only once at the end | These are the metrics credit teams use, and accuracy is misleading when classes are imbalanced |
| Calibration | Reliability curves and calibration | A PD has to be a real probability before it can drive expected loss |
| Explainability | SHAP | Needed for model risk review and to explain individual decisions |
| Tracking | MLflow (experiment `credit-risk - home credit`) | Every run is reproducible and comparable |

## Results

_TBD. Validation and test metrics will be added here._

| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic regression (baseline) | _TBD_ | _TBD_ | _TBD_ |
| LightGBM | _TBD_ | _TBD_ | _TBD_ |

## Project structure (planned)

```
credit-risk-pd/
├── src/credit_risk_pd/
│   ├── data/        # loading and splitting
│   ├── features/    # feature engineering
│   ├── models/      # training and inference
│   └── metrics/     # KS, Gini, AUC
├── scripts/         # entry points (train, evaluate)
├── notebooks/       # EDA only
├── tests/           # unit tests (e.g. KS and Gini against hand-computed cases)
└── data/            # local only, not versioned
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
git clone https://github.com/rebertmatheus/credit-risk-pd.git
cd credit-risk-pd
uv sync            # installs runtime + dev dependencies from uv.lock
uv run pytest      # run the tests
```

## Data

The data is **not redistributed** in this repository. To reproduce the results:

1. Accept the rules of the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) competition on Kaggle.
2. Download **`application_train.csv`** only. `application_test.csv` has no labels and is not used.
3. Place it at `data/raw/application_train.csv`.

## Roadmap

- [ ] Setup, EDA, and stratified split
- [ ] Baseline (logistic regression) and metrics (KS, Gini, AUC) tracked in MLflow
- [ ] LightGBM challenger
- [ ] Calibration
- [ ] SHAP explanations (global and per client)
- [ ] Cost-based approval cutoff
- [ ] PD → expected loss (PD × LGD × EAD)
- [ ] REST API (FastAPI) and Docker
- [ ] Model card

**Future work:** Home Credit auxiliary tables, hyperparameter tuning, fairness analysis, drift monitoring.

## License

[MIT](LICENSE)
