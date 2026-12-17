# Predictive Reorder Point Optimization in Retail Inventory Using Machine Learning

A machine-learning prototype that predicts **reorder points** for supermarket products from sales and stock data, with a small Flask web app for looking up predictions. It was built as my B.Sc. Computer Science final-year project at Michael Okpara University of Agriculture, Umudike (August 2025). The data comes from **Leo Mart Supermarket**.

The traditional reorder point is `ROP = average daily demand x lead time`. This project trains a model to predict the reorder point from each product's sales volume, lead time and category, and wraps it in a simple validation workflow: predictions that look too low are flagged for human review, the rest are adopted automatically.

## Results (please read the caveats)

Evaluated on 63 products, with a random 80/20 split (50 train / 13 held-out, `random_state=42`):

| Model | Held-out MAE | Held-out RMSE | Held-out R² | 5-fold CV R² |
|---|---|---|---|---|
| Random Forest (used in the app) | 6.77 | 9.08 | 0.829 | 0.812 |
| Linear Regression (baseline) | 1.66 | 2.06 | 0.991 | 0.905 |

The project report quotes MAE 4.49, MSE 45.34 and R² 0.9776. Those were computed on all products, including the ones the model was trained on, so they are optimistic. Re-running `train.py` gives MAE 4.25 / MSE 56.12 / R² 0.972 on the same in-sample basis (small differences come from the random forest and library versions).

**Caveats**

- **The target is synthetic.** The dataset has no real record of when reorders happened. The `REORDER POINT` column is a reference value generated from quantity sold (roughly 30% of it), so a high R² shows the model can recover that relationship. It does not show the model beats real-world reorder decisions.
- **A simple linear model does better than the random forest here.** Because the reference value is close to linear in quantity sold, linear regression generalises better, especially for the few fast-selling products that tree models cannot extrapolate to.
- **Small data.** 63 products, one period, and a fixed 4-day lead time (the data has no lead-time column), so the model cannot learn lead-time effects.
- **The "human validation" step is simulated.** Flagged predictions are auto-approved if they are 80 or more. There is no real reviewer.
- **Every product is adopted in this repo's run.** The validation threshold (`quantity sold / 30 x lead time`) is below the predicted reorder points for all 63 products, so none are flagged. The report's 96.2% / 3.8% split does not reproduce with this code.

Full numbers are in `results/metrics.json`.

## Project structure

```
.
├── app.py                 # Flask web app (login + prediction page)
├── train.py               # trains the model, writes held-out metrics
├── evaluate.py            # predictions for every product + charts
├── common.py              # shared settings and helper functions
├── data/leo_mart_inventory.xlsx
├── templates/             # login.html, index.html
├── results/               # metrics.json, prediction_results.csv, charts
├── docs/project_report.pdf
├── models/                # trained model is saved here (not committed)
└── requirements.txt
```

## Setup

Requires Python 3.10 or newer.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python train.py       # trains the model, saves models/reorder_point_model.joblib, writes results/metrics.json
python evaluate.py    # writes results/prediction_results.csv and the charts
python app.py         # starts the web app at http://127.0.0.1:5000
```

In the app, log in, enter a product ID from `data/leo_mart_inventory.xlsx` (for example `1019` or `52`), and click **Predict**.

### Configuration

| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | Flask session key | random on each start |
| `APP_USERNAME` | login username | `admin` |
| `APP_PASSWORD` | login password | `admin123` (demo only) |
| `FLASK_DEBUG` | set to `1` for debug mode | off |

The default login is for local demos only. Set your own `APP_PASSWORD` and `SECRET_KEY` before running this anywhere other than your own machine.

PowerShell example: `$env:APP_PASSWORD = "choose-a-password"; python app.py`

## How it works

1. **Features:** `QUANTITY SOLD` (monthly), `lead_time_days` (fixed at 4), and the product category (encoded as an integer).
2. **Model:** `RandomForestRegressor(n_estimators=100)`. `train.py` evaluates on a held-out split, then refits on all 63 products for the app.
3. **Validation rule:** a prediction is flagged for review if it is below `(quantity sold / 30) x lead time`. Flagged predictions that are not approved go to "Feedback to model / retraining required".

## Ideas for future work

- Collect real reorder events and lead times from the supermarket, so the target is not synthetic.
- Compare against the standard `d x L + safety stock` formula on real stockouts and overstock.
- Add time-series demand forecasting (ARIMA, Prophet, LightGBM) as proposed in the report.
- Try regularised linear models or gradient boosting, and report intervals and per-category errors.

## Data

`data/leo_mart_inventory.xlsx` holds one row per product (opening stock, quantity received and sold, closing stock, unit price, total sales, category). It was collected from Leo Mart Supermarket, and the reference `REORDER POINT` column is synthetic (see above).

## Author

Goodluck Chukwudi Maxwell ([@Maxgoody](https://github.com/Maxgoody))
