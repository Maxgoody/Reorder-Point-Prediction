"""Shared configuration and helpers for training, evaluation and the web app."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "leo_mart_inventory.xlsx"
MODEL_PATH = ROOT / "models" / "reorder_point_model.joblib"
RESULTS_DIR = ROOT / "results"

LEAD_TIME_DAYS = 4       # fixed, simulated restock time (the dataset has no lead-time column)
DAYS_PER_MONTH = 30      # monthly sales are normalised to daily rates with this approximation
HUMAN_APPROVAL_MIN = 80  # simulated human reviewer: approves flagged predictions >= this value
RANDOM_STATE = 42
TEST_SIZE = 0.2

FEATURES = ["QUANTITY SOLD", "lead_time_days", "category_encoded"]
TARGET = "REORDER POINT"


def load_inventory(categories=None):
    """Load the Leo Mart sheet and add the model input columns.

    `categories` fixes the category -> integer mapping. Training stores it with the
    model so the web app always encodes categories the same way.
    """
    df = pd.read_excel(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    if categories is None:
        categories = sorted(df["CATEGORY"].dropna().unique())
    df["category_encoded"] = pd.Categorical(df["CATEGORY"], categories=categories).codes
    df["lead_time_days"] = LEAD_TIME_DAYS
    return df, list(categories)


def dynamic_threshold(quantity_sold, lead_time_days=LEAD_TIME_DAYS):
    """Equation 4.1: expected sales over the lead time = (Qs / 30) x lead time."""
    return (quantity_sold / DAYS_PER_MONTH) * lead_time_days


def final_status(predicted_rop, quantity_sold):
    """Validation flag and final status for one prediction."""
    needs_review = predicted_rop < dynamic_threshold(quantity_sold)
    approved = predicted_rop >= HUMAN_APPROVAL_MIN  # simulated, not a real reviewer
    adopted = (not needs_review) or approved
    status = "Adopted into inventory software" if adopted else "Feedback to model / retraining required"
    return needs_review, approved, status
