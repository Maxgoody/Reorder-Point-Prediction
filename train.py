"""Train the reorder-point model, report honest held-out metrics, and save the model.

Usage:  python train.py
"""
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from common import (FEATURES, MODEL_PATH, RANDOM_STATE, RESULTS_DIR, TARGET,
                    TEST_SIZE, load_inventory)


def scores(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "MSE": round(mse, 2),
            "RMSE": round(float(np.sqrt(mse)), 2),
            "R2": round(r2_score(y_true, y_pred), 4)}


def main():
    df, categories = load_inventory()
    df = df.dropna(subset=FEATURES + [TARGET])
    X, y = df[FEATURES], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE).fit(X_train, y_train)
    baseline = LinearRegression().fit(X_train, y_train)

    report = {
        "n_products": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_forest_held_out": scores(y_test, rf.predict(X_test)),
        "linear_regression_held_out": scores(y_test, baseline.predict(X_test)),
        "random_forest_in_sample": scores(y, rf.predict(X)),
        "random_forest_5fold_cv_r2_mean": round(float(cross_val_score(
            RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
            X, y, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2").mean()), 4),
        "linear_regression_5fold_cv_r2_mean": round(float(cross_val_score(
            LinearRegression(), X, y, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2").mean()), 4),
    }

    # Refit on every product for deployment (the evaluation above is on the held-out split).
    final_model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final_model, "features": FEATURES, "categories": categories}, MODEL_PATH)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
