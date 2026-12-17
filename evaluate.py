"""Generate predictions for every product plus the result charts.

Usage:  python evaluate.py      (run train.py first)
"""
import joblib
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from common import (FEATURES, MODEL_PATH, RANDOM_STATE, RESULTS_DIR, TARGET,
                    TEST_SIZE, final_status, load_inventory)


def main():
    bundle = joblib.load(MODEL_PATH)
    df, _ = load_inventory(bundle["categories"])
    df = df.dropna(subset=["PRODUCT ID", "PRODUCT NAME", "QUANTITY SOLD", "CLOSING STOCK"]).copy()

    df["Predicted Reorder Point"] = bundle["model"].predict(df[FEATURES]).round(2)
    flags = [final_status(p, q) for p, q in zip(df["Predicted Reorder Point"], df["QUANTITY SOLD"])]
    df["Validation Required"] = [f[0] for f in flags]
    df["Human Approved (simulated)"] = [f[1] for f in flags]
    df["Final Status"] = [f[2] for f in flags]

    RESULTS_DIR.mkdir(exist_ok=True)
    cols = ["PRODUCT ID", "PRODUCT NAME", "CLOSING STOCK", "QUANTITY SOLD", "Predicted Reorder Point",
            "Validation Required", "Human Approved (simulated)", "Final Status"]
    df[cols].to_csv(RESULTS_DIR / "prediction_results.csv", index=False)

    counts = df["Final Status"].value_counts()
    print(counts.to_string())

    # 1. Outcome summary
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values, color=["#3f6580", "#43b077"][: len(counts)])
    plt.title("Prediction Outcome Summary")
    plt.ylabel("Number of Products")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "prediction_outcome_summary.png", dpi=150)
    plt.close()

    # 2. Predicted vs actual. Uses a model fitted on the 80% training split only, so the
    #    held-out points are genuinely unseen (the deployed model is refit on all products).
    if TARGET in df.columns:
        train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        split_model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
        split_model.fit(train[FEATURES], train[TARGET])
        lim = [0, df[TARGET].max() * 1.05]
        plt.figure(figsize=(7, 6))
        plt.scatter(train[TARGET], split_model.predict(train[FEATURES]), color="#b0b0b0",
                    label="Training split (seen by the model)")
        plt.scatter(test[TARGET], split_model.predict(test[FEATURES]), color="teal",
                    label="Held-out split (unseen)")
        plt.plot(lim, lim, "r--", label="Perfect prediction")
        plt.xlabel("Reference reorder point")
        plt.ylabel("Predicted reorder point")
        plt.title("Predicted vs Reference Reorder Points")
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "predicted_vs_actual.png", dpi=150)
        plt.close()
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
