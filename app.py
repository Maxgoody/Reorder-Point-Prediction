"""Flask web app: log in, enter a product ID, get a reorder-point prediction.

Usage:  python app.py     (run train.py first)
Configure with environment variables - see README.md.
"""
import hmac
import os
import secrets

import joblib
import pandas as pd
from flask import (Flask, jsonify, redirect, render_template, request,
                   session, url_for)

from common import MODEL_PATH, final_status, load_inventory

app = Flask(__name__, static_folder="static", template_folder="templates")

if "SECRET_KEY" not in os.environ:
    print("[warning] SECRET_KEY not set - using a random key; sessions reset on restart.")
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

APP_USERNAME = os.environ.get("APP_USERNAME", "admin")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "admin123")
if "APP_PASSWORD" not in os.environ:
    print("[warning] APP_PASSWORD not set - using the demo login (admin / admin123). Local use only.")

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run `python train.py` first.")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["features"]
df_inventory, _ = load_inventory(bundle["categories"])


def predict_reorder_point(product_id_raw):
    if not str(product_id_raw or "").strip().isdigit():
        return {"error": "Invalid product ID. Must be a non-empty number."}
    rows = df_inventory[df_inventory["PRODUCT ID"] == int(product_id_raw)]
    if rows.empty:
        return {"error": "Product ID not found in inventory."}

    row = rows.iloc[0]
    reorder_point = float(model.predict(pd.DataFrame([row[FEATURES].to_dict()]))[0])
    needs_review, approved, status = final_status(reorder_point, row["QUANTITY SOLD"])
    return {
        "product_id": int(row["PRODUCT ID"]),
        "product_name": row["PRODUCT NAME"],
        "closing_stock": int(row["CLOSING STOCK"]),
        "avg_daily_sales": round(float(row["QUANTITY SOLD"]) / 30, 2),
        "reorder_point": round(reorder_point, 2),
        "validation_required": bool(needs_review),
        "status": status,
    }


@app.route("/")
def login_page():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    ok = (hmac.compare_digest(str(data.get("username", "")), APP_USERNAME)
          and hmac.compare_digest(str(data.get("password", "")), APP_PASSWORD))
    if ok:
        session["user"] = APP_USERNAME
    return jsonify({"success": ok})


@app.route("/predictor")
def predictor_page():
    if "user" not in session:
        return redirect(url_for("login_page"))
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"status": "Error", "message": "Unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    prediction = predict_reorder_point(data.get("product_id"))
    if "error" in prediction:
        return jsonify({"status": "Error", "message": prediction["error"]}), 404
    return jsonify({"status": prediction.pop("status"), "prediction": prediction})


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
