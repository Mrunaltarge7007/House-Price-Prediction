"""
app.py
------
Flask web application that serves the house price prediction model.

Run locally:
    python app.py
Then open http://localhost:5000
"""

import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# Load model artifacts once at startup
model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.pkl"))
with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METADATA = json.load(f)

NUMERIC_FEATURES = METADATA["numeric_features"]
BINARY_FEATURES = METADATA["binary_features"]
CATEGORICAL_FEATURES = METADATA["categorical_features"]
FURNISHING_OPTIONS = METADATA["categorical_options"]["furnishingstatus"]


def build_dataframe(payload: dict) -> pd.DataFrame:
    row = {}
    for col in NUMERIC_FEATURES:
        row[col] = float(payload.get(col, 0))
    for col in BINARY_FEATURES:
        val = payload.get(col, "no")
        row[col] = 1 if str(val).lower() in ("1", "yes", "true", "on") else 0
    for col in CATEGORICAL_FEATURES:
        row[col] = payload.get(col, FURNISHING_OPTIONS[0])
    return pd.DataFrame([row])


@app.route("/")
def index():
    return render_template(
        "index.html",
        numeric_features=NUMERIC_FEATURES,
        binary_features=BINARY_FEATURES,
        furnishing_options=FURNISHING_OPTIONS,
        best_model=METADATA["best_model"],
        results=METADATA["results"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.form.to_dict() if request.form else request.get_json(force=True)
        df = build_dataframe(payload)
        X = preprocessor.transform(df)
        prediction = float(model.predict(X)[0])
        prediction = max(prediction, 0)

        if request.is_json:
            return jsonify({"predicted_price": round(prediction, 2)})

        return render_template(
            "index.html",
            numeric_features=NUMERIC_FEATURES,
            binary_features=BINARY_FEATURES,
            furnishing_options=FURNISHING_OPTIONS,
            best_model=METADATA["best_model"],
            results=METADATA["results"],
            prediction=round(prediction, 2),
            form_values=payload,
        )
    except Exception as e:
        if request.is_json:
            return jsonify({"error": str(e)}), 400
        return render_template(
            "index.html",
            numeric_features=NUMERIC_FEATURES,
            binary_features=BINARY_FEATURES,
            furnishing_options=FURNISHING_OPTIONS,
            best_model=METADATA["best_model"],
            results=METADATA["results"],
            error=str(e),
        )


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": METADATA["best_model"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
