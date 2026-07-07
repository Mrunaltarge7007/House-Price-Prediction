"""
train.py
--------
Trains a house price prediction model on data/Housing.csv and saves:
  - model/model.pkl          (best trained regressor)
  - model/preprocessor.pkl   (fitted preprocessing pipeline)
  - model/metrics.json       (evaluation metrics + metadata used by the app)

Run:
    python src/train.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Housing.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET = "price"

NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
CATEGORICAL_FEATURES = ["furnishingstatus"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    # Normalize yes/no columns to 1/0 up front (keeps the OneHotEncoder simple
    # and the preprocessor small enough to ship).
    for col in BINARY_FEATURES:
        df[col] = df[col].map({"yes": 1, "no": 0})
    return df


def build_preprocessor():
    numeric_and_binary = NUMERIC_FEATURES + BINARY_FEATURES
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_and_binary),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def main():
    df = load_data()
    X = df[NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=8, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    best_name, best_model, best_r2 = None, None, -np.inf

    for name, model in candidates.items():
        model.fit(X_train_t, y_train)
        preds = model.predict(X_test_t)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        results[name] = {"r2": r2, "mae": mae, "rmse": rmse}
        print(f"{name}: R2={r2:.4f}  MAE={mae:,.0f}  RMSE={rmse:,.0f}")
        if r2 > best_r2:
            best_name, best_model, best_r2 = name, model, r2

    print(f"\nBest model: {best_name} (R2={best_r2:.4f})")

    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.pkl"))

    metadata = {
        "best_model": best_name,
        "results": results,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": {
            "furnishingstatus": sorted(df["furnishingstatus"].unique().tolist())
        },
        "feature_ranges": {
            col: {"min": float(df[col].min()), "max": float(df[col].max())}
            for col in NUMERIC_FEATURES
        },
        "target": TARGET,
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model, preprocessor, and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    main()
