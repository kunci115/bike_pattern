"""
Model training pipeline for Seoul Bike Sharing demand prediction.
Run: python train.py
Requires: datas/seoul_bike_clean.csv (run main.py first if missing)
Outputs:
  outputs/models/   — saved .joblib files
  outputs/plots/    — PNG charts
  outputs/metrics.csv
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "models"))

import linear
import random_forest
import xgboost_model
from features import build_features, load_clean_data

OUT_MODELS = BASE_DIR / "outputs" / "models"
OUT_PLOTS = BASE_DIR / "outputs" / "plots"
OUT_METRICS = BASE_DIR / "outputs" / "metrics.csv"

MODELS = [
    ("linear_regression", linear),
    ("random_forest", random_forest),
    ("xgboost", xgboost_model),
]


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "R2": round(r2_score(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "MAE": round(mean_absolute_error(y_true, y_pred), 2),
    }


def plot_pred_vs_actual(y_true, y_pred, name: str, r2: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.2, label="Perfect prediction")
    ax.set_xlabel("Actual rented_bike_count")
    ax.set_ylabel("Predicted rented_bike_count")
    ax.set_title(f"{name} — Predicted vs Actual (R²={r2:.4f})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / f"pred_vs_actual_{name}.png", dpi=120)
    plt.close(fig)


def plot_feature_importance(importances: dict, name: str, top_n: int = 15) -> None:
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, scores = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=list(scores), y=list(features), ax=ax, hue=list(features), palette="Blues_r", legend=False)
    ax.set_title(f"{name} — Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / f"feature_importance_{name}.png", dpi=120)
    plt.close(fig)


def main() -> None:
    print("=" * 55)
    print("Seoul Bike Sharing — Model Training Pipeline")
    print("=" * 55)

    clean_csv = BASE_DIR / "datas" / "seoul_bike_clean.csv"
    if not clean_csv.exists():
        print(f"\nERROR: {clean_csv} not found.")
        print("Run 'python main.py' first to generate the clean data.")
        sys.exit(1)

    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] Loading data...")
    df = load_clean_data(str(BASE_DIR))
    print(f"      Loaded {len(df)} rows")

    print("\n[2/4] Building features...")
    X_train, X_test, y_train, y_test, feature_names = build_features(df)
    print(f"      Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"      Features ({len(feature_names)}): {feature_names}")

    print("\n[3/4] Training models...")
    results = []

    for name, module in MODELS:
        t0 = time.time()
        model = module.train(X_train, y_train)
        preds = module.predict(model, X_test)
        m = compute_metrics(y_test, preds)
        elapsed = time.time() - t0

        print(f"      {name:<22} R²={m['R2']:.4f}  RMSE={m['RMSE']:.1f}  MAE={m['MAE']:.1f}  ({elapsed:.1f}s)")
        results.append({"model": name, **m})

        joblib.dump(model, OUT_MODELS / f"{name}.joblib")
        plot_pred_vs_actual(y_test, preds, name, m["R2"])

        if hasattr(module, "feature_importance"):
            imp = module.feature_importance(model, feature_names)
            plot_feature_importance(imp, name)

    print("\n[4/4] Saving outputs...")
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(OUT_METRICS, index=False)
    print(f"      metrics.csv  → {OUT_METRICS}")
    print(f"      models/      → {OUT_MODELS}")
    print(f"      plots/       → {OUT_PLOTS}")

    print("\n" + "=" * 55)
    print("Training complete.")
    print("\nMetrics summary:")
    print(metrics_df.to_string(index=False))
    print("=" * 55)


if __name__ == "__main__":
    main()
