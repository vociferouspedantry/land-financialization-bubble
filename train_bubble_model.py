"""
ISFO — Land Bubble Early Warning System
=========================================
Trains a gradient-boosted classifier to estimate district-level probability
of land-market overheating, using a labeling heuristic inspired by documented
asset-bubble episodes (Japan 1986-91, China 2013-15, Spain 2003-07): bubbles
are characterized by credit growth outpacing income growth, compressed rental
yields, rising inventory-to-absorption mismatch, and land appreciation
decoupled from productive output.

This is a METHODOLOGY DEMONSTRATION on synthetic, calibrated data — the
labeling rule below is a transparent, reproducible heuristic (not a ground-truth
historical bubble dataset, which does not exist at Indian district granularity).
Swapping in real RBI/NHB/Registration-Department series would let the same
pipeline produce genuine forecasts.

Run: python train_bubble_model.py
Output: bubble_predictions.csv, feature_importance.json, model_metrics.json
"""

import numpy as np
import pandas as pd
import json
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve

np.random.seed(7)

FEATURES = [
    "land_growth_3y", "credit_growth_pct", "gdp_growth_3y", "rental_yield_pct",
    "housing_inventory_months", "nbfc_penetration_pct", "circle_rate_gap",
    "construction_activity_index", "net_migration_rate_pct", "LFR",
    "credit_to_land_multiplier",
]


def label_overheating(row):
    """
    Heuristic bubble label, scored 0-1 then thresholded, combining four
    canonical pre-crisis signatures documented in the asset-bubble literature
    (Kindleberger, Reinhart-Rogoff, BIS credit-to-GDP gap framework):
      1. Credit growth structurally outrunning income growth (LFR proxy)
      2. Compressed rental yields (price detached from rental income)
      3. Elevated inventory relative to absorption (oversupply building)
      4. Circle-rate gap widening (informal price > administrative price, a
         classic sign of speculative premium in Indian land markets)
    """
    score = 0
    if row["LFR"] > 1.8:
        score += 0.30
    elif row["LFR"] > 1.3:
        score += 0.15
    if row["rental_yield_pct"] < 2.2:
        score += 0.20
    if row["housing_inventory_months"] > 11:
        score += 0.20
    if row["circle_rate_gap"] > 0.35:
        score += 0.15
    if row["credit_growth_pct"] > row["gdp_growth_3y"] + 6:
        score += 0.15
    return 1 if score >= 0.45 else 0


def main():
    df = pd.read_csv("isfo_panel.csv")
    df = df[df.year >= 2008].copy()  # drop early warm-up years with thin rolling windows
    df["overheating_label"] = df.apply(label_overheating, axis=1)

    print(f"Base rate of overheating label: {df['overheating_label'].mean():.1%}")

    X = df[FEATURES].fillna(0)
    y = df["overheating_label"]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.25, random_state=7, stratify=y
    )

    model = XGBClassifier(
        n_estimators=220, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        eval_metric="logloss", random_state=7,
    )
    model.fit(X_train, y_train)

    proba_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_test)
    report = classification_report(y_test, (proba_test >= 0.5).astype(int), output_dict=True)
    print(f"Test AUC: {auc:.3f}")

    # Score the FULL panel (in-sample for train rows, out-of-sample for test rows)
    # so the dashboard can show every district-year's probability.
    df["bubble_probability"] = model.predict_proba(X)[:, 1]

    out_cols = ["district", "state", "year", "archetype", "LFR", "bubble_probability", "overheating_label"]
    df[out_cols].to_csv("bubble_predictions.csv", index=False)

    # Latest-year ranking for the "Bubble Radar" widget
    latest = df[df.year == df.year.max()].sort_values("bubble_probability", ascending=False)
    latest[["district", "state", "bubble_probability", "LFR", "rental_yield_pct",
            "housing_inventory_months"]].head(20).to_csv("bubble_radar_top20.csv", index=False)

    importance = dict(zip(FEATURES, model.feature_importances_.round(4).tolist()))
    importance = dict(sorted(importance.items(), key=lambda kv: -kv[1]))

    metrics = dict(
        test_auc=round(float(auc), 4),
        base_rate=round(float(y.mean()), 4),
        n_train=len(X_train), n_test=len(X_test),
        precision_overheating=round(report["1"]["precision"], 3) if "1" in report else None,
        recall_overheating=round(report["1"]["recall"], 3) if "1" in report else None,
        feature_importance=importance,
    )
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
