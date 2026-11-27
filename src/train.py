"""Train baseline, logistic regression and random forest with a TEMPORAL split.

Usage:  python -m src.train --cutoff 2025-01-01
Train = flights before cutoff, test = flights on/after cutoff.
Saves best-by-AUC model to models/best_model.joblib.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path("data/processed/dfw_clean.csv")
MODELS = Path("models")
CATEGORICAL = ["carrier", "dest_top", "bank", "month", "day_of_week", "dep_hour"]
NUMERIC = ["distance"]
FEATURES = CATEGORICAL + NUMERIC


def add_dest_top(df, top):
    df = df.copy()
    df["dest_top"] = df["dest"].where(df["dest"].isin(top), "OTHER")
    return df


def make_pre():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


def evaluate(name, y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    r = {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "precision_delayed": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall_delayed": round(float(recall_score(y_true, pred)), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    print(f"\n{name}\n  AUC={r['roc_auc']}  precision={r['precision_delayed']}  "
          f"recall={r['recall_delayed']}  acc={r['accuracy']}\n  confusion={r['confusion']}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2025-01-01")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--top-dest", type=int, default=20)
    a = ap.parse_args()

    df = pd.read_csv(DATA, parse_dates=["FL_DATE"])
    train, test = df[df.FL_DATE < a.cutoff], df[df.FL_DATE >= a.cutoff]
    if train.empty or test.empty:
        raise SystemExit("Train or test is empty - check --cutoff vs. the data you downloaded.")
    print(f"train={len(train):,} ({train.FL_DATE.min().date()}..{train.FL_DATE.max().date()})  "
          f"test={len(test):,} ({test.FL_DATE.min().date()}..{test.FL_DATE.max().date()})")

    top = train["dest"].value_counts().head(a.top_dest).index.tolist()
    train, test = add_dest_top(train, top), add_dest_top(test, top)
    Xtr, ytr, Xte, yte = train[FEATURES], train["delayed"], test[FEATURES], test["delayed"]

    results = []
    # Baseline: always predict "not delayed"
    base_acc = float((yte == 0).mean())
    print(f"\nBaseline (always on-time): accuracy={base_acc:.4f}, recall=0, AUC=0.5")
    results.append({"model": "baseline", "accuracy": round(base_acc, 4), "roc_auc": 0.5,
                    "precision_delayed": 0.0, "recall_delayed": 0.0})

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42,
            class_weight="balanced_subsample"),
    }
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(Xtr, ytr)
        fitted[name] = pipe
        results.append(evaluate(name, yte, pipe.predict_proba(Xte)[:, 1], a.threshold))

    best = max((r for r in results if r["model"] in fitted), key=lambda r: r["roc_auc"])
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": fitted[best["model"]], "top_dests": top,
                 "threshold": a.threshold, "features": FEATURES},
                MODELS / "best_model.joblib")
    (MODELS / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved best model: {best['model']} (AUC {best['roc_auc']})")

    # Feature importance plots
    rf = fitted["random_forest"]
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).nlargest(15)
    imp.sort_values().plot.barh(figsize=(8, 6), title="Random Forest - top 15 features")
    plt.tight_layout(); plt.savefig(MODELS / "feature_importance.png", dpi=120); plt.close()

    lr = fitted["logistic_regression"]
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names)
    print("\nTop logistic-regression coefficients (log-odds; exp() = odds ratio):")
    print(pd.concat([coef.nlargest(8), coef.nsmallest(5)]).round(3).to_string())


if __name__ == "__main__":
    main()
