"""Train and compare failure-prediction models on the AI4I 2020 data.
Usage: python train.py            (expects ai4i2020.csv in this folder)
"""
import re
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Assumed costs in rupees. Change them to see the alert threshold move.
COST_MISSED_FAILURE = 10000
COST_FALSE_ALARM = 500

FEATURES = ["type_code", "air_temp", "process_temp", "speed", "torque",
            "tool_wear", "temp_diff", "power"]


def load(path):
    df = pd.read_csv(path)
    df.columns = [re.sub(r"\s*\[.*?\]", "", c).strip() for c in df.columns]
    return df


def make_features(df):
    """TWF, HDF, PWF, OSF and RNF are left out: they reveal the answer."""
    X = pd.DataFrame(index=df.index)
    X["type_code"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
    X["air_temp"] = df["Air temperature"]
    X["process_temp"] = df["Process temperature"]
    X["speed"] = df["Rotational speed"]
    X["torque"] = df["Torque"]
    X["tool_wear"] = df["Tool wear"]
    X["temp_diff"] = X["process_temp"] - X["air_temp"]
    X["power"] = X["torque"] * X["speed"] * 2 * np.pi / 60
    return X[FEATURES]


def total_cost(y, p, threshold):
    _, fp, fn, _ = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return fn * COST_MISSED_FAILURE + fp * COST_FALSE_ALARM


def main(path="ai4i2020.csv"):
    df = load(path)
    X, y = make_features(df), df["Machine failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    models = {
        "Baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            scale_pos_weight=ratio, random_state=42, eval_metric="aucpr"),
    }

    # Model and threshold are chosen on training data only.
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof, rows = {}, []
    for name, model in models.items():
        oof[name] = cross_val_predict(model, X_train, y_train, cv=cv,
                                      method="predict_proba")[:, 1]
        rows.append((name, average_precision_score(y_train, oof[name]),
                     roc_auc_score(y_train, oof[name])))
    table = pd.DataFrame(rows, columns=["model", "avg_precision", "roc_auc"])
    best = table.sort_values("avg_precision", ascending=False).iloc[0]["model"]

    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [total_cost(y_train, oof[best], t) for t in thresholds]
    threshold = float(thresholds[int(np.argmin(costs))])

    model = models[best].fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    lines = ["# Results", "", "## Cross-validation (training data)", "",
             "| Model | Average precision | ROC AUC |", "|---|---|---|"]
    lines += [f"| {r.model} | {r.avg_precision:.3f} | {r.roc_auc:.3f} |"
              for r in table.itertuples()]
    pred = p >= threshold
    lines += ["", f"## Test data: {best}, threshold {threshold:.2f}", "",
              f"- Failures in test set: {int(y_test.sum())} of {len(y_test)}",
              f"- Recall: {recall_score(y_test, pred):.3f}",
              f"- Precision: {precision_score(y_test, pred, zero_division=0):.3f}",
              f"- Average precision: {average_precision_score(y_test, p):.3f}",
              f"- Cost at chosen threshold: Rs {total_cost(y_test, p, threshold):,}",
              f"- Cost at default 0.50: Rs {total_cost(y_test, p, 0.5):,}"]
    open("results.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.figure(figsize=(7, 4))
    plt.plot(thresholds, costs)
    plt.axvline(threshold, linestyle="--", color="gray")
    plt.xlabel("Alert threshold")
    plt.ylabel("Cost on training folds (Rs)")
    plt.title(f"{best}: cost by threshold")
    plt.tight_layout()
    plt.savefig("cost_curve.png", dpi=150)
    plt.close()

    joblib.dump({"model": model, "name": best, "threshold": threshold,
                 "background": X_train.sample(100, random_state=42)}, "model.joblib")

    shap.summary_plot(explain(joblib.load("model.joblib"), X_test), X_test, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150)
    plt.close()


def explain(bundle, X):
    """SHAP values for the failure class, for whichever model won."""
    model, bg = bundle["model"], bundle["background"]
    if bundle["name"] in ("XGBoost", "Random forest"):
        values = shap.TreeExplainer(model).shap_values(X)
        values = values[1] if isinstance(values, list) else values
        return values[:, :, 1] if values.ndim == 3 else values
    scaler, clf = model[0], model[-1]
    return shap.LinearExplainer(clf, scaler.transform(bg)).shap_values(scaler.transform(X))


if __name__ == "__main__":
    main(*sys.argv[1:])
