"""Monitoring report: inputs, missing values, drift, predictions, latency, live error."""
import os
import joblib
import numpy as np
import pandas as pd

info = joblib.load("model_info.joblib")
ref = pd.read_csv("train_reference.csv")


def psi(expected, actual, numeric):
    """Population Stability Index; above 0.2 is treated as drift."""
    if numeric:
        edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, 11)))[1:-1]
        cut = lambda s: pd.Series(np.searchsorted(edges, s.dropna(), side="right"))
        expected, actual = cut(expected), cut(actual)
    e, a = expected.value_counts(normalize=True), actual.value_counts(normalize=True)
    keys = e.index.union(a.index)
    e, a = e.reindex(keys, fill_value=0) + 1e-4, a.reindex(keys, fill_value=0) + 1e-4
    return float(((a - e) * np.log(a / e)).sum())


lines = ["# Monitoring report", ""]
if os.path.exists("prediction_log_v2.csv"):
    log = pd.read_csv("prediction_log_v2.csv")
    lines += [f"Requests logged: {len(log)}",
              f"Median prediction: ${log['Predicted Price'].median():,.0f}",
              f"Latency (s): mean {log['Latency'].mean():.4f}, p95 {log['Latency'].quantile(.95):.4f}",
              "", "| Feature | Missing % | PSI | Status |", "|---|---|---|---|"]
    for c in info["feature_cols"]:
        value = psi(ref[c], log[c], c in info["num_cols"])
        status = "too few rows" if len(log) < 100 else ("DRIFT" if value > 0.2 else "ok")
        lines.append(f"| {c} | {log[c].isna().mean() * 100:.1f} | {value:.3f} | {status} |")
else:
    lines.append("No predictions logged yet.")

lines += ["", "## Live error"]
if os.path.exists("actual_sales.csv"):  # feature columns + SalePrice
    new = pd.read_csv("actual_sales.csv")
    err = new["SalePrice"] - joblib.load("house_model_v1.joblib").predict(new[info["feature_cols"]])
    mae, rmse = err.abs().mean(), np.sqrt((err ** 2).mean())
    lines += [f"Rows: {len(new)} | MAE: ${mae:,.0f} | RMSE: ${rmse:,.0f}",
              "Retraining recommended." if mae > 1.15 * info["mae"] else "Within the retraining threshold."]
else:
    lines.append("Not available: add actual_sales.csv when real sale prices arrive.")

open("monitoring_report.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
