"""Experiment tracking, model registry, approval and rollback."""
import os, shutil, sys
from datetime import datetime
import pandas as pd

EXPERIMENTS, REGISTRY = "experiments.csv", "model_registry.csv"


def log_experiments(rows):
    df = pd.DataFrame(rows)
    df.insert(0, "date", datetime.now().isoformat(timespec="seconds"))
    if os.path.exists(EXPERIMENTS):
        df = pd.concat([pd.read_csv(EXPERIMENTS), df], ignore_index=True)
    df.to_csv(EXPERIMENTS, index=False)


def _load():
    return pd.read_csv(REGISTRY) if os.path.exists(REGISTRY) else pd.DataFrame(
        columns=["version", "model", "test_mae", "status", "date"])


def register(name, test_mae):
    """Store the current model files as a new candidate version."""
    reg = _load()
    v = int(reg["version"].max()) + 1 if len(reg) else 1
    os.makedirs(f"models/v{v}", exist_ok=True)
    for f in ("house_model_v1.joblib", "model_info.joblib"):
        shutil.copy(f, f"models/v{v}/{f}")
    row = pd.DataFrame([{"version": v, "model": name, "test_mae": test_mae, "status": "candidate",
                         "date": datetime.now().isoformat(timespec="seconds")}])
    (row if reg.empty else pd.concat([reg, row], ignore_index=True)).to_csv(REGISTRY, index=False)
    return v


def activate(v):
    """Approve version v (also used for rollback). Restart the API afterwards."""
    reg = _load()
    if v not in reg["version"].values:
        raise ValueError(f"Unknown version {v}")
    for f in ("house_model_v1.joblib", "model_info.joblib"):
        shutil.copy(f"models/v{v}/{f}", f)
    reg.loc[reg["status"] == "approved", "status"] = "archived"
    reg.loc[reg["version"] == v, "status"] = "approved"
    reg.to_csv(REGISTRY, index=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("approve", "rollback"):
        activate(int(sys.argv[2]))
    print(_load().to_string(index=False))
