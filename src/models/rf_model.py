import json
import random
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

from data_pipeline.rf_labels import make_labels, add_neighbor_features

# define variables
DATA_DIR = Path("data/translated/highD")
OUT_DIR = Path("models")
N_RUNS = 3
N_VAL = 3
BASE_SEED = 42
FEATURE_COLS = ["x", "y", "vx", "vy", "heading", "ax", "ay", "length",
                "preceding_dx", "preceding_dvx",
                "following_dx", "following_dvx",
                "leftPreceding_dx", "leftPreceding_dvx",
                "leftFollowing_dx", "leftFollowing_dvx",
                "rightPreceding_dx", "rightPreceding_dvx",
                "rightFollowing_dx", "rightFollowing_dvx",]
NEEDED_COLS = ["id", "frame", "lane_id", "x", "y", "vx", "vy", "heading",
                "ax", "ay", "length", "ttc", "precedingId", "followingId",
                "leftPrecedingId", "leftFollowingId", "rightPrecedingId",
                "rightFollowingId",]

def load(files):
    parts = []
    for f in files:
        df = pl.read_csv(f, columns=NEEDED_COLS)
        df = add_neighbor_features(df)
        df = make_labels(df)
        df = df.filter(pl.col("lane_change_soon").is_not_null())
        df = df.with_columns(pl.col("lane_change_soon").cast(pl.Int8))
        parts.append(df)
    return pl.concat(parts)

def print_confusion(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion matrix ({name})")
    print(f"        pred 0      pred 1")
    print(f"actual 0    {tn:>12,d} {fp:>11,d}")
    print(f"actual 1    {fn:>12,d} {tp:>11,d}")

def train_eval(train_files, val_files, test_file):
    train_df = load(train_files)
    X_train = train_df.select(FEATURE_COLS).to_numpy()
    y_train = train_df["lane_change_soon"].to_numpy()

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        tree_method="hist",
        eval_metric="aucpr",
    )
    model.fit(X_train, y_train)

    #Validation: AUCPR and the threshold that maximises F1
    val_df = load(val_files)
    X_val = val_df.select(FEATURE_COLS).to_numpy()
    y_val = val_df["lane_change_soon"].to_numpy()
    proba_val = model.predict_proba(X_val)[:, 1]

    val_aucpr = average_precision_score(y_val, proba_val)
    precision, recall, thresholds = precision_recall_curve(y_val, proba_val)
    f1_curve = 2 * precision * recall / (precision + recall + 1e-12)
    threshold = float(thresholds[np.argmax(f1_curve[:-1])])

    #Test: report only, never used for selection
    test_df = load([test_file])
    X_test = test_df.select(FEATURE_COLS).to_numpy()
    y_test = test_df["lane_change_soon"].to_numpy()
    proba_test = model.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)
    
    print_confusion("test", y_test, pred_test)

    return {
        "model": model,
        "threshold": threshold,
        "val_aucpr": float(val_aucpr),
        "test_precision": float(precision_score(y_test, pred_test)),
        "test_recall": float(recall_score(y_test, pred_test)),
        "test_f1": float(f1_score(y_test, pred_test)),
    }

all_files = sorted(DATA_DIR.glob("*_processed.csv"))
runs = []

print(f"Data dir exists: {DATA_DIR.exists()}")
print(f"Files found: {len(all_files)}")
print(f"Example: {all_files[:3]}")


for i in range(N_RUNS):
    rng = random.Random(BASE_SEED + i)
    drawn = rng.sample(all_files, N_VAL + 1)
    test_file = drawn[0]
    val_files = drawn[1:]
    train_files = [f for f in all_files if f != test_file and f not in val_files]
    
    print(f"train={len(train_files)} val={len(val_files)} test={test_file.name}")

    result = train_eval(train_files, val_files, test_file)
    result.update({
        "run": i,
        "test_file": test_file.name,
        "validation_files": [p.name for p in val_files],
    })
    runs.append(result)
    print(f"Run {i}: val AUCPR {result['val_aucpr']:.5f}, test F1 {result['test_f1']:.2f}")

# Select by validation AUCPR only
best = max(runs, key=lambda r: r["val_aucpr"])

# Spread across runs, to judge stability
f1s = np.array([r["test_f1"] for r in runs])
print(f"Test F1 accross {N_RUNS} runs: {f1s.mean():.3f} ± {f1s.std():.3f}")

# Export the best run
OUT_DIR.mkdir(exist_ok=True)
best["model"].save_model(OUT_DIR / "rf_xgb.json")

metadata = {
    "best_run": best["run"],
    "threshold": best["threshold"],
    "features": FEATURE_COLS,
    "test_file": best["test_file"],
    "validation_files": best["validation_files"],
    "val_aucpr": best["val_aucpr"],
    "test_metrics": {
        "precision_class_1": best["test_precision"],
        "recall_class_1": best["test_recall"],
        "f1_class_1": best["test_f1"],
    },
    "all_runs_test_f1": {
        "mean": float(f1s.mean()),
        "std": float(f1s.std()),
    },
}
with open(OUT_DIR / "rf_xgb_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)



