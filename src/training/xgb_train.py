import gc
import json

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from tensorboardX import SummaryWriter

from xgb_config import (
    BASE_SEED,
    BASE_XGB_PARAMS,
    FEATURE_COLS,
    FEATURE_DIR,
    METADATA_PATH,
    MODEL_PATH,
    SPLIT_PATH,
    TARGET_COL,
    TARGET_HORIZON_SECONDS,
    TENSORBOARD_DIR,
    TEST_REPORT_PATH,
    TUNING_PATH,
)
from data_pipeline.preprocessing.xgb_dataset import load_array
from models.xgb_tune import TensorBoardCallback

def paths_for(names):
    return [FEATURE_DIR / name for name in names]

def choose_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)

    f1 = (2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12))

    return float(thresholds[int(np.nanargmax(f1))])

def main():
    split = json.loads(SPLIT_PATH.read_text())
    tuning = json.loads(TUNING_PATH.read_text())

    final_train_names = split["train"] + split["validation"]
    X_train, y_train = load_array(paths_for(final_train_names))
    X_cal, y_cal = load_array(paths_for(split["calibration"]))
    X_test, y_test = load_array(paths_for(split["test"]))

    dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
    dcal = xgb.DMatrix(X_cal, label=y_cal)
    dtest = xgb.DMatrix(X_test, label=y_test)

    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(TENSORBOARD_DIR / "final_fit"))

    try:
        booster = xgb.train(
            params=tuning["params"],
            dtrain=dtrain,
            num_boost_round=int(tuning["rounds"]),
            evals=[(dtrain, "train")],
            callbacks=[TensorBoardCallback(writer)],
            verbose_eval=False,
        )
    finally:
        writer.close()

    calibration_proba = booster.predict(dcal)
    threshold = choose_threshold(y_cal, calibration_proba)

    test_proba = booster.predict(dtest)
    test_pred = (test_proba >= threshold).astype(np.uint8)

    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0,1]).ravel()

    report = {
        "test_average_precision": float(average_precision_score(y_test, test_proba)),
        "threshold_from_calibration": threshold,
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_recordings": split["calibration"],
        "test_recordings": split["test"],
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(MODEL_PATH)

    metadata = {
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "prediction_horizon_seconds": TARGET_HORIZON_SECONDS,
        "threshold": threshold,
        "xgboost_params": tuning["params"],
        "num_boost_round": int(tuning["rounds"]),
        "model_file": MODEL_PATH.name,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    TEST_REPORT_PATH.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))

    del dtrain, dcal, dtest, booster
    del X_train, y_train, X_cal, y_cal, X_test, y_test
    gc.collect()


if __name__ == "__main__":
    main()









