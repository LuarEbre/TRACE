import gc
import json
import random

import numpy as np
import optuna
import xgboost as xgb
from tensorboardX import SummaryWriter

from xgb_config import (
    BASE_SEED,
    BASE_XGB_PARAMS,
    EARLY_STOPPING_ROUNDS,
    FEATURE_DIR,
    MAX_BOOST_ROUNDS,
    N_TRIALS,
    OPTUNA_DB,
    SEARCH_TRAIN_FRACTION,
    SPLIT_PATH,
    TENSORBOARD_DIR,
    TUNING_PATH,
)
from data_pipeline.preprocessing.xgb_dataset import load_array

class TensorBoardCallback(xgb.callback.TrainingCallback):
    def __init__(self, writer):
        self.writer = writer

    def after_iteration(self, model, epoch, evals_log):
        for data_name, metrics in evals_log.items():
            for metric_name, values in metrics.items():
                self.writer.add_scalar(
                    f"{data_name}/{metric_name}",
                    float(values[-1]),
                    epoch,
                )
        return False

def paths_for(names):
    return [FEATURE_DIR / name for name in names]

def make_objective(dtrain, dval):
    def objective(trial):
        params = {
            **BASE_XGB_PARAMS,
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "eta": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1.0, 20.0, log=True
            ),
            "lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        }

        writer = SummaryWriter(
            str(TENSORBOARD_DIR / "optuna" / f"trial_{trial.number:04d}")
        )

        try:
            booster = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=MAX_BOOST_ROUNDS,
                evals=[(dval, "validation")],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                callbacks=[TensorBoardCallback(writer)],
                verbose_eval=False,
            )

            score = float(booster.best_score)
            best_iteration = int(booster.best_iteration)

            trial.set_user_attr("best_iteration", best_iteration)
            writer.add_scalar("summary/best_aucpr", score, best_iteration)
            writer.add_scalar("summary/best_iteration", best_iteration, 0)

            del booster
            return score
        finally:
            writer.close()

    return objective

def main():
    split = json.loads(SPLIT_PATH.read_text())

    shuffled_train = list(split["train"])
    random.Random(BASE_SEED).shuffle(shuffled_train)

    n_search = max(1, round(len(shuffled_train) * SEARCH_TRAIN_FRACTION))
    search_train_names = shuffled_train[:n_search]

    X_train, y_train = load_array(paths_for(search_train_names))
    X_val, y_val = load_array(paths_for(split["validation"]))

    print(f"Search train recordings: {len(search_train_names)}")
    print(f"Validation recordings: {len(split['validation'])}")
    print(f"Search train rows: {len(y_train):,}; positive rate={y_train.mean():.5f}")
    print(f"Validation rows:   {len(y_val):,}; positive rate={y_val.mean():.5f}")

    dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
    dval = xgb.QuantileDMatrix(X_val, label=y_val, ref=dtrain)

    del X_train, y_train, X_val, y_val
    gc.collect()

    OPTUNA_DB.parent.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)
    TUNING_PATH.parent.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name="lane_change_search_v1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=BASE_SEED),
        storage=f"sqlite:///{OPTUNA_DB.resolve()}",
        load_if_exists=True,
    )

    study.optimize(
        make_objective(dtrain, dval),
        n_trials=N_TRIALS,
        show_progress_bar=True,
    )

    trial = study.best_trial
    p = trial.params

    params = {
        **BASE_XGB_PARAMS,
        "max_depth": p["max_depth"],
        "eta": p["learning_rate"],
        "subsample": p["subsample"],
        "colsample_bytree": p["colsample_bytree"],
        "min_child_weight": p["min_child_weight"],
        "lambda": p["reg_lambda"],
        "gamma": p["gamma"],
    }

    result = {
        "params": params,
        "rounds": int(trial.user_attrs["best_iteration"]) + 1,
        "best_trial": int(trial.number),
        "validation_aucpr": float(study.best_value),
        "search_train_recordings": search_train_names,
        "validation_recordings": split["validation"],
    }

    TUNING_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    del dtrain, dval
    gc.collect()


if __name__ == "__main__":
    main()


