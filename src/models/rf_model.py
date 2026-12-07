from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from data_pipeline.rf_labels import make_labels, add_neighbor_features
import polars as pl
import numpy as np
import xgboost as xgb

# loading path and files
folder = Path("data/translated/highD")
files = sorted(folder.glob("*_processed.csv"))
test_file = "03_processed.csv"
val_file = "08_processed.csv"

# specify all the columns that are neaded after reading the file
needed = ["id", "frame", "lane_id", "x", "y", "vx", "vy", "heading", 
          "ax", "ay", "length", "ttc", "precedingId", "followingId",
          "leftPrecedingId", "leftFollowingId", "rightPrecedingId", 
          "rightFollowingId",]

# specifiy all the columns that will be extracted as features
feature_cols = ["x", "y", "vx", "vy", "heading", "ax", "ay", "length", 
                "preceding_dx", "preceding_dvx", 
                "following_dx", "following_dvx",
                "leftPreceding_dx", "leftPreceding_dvx",
                "leftFollowing_dx", "leftFollowing_dvx",
                "rightPreceding_dx", "rightPreceding_dvx",
                "rightFollowing_dx", "rightFollowing_dvx",]

# specify all the columns that will be needed for training
model_cols = [*feature_cols, "lane_change_soon"]

# places to store the data
train_parts = []
test_df = None
val_df = None

# read the files and process them, split test, training, validation
for path in files:
    raw = pl.read_csv(path).select(needed)
    
    raw = add_neighbor_features(raw)
    labeled_part = make_labels(raw)
    
    # remove rows with unkown labels and discard unused columns now
    labeled_part = (
        labeled_part
        .filter(pl.col("lane_change_soon").is_not_null())
        .select(model_cols)
    )
    del raw
    
    if path.name == test_file:
        test_df = labeled_part
    elif path.name == val_file:
        val_df = labeled_part
    else:
        train_parts.append(labeled_part)
    
    del labeled_part

if test_df is None:
    raise ValueError(f"Could not find file: {test_file}")
if val_df is None:
    raise ValueError(f"Could not find file: {val_file}")

# converts array into a data frame
train_df = pl.concat(train_parts)
del train_parts

# specify the labels of the datasets into X and y
X_train = train_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
y_train = train_df["lane_change_soon"].cast(pl.Int32).to_numpy()

X_test = test_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
y_test = test_df["lane_change_soon"].cast(pl.Int32).to_numpy()

X_val = val_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
y_val = val_df["lane_change_soon"].cast(pl.Int32).to_numpy()

# Give positive examples more training weight
#negative_count = (y_train == 0).sum()
#positive_count = (y_train == 1).sum()
#scale_pos_weight = negative_count / positive_count

# Create DMatrix for the data
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

#y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)

dval = xgb.DMatrix(X_val, label=y_val)

# delete not needed data
del X_train, X_test, X_val
del y_train
del train_df, test_df, val_df

# specify the params of the training
params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        #"scale_pos_weight": scale_pos_weight,
        "max_depth": 5,
        "eta": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
}

# train the model
model = xgb.train(
            params,
            dtrain,
            num_boost_round=300,
            evals=[(dval, "validation")],
            early_stopping_rounds=30,
            verbose_eval=25,
        )

# Tune the probability cutoff on validation data
val_prob = model.predict(
            dval,
            iteration_range=(0, model.best_iteration + 1),
        )

# calculate precision, recall and thresholds
precision, recall, thresholds = precision_recall_curve(y_val, val_prob)

# among cutoffs with specified recall, choose one with best precision
eligible = np.where(recall[:-1] >= 0.8)[0]

# find the best threshold
if len(eligible):
    best_idx = eligible[np.argmax(precision[:-1][eligible])]
    threshold = thresholds[best_idx]
else:
    # if no cutoff reaches the recall, choose best f1 cutoff
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = thresholds[np.argmax(f1)]

# Evaluate once on the untouched test recording
test_prob = model.predict(
            dtest,
            iteration_range=(0, model.best_iteration + 1),
        )
test_pred = (test_prob >= threshold).astype(int)

print("Choosen threshold: ", threshold)
print(confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred, zero_division=0))


