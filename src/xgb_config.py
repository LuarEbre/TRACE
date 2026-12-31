from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "highD"
TRANSLATED_DIR = ROOT / "data" / "translated" / "highD"
FEATURE_DIR = ROOT / "data" / "translated" / "xgb_features"

SPLIT_PATH = ROOT / "splits" / "xgb" / "recordings.json"
OPTUNA_DB = ROOT / "model-repository" / "xgb" / "optuna.db"
TUNING_PATH = ROOT / "model-repository" / "xgb" / "tuning.json"
MODEL_PATH = ROOT / "model-repository" / "xgb" / "lane_change.json"
METADATA_PATH = ROOT / "model-repository" / "xgb" / "lane_change_metadata.json"
TEST_REPORT_PATH = ROOT / "model-repository" / "xgb" / "test_report.json"

TENSORBOARD_DIR = ROOT / "runs" / "xgb"

BASE_SEED = 42

RAW_GLOB = "*.csv"
TRANSLATED_GLOB = "*_processed.csv"

TARGET_COL = "lane_change_soon"
TARGET_HORIZON_SECONDS = 3

FEATURE_COLS = [
    "x", "y", "vx", "vy", "heading", "ax", "ay", "length",
    "preceding_dx", "preceding_dvx",
    "following_dx", "following_dvx",
    "leftPreceding_dx", "leftPreceding_dvx",
    "leftFollowing_dx", "leftFollowing_dvx",
    "rightPreceding_dx", "rightPreceding_dvx",
    "rightFollowing_dx", "rightFollowing_dvx",
]

NEEDED_COLS = [
    "id", "frame", "lane_id", "x", "y", "vx", "vy", "heading",
    "ax", "ay", "length", "ttc",
    "precedingId", "followingId",
    "leftPrecedingId", "leftFollowingId",
    "rightPrecedingId", "rightFollowingId",
]

BASE_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "nthread": -1,
}

N_TRIALS = 30
SEARCH_TRAIN_FRACTION = 0.40
MAX_BOOST_ROUNDS = 1000
EARLY_STOPPING_ROUNDS = 30

N_TEST_RECORDINGS =2 
N_CALIBRATION_RECORDINGS = 2
VALIDATION_FRACTION = 0.15
