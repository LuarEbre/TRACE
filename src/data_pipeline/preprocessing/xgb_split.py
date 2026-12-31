import json
import random

from xgb_config import(
    BASE_SEED,
    FEATURE_DIR,
    N_CALIBRATION_RECORDINGS,
    N_TEST_RECORDINGS,
    SPLIT_PATH,
    VALIDATION_FRACTION,
)

def main():
    files = sorted(FEATURE_DIR.glob("*.parquet"))
    names = [p.name for p in files]

    random.Random(BASE_SEED).shuffle(names)

    n_test = N_TEST_RECORDINGS
    n_cal = N_CALIBRATION_RECORDINGS
    n_val = max(1, round(len(names) * VALIDATION_FRACTION))

    test = names[:n_test]
    calibration = names[n_test:n_test + n_cal]
    validation = names[n_test + n_cal:n_test + n_cal + n_val]
    train = names[n_test + n_cal + n_val:]

    split = {
        "train": train,
        "validation": validation,
        "calibration": calibration,
        "test": test,
        "seed": BASE_SEED,
    }

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split, indent=2))
    print(json.dumps(split, indent=2))

if __name__ == "__main__":
    main()


