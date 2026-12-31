from pathlib import Path

import numpy as np
import polars as pl

from xgb_config import(
    FEATURE_COLS,
    FEATURE_DIR,
    NEEDED_COLS,
    TARGET_COL,
    TRANSLATED_DIR,
    TRANSLATED_GLOB,
)
from data_pipeline.preprocessing.xgb_labels import add_neighbor_features, make_labels

def feature_path_for(translated_path: Path) -> Path:
    return FEATURE_DIR / f"{translated_path.stem}.parquet"

def build_features(translated_path: Path) -> Path:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = feature_path_for(translated_path)

    df = pl.read_csv(translated_path, columns=NEEDED_COLS)

    df = add_neighbor_features(df)
    df = make_labels(df)

    df = df.filter(pl.col(TARGET_COL).is_not_null())

    df = df.select(
        [pl.col(c).cast(pl.Float32) for c in FEATURE_COLS]
        + [pl.col(TARGET_COL).cast(pl.Int8)]
    )

    df.write_parquet(output_path)
    print(f"Cached features/labels: {output_path.name}")
    return output_path

def prepare_all():
    translated_files = sorted(TRANSLATED_DIR.glob(TRANSLATED_GLOB))

    return [build_features(p) for p in translated_files]

def load_array(files):
    frames = [pl.read_parquet(file) for file in files]
    df = pl.concat(frames, how="vertical")

    X = df.select(FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
    y = df[TARGET_COL].to_numpy().astype(np.int32, copy=False)

    del frames, df
    return X,y
