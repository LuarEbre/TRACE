import numpy as np
import polars as pl

NEIGHBOR_IDS = [
    "precedingId",
    "followingId",
    "leftPrecedingId",
    "leftFollowingId",
    "rightPrecedingId",
    "rightFollowingId",
]

# create the labels for the horizon
def make_labels(df : pl.DataFrame) -> pl.DataFrame:
    H = 25
    TTC_CAP = 10.0

    # Keep one sorted frame; find each vehicle's contiguous row range
    out = df.sort(["id", "frame"])
    ids = out["id"].to_numpy()
    frames_all = out["frame"].to_numpy()
    
    # finds were vehicle ids beginn and end
    boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    # initalize the labes array with nones
    labels = [None] * len(ids)

    # Process each vehicle's frames
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        # look only at the frames where the vehicle is inside
        frames = frames_all[start:end]
        # store only the lanes where the vehicle is at
        lanes = out["lane_id"].slice(start, end - start).to_list()
        n = end - start
        
        if n == 0:
            continue

        # init array for the lane change
        lane_change = np.zeros(n, dtype=bool)
        if n > 1:
            # check if lane ids are known for following frames
            valid_lane_pair = np.array(
                [lanes[i] is not None and lanes[i-1] is not None
                for i in range(1, n)],
                dtype=bool
            )
            # if is a valid pair and there is a change, set 1
            lane_change[1:] = valid_lane_pair & (
                np.asarray(lanes[1:], dtype=object) 
                != np.asarray(lanes[:-1], dtype=object)
            )

        # For every row find the end of its future frame once
        stops = np.searchsorted(frames, frames + H, side="right")
        complete = (frames + H) <= frames[-1]

        
        # Prefix sums count lane changes in future window
        prefix = np.r_[0, np.cumsum(lane_change, dtype=np.int64)]
        idx = np.arange(n)
        future_change = (prefix[stops] - prefix[idx + 1]) > 0
        
        # set the label for the window to true if a change happend
        labels[start:end] = [
            bool(future_change[i]) if complete[i] else None
            for i in range(n)
        ]
    
    # add the column lane_change_soon with true or fals
    out  = out.with_columns(
        pl.Series("lane_change_soon", labels, dtype=pl.Boolean),
        pl.col("ttc").cast(pl.Float64, strict=False).alias("ttc")
    )
    
    # normalize ttc
    out = out.with_columns(
        pl.when(
            pl.col("ttc").is_null()
            | pl.col("ttc").is_nan()
            | pl.col("ttc").is_infinite()
        )
        .then(TTC_CAP)
        .otherwise(pl.col("ttc").clip(upper_bound=TTC_CAP))
        .alias("ttc")
    )

    return out

# adds features for following and preceding vehicles
def add_neighbor_features(df: pl.DataFrame) -> pl.DataFrame:
    # get all the relations that are specified and are in the dataframe
    relations = [c for c in NEIGHBOR_IDS if c in df.columns]
    if not relations:
        raise ValueError(f"No neighbor ID columns found. Columns: {df.columns}")

    # One small lookup table reused for all six joins
    lookup = df.select("frame", "id", "x", "vx")
    out = df
    del df
    
    # loop through relations, getting the vehicle id of neighboring vehicle
    for rel in relations:
        prefix = rel.removesuffix("Id")
        temp_id = f"_{prefix}_id"
        temp_x = f"_{prefix}_x"
        temp_vx = f"_{prefix}_vx"
        
        # get the information of the neighboring vehicle 
        neighbor_rows = lookup.select(
            "frame",
            pl.col("id").alias(temp_id),
            pl.col("x").alias(temp_x),
            pl.col("vx").alias(temp_vx),
        )
        
        # join current vehicle with its neighboring one
        # and create relative motion features, drops tempory values
        out = (
            out.join(
                neighbor_rows,
                left_on=["frame", rel],
                right_on=["frame", temp_id],
                how="left"
            )
            .with_columns(
                (pl.col(temp_x) - pl.col("x")).alias(f"{prefix}_dx"),
                (pl.col(temp_vx) - pl.col("vx")).alias(f"{prefix}_dvx"),
            )
            .drop(temp_x, temp_vx)
        )
    
    return out

