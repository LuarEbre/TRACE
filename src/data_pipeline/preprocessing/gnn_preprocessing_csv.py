from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch_geometric.data import Data

STATE_COLUMNS = ["x", "y", "vx", "vy", "ax", "ay", "length", "width"]
NODE_SCALE = torch.tensor([40.0, 1.0, 2.0, 1.0, 10.0, 3.0])
EDGE_SCALE = torch.tensor([50.0, 4.0, 10.0, 1.0])
FUTURE_TIMES = torch.arange(1, 26) * 0.2 


def build_graph(state):
    state = torch.tensor(state, dtype=torch.float32).reshape(-1, len(STATE_COLUMNS))

    diff = state[None, :, :4] - state[:, None, :4]
    near = (diff[..., 0].abs() <= 100) & (diff[..., 1].abs() <= 8)
    near.fill_diagonal_(False)
    i, j = near.nonzero(as_tuple=True)

    return Data(
        x=state[:, 2:] / NODE_SCALE,
        edge_index=torch.stack([j, i]),
        edge_attr=diff[i, j] / EDGE_SCALE,
    )


def constant_velocity(state):
    state = torch.tensor(state, dtype=torch.float32).reshape(-1, len(STATE_COLUMNS))
    return state[:, None, :2] + state[:, None, 2:4] * FUTURE_TIMES[None, :, None]

FUTURE_FRAMES = np.arange(1, 26) * 5
SAMPLE_EVERY = 25 


def load_csv(path):
    df = pl.read_csv(path)
    for column, x_name, y_name in [("position", "x", "y"),
                                   ("velocity", "vx", "vy"),
                                   ("acceleration", "ax", "ay")]:
        parts = df[column].str.strip_chars("[]").str.split(", ")
        df = df.with_columns(
            parts.list.get(0).cast(pl.Float64).alias(x_name),
            parts.list.get(1).cast(pl.Float64).alias(y_name),
        )
    return df


def process_recording(df):
    tracks = {}
    for (vehicle_id,), track in df.group_by("id"):
        track = track.sort("frame")
        tracks[vehicle_id] = (track["frame"][0], track.select("x", "y").to_numpy())

    graphs = []
    sampled = df.filter(pl.col("frame") % SAMPLE_EVERY == 0)
    for (frame,), vehicles in sampled.group_by("frame", maintain_order=True):
        state = vehicles.select(STATE_COLUMNS).to_numpy()
        graph = build_graph(state)
        baseline = constant_velocity(state)

        graph.y = torch.zeros_like(baseline)
        graph.has_future = torch.zeros(len(state), dtype=torch.bool)
        for n, vehicle_id in enumerate(vehicles["id"]):
            first_frame, positions = tracks[vehicle_id]
            rows = frame - first_frame + FUTURE_FRAMES
            if rows[-1] < len(positions):
                future = torch.tensor(positions[rows], dtype=torch.float32)
                graph.y[n] = future - baseline[n]
                graph.has_future[n] = True

        if graph.has_future.any():
            graphs.append(graph)
    return graphs


def main():
    input_path = Path("data/translated/highD")
    output_path = Path("data/training_data/highD")
    output_path.mkdir(parents=True, exist_ok=True)

    for csv_file in sorted(input_path.glob("*_processed.csv")):
        graphs = process_recording(load_csv(csv_file))
        recording = csv_file.name.split("_")[0]
        torch.save(graphs, output_path / f"{recording}_pyg.pth")
        print(f"Recording {recording}: saved {len(graphs)} graphs")


if __name__ == "__main__":
    main()
