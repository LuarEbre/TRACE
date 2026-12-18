import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.policy.idm_policy import IDMPolicy
from anomaly_env import AnomalyMetaDriveEnv, apply_episode_config

# use BGR color ranges to detect different types of anomalies 
ANOMALY_SEMANTIC_RANGES_BGR: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "pedestrian": [
        ((0, 0, 165), (30, 15, 205)),    # gamma-shaded pedestrian around BGR (14, 2, 182)
        ((45, 10, 205), (75, 30, 235)),  # Semantics.PEDESTRIAN.color BGR (60, 20, 220)
    ],
    "cyclist": [
        ((26, 5, 113), (38, 17, 125)),   # Semantics.BIKE.color BGR (32, 11, 119)
    ],
    "static_object": [
        ((147, 147, 184), (159, 159, 196)),  # Semantics.TRAFFIC_OBJECT.color BGR (153, 153, 190)
    ],
}

# per-class pixel thresholds account for object size differences (e.g. pedestrians are thinner than cyclists)
MIN_ANOMALY_PIXELS_BY_CLASS: Dict[str, int] = {
    "pedestrian": 16,
    "cyclist": 52,
    "static_object": 20,
}

# different types of scenarios, which are randomly chosen based on weights
BUCKET_WEIGHTS: List[Tuple[str, float]] = [
    ("static_hazards_only", 0.22),
    ("cyclists_only", 0.22),
    ("pedestrians_only", 0.22),
    ("mixed_chaotic", 0.34),
]

# returns configs based on bucket names and sets density values to be random
def sample_bucket_params(bucket_name: str, rng: random.Random) -> Dict:
    if bucket_name == "static_hazards_only":
        return {
            "bucket": bucket_name,
            "traffic_density": round(rng.uniform(0.25, 0.50), 3),
            "accident_prob": round(rng.uniform(0.40, 0.80), 3),
            "static_traffic_object": True,
            "cyclist_density": 0.0,
            "pedestrian_density": 0.0,
        }
    if bucket_name == "cyclists_only":
        return {
            "bucket": bucket_name,
            "traffic_density": round(rng.uniform(0.25, 0.50), 3),
            "accident_prob": 0.33,
            "static_traffic_object": True,
            "cyclist_density": round(rng.uniform(0.20, 0.40), 3),
            "pedestrian_density": 0.0,
        }
    if bucket_name == "pedestrians_only":
        return {
            "bucket": bucket_name,
            "traffic_density": round(rng.uniform(0.25, 0.50), 3),
            "accident_prob": 0.33,
            "static_traffic_object": True,
            "cyclist_density": 0.0,
            "pedestrian_density": round(rng.uniform(0.25, 0.50), 3),
        }
    if bucket_name == "mixed_chaotic":
        return {
            "bucket": bucket_name,
            "traffic_density": round(rng.uniform(0.25, 0.50), 3),
            "accident_prob": round(rng.uniform(0.15, 0.55), 3),
            "static_traffic_object": True,
            "cyclist_density": round(rng.uniform(0.20, 0.35), 3),
            "pedestrian_density": round(rng.uniform(0.20, 0.35), 3),
        }

# builds a list of "bucket" schedules for all n simulations
def build_bucket_schedule(num_sims: int, rng: random.Random) -> List[str]:

    raw = [(name, num_sims * weight) for name, weight in BUCKET_WEIGHTS]
    counts = {name: int(math.floor(val)) for name, val in raw}
    remainder = num_sims - sum(counts.values())
    for name, _ in sorted(raw, key=lambda x: x[1] - math.floor(x[1]), reverse=True)[:remainder]:
        counts[name] += 1

    schedule = [name for name, count in counts.items() for _ in range(count)]
    rng.shuffle(schedule)
    return schedule

# returns the anomaly flag (0/1 whether an anomaly is present) as well as the pixel counts (pedestrian: X, cyclist: Y, static_object: Z)
def detect_anomaly_from_semantic(sem_img_bgr: np.ndarray) -> Tuple[int, Dict[str, int]]:
    pixel_counts: Dict[str, int] = {}
    for name, ranges in ANOMALY_SEMANTIC_RANGES_BGR.items():
        combined_mask = np.zeros(sem_img_bgr.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.inRange(
                sem_img_bgr,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            )
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        pixel_counts[name] = int(np.count_nonzero(combined_mask))

    anomaly_flag = int(
        any(pixel_counts[name] >= min_px for name, min_px in MIN_ANOMALY_PIXELS_BY_CLASS.items())
    )
    return anomaly_flag, pixel_counts

def run_simulations(args: argparse.Namespace) -> None:
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    base_seed = args.start_seed if args.start_seed is not None else random.randint(1000, 90000)
    rng = random.Random(base_seed)

    # set up initial config along with RGB- and SemanticCamera
    env_config = dict(
        use_render=args.render,
        image_observation=True,
        sensors=dict(
            rgb_camera=(RGBCamera, 256, 128),
            # render semantic mask at 2x resolution for more detailed anomaly detection
            semantic_camera=(SemanticCamera, 512, 256),
        ),
        agent_policy=IDMPolicy,
        num_scenarios=args.num_sims,
        start_seed=base_seed,
        map=4,
        random_traffic=True,
        traffic_mode="respawn",
        # keep non-zero accident_prob at init so MetaDrive registers TrafficObjectManager
        accident_prob=0.5,
        horizon=args.max_steps,
        random_lane_width=True,
        random_lane_num=True,
        out_of_route_done=False,
        crash_vehicle_done=False,
        crash_object_done=False,
        crash_human_done=False,
        log_level=50,
    )

    # build the bucket schedule for all n simulations
    bucket_schedule = build_bucket_schedule(args.num_sims, rng)


    env = AnomalyMetaDriveEnv(env_config)

    # balance write speed and image size using compression level 3
    write_opts = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    try:
        for sim_idx in range(args.num_sims):
            current_seed = base_seed + sim_idx

            # get the config from sim's bucket along with random rng values
            ep_params = sample_bucket_params(bucket_schedule[sim_idx], rng)

            apply_episode_config(env, ep_params)
            env.reset(seed=current_seed)

            sim_folder = output_root / f"sim_{sim_idx:04d}"
            sim_folder.mkdir(parents=True, exist_ok=True)

            rgb_sensor = env.engine.get_sensor("rgb_camera")
            sem_sensor = env.engine.get_sensor("semantic_camera")
            frames_metadata: List[Dict] = []

            print(
                f"[Sim {sim_idx}/{args.num_sims - 1}] Seed {current_seed} | Bucket: {ep_params['bucket']} "
                f"(acc={ep_params['accident_prob']}, cyc={ep_params['cyclist_density']}, "
                f"ped={ep_params['pedestrian_density']}, traf={ep_params['traffic_density']})"
            )

            for step in range(args.max_steps):
                # advance a step in the simulation without a manual action
                # ignore obs & reward (_, _, ...)
                # terminated: boolean flag whether the episode has ended due to natural causes
                # truncated:  boolean flag whether the episode has ended due to hitting the step limit
                _, _, terminated, truncated, _ = env.step([0.0, 0.0])

                # check whether we should export a frame based on modulo on frame_stride
                if step % args.frame_stride == 0:
                    rgb_img = rgb_sensor.perceive(to_float=False)
                    if not isinstance(rgb_img, np.ndarray):
                        rgb_img = rgb_img.get()

                    sem_img = sem_sensor.perceive(to_float=False)
                    if not isinstance(sem_img, np.ndarray):
                        sem_img = sem_img.get()

                    # write RGB image (4 digit zero padding)
                    rgb_filename = f"frame_{step:04d}_rgb.png"
                    cv2.imwrite(str(sim_folder / rgb_filename), rgb_img, write_opts)

                    # only write Semantic image if flag is set
                    if args.save_semantic:
                        sem_filename = f"frame_{step:04d}_semantic.png"
                        cv2.imwrite(str(sim_folder / sem_filename), sem_img, write_opts)

                    # get the anomaly flag value (0: no anomaly on screen, 1: anomaly on screen)
                    # write what anomaly was on screen (pedestrian, cyclist, static_object) only used for human validation
                    anomaly_flag, pixel_counts = detect_anomaly_from_semantic(sem_img)
                    frames_metadata.append({
                        "frame_id": step,
                        "anomaly": anomaly_flag,
                        "pedestrian": int(pixel_counts["pedestrian"] >= MIN_ANOMALY_PIXELS_BY_CLASS["pedestrian"]),
                        "cyclist": int(pixel_counts["cyclist"] >= MIN_ANOMALY_PIXELS_BY_CLASS["cyclist"]),
                        "static_object": int(pixel_counts["static_object"] >= MIN_ANOMALY_PIXELS_BY_CLASS["static_object"]),
                    })

                # if current episode has ended, break
                if terminated or truncated:
                    break

            # dump anomaly flag JSON into the same folder
            json_path = sim_folder / "annotations.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(frames_metadata, f, indent=2)

            pos_count = sum(item["anomaly"] for item in frames_metadata)
            print(
                f"  -> Saved {len(frames_metadata)} frames "
                f"(anomalies: {pos_count}/{len(frames_metadata)}) to {sim_folder.name}"
            )
    finally:
        env.close()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 256x128 MetaDrive RGB frames and semantic-derived binary anomaly labels."
    )
    parser.add_argument("-n", "--num-sims", type=int, default=10, help="Number of simulations to run.")
    parser.add_argument("-o", "--output-dir", type=str, default="training_data/exported_frames", help="Root output directory.")
    parser.add_argument(
        "--save-semantic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also save semantic PNGs to disk for debugging (off by default).",
    )
    parser.add_argument("--frame-stride", type=int, default=1, help="Export every Nth frame.")
    parser.add_argument("--max-steps", type=int, default=800, help="Maximum simulation steps per run.")
    parser.add_argument("--start-seed", type=int, default=None, help="Fixed starting seed.")
    parser.add_argument("--render", action="store_true", help="Display MetaDrive live 3D window.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    frames_per_sim = math.ceil(args.max_steps / args.frame_stride)
    # ~25 KB per 256x128 RGB PNG, ~45 KB when also saving semantic PNGs
    mb_per_sim = frames_per_sim * (0.045 if args.save_semantic else 0.025)
    est_mb = args.num_sims * mb_per_sim
    formatted_size = f"{est_mb / 1024:.2f} GB" if est_mb >= 1024 else f"{est_mb:.1f} MB"
    if input(f"Expected output size: ~{formatted_size}. Continue? [Y/N]: ").strip().lower() != "y":
        print("Aborted.")
        sys.exit(0)
    run_simulations(args)