import math
from typing import Dict, List, Tuple

import numpy as np
from metadrive.component.traffic_participants.cyclist import Cyclist
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.constants import Decoration, MetaDriveType
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.manager.base_manager import BaseManager
from metadrive.utils import Config


# manager that spawns and moves cyclists and pedestrians each episode
class AnomalyManager(BaseManager):
    PRIORITY = 11  # run after map, ego, traffic, and static object managers

    # override init to store density values and mover tracking state
    def __init__(self, anomaly_config: Dict):
        super().__init__()
        self.anomaly_config = dict(anomaly_config)
        self.movers: List[List] = []  # [participant, lane, speed, direction_sign, lateral_offset]
        self._last_episode_step = -1

    # override before_reset to clean up all spawned objects and state
    def before_reset(self):
        # destroy instead of pooling so stale physics/velocity state never carries over
        self.clear_objects(list(self.spawned_objects.keys()), force_destroy=True)
        self.spawned_objects = {}
        self.movers.clear()
        self._last_episode_step = -1

    # override reset to spawn cyclists and pedestrians on valid street roads
    def reset(self):
        # collect ego and existing object positions so new spawns don't overlap them
        created_agents = getattr(self.engine.agent_manager, "episode_created_agents", None) or {}
        ego_positions = [np.asarray(agent.position[:2], dtype=np.float64) for agent in created_agents.values()] or [
            np.zeros(2, dtype=np.float64)
        ]
        occupied_positions = [
            np.asarray(scene_obj.position[:2], dtype=np.float64) for scene_obj in self.engine.get_objects().values()
        ]

        # gather drivable street segments at least 15m long, skipping start/end stubs
        road_network = self.engine.current_map.road_network
        street_roads = [
            lanes
            for from_node, outgoing_roads in road_network.graph.items()
            if from_node != Decoration.start
            for to_node, lanes in outgoing_roads.items()
            if to_node != Decoration.end
            and lanes
            and lanes[0].metadrive_type == MetaDriveType.LANE_SURFACE_STREET
            and lanes[0].length >= 15.0
        ]

        # spawn cyclists on drivable lanes and pedestrians on sidewalks/curbs
        self._spawn_participants(
            Cyclist,
            street_roads,
            float(self.anomaly_config.get("cyclist_density", 0.0)),
            ego_positions,
            occupied_positions,
            allow_sidewalk=False,
            speed_range=(3.5, 5.5),
            min_ego_distance=18.0,
            min_separation=6.0,
        )
        self._spawn_participants(
            Pedestrian,
            street_roads,
            float(self.anomaly_config.get("pedestrian_density", 0.0)),
            ego_positions,
            occupied_positions,
            allow_sidewalk=True,
            speed_range=(1.0, 1.6),
            min_ego_distance=12.0,
            min_separation=4.0,
        )

    # helper method to spawn both types of dynamic anomaly
    def _spawn_participants(
        self,
        participant_cls,
        street_roads,
        density: float,
        ego_positions,
        occupied_positions,
        allow_sidewalk: bool,
        speed_range: Tuple[float, float],
        min_ego_distance: float,
        min_separation: float,
    ):
        if density <= 0.0 or not street_roads:
            return

        # split each road into ~30m candidate slots and randomize order
        slots = []
        for lanes in street_roads:
            road_length = lanes[0].length
            num_slots = max(1, int(road_length // 30.0))
            segment_length = max(0.1, road_length - 8.0) / num_slots
            for slot_idx in range(num_slots):
                lane = lanes[-1] if allow_sidewalk else lanes[int(self.np_random.randint(len(lanes)))]
                longitudinal = min(
                    lane.length - 4.0,
                    max(4.0, 4.0 + (slot_idx + float(self.np_random.uniform(0.15, 0.85))) * segment_length),
                )
                slots.append((lane, longitudinal))
        self.np_random.shuffle(slots)

        # spawn up to density * total slots (at least 1 when density > 0)
        target_count = max(1, int(round(density * len(slots))))
        spawned_count = 0
        for lane, longitudinal in slots:
            if spawned_count >= target_count:
                break

            # pick lateral offset: pedestrians split 50/50 between curb intrusion and sidewalk, cyclists stay in lane
            if allow_sidewalk:
                if self.np_random.random() < 0.5:
                    lateral_offset = float(self.np_random.uniform(-0.35, lane.width_at(longitudinal) / 2.0))
                else:
                    lateral_offset = lane.width_at(longitudinal) / 2.0 + float(self.np_random.uniform(0.5, 1.1))
            else:
                lateral_offset = float(self.np_random.uniform(-0.35, 0.35))

            # skip slots too close to the ego vehicle or any already-occupied spot
            position = lane.position(longitudinal, lateral_offset)
            position_2d = np.asarray(position[:2], dtype=np.float64)
            if any(math.hypot(*(position_2d - ego_pos)) < min_ego_distance for ego_pos in ego_positions) or any(
                math.hypot(*(position_2d - occupied_pos)) < min_separation for occupied_pos in occupied_positions
            ):
                continue

            # cyclists travel forward along the lane; pedestrians walk either way
            direction_sign = (1 if self.np_random.random() < 0.5 else -1) if allow_sidewalk else 1
            heading = lane.heading_theta_at(longitudinal) + (0.0 if direction_sign > 0 else math.pi)
            participant = self.spawn_object(
                participant_cls, position=position, heading_theta=heading, force_spawn=True
            )
            occupied_positions.append(position_2d)
            speed = float(self.np_random.uniform(*speed_range))
            self.movers.append([participant, lane, speed, direction_sign, lateral_offset])
            spawned_count += 1

    # override step to advance each spawned cyclist and pedestrian along its lane
    def step(self):
        # only update once per env.step() so bullet doesn't reset transforms on every physics substep
        if self._last_episode_step == self.episode_step:
            return
        self._last_episode_step = self.episode_step

        road_network = self.engine.current_map.road_network
        for mover in self.movers:
            participant, lane, speed, direction_sign, lateral_offset = mover
            longitudinal, _ = lane.local_coordinates(participant.position[:2])

            # cyclists transition to a random outgoing road at lane end (or turn around at dead ends)
            if isinstance(participant, Cyclist) and longitudinal >= lane.length - 0.5:
                next_roads = [
                    outgoing_lanes
                    for to_node, outgoing_lanes in road_network.graph.get(lane.index[1], {}).items()
                    if to_node != Decoration.end and outgoing_lanes
                ]
                if next_roads:
                    next_lanes = next_roads[int(self.np_random.randint(len(next_roads)))]
                    lane = next_lanes[min(lane.index[2], len(next_lanes) - 1)]
                    mover[1] = lane
                    longitudinal, _ = lane.local_coordinates(participant.position[:2])
                else:
                    direction_sign = mover[3] = -1
            # pedestrians reverse direction when reaching either end of a lane
            elif isinstance(participant, Pedestrian) and (
                (direction_sign > 0 and longitudinal >= lane.length - 1.0)
                or (direction_sign < 0 and longitudinal <= 1.0)
            ):
                direction_sign = mover[3] = -direction_sign

            # aim 3m ahead along the lane to follow curves smoothly, then apply heading and speed
            lookahead_longitudinal = max(0.0, min(lane.length, longitudinal + direction_sign * 3.0))
            target_position = lane.position(lookahead_longitudinal, lateral_offset)
            delta_x = float(target_position[0] - participant.position[0])
            delta_y = float(target_position[1] - participant.position[1])
            if math.hypot(delta_x, delta_y) > 0.25:
                move_heading = math.atan2(delta_y, delta_x)
            else:
                clamped_longitudinal = max(0.0, min(lane.length, longitudinal))
                move_heading = lane.heading_theta_at(clamped_longitudinal) + (0.0 if direction_sign > 0 else math.pi)
            participant.set_heading_theta(move_heading)
            participant.set_velocity([math.cos(move_heading), math.sin(move_heading)], speed)


# metadrive env wrapper that registers anomaly_manager and density config keys
class AnomalyMetaDriveEnv(MetaDriveEnv):
    # override default_config to accept pedestrian_density and cyclist_density
    @classmethod
    def default_config(cls) -> Config:
        config = super().default_config()
        config.update({"pedestrian_density": 0.0, "cyclist_density": 0.0})
        return config

    # override setup_engine to register our custom anomaly_manager
    def setup_engine(self):
        super().setup_engine()
        self.engine.register_manager(
            "anomaly_manager",
            AnomalyManager({
                "pedestrian_density": self.config["pedestrian_density"],
                "cyclist_density": self.config["cyclist_density"],
            }),
        )


# temporarily disable config immutability to update a locked metadrive config key
def _set_config_value(config, key: str, value) -> None:
    if hasattr(config, "_unchangeable") and config._unchangeable:
        config._unchangeable = False
        config[key] = value
        config._unchangeable = True
    else:
        config[key] = value


# update per-episode traffic and anomaly params before env.reset() (only needed for generate_training_frames)
def apply_episode_config(env: AnomalyMetaDriveEnv, params: Dict) -> None:
    anomaly_config = {
        "pedestrian_density": float(params["pedestrian_density"]),
        "cyclist_density": float(params["cyclist_density"]),
    }
    updates = {
        "traffic_density": float(params["traffic_density"]),
        "accident_prob": float(params["accident_prob"]),
        "static_traffic_object": bool(params["static_traffic_object"]),
        **anomaly_config,
    }

    # write updates to both env.config and engine.global_config
    for target_config in (env.config, getattr(env.engine, "global_config", None)):
        if target_config is None:
            continue
        for key, value in updates.items():
            _set_config_value(target_config, key, value)

    # sync cached density/probability fields directly on live managers
    if env.engine is not None:
        anomaly_manager = getattr(env.engine, "anomaly_manager", None)
        if anomaly_manager is not None:
            anomaly_manager.anomaly_config = dict(anomaly_config)

        object_manager = getattr(env.engine, "object_manager", None)
        if object_manager is not None and hasattr(object_manager, "accident_prob"):
            if not isinstance(getattr(type(object_manager), "accident_prob", None), property):
                object_manager.accident_prob = float(params["accident_prob"])

        traffic_manager = getattr(env.engine, "traffic_manager", None)
        if traffic_manager is not None and hasattr(traffic_manager, "density"):
            if not isinstance(getattr(type(traffic_manager), "density", None), property):
                traffic_manager.density = float(params["traffic_density"])