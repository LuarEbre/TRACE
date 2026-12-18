from dataclasses import dataclass, field
import json
from metadrive.policy.idm_policy import IDMPolicy
from simulation_initializer import start_simulation


class SimulationConfig:

    def __init__(self, llm_output: str):
        data = json.loads(llm_output)

        # directly create AnomalyMetaDriveEnv(MetaDriveEnv) -> pass dict

        #pedestrian_density = float(data.pop("pedestrian", 0.0))
        #cyclist_density = float(data.pop("cyclist", 0.0))

        self.raw_llm_data: dict = data  # dictionary of raw LLM output
        self.pedestrian_density: float = 0.0
        self.cyclist_density: float = 0.0

        # Defaults
        self.horizon: int = 1000000  # must (potentially) be calculated
        self.crash_vehicle_done: bool = False
        self.crash_object_done: bool = False
        self.out_of_road_done: bool = False
        self.use_render: bool = True
        self.manual_control: bool = False
        self.show_sidewalk: bool = True
        self.show_crosswalk: bool = True
        self.random_traffic: bool = False
        self.num_scenarios: int = 1

        # Gui Parameter
        self.show_fps: bool = True
        self.show_logo: bool = False
        self.show_mouse: bool = True
        self.show_skybox: bool = True
        self.show_terrain: bool = True
        self.show_interface: bool = True

        # Vehicle Parameter
        self.vehicle_model: str = "default"  # default, s = mini, m, l =  millitary, xl = DHL 

    def to_metadrive_dict(self) -> dict:
        config = dict(self.raw_llm_data)

        # AnomalyManager-Keys
        config["pedestrian_density"] = self.pedestrian_density
        config["cyclist_density"] = self.cyclist_density

        # build metadrive config 
        config.update({
            "horizon": self.horizon,
            "crash_vehicle_done": self.crash_vehicle_done,
            "crash_object_done": self.crash_object_done,
            "out_of_road_done": self.out_of_road_done,
            "use_render": self.use_render,
            "manual_control": self.manual_control,
            "show_sidewalk": self.show_sidewalk,
            "show_crosswalk": self.show_crosswalk,
            "random_traffic": self.random_traffic,
            "num_scenarios": self.num_scenarios,
            "show_fps": self.show_fps,
            "show_logo": self.show_logo,
            "show_mouse": self.show_mouse,
            "show_skybox": self.show_skybox,
            "show_terrain": self.show_terrain,
            "show_interface": self.show_interface,
            "agent_policy": IDMPolicy,
        })

        vehicle_cfg = dict(config.get("vehicle_config", {})) # copies LLM vehicle_config output -> default {}
        vehicle_cfg["vehicle_model"] = self.vehicle_model 
        config["vehicle_config"] = vehicle_cfg # add vehicle config to complete config

        #print(config)

        return config


class SimulationController:

    def __init__(self):
        self.configs: list[SimulationConfig] = []
        self.current_config_index: int | None = None
        self.is_running: bool = False

    def _get_active_config(self) -> SimulationConfig:
        if self.current_config_index is None or not self.configs:
            raise ValueError("No Simulation Configs exist.")
        return self.configs[self.current_config_index]


    def add_llm_config(self, llm_output: str) -> SimulationConfig:
        cfg = SimulationConfig.from_llm_json(llm_output)
        self.configs.append(cfg)
        self.current_config_index = len(self.configs) - 1
        return cfg

    # FastAPI setter methods -> Update static parameters via gui, only allow changes when Sim is not running

    def set_manual_control(self, enabled: bool):
        self._get_active_config().manual_control = enabled

    def set_random_traffic(self, enabled: bool):
        self._get_active_config().random_traffic = enabled

    def set_show_crosswalk(self, enabled: bool):
        self._get_active_config().show_crosswalk = enabled

    def set_show_sidewalk(self, enabled: bool):
        self._get_active_config().show_sidewalk = enabled

    # "vehicle_model": "s",
    def set_vehicle_model(self, model: str):
        try:
            self._get_active_config().vehicle_model = model
        except:
            print("Invalid vehicle model passed")
            return
            

    """
    def set_num_scenarios(self, num: int):
        if num < 1:
            raise ValueError("num_scenarios muss >= 1 sein.")
        self._get_active_config().num_scenarios = num
    """
    def start(self):
        cfg = self._get_active_config()
        self.is_running = True
        try:
            start_simulation(cfg.to_metadrive_dict())
        finally:
            self.is_running = False


if __name__ == "__main__":
    input_test = (
        '{"start_seed": 4821, "random_lane_width": false, "random_lane_num": false, '
        '"traffic_density": 0.6, "need_inverse_traffic": true, "traffic_mode": "basic", '
        '"accident_prob": 0.05, "static_traffic_object": false, "pedestrian": 0.2, '
        '"cyclist": 0.15, "map_config": {"type": "block_num", "config": 8, "lane_num": 3, '
        '"lane_width": 3.5, "exit_length": 120}, "vehicle_config": {"no_wheel_friction": false}}'
    )

    controller = SimulationController()
    controller.add_llm_config(input_test)
    controller.set_random_traffic(True)
    controller.start()