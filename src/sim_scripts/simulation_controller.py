import json
from metadrive import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from simulation_initializer import start_simulation


# task: get output from LLM, adjust JSON, submit additional parameters, start metadrive simulation   


# s = '{"name": "John", "age": 30, "city": "New York"}'
# res= json.loads(s)

def receive_llm_config(llm_output:str):
    config = json.loads(llm_output) # convert string into dict, error handling should be done before hand
    print("Receiving LLM output JSON")

    ped_density = config.pop("pedestrian")
    cyc_density = config.pop("cyclist")

    return config

def inject_static_parameter(config: dict):

    static_param = {
        "horizon": 1000, # should be adjusted automatically based on scale 
        "crash_vehicle_done": False,
        "crash_object_done": False,
        "out_of_road_done": False,
        "use_render": True,
        "manual_control": False,
        "show_interface": True,
        # "daytime": "22:00",
        "show_sidewalk": True,
        "show_crosswalk": True,
        "random_traffic": False,
        "num_scenarios": 1,
    }   

    config.update(static_param)
    config["agent_policy"] = IDMPolicy # automatic vehicle control
    return config

# static feature adjustments

def set_manual_control(manual_control: bool):
    print()

def set_random_traffic(random_traffic: bool):
    print()

def show_crosswalk(crosswalk: bool):
    print()

def show_sidewalk(sidewalk: bool):
    print()

def set_num_scenarios(num:int):
    print()

def main():
    input_test = '{"start_seed": 4821, "random_lane_width": false, "random_lane_num": false, "traffic_density": 0.6, "need_inverse_traffic": true, "traffic_mode": "basic", "accident_prob": 0.05, "static_traffic_object": false, "pedestrian": 0.2, "cyclist": 0.15, "map_config": {"type": "block_num", "config": 8, "lane_num": 3, "lane_width": 3.5, "exit_length": 120}, "vehicle_config": {"no_wheel_friction": false}}'

    sim_config = inject_static_parameter(receive_llm_config(input_test))
    #print(json.dumps(sim_config))

    start_simulation(sim_config)

if __name__ == "__main__":
    main()