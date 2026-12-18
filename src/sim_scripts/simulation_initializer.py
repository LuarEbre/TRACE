import json
from metadrive import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy

# starts metadrive config
def start_simulation(scenario_config:dict):
    env = MetaDriveEnv(config=scenario_config)
    print("Start MetaDrive Sim...")
    
    try:
        obs, info = env.reset()
        print(f"Loaded map successfully with Seed: {env.current_seed}")

        for step in range(scenario_config["horizon"]):
                
            obs, reward, terminated, truncated, info = env.step([0.0, 0.0]) # one simulation step
                
            if terminated or truncated:
                print(f"Sim stopped after {step} steps")
                obs, info = env.reset()
                break

    finally:
        env.close()
        print("Simulation exited successfully.")