from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from simulation_controller import SimulationController


app = FastAPI(title="MetaDrive Simulation API")

controller = SimulationController()

class LlmConfigRequest(BaseModel):
    llm_json: str
