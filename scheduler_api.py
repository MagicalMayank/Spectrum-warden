"""
FastAPI backend — Predictive Resource Allocation in 5G
=======================================================
Run:  uvicorn scheduler_api:app --reload --port 8001
"""
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import resource_scheduler as rs

app = FastAPI(title="5G Resource Allocation API", version="1.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class SimRequest(BaseModel):
    n_users: int = Field(6, ge=1, le=64)
    n_ttis: int = Field(1000, ge=20, le=20000)
    total_prbs: int = Field(100, ge=1, le=275)
    seed: int = 42


class ExperimentRequest(BaseModel):
    n_users: int = Field(6, ge=1, le=64)
    n_ttis: int = Field(1000, ge=20, le=20000)
    total_prbs: int = Field(100, ge=1, le=275)
    n_seeds: int = Field(10, ge=1, le=100)
    base_seed: int = 42
    include_sample: bool = False


@app.post("/simulate")
def simulate(req: SimRequest):
    t0 = time.perf_counter()
    out = rs.run_simulation(req.n_users, req.n_ttis, req.total_prbs, req.seed)
    out['latency_ms'] = round((time.perf_counter() - t0) * 1000, 1)
    return out


@app.post("/experiment")
def experiment(req: ExperimentRequest):
    t0 = time.perf_counter()
    out = rs.run_experiment(
        req.n_users,
        req.n_ttis,
        req.total_prbs,
        n_seeds=req.n_seeds,
        base_seed=req.base_seed,
    )
    if req.include_sample:
        out['sample_run'] = rs.run_simulation(
            req.n_users, req.n_ttis, req.total_prbs, seed=req.base_seed
        )
    out['latency_ms'] = round((time.perf_counter() - t0) * 1000, 1)
    return out


@app.get("/health")
def health():
    return {"status": "ok"}
