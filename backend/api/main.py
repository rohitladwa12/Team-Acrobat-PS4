from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import os
from pydantic import BaseModel
from typing import List, Dict, Any

from core.precision import AGAPEngine
from core.dataset_generator import generate_random_patterns, create_eval_set, apply_corruption
from core.evaluation import run_evaluation, calculate_metrics

app = FastAPI(title="AGAP: Adaptive Geometry-Aligned Precision API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State (Persistent for demo)
# In a real app, this might be a database or session-based.
class GlobalState:
    def __init__(self):
        self.memories = None
        self.engine = None
        self.eval_set = None

state = GlobalState()

# Request Models
class InitRequest(BaseModel):
    n: int = 10
    d: int = 100
    seed: int = 42

class RetrieveRequest(BaseModel):
    query: List[float]

class CorruptRequest(BaseModel):
    idx: int
    strength: float = 0.3
    type: str = "gaussian"

@app.post("/init")
async def initialize(req: InitRequest):
    """Initializes the PCAM memories and AGAP engine."""
    state.memories = generate_random_patterns(req.n, req.d, req.seed)
    state.engine = AGAPEngine(state.memories)
    
    # Return basic geometry stats for visualization
    return {
        "status": "initialized",
        "n": req.n,
        "d": req.d,
        "anisotropy": float(np.max(state.engine.stats['eigenvalues']) / (np.min(state.engine.stats['eigenvalues']) + 1e-9)),
        "eigenvalues": state.engine.stats['eigenvalues'].tolist(),
        "variance": state.engine.stats['variance'].tolist()
    }

@app.get("/memories")
async def get_memories():
    """Returns all stored memory patterns."""
    if state.memories is None:
        raise HTTPException(status_code=400, detail="Engine not initialized")
    return {"memories": state.memories.tolist()}

@app.post("/corrupt")
async def corrupt_memory(req: CorruptRequest):
    """Corrupts a specific memory for testing."""
    if state.memories is None:
        raise HTTPException(status_code=400, detail="Engine not initialized")
    
    original = state.memories[req.idx]
    corrupted = apply_corruption(original, req.strength, req.type)
    
    return {
        "original": original.tolist(),
        "corrupted": corrupted.tolist(),
        "idx": req.idx
    }

@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    """Performs retrieval on a provided query."""
    if state.engine is None:
        raise HTTPException(status_code=400, detail="Engine not initialized")
    
    query = np.array(req.query)
    retrieved, precision = state.engine.retrieve(query)
    
    # Find original to calculate metrics
    # In demo mode, we just find the closest memory
    best_idx = np.argmax(np.dot(state.memories, retrieved))
    original = state.memories[best_idx]
    
    metrics = calculate_metrics(original, retrieved)
    
    return {
        "retrieved": retrieved.tolist(),
        "precision": precision.tolist(),
        "metrics": metrics,
        "best_idx": int(best_idx)
    }

@app.get("/evaluate")
async def evaluate(num_samples: int = 20, strength: float = 0.3):
    """Runs a batch evaluation."""
    if state.engine is None:
        raise HTTPException(status_code=400, detail="Engine not initialized")
    
    eval_set = create_eval_set(state.memories, num_samples, strength)
    results = run_evaluation(state.engine, eval_set)
    
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
