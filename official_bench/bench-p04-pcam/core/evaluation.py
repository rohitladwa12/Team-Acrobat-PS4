import numpy as np
import time
from .precision import AGAPEngine

def calculate_metrics(original: np.ndarray, retrieved: np.ndarray) -> dict:
    """
    Calculates retrieval performance metrics.
    """
    # Success is defined as perfect bit-wise recovery (for binary patterns)
    # Or high cosine similarity for continuous patterns.
    success = np.all(np.sign(original) == np.sign(retrieved))
    
    # Cosine Similarity
    cos_sim = np.dot(original, retrieved) / (np.linalg.norm(original) * np.linalg.norm(retrieved) + 1e-9)
    
    # Mean Squared Error
    mse = np.mean((original - retrieved)**2)
    
    return {
        "success": bool(success),
        "cosine_similarity": float(cos_sim),
        "mse": float(mse)
    }

def run_evaluation(engine: AGAPEngine, eval_set: list) -> dict:
    """
    Runs a batch evaluation and computes aggregate stats.
    """
    results = []
    start_time = time.time()
    
    for item in eval_set:
        retrieved, precision = engine.retrieve(item['corrupted'])
        metrics = calculate_metrics(item['original'], retrieved)
        results.append(metrics)
        
    end_time = time.time()
    
    # Aggregates
    success_rate = np.mean([r['success'] for r in results])
    avg_cos_sim = np.mean([r['cosine_similarity'] for r in results])
    total_time = end_time - start_time
    avg_latency = total_time / len(eval_set)
    
    return {
        "success_rate": float(success_rate),
        "avg_cosine_similarity": float(avg_cos_sim),
        "total_time": float(total_time),
        "avg_latency": float(avg_latency),
        "num_samples": len(eval_set)
    }
