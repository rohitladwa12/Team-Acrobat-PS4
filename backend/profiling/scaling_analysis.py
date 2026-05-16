import time
import numpy as np
import matplotlib.pyplot as plt
from core.precision import AGAPEngine
from core.dataset_generator import generate_random_patterns

def analyze_scaling():
    """
    Measures how AGAP initialization and inference scales with D.
    """
    dimensions = [100, 500, 1000, 2000]
    init_times = []
    inference_times = []
    
    print("--- AGAP Scaling Analysis ---")
    
    for d in dimensions:
        memories = generate_random_patterns(10, d)
        
        # Profile Initialization (D^3 complexity)
        start = time.perf_counter()
        engine = AGAPEngine(memories)
        init_times.append(time.perf_counter() - start)
        
        # Profile Inference (D complexity)
        query = memories[0]
        start = time.perf_counter()
        for _ in range(10): # Average over 10 runs
            engine.compute_precision(query)
        inference_times.append((time.perf_counter() - start) / 10)
        
        print(f"D={d}: Init={init_times[-1]*1000:.2f}ms, Infer={inference_times[-1]*1000:.2f}ms")

    # Generate Scaling Plot
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(dimensions, init_times, 'o-', color='#2a9d8f')
    plt.title("Initialization Scaling (O(D^3))")
    plt.xlabel("Dimension (D)")
    plt.ylabel("Time (s)")
    
    plt.subplot(1, 2, 2)
    plt.plot(dimensions, inference_times, 'o-', color='#e9c46a')
    plt.title("Inference Scaling (O(D))")
    plt.xlabel("Dimension (D)")
    plt.ylabel("Time (s)")
    
    plt.tight_layout()
    os.makedirs("profiling/scaling_reports", exist_ok=True)
    plt.savefig("profiling/scaling_reports/scaling_analysis.png")
    print("Scaling plots saved to profiling/scaling_reports/")

if __name__ == "__main__":
    import os
    analyze_scaling()
