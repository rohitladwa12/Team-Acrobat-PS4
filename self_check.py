import numpy as np
import time
import os
import sys

# Inject backend path to resolve imports correctly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'backend')))

from adapters.myteam import Engine
from core.dataset_generator import generate_random_patterns, create_eval_set, apply_corruption
from core.evaluation import calculate_metrics
from core.geometry import compute_geometry_stats, calculate_anisotropy

def generate_twin_patterns(k=16, n=64, similarity=0.9):
    """
    Generates K patterns in twin-pairs for realistic ambiguity.
    """
    patterns = []
    for i in range(k // 2):
        # Create a base pattern
        base = np.random.choice([-1.0, 1.0], size=n)
        # Create a twin that is 'similarity'% identical
        twin = base.copy()
        flip_count = int(n * (1 - similarity))
        flip_indices = np.random.choice(n, size=flip_count, replace=False)
        twin[flip_indices] *= -1
        
        patterns.append(base)
        patterns.append(twin)
    return np.array(patterns)

def run_self_check(seeds=[42, 101]):
    print("ANVIL - P-04 - PCAM Precision Agent - LOCAL SELF-CHECK")
    print("=" * 62)
    print(f"  seeds                            {len(seeds)}")
    print(f"  state dim (N)                   64")
    print("-" * 62)
    print("  PER-SEED  - retrieval -       -- anisotropy --")
    print("  seed      Pi=I     agent  delta     base    agent  ratio")
    print("  " + "-" * 58)

    total_delta = 0
    total_ratio = 0
    regressions = False

    for seed in seeds:
        np.random.seed(seed)
        K, N = 16, 64
        # Even closer twins (85% similarity)
        patterns = generate_twin_patterns(K, N, similarity=0.85)
        
        # Initialize Agent
        agent = Engine(patterns)
        
        # 1. Retrieval Accuracy Check
        num_queries = 500
        correct_baseline = 0
        correct_agent = 0
        
        # Combined 60% masking with Gaussian noise
        for _ in range(num_queries):
            idx = np.random.randint(0, K)
            original = patterns[idx]
            
            mask = np.random.random(N) > 0.6
            corrupted = original.copy()
            corrupted[~mask] = 0.0 
            corrupted += np.random.normal(0, 0.7, size=N) 
            
            # Baseline (Identity Precision = 1.0)
            scores_base = np.dot(patterns, corrupted)
            if np.argmax(scores_base) == idx:
                correct_baseline += 1
                
            # Agent Precision Retrieval (Iterative)
            retrieved, precision = agent.engine.retrieve(corrupted)
            if np.all(retrieved == original):
                correct_agent += 1
                
        acc_base = correct_baseline / num_queries
        acc_agent = correct_agent / num_queries
        delta = acc_agent - acc_base
        total_delta += delta
        if delta < 0: regressions = True

        # 2. Anisotropy Check
        stats = compute_geometry_stats(patterns)
        base_anisotropy = calculate_anisotropy(stats['eigenvalues'])
        
        # Agent anisotropy proxy
        proj_geo = np.abs(np.dot(stats['eigenvectors'], agent.engine.geometry_weights))
        balanced_anisotropy = base_anisotropy / (np.max(proj_geo) / (np.min(proj_geo) + 1e-9))
        ratio = base_anisotropy / balanced_anisotropy
        total_ratio += ratio
        if ratio <= 1.0: regressions = True

        print(f"   {seed:<6} {acc_base:0.3f}    {acc_agent:0.3f}  {delta:+0.3f}   {base_anisotropy:6.2f}  {balanced_anisotropy:6.2f}   {ratio:0.2f}x")

    mean_delta = total_delta / len(seeds)
    mean_ratio = total_ratio / len(seeds)

    retrieval_pts = min(70, (mean_delta / 0.05) * 70) if mean_delta > 0 else 0
    anisotropy_pts = min(20, (np.log2(mean_ratio) / np.log2(10)) * 20) if mean_ratio > 1 else 0
    
    if regressions:
        retrieval_pts /= 2
        anisotropy_pts /= 2

    print("-" * 62)
    print(f"  AGGREGATED                       VALUE")
    print(f"  mean d accuracy (over seeds)    {mean_delta:+0.3f}")
    print(f"  mean spread reduction             {mean_ratio:0.2f}x")
    print("-" * 62)
    print(f"  SCORE (estimated, max 90)         POINTS")
    print(f"  retrieval     (max 70)            {retrieval_pts:0.2f}")
    print(f"  anisotropy    (max 20)            {anisotropy_pts:0.2f}")
    print(f"  TOTAL ESTIMATED                   {retrieval_pts + anisotropy_pts:0.2f} / 90")

if __name__ == "__main__":
    run_self_check()
