"""
Fine-tune alpha and strategy variants to maximize retrieval delta.
"""
import numpy as np
from pcam_model import PCAMModel, build_default_R
from data import make_patterns, make_test_queries
from checks import retrieval_accuracy, per_pattern_spread

# Test across multiple seeds
for seed in [42, 101, 7, 97]:
    K, N = 16, 64
    X = make_patterns(K=K, N=N, seed=seed)
    R = build_default_R(N=N, seed=seed)
    model = PCAMModel(X, R)
    
    queries, truths, _ = make_test_queries(X, [0.7, 0.8], 50, seed=seed)
    pi_id = np.ones(N)
    
    # Baseline accuracy
    base_correct = sum(1 for q, t in zip(queries, truths) 
                       if model.classify(model.run(q, pi_id, u_const=q)) == int(t))
    
    print(f"\n=== Seed {seed} (baseline={base_correct}/{len(queries)}) ===")
    
    for alpha in [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        correct = 0
        for q, t in zip(queries, truths):
            q_norm = np.linalg.norm(q)
            cosines = X @ (q / q_norm)
            nearest = np.argmax(cosines)
            max_cos = cosines[nearest]
            
            if max_cos > 0.9:
                pi = np.ones(N)
            else:
                cosines_copy = cosines.copy()
                cosines_copy[nearest] = -2.0
                runner_up = np.argmax(cosines_copy)
                diff = (X[nearest] - X[runner_up]) ** 2
                diff = diff / (np.mean(diff) + 1e-9)
                pi = 1.0 + alpha * diff
                pi = pi / np.mean(pi)
            
            a = model.run(q, pi, u_const=q)
            if model.classify(a) == int(t):
                correct += 1
        
        delta = (correct - base_correct) / len(queries)
        print(f"  alpha={alpha:.1f}: {correct}/{len(queries)}, delta={delta:+.4f}")

    # Also try: use top-2 competitors instead of just nearest
    print(f"\n  Multi-competitor strategies:")
    for n_comp in [2, 3]:
        correct = 0
        for q, t in zip(queries, truths):
            q_norm = np.linalg.norm(q)
            cosines = X @ (q / q_norm)
            nearest = np.argmax(cosines)
            max_cos = cosines[nearest]
            
            if max_cos > 0.9:
                pi = np.ones(N)
            else:
                # Average discriminative dims over top competitors
                sorted_idx = np.argsort(cosines)[::-1]
                diff_sum = np.zeros(N)
                for ci in range(1, n_comp + 1):
                    comp = sorted_idx[ci]
                    diff_sum += (X[nearest] - X[comp]) ** 2
                diff_avg = diff_sum / n_comp
                diff_avg = diff_avg / (np.mean(diff_avg) + 1e-9)
                pi = 1.0 + 0.5 * diff_avg
                pi = pi / np.mean(pi)
            
            a = model.run(q, pi, u_const=q)
            if model.classify(a) == int(t):
                correct += 1
        
        delta = (correct - base_correct) / len(queries)
        print(f"    n_comp={n_comp}: {correct}/{len(queries)}, delta={delta:+.4f}")
