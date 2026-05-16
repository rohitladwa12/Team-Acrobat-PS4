"""
Test the "discriminative boost" strategy:
For each query, find the nearest pattern, identify its most confusable competitor,
then boost precision on dimensions that discriminate them.
"""
import numpy as np
from pcam_model import PCAMModel, build_default_R
from data import make_patterns, make_test_queries

seed = 42
K, N = 16, 64
X = make_patterns(K=K, N=N, seed=seed)
R = build_default_R(N=N, seed=seed)
model = PCAMModel(X, R)

queries, truths, levels = make_test_queries(X, [0.5, 0.7, 0.8], 250, seed=seed)
pi_id = np.ones(N)

# Precompute: for each pattern, find top-2 competitors and discriminative dims
competitors = {}
for i in range(K):
    cosines = X @ X[i]
    cosines[i] = -2  # exclude self
    sorted_idx = np.argsort(cosines)[::-1]
    competitors[i] = sorted_idx[:3]  # top 3 competitors

def make_discriminative_pi(query, alpha):
    """Create precision that boosts dimensions discriminating the predicted class."""
    q_norm = np.linalg.norm(query)
    if q_norm < 1e-12:
        return np.ones(N)
    
    cosines = X @ (query / q_norm)
    nearest = np.argmax(cosines)
    
    # Find the runner-up (most confusable)
    cosines_copy = cosines.copy()
    cosines_copy[nearest] = -2
    runner_up = np.argmax(cosines_copy)
    
    # Discriminative dimensions: where nearest and runner_up differ
    diff = (X[nearest] - X[runner_up]) ** 2
    # Normalize
    diff = diff / (np.mean(diff) + 1e-9)
    
    # Boost discriminative dims
    pi = 1.0 + alpha * diff
    pi = pi / np.mean(pi)
    return pi

# Test different alpha values
print("=== Discriminative Boost Sweep ===")
for alpha in [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]:
    correct = 0
    baseline_correct = 0
    for q, t in zip(queries, truths):
        # Baseline
        a_base = model.run(q, pi_id, u_const=q)
        if model.classify(a_base) == int(t):
            baseline_correct += 1
        
        # Discriminative
        pi = make_discriminative_pi(q, alpha)
        a = model.run(q, pi, u_const=q)
        if model.classify(a) == int(t):
            correct += 1
    
    delta = (correct - baseline_correct) / len(queries)
    print(f"  alpha={alpha:.1f}: baseline={baseline_correct}, agent={correct}, "
          f"delta={delta:+.4f}")

# Also test INVERSE discriminative (suppress diff dims)
print("\n=== Inverse Discriminative Sweep ===")
for alpha in [0.1, 0.2, 0.5, 1.0, 2.0]:
    correct = 0
    for q, t in zip(queries, truths):
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-12:
            pi = np.ones(N)
        else:
            cosines = X @ (q / q_norm)
            nearest = np.argmax(cosines)
            cosines_copy = cosines.copy()
            cosines_copy[nearest] = -2
            runner_up = np.argmax(cosines_copy)
            diff = (X[nearest] - X[runner_up]) ** 2
            diff = diff / (np.mean(diff) + 1e-9)
            pi = 1.0 / (1.0 + alpha * diff)
            pi = pi / np.mean(pi)
        
        a = model.run(q, pi, u_const=q)
        if model.classify(a) == int(t):
            correct += 1
    
    delta = (correct - baseline_correct) / len(queries)
    print(f"  alpha={alpha:.1f}: agent={correct}, delta={delta:+.4f}")

# Test query-magnitude-based approach
print("\n=== Query Magnitude Weighting ===")
for power in [0.5, 1.0, 2.0, 3.0]:
    correct = 0
    for q, t in zip(queries, truths):
        # Weight by absolute query magnitude (proxy for reliability)
        pi = np.abs(q) ** power
        pi = pi / (np.mean(pi) + 1e-9)
        pi = np.clip(pi, 0.1, 10.0)
        pi = pi / np.mean(pi)
        
        a = model.run(q, pi, u_const=q)
        if model.classify(a) == int(t):
            correct += 1
    
    delta = (correct - baseline_correct) / len(queries)
    print(f"  power={power:.1f}: agent={correct}, delta={delta:+.4f}")
