"""
Find queries the baseline gets WRONG, then search for precision that fixes them.
Also: understand the dynamics of retrieval failure.
"""
import numpy as np
from pcam_model import PCAMModel, build_default_R
from data import make_patterns, make_test_queries

seed = 42
K, N = 16, 64
X = make_patterns(K=K, N=N, seed=seed)
R = build_default_R(N=N, seed=seed)
model = PCAMModel(X, R)

# Generate queries at the hardest noise level
queries, truths, levels = make_test_queries(X, [0.8], 200, seed=seed)

# Find failures under identity precision
pi_id = np.ones(N)
failures = []
successes = []
for i, (q, t) in enumerate(zip(queries, truths)):
    a_star = model.run(q, pi_id, u_const=q)
    pred = model.classify(a_star)
    if pred != int(t):
        failures.append((i, q, int(t), pred))
    else:
        successes.append((i, q, int(t)))

print(f"Noise level 0.8: {len(successes)}/{len(queries)} correct ({len(failures)} failures)")
print()

if not failures:
    print("No failures to fix!")
    exit()

# Analyze failure patterns
print("=== Failure Analysis ===")
# Check: are failures concentrated on twin pairs?
twin_map = {}
for i in range(K):
    cosines = X @ X[i]
    cosines[i] = -1
    twin = np.argmax(cosines)
    twin_map[i] = twin

failure_types = {"twin_confusion": 0, "other": 0}
for idx, q, truth, pred in failures[:20]:
    is_twin = (pred == twin_map[truth]) or (truth == twin_map[pred])
    if is_twin:
        failure_types["twin_confusion"] += 1
    else:
        failure_types["other"] += 1
    
print(f"Twin confusions: {failure_types['twin_confusion']}")
print(f"Other errors: {failure_types['other']}")
print()

# For the first few failures, try to find a precision that fixes them
print("=== Precision Search for Failed Queries ===")
from scipy.optimize import differential_evolution

fixed_count = 0
for trial, (idx, q, truth, pred) in enumerate(failures[:5]):
    print(f"\nFailure {trial}: truth={truth}, pred={pred}, twin={twin_map[truth]}")
    
    # What cosine similarities does the query have?
    q_norm = q / np.linalg.norm(q)
    cosines = X @ q_norm
    print(f"  Query cosines: truth={cosines[truth]:.4f}, pred={cosines[pred]:.4f}, "
          f"twin={cosines[twin_map[truth]]:.4f}")
    
    def objective(pi_flat):
        pi = np.clip(pi_flat, 0.1, 10.0)
        pi = pi / np.mean(pi)
        a_star = model.run(q, pi, u_const=q)
        p = model.classify(a_star)
        if p == truth:
            # Success! Minimize deviation from identity for stability
            return -1.0 + np.std(pi) * 0.01
        else:
            # Still wrong: penalize by distance to correct attractor
            a_norm = np.linalg.norm(a_star)
            if a_norm > 1e-12:
                cos_truth = np.dot(X[truth], a_star / a_norm)
                cos_pred = np.dot(X[p], a_star / a_norm)
                return cos_pred - cos_truth  # want truth > pred
            return 1.0
    
    # Quick random search
    best_val = 1.0
    best_pi = None
    rng = np.random.default_rng(42)
    for attempt in range(500):
        # Try random precision vectors
        log_pi = rng.standard_normal(N) * 0.5
        pi = np.exp(log_pi)
        val = objective(pi)
        if val < best_val:
            best_val = val
            best_pi = pi
    
    if best_val < 0:
        fixed_count += 1
        print(f"  FIXED! (val={best_val:.4f})")
        # Analyze what precision did
        bp = np.clip(best_pi, 0.1, 10.0)
        bp = bp / np.mean(bp)
        print(f"  Pi range: [{bp.min():.3f}, {bp.max():.3f}], std={bp.std():.3f}")
        
        # Which dimensions differ most from identity?
        diff = bp - 1.0
        top_dims = np.argsort(np.abs(diff))[-5:]
        for d in top_dims:
            print(f"    dim {d}: pi={bp[d]:.3f}, x_truth={X[truth][d]:.3f}, "
                  f"x_pred={X[pred][d]:.3f}")
    else:
        print(f"  Could not fix (best_val={best_val:.4f})")

print(f"\n=== Fixed {fixed_count}/{min(5, len(failures))} failures ===")

# KEY TEST: What if we use a simple "nearest pattern" strategy
# with Hessian-based precision?
print("\n=== Class-Conditional Hessian Strategy ===")
correct_hessian = 0
correct_baseline = 0
for q, t in zip(queries, truths):
    # Baseline
    a_base = model.run(q, pi_id, u_const=q)
    if model.classify(a_base) == int(t):
        correct_baseline += 1
    
    # Class-conditional: find nearest pattern, compute Hessian there
    q_norm = q / np.linalg.norm(q)
    cosines = X @ q_norm
    nearest = np.argmax(cosines)
    H = model.hessian(X[nearest])
    h_diag = np.diag(H)
    # Try: precision proportional to H_ii (reinforce local curvature)
    pi_h = h_diag / np.mean(h_diag)
    a_h = model.run(q, pi_h, u_const=q)
    if model.classify(a_h) == int(t):
        correct_hessian += 1

print(f"Baseline: {correct_baseline}/{len(queries)}")
print(f"Hessian-diagonal: {correct_hessian}/{len(queries)}")
print(f"Delta: {(correct_hessian - correct_baseline)/len(queries):+.4f}")
