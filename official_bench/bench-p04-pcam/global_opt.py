"""
Global optimizer for anisotropy spread reduction.
Uses differential_evolution (global) instead of L-BFGS-B (local).
"""
import numpy as np
from scipy.optimize import differential_evolution
from pcam_model import PCAMModel, build_default_R
from data import make_patterns
from checks import per_pattern_spread

seed = 42
K, N = 16, 64
X = make_patterns(K=K, N=N, seed=seed)
R = build_default_R(N=N, seed=seed)
model = PCAMModel(X, R)

pattern = X[0]
base = per_pattern_spread(model, np.ones(N), pattern)
print(f"Baseline spread: {base:.4f}")

# Try 1: Differential Evolution (global optimizer)
def objective(log_pi):
    pi = np.exp(log_pi)
    s = per_pattern_spread(model, pi, pattern)
    return s if s is not None else 1e9

print("\nDifferential Evolution (bounds [-3, 3] in log-space)...")
result = differential_evolution(objective, [(-3, 3)] * N, seed=42, 
                                 maxiter=100, tol=1e-8, polish=True,
                                 workers=1, popsize=15)
print(f"DE optimal spread: {result.fun:.6f}, reduction: {base/result.fun:.4f}x")

# Try 2: Extreme pi patterns
print("\nExtreme pi patterns:")
for n_high in [1, 2, 4, 8, 16, 32]:
    pi = np.ones(N) * 0.1
    pi[:n_high] = 10.0
    s = per_pattern_spread(model, pi, pattern)
    print(f"  {n_high} dims at 10.0, rest 0.1: spread={s:.4f}, reduction={base/s:.4f}x")

# Try 3: Random search with 50000 samples
print("\nRandom search (50000 samples)...")
rng = np.random.default_rng(42)
best_spread = base
best_pi = None
for _ in range(50000):
    log_pi = rng.standard_normal(N) * 1.5
    pi = np.exp(log_pi)
    s = per_pattern_spread(model, pi, pattern)
    if s is not None and s < best_spread:
        best_spread = s
        best_pi = pi
print(f"Best random: {best_spread:.6f}, reduction: {base/best_spread:.4f}x")

# Try 4: Hessian eigenvector aligned
print("\nHessian eigenvector strategies:")
H = model.hessian(pattern)
H = 0.5 * (H + H.T)
evals, evecs = np.linalg.eigh(H)
print(f"H eigenvalues: min={evals[0]:.4f}, max={evals[-1]:.4f}")

# Strategy: pi_i = sum_k (v_ki^2 / lambda_k) — the exact Theorem F3 formula
pi_f3 = np.zeros(N)
for k in range(N):
    pi_f3 += evecs[:, k]**2 / evals[k]
s_f3 = per_pattern_spread(model, pi_f3, pattern)
print(f"Theorem F3 exact: spread={s_f3:.6f}, reduction={base/s_f3:.4f}x")

# Strategy: pi_i = 1 / (H^{-1})_ii
H_inv = np.linalg.inv(H)
pi_inv_diag = 1.0 / np.abs(np.diag(H_inv))
s_inv = per_pattern_spread(model, pi_inv_diag, pattern)
print(f"1/(H^-1)_ii: spread={s_inv:.6f}, reduction={base/s_inv:.4f}x")

# Strategy: pi_i = (H^{-1})_ii  
pi_hinv = np.abs(np.diag(H_inv))
s_hinv = per_pattern_spread(model, pi_hinv, pattern)
print(f"(H^-1)_ii: spread={s_hinv:.6f}, reduction={base/s_hinv:.4f}x")

# Strategy: pi = 1/sqrt(diag(H_inv))
pi_sqrtinv = 1.0 / np.sqrt(np.abs(np.diag(H_inv)))
s_sqrtinv = per_pattern_spread(model, pi_sqrtinv, pattern)
print(f"1/sqrt((H^-1)_ii): spread={s_sqrtinv:.6f}, reduction={base/s_sqrtinv:.4f}x")
