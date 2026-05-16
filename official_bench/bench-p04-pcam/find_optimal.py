"""
Diagnostic: Find the mathematically optimal diagonal precision
for the REAL benchmark setup (not random patterns).
"""
import numpy as np
from scipy.optimize import minimize
from pcam_model import PCAMModel, build_default_R
from data import make_patterns
from checks import per_pattern_spread

seed = 42
K, N = 16, 64
X = make_patterns(K=K, N=N, seed=seed)
R = build_default_R(N=N, seed=seed)
model = PCAMModel(X, R)

print(f"=== Seed {seed}, K={K}, N={N} ===")
print(f"R condition number: {np.linalg.cond(R):.4f}")
print(f"R diagonal range: [{np.diag(R).min():.4f}, {np.diag(R).max():.4f}]")
print()

# Check Hessian structure at pattern 0
H = model.hessian(X[0])
H = 0.5 * (H + H.T)
eigs_H = np.linalg.eigvalsh(H)
print(f"H(x_0) eigenvalue range: [{eigs_H.min():.6f}, {eigs_H.max():.6f}]")
print(f"H(x_0) condition number: {eigs_H.max()/eigs_H.min():.4f}")
print(f"H(x_0) diagonal range: [{np.diag(H).min():.6f}, {np.diag(H).max():.6f}]")
print()

# Try Jacobi preconditioner
h_diag = np.diag(H)
jacobi_pi = 1.0 / h_diag
jacobi_spread = per_pattern_spread(model, jacobi_pi, X[0])
base_spread = per_pattern_spread(model, np.ones(N), X[0])
print(f"Pattern 0: base_spread={base_spread:.4f}, jacobi_spread={jacobi_spread:.4f}")
print(f"Jacobi reduction: {base_spread/jacobi_spread:.4f}x")
print()

# Try inverse-sqrt Jacobi
inv_sqrt_pi = 1.0 / np.sqrt(h_diag)
inv_sqrt_spread = per_pattern_spread(model, inv_sqrt_pi, X[0])
print(f"Inv-sqrt Jacobi spread: {inv_sqrt_spread:.4f}, reduction: {base_spread/inv_sqrt_spread:.4f}x")

# Try full inverse diagonal H^-1
try:
    H_inv = np.linalg.inv(H)
    h_inv_diag = np.diag(H_inv)
    h_inv_spread = per_pattern_spread(model, np.abs(h_inv_diag), X[0])
    print(f"H^-1 diagonal spread: {h_inv_spread:.4f}, reduction: {base_spread/h_inv_spread:.4f}x")
except:
    print("H is singular")

print()

# Scipy optimization for pattern 0
def objective(log_pi):
    pi = np.exp(log_pi)
    s = per_pattern_spread(model, pi, X[0])
    return s if s is not None else 1e9

print("Running scipy optimizer for pattern 0...")
res = minimize(objective, np.zeros(N), method='L-BFGS-B', 
               options={'maxiter': 500, 'ftol': 1e-10})
opt_spread = res.fun
opt_pi = np.exp(res.x)
print(f"Optimal spread: {opt_spread:.6f}")
print(f"Optimal reduction: {base_spread/opt_spread:.4f}x")
print(f"Optimal pi range: [{opt_pi.min():.4f}, {opt_pi.max():.4f}]")
print(f"Optimal pi (clipped) range after normalization:")
opt_pi_norm = model.clip_and_normalise(opt_pi)
print(f"  [{opt_pi_norm.min():.4f}, {opt_pi_norm.max():.4f}]")
opt_norm_spread = per_pattern_spread(model, opt_pi_norm, X[0])
print(f"  Spread after clip+normalize: {opt_norm_spread:.6f}")
print(f"  Reduction after clip+normalize: {base_spread/opt_norm_spread:.4f}x")
print()

# Now check ALL patterns
print("=== All patterns ===")
total_base = 0
total_opt = 0
for i in range(K):
    b = per_pattern_spread(model, np.ones(N), X[i])
    
    def obj_i(log_pi):
        pi = np.exp(log_pi)
        s = per_pattern_spread(model, pi, X[i])
        return s if s is not None else 1e9
    
    r = minimize(obj_i, np.zeros(N), method='L-BFGS-B',
                 options={'maxiter': 200})
    o = r.fun
    if b is not None and o is not None:
        total_base += b
        total_opt += o
        print(f"  Pattern {i:2d}: base={b:.4f}, optimal={o:.4f}, reduction={b/o:.2f}x")

avg_base = total_base / K
avg_opt = total_opt / K
print(f"\nAverage: base={avg_base:.4f}, optimal={avg_opt:.4f}, reduction={avg_base/avg_opt:.2f}x")
