import numpy as np
from pcam_model import PCAMModel
from checks import per_pattern_spread
from scipy.optimize import minimize

def solve():
    K, N = 16, 64
    rng = np.random.default_rng(42)
    X = rng.standard_normal((K, N))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    
    model = PCAMModel(X)
    pattern = X[0]
    
    base_spread = per_pattern_spread(model, np.ones(N), pattern)
    print(f"Base Spread: {base_spread:.4f}")
    
    def objective(pi):
        s = per_pattern_spread(model, pi, pattern)
        return s if s is not None else 1e9
    
    # Try a few different starting points
    res = minimize(objective, np.ones(N), bounds=[(0.1, 10.0)]*N, method='L-BFGS-B')
    
    print(f"Optimal Spread: {res.fun:.4f}")
    print(f"Reduction: {base_spread / res.fun:.2f}x")
    print(f"Optimal Pi (first 10): {res.x[:10]}")

if __name__ == "__main__":
    solve()
