"""
Deep diagnostic: Check if different seeds produce different R structures,
and whether R itself has exploitable diagonal variation.
Also: check the FULL Hessian eigenvector structure.
"""
import numpy as np
from pcam_model import PCAMModel, build_default_R
from data import make_patterns
from checks import per_pattern_spread

for seed in [7, 42, 97, 503]:
    K, N = 16, 64
    X = make_patterns(K=K, N=N, seed=seed)
    R = build_default_R(N=N, seed=seed)
    model = PCAMModel(X, R)
    
    # Full R analysis
    evals_R = np.linalg.eigvalsh(R)
    print(f"\n=== Seed {seed} ===")
    print(f"R eigenvalues: min={evals_R.min():.4f}, max={evals_R.max():.4f}, cond={evals_R.max()/evals_R.min():.4f}")
    print(f"R diagonal: min={np.diag(R).min():.6f}, max={np.diag(R).max():.6f}, std={np.diag(R).std():.8f}")
    
    # Full Hessian at pattern 0
    H = model.hessian(X[0])
    H = 0.5 * (H + H.T)
    evals_H = np.linalg.eigvalsh(H)
    print(f"H eigenvalues: min={evals_H.min():.6f}, max={evals_H.max():.6f}")
    print(f"H diagonal: min={np.diag(H).min():.6f}, max={np.diag(H).max():.6f}, std={np.diag(H).std():.8f}")
    
    # KEY: What is the off-diagonal structure of R?
    R_offdiag = R - np.diag(np.diag(R))
    print(f"R off-diagonal: min={R_offdiag.min():.6f}, max={R_offdiag.max():.6f}")
    print(f"R off-diagonal abs mean: {np.abs(R_offdiag).mean():.6f}")
    
    # KEY: How many non-zero off-diagonal elements?
    nonzero = np.count_nonzero(np.abs(R_offdiag) > 0.01)
    print(f"R off-diagonal elements > 0.01: {nonzero} / {N*N - N}")
    
    # What if we use the FULL eigenvector decomposition?
    evals_H_full, evecs_H = np.linalg.eigh(H)
    # The optimal FULL preconditioner is H^(-1), giving cond=1.
    # But we need a DIAGONAL one. 
    # The Ruiz equilibration: pi_i = 1/||row_i(H)||
    row_norms = np.linalg.norm(H, axis=1)
    ruiz_pi = 1.0 / row_norms
    ruiz_spread = per_pattern_spread(model, ruiz_pi, X[0])
    base_spread = per_pattern_spread(model, np.ones(N), X[0])
    print(f"Ruiz equilibration: spread={ruiz_spread:.4f}, reduction={base_spread/ruiz_spread:.4f}x")
    
    # Try: pi_i = 1 / sqrt(H_ii)
    sqrt_pi = 1.0 / np.sqrt(np.diag(H))
    sqrt_spread = per_pattern_spread(model, sqrt_pi, X[0])
    print(f"1/sqrt(H_ii): spread={sqrt_spread:.4f}, reduction={base_spread/sqrt_spread:.4f}x")
    
    # Try: Leverage scores (diagonal of H * H^-1)
    try:
        HiH = H @ np.linalg.inv(H)  # Should be I
        leverage = np.diag(np.linalg.inv(H) @ H @ np.linalg.inv(H))
        lev_pi = np.abs(leverage)
        lev_spread = per_pattern_spread(model, lev_pi, X[0])
        print(f"Leverage: spread={lev_spread:.4f}, reduction={base_spread/lev_spread:.4f}x")
    except:
        pass

    # CRITICAL TEST: What if we operate in the eigenvector basis?
    # If we could apply a FULL matrix, optimal is Π = H^(-1).
    # The condition of diag(d) * H * diag(d) where d_i = 1/sqrt(H_ii)
    # is bounded by N * cond(H) / cond(diag(H))
    # Since diag(H) ≈ constant, this gives no improvement.
    
    # The ONLY way to get 10x+ with a diagonal is if the Hessian
    # has structure aligned with coordinate axes. Let's check:
    # How much variance do the eigenvectors have across coordinates?
    print(f"\nEigenvector coordinate alignment (top/bottom 3 evals):")
    for idx in [0, 1, 2, -3, -2, -1]:
        ev = evecs_H[:, idx]
        print(f"  eval={evals_H_full[idx]:.4f}: max|v|={np.max(np.abs(ev)):.4f}, "
              f"min|v|={np.min(np.abs(ev)):.4f}, "
              f"sparsity={np.sum(ev**2 > 0.1/N)}/{N}")
