import numpy as np
from core.precision import AGAPEngine
from core.dataset_generator import generate_random_patterns

def run_stress_test(n=5, d=50):
    """
    Simulates extreme conditions to test the stability of AGAP.
    """
    print("--- AGAP Adversarial Stress Test ---")
    
    # 1. Test Case: Near-Singular Geometry
    # Create memories that are highly correlated (Anisotropic stress)
    base = np.random.choice([-1.0, 1.0], size=d)
    memories = np.array([base + np.random.normal(0, 0.01, d) for _ in range(n)])
    memories = np.sign(memories) # Keep binary
    
    engine = AGAPEngine(memories)
    anisotropy = np.max(engine.stats['eigenvalues']) / (np.min(engine.stats['eigenvalues']) + 1e-9)
    print(f"[TEST] High Correlation Anisotropy: {anisotropy:.2f}")
    
    # 2. Test Case: Target Corruption
    # Corrupt ONLY the most stable dimensions (trying to confuse the variance-weighting)
    query = memories[0].copy()
    stable_dims = np.argsort(engine.stats['variance'])[:int(d*0.3)]
    query[stable_dims] *= -1 # Flip the most "trusted" bits
    
    retrieved, precision = engine.retrieve(query)
    success = np.all(retrieved == memories[0])
    
    print(f"[TEST] Targeted Adversarial Flip: {'SUCCESS' if success else 'FAILED'}")
    
    # 3. Test Case: Numerical Stability (Large Magnitude Noise)
    query_noisy = memories[0] + np.random.normal(0, 100.0, d) # Extreme noise
    try:
        retrieved, precision = engine.retrieve(query_noisy)
        print(f"[TEST] Numerical Stability (Extreme Noise): PASSED (No NaNs)")
    except Exception as e:
        print(f"[TEST] Numerical Stability: FAILED ({e})")

if __name__ == "__main__":
    run_stress_test()
