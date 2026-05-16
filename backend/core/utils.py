import numpy as np

def normalize_vector(v: np.ndarray, mean_val: float = 1.0) -> np.ndarray:
    """
    Normalizes a vector to have a specific mean.
    Used for precision vectors to keep retrieval dynamics stable.
    """
    return v * (mean_val / (np.mean(v) + 1e-9))

def safe_divide(a, b, epsilon=1e-9):
    """
    Performs division with epsilon stabilization.
    """
    return a / (b + epsilon)

def set_seed(seed: int):
    """
    Ensures deterministic behavior across the system.
    """
    np.random.seed(seed)
