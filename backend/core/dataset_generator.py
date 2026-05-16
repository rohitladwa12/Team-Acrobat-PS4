import numpy as np
from typing import Tuple, List

def generate_random_patterns(n: int, d: int, seed: int = 42) -> np.ndarray:
    """
    Generates N random binary patterns {-1, 1} of dimension D.
    """
    np.random.seed(seed)
    return np.random.choice([-1.0, 1.0], size=(n, d))

def apply_corruption(pattern: np.ndarray, strength: float = 0.2, type: str = "gaussian") -> np.ndarray:
    """
    Applies various types of corruption to a pattern.
    
    Types:
    - 'gaussian': Additive white noise.
    - 'masking': Randomly sets bits to zero.
    - 'flipping': Randomly flips bit signs.
    - 'adversarial': Structured noise targeting specific dimensions.
    """
    corrupted = pattern.copy()
    d = pattern.shape[0]
    
    if type == "gaussian":
        noise = np.random.normal(0, strength, size=d)
        corrupted += noise
    elif type == "masking":
        mask = np.random.random(size=d) > strength
        corrupted *= mask
    elif type == "flipping":
        flip_mask = np.random.random(size=d) < strength
        corrupted[flip_mask] *= -1
    elif type == "adversarial":
        # Adversarial noise: concentrate noise on the most 'stable' dimensions (low variance)
        # to confuse the geometry-aware logic.
        corrupted[:int(d*strength)] += np.random.normal(0, 1.0, size=int(d*strength))
        
    return corrupted

def create_eval_set(memories: np.ndarray, num_queries: int = 100, strength: float = 0.3) -> List[dict]:
    """
    Creates a set of corrupted queries for evaluation.
    """
    n, d = memories.shape
    eval_set = []
    
    for i in range(num_queries):
        # Pick a random memory to corrupt
        idx = np.random.randint(0, n)
        original = memories[idx]
        
        # Apply random corruption type
        ctype = np.random.choice(["gaussian", "masking", "flipping"])
        corrupted = apply_corruption(original, strength, type=ctype)
        
        eval_set.append({
            "original_idx": idx,
            "original": original,
            "corrupted": corrupted,
            "type": ctype,
            "strength": strength
        })
        
    return eval_set
