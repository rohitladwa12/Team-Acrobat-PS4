import numpy as np

def estimate_reliability(query: np.ndarray, attractor: np.ndarray = None, alpha: float = 1.0) -> np.ndarray:
    """
    Softer reliability estimate to prevent over-correction.
    Mixes identity with query magnitude.
    """
    # Soft reliability: identity (0.5) + weighted magnitude (0.5 * |q|)
    # This prevents masked bits from being totally ignored.
    reliability = 0.5 + 0.5 * np.abs(query)
    
    # Clip to standard range
    reliability = np.clip(reliability, 0.5, 1.0)
    
    return reliability

def estimate_local_anchor(query: np.ndarray, memories: np.ndarray) -> np.ndarray:
    """
    Finds the nearest memory pattern (attractor) to the query.
    
    This serves as the 'local geometric anchor' for reliability estimation.
    Uses Cosine Similarity for robust matching.
    
    Args:
        query: Corrupted input.
        memories: All stored patterns (N, D).
        
    Returns:
        The nearest memory pattern (D,).
    """
    # Normalize query and memories for cosine similarity
    q_norm = query / (np.linalg.norm(query) + 1e-9)
    m_norms = memories / (np.linalg.norm(memories, axis=1, keepdims=True) + 1e-9)
    
    # Compute dot products (equivalent to cosine sim after normalization)
    similarities = np.dot(m_norms, q_norm)
    
    # Find index of maximum similarity
    best_idx = np.argmax(similarities)
    
    return memories[best_idx]
