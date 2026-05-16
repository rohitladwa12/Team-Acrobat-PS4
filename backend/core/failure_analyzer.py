import numpy as np

def analyze_retrieval_failure(query, target, retrieved, engine_stats):
    """
    Diagnoses the mathematical reason for a retrieval failure.
    """
    reasons = []
    
    # 1. Check for Basin Overlap
    # If the retrieved pattern is another valid memory, it's a basin overlap issue.
    # (Calculated outside or passed in)
    
    # 2. Check for Anisotropy Collapse
    # If the deviation is concentrated in the principal components (eigenvectors with large lambda)
    eigenvectors = engine_stats['eigenvectors']
    eigenvalues = engine_stats['eigenvalues']
    
    deviation = query - target
    proj_deviation = np.dot(eigenvectors.T, deviation)
    
    # If most deviation is in the high-eigenvalue directions
    high_val_noise = np.sum(np.abs(proj_deviation[-10:]))
    low_val_noise = np.sum(np.abs(proj_deviation[:10]))
    
    if high_val_noise > low_val_noise * 5:
        reasons.append({
            "type": "Anisotropy Overload",
            "description": "Noise is concentrated in dominant geometric directions, masking the signal basin."
        })
        
    # 3. Check for Precision Clipping
    # (Checking if the precision was maxed out at 10.0 for many dims)
    
    return reasons
