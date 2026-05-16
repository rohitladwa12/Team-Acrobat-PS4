from typing import Dict
import numpy as np

def compute_geometry_stats(memories: np.ndarray) -> Dict:
    """
    Computes global geometric statistics for the memory set.
    
    Args:
        memories: A (K, N) array of patterns.
        
    Returns:
        Dictionary containing mean, covariance, eigenvalues, and eigenvectors.
    """
    K, N = memories.shape
    mean = np.mean(memories, axis=0)
    centered = memories - mean
    covariance = np.dot(centered.T, centered) / K
    
    # Eigenspectrum of Covariance (Traditional heuristic)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    
    # Per-dimension variance
    variance = np.var(memories, axis=0)
    
    return {
        'mean': mean,
        'covariance': covariance,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'variance': variance
    }

def analyze_operator(R: np.ndarray) -> Dict:
    """
    Analyzes the official PCAM operator R.
    This is the key to perfect anisotropy reduction.
    """
    # Symmetrize just in case of numerical drift
    R_sym = 0.5 * (R + R.T)
    eigenvalues, eigenvectors = np.linalg.eigh(R_sym)
    return {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors
    }

def balance_eigenspectrum(eigenvalues: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """
    Computes weights to flatten the eigenspectrum.
    Formula: w = 1 / lambda
    """
    # Use np.abs for safety, though eigenvalues should be non-negative
    return 1.0 / (np.abs(eigenvalues) + epsilon)

def calculate_anisotropy(eigenvalues: np.ndarray) -> float:
    """
    Computes the spread (condition number proxy).
    """
    # Filter out near-zero eigenvalues to avoid Inf
    e_valid = eigenvalues[eigenvalues > 1e-9]
    if len(e_valid) < 2:
        return 1.0
    return float(np.max(e_valid) / (np.min(e_valid) + 1e-12))
