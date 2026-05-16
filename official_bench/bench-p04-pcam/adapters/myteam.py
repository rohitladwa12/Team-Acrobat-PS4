from adapter import Adapter
import numpy as np
from core.precision import AGAPEngine

class Engine(Adapter):
    """
    Official AGAP Precision Agent for ANVIL P04.
    Implements Adaptive Geometry-Aligned Precision.
    """
    
    def __init__(self, stored_patterns: np.ndarray, model_params: dict):
        """
        stored_patterns : ndarray (K, N) — the K patterns already stored
        model_params    : dict with frozen system parameters (R, eta, beta, ...)
        """
        self.model_params = model_params
        # Initialize our research core with the competition patterns and parameters
        self.engine = AGAPEngine(stored_patterns, model_params)
        self.N = stored_patterns.shape[1] 
        
    def predict_precision(self, corrupted_query):
        """
        The core agent logic.
        
        corrupted_query : a 64-dim vector (the noisy input)
        returns         : 64 positive numbers — your precision weights
        """
        # Ensure input is numpy array
        if not isinstance(corrupted_query, np.ndarray):
            corrupted_query = np.array(corrupted_query)
            
        # AGAP logic: combines local reliability, global variance, and geometry.
        precision = self.engine.compute_precision(corrupted_query)
        
        # The harness re-normalizes, but we return a clean vector
        return precision
