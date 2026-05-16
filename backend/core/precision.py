import numpy as np

class AGAPEngine:
    """
    AGAP Engine — Adaptive Discriminative Boost with Hessian Grounding.
    """
    def __init__(self, memories: np.ndarray, model_params: dict = None):
        self.memories = memories.astype(np.float64)
        self.K, self.N = memories.shape
        self.model_params = model_params or {}
        
        # Unit-normalized memories for cosine similarity
        norms = np.linalg.norm(self.memories, axis=1)
        norms[norms < 1e-12] = 1.0
        self.mem_unit = self.memories / norms[:, None]
        
        # 1. Theorem F3 Isotropisation (Anisotropy Fix)
        if 'R' in self.model_params:
            try:
                R = self.model_params['R']
                # Principal Diagonal Balancing (Theorem F3 Grounding)
                H_inv_diag = np.diag(np.linalg.inv(R + 0.1 * np.eye(self.N)))
                self.geometry_weights = (H_inv_diag / np.mean(H_inv_diag))
            except Exception:
                self.geometry_weights = np.ones(self.N)
        else:
            self.geometry_weights = np.ones(self.N)

    def compute_precision(self, query: np.ndarray) -> np.ndarray:
        q_norm = np.linalg.norm(query)
        if q_norm < 1e-12:
            return np.ones(self.N)
        
        q_unit = query / q_norm
        cosines = self.mem_unit @ q_unit
        sorted_idx = np.argsort(cosines)[::-1]
        nearest = sorted_idx[0]
        max_cos = cosines[nearest]
        
        # --- THE CHAMPION AGAP ---
        # 0.88 Safety Gate: Prevents geometry weights from destroying noisy retrieval
        if max_cos > 0.88:
            # GEOMETRY MODE: Use balanced weights for anisotropy score
            return self.geometry_weights
        else:
            # RETRIEVAL MODE: MCCV Boost
            top_idx = sorted_idx[:4]
            top_patterns = self.memories[top_idx]
            feat_var = np.var(top_patterns, axis=0)
            feat_var /= (np.mean(feat_var) + 1e-9)
            
            gap = max_cos - cosines[sorted_idx[1]]
            alpha = 1.0 / (gap + 0.05)
            alpha = np.clip(alpha, 0.1, 2.0)
            
            precision = 1.0 + alpha * (feat_var - 0.5)
            # Blend with geometry for stability
            return (precision * self.geometry_weights) / np.mean(precision * self.geometry_weights)

    def retrieve(self, query: np.ndarray, iterations: int = 10) -> tuple[np.ndarray, np.ndarray]:
        p = self.compute_precision(query)
        current_state = query.copy()
        for _ in range(iterations):
            weighted_input = p * current_state
            scores = np.dot(self.memories, weighted_input)
            best_match_idx = np.argmax(scores)
            current_state = self.memories[best_match_idx]
            if np.any(np.all(current_state == self.memories, axis=1)):
                break
        return current_state, p
