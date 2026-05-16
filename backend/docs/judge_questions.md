# Judge Q&A Preparation: AGAP

## 1. Why use $1/\sqrt{\lambda}$ instead of $1/\lambda$ for spectral balancing?
**Answer:** While $1/\lambda$ provides theoretical "perfect" whitening, it is extremely sensitive to small eigenvalues (noise floors), leading to numerical instability and explosive precision values. The square root version provides a smoother "damping" effect that balances the geometry without making the system hyper-sensitive to low-variance noise dimensions.

## 2. How do you handle cases where the nearest attractor estimation is wrong?
**Answer:** AGAP uses a "soft" reliability estimation. Even if the initial attractor estimate is slightly off, the precision vector still suppresses the most extreme deviations. As retrieval progresses, the query moves closer to the true attractor, and the precision can be re-calculated (adaptive inference-time control) to refine the trajectory.

## 3. Why is anisotropy reduction important for retrieval?
**Answer:** In an anisotropic landscape, the "force" pulling the query towards the attractor is much stronger in some directions than others. This causes the query to oscillate or "slide" along dominant axes rather than moving directly towards the pattern center. By balancing the geometry, we ensure that every bit of information in the pattern contributes equally to the convergence pressure.

## 4. Is the system CPU efficient?
**Answer:** Yes. The heavy geometry computations (eigen-decomposition) are performed only once during initialization ($O(D^3)$). Real-time inference involves simple vector operations ($O(D)$) and a single matrix-vector projection, making it suitable for high-frequency deployment on standard hardware.

## 5. How does AGAP handle adversarial corruption?
**Answer:** Adversarial noise often targets the most "stable" dimensions (low variance) to maximize disruption. AGAP's reliability estimation detects these deviations by comparing them to the local geometric anchor, effectively nullifying the adversarial bits while relying on the remaining consistent features.
