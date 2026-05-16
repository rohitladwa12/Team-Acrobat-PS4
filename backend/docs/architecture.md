# AGAP System Architecture

```mermaid
graph TD
    subgraph Frontend [Scientific Dashboard]
        UI[React/Plotly UI]
        API_Client[Axios Client]
    end

    subgraph Backend [AGAP Research Engine]
        API[FastAPI Server]
        Core[AGAP Core]
        Geom[Geometry Module]
        Rel[Reliability Module]
        Eval[Evaluation Module]
    end

    subgraph Logic [Mathematical Pipeline]
        init[Initialization: Global Covariance & Eigenspectrum]
        infer[Inference: Query-Conditioned Reliability]
        comp[Composition: Spectral Balancing & Clipping]
    end

    UI <--> API_Client
    API_Client <--> API
    API <--> Core
    Core --> Geom
    Core --> Rel
    Core --> Eval
    
    API_Client --> init
    API_Client --> infer
    API_Client --> comp
```

## Data Flow
1. **Centering**: Memories are centered and covariance is computed.
2. **Spectral Analysis**: Eigen-decomposition reveals principal directions and anisotropy.
3. **Adaptive Precision**: For each query, a precision vector is composed from local reliability and global geometric priors.
4. **Retrieval**: The element-wise weighted query descends the modified energy landscape to the target attractor.
