import matplotlib.pyplot as plt
import numpy as np
import os

def plot_eigenvalue_spread(eigenvalues: np.ndarray, save_path: str):
    """
    Plots the eigenspectrum to visualize anisotropy.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(eigenvalues[::-1], marker='o', linestyle='-', color='#2a9d8f')
    plt.yscale('log')
    plt.title("Eigenspectrum of Memory Covariance")
    plt.xlabel("Eigenvalue Rank")
    plt.ylabel("Magnitude (log scale)")
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_precision_heatmap(precision: np.ndarray, save_path: str):
    """
    Plots a heatmap of the precision vector.
    """
    d = len(precision)
    # Reshape into a square-ish grid for visualization if possible
    side = int(np.sqrt(d))
    if side * side == d:
        grid = precision.reshape(side, side)
    else:
        grid = precision.reshape(1, -1)
        
    plt.figure(figsize=(12, 4))
    plt.imshow(grid, cmap='viridis', aspect='auto')
    plt.colorbar(label='Precision Weight')
    plt.title("AGAP Precision Allocation Heatmap")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_retrieval_comparison(original: np.ndarray, corrupted: np.ndarray, retrieved: np.ndarray, save_path: str):
    """
    Visualizes the original vs corrupted vs retrieved patterns.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for ax, data, title in zip(axes, [original, corrupted, retrieved], ["Original", "Corrupted", "Retrieved"]):
        ax.imshow(data.reshape(1, -1), cmap='binary', aspect='auto')
        ax.set_title(title)
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
