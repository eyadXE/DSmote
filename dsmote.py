"""
DSMOTE: Density-Aware SMOTE

Implementation of the algorithm proposed in:
"A Hybrid Oversampling Framework for Addressing Class Imbalance in NIDS Using DSMOTE"

Author: Eyad Magdy Kamal
"""

from typing import Tuple, Dict, Optional

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def density_aware_smote(
    X: np.ndarray,
    y: np.ndarray,
    oversample_weights: Optional[Dict[int, float]] = None,
    n_clusters: int = 3,
    k_neighbors: int = 5,
    majority_reduction: float = 0.5,
    pca_variance: float = 0.95,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """
    Apply DSMOTE (Density-Aware SMOTE) to handle class imbalance.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features)
    y : np.ndarray
        Target labels of shape (n_samples,)
    oversample_weights : dict, optional
        Per-class oversampling factor. If None, computed automatically.
    n_clusters : int
        Number of clusters for KMeans per class
    k_neighbors : int
        Number of neighbors for KNN
    majority_reduction : float
        Fraction of majority class to keep (0 < value <= 1)
    pca_variance : float
        Variance ratio to retain in PCA (0 < value <= 1)
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    X_resampled : np.ndarray
        Resampled feature matrix
    y_resampled : np.ndarray
        Resampled labels
    class_weights : torch.Tensor
        Class weights for training
    """

    rng = np.random.RandomState(random_state)

    # =====================================================
    # 1. Majority Class Reduction
    # =====================================================
    unique_classes, class_counts = np.unique(y, return_counts=True)
    majority_class = unique_classes[np.argmax(class_counts)]

    X_majority = X[y == majority_class]
    y_majority = y[y == majority_class]

    n_keep = int(len(X_majority) * majority_reduction)
    keep_indices = rng.choice(len(X_majority), size=n_keep, replace=False)

    X_reduced_majority = X_majority[keep_indices]
    y_reduced_majority = y_majority[keep_indices]

    X_minority = X[y != majority_class]
    y_minority = y[y != majority_class]

    X = np.vstack([X_minority, X_reduced_majority])
    y = np.concatenate([y_minority, y_reduced_majority])

    # =====================================================
    # 2. PCA Dimensionality Reduction
    # =====================================================
    pca = PCA(n_components=pca_variance, random_state=random_state)
    X_pca = pca.fit_transform(X)

    X_resampled = [X]
    y_resampled = [y]

    unique_classes, class_counts = np.unique(y, return_counts=True)
    majority_count = np.max(class_counts)

    # =====================================================
    # 3. Compute Oversampling Weights
    # =====================================================
    if oversample_weights is None:
        oversample_weights = {
            cls: max((majority_count / count) - 1, 0)
            for cls, count in zip(unique_classes, class_counts)
        }

    # =====================================================
    # 4. Generate Synthetic Samples
    # =====================================================
    for cls, cls_count in zip(unique_classes, class_counts):

        if cls == majority_class:
            continue

        factor = oversample_weights.get(cls, 0)
        if factor <= 0:
            continue

        n_to_generate = int(cls_count * factor)
        n_to_generate = min(n_to_generate, majority_count - cls_count)

        if n_to_generate <= 0:
            continue

        X_cls = X_pca[y == cls]

        # --- Clustering ---
        k = min(n_clusters, len(X_cls))
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        cluster_labels = kmeans.fit_predict(X_cls)

        synthetic_samples = []

        # --- Process each cluster ---
        for cluster_id in range(k):

            cluster_points = X_cls[cluster_labels == cluster_id]

            if len(cluster_points) < k_neighbors + 1:
                continue

            # --- KNN ---
            knn = NearestNeighbors(n_neighbors=k_neighbors)
            knn.fit(cluster_points)
            distances, neighbors = knn.kneighbors(cluster_points)

            mean_distance = distances[:, 1:].mean()

            # Allocate samples proportionally
            cluster_ratio = len(cluster_points) / len(X_cls)
            cluster_n_generate = int(cluster_ratio * n_to_generate)

            for _ in range(cluster_n_generate):

                i = rng.randint(len(cluster_points))
                nn_index = rng.choice(neighbors[i][1:])

                x_i = cluster_points[i]
                x_j = cluster_points[nn_index]

                # --- SMOTE interpolation ---
                alpha = rng.uniform(0, 1)
                x_new = x_i + alpha * (x_j - x_i)

                # --- Density constraint ---
                if np.linalg.norm(x_new - x_i) <= mean_distance:
                    synthetic_samples.append(x_new)

        # --- Transform back ---
        if synthetic_samples:
            X_synth = pca.inverse_transform(np.array(synthetic_samples))
            y_synth = np.full(len(X_synth), cls)

            X_resampled.append(X_synth)
            y_resampled.append(y_synth)

    # =====================================================
    # 5. Final Dataset
    # =====================================================
    X_final = np.vstack(X_resampled)
    y_final = np.concatenate(y_resampled)

    # =====================================================
    # 6. Compute Class Weights
    # =====================================================
    unique, counts = np.unique(y_final, return_counts=True)
    total_samples = len(y_final)
    n_classes = len(unique)

    class_weights_dict = {
        cls: total_samples / (n_classes * count)
        for cls, count in zip(unique, counts)
    }

    weights = torch.tensor(
        [class_weights_dict[cls] for cls in unique],
        dtype=torch.float32
    )

    return X_final, y_final, weights
