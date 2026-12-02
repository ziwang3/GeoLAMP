"""Global / local point selection for the GeoLAMP dual encoders.

* Global encoder (GE): farthest point sampling (FPS) over the full point cloud,
  for domain-wide coverage (inlet, outlet, boundary).
* Local encoder (LE): covariance-based sampling (CBS) over the points FPS did
  not select. For each point the k-NN covariance eigenvalues
  ``l_1 <= ... <= l_d`` give an isotropy score ``l_1 / sum(l)``, and the ``M``
  highest-scoring points are kept. This densifies pore and channel interiors.

This matches the preprocessing used to build the released datasets
(``np.random.seed(42)`` before looping over sequences, ``M = 2048`` per encoder,
``k = 20``).
"""
from __future__ import annotations

import numpy as np


def farthest_point_sampling_2d(points: np.ndarray, M: int) -> np.ndarray:
    """Greedy max-min FPS. The start index comes from ``np.random`` (seed it outside)."""
    N = points.shape[0]
    sampled_indices = np.zeros(M, dtype=int)
    distances = np.ones(N) * 1e10

    farthest = np.random.randint(0, N)
    for i in range(M):
        sampled_indices[i] = farthest
        centroid = points[farthest].reshape(1, -1)
        dist = np.sum((points - centroid) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = np.argmax(distances)

    return sampled_indices


def curvature_sampling_2d(points: np.ndarray, M: int, k: int = 20) -> np.ndarray:
    """Covariance-based sampling: indices of the ``M`` most isotropic neighbourhoods."""
    from sklearn.neighbors import NearestNeighbors

    N = points.shape[0]
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(N)
    for i in range(N):
        neighbors = points[indices[i][1:]]  # exclude self
        eigvals = np.sort(np.linalg.eigvalsh(np.cov(neighbors.T)))
        scores[i] = eigvals[0] / (eigvals.sum() + 1e-8)

    return np.argsort(scores)[-M:]


def select_global_local(points: np.ndarray, M: int = 2048, k: int = 20):
    """Return ``(fps_idx, cbs_idx)``, two disjoint index arrays into ``points``.

    CBS is run only on the points FPS did not pick. If fewer than ``M`` points
    remain, all remaining points are ranked and returned.
    """
    N = points.shape[0]
    fps_idx = farthest_point_sampling_2d(points, M)
    remaining_mask = np.ones(N, dtype=bool)
    remaining_mask[fps_idx] = False
    remaining_idx = np.where(remaining_mask)[0]
    local = curvature_sampling_2d(points[remaining_idx], min(M, len(remaining_idx)), k=k)
    return fps_idx, remaining_idx[local]
