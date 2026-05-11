"""
imgraft.cluster
---------------
HDBSCAN clustering on CLIP embeddings.

HDBSCAN is ideal for image datasets because:
  - No need to specify number of clusters upfront
  - Handles clusters of varying density / shape
  - Explicitly marks outliers/OOD images as noise (label = -1)
  - Scales well to 100k+ images with UMAP pre-reduction

Pipeline
--------
  embeddings (N, D)
    → optional UMAP reduction to (N, n_components) for speed
    → HDBSCAN clustering
    → ClusterResult with labels, noise mask, per-cluster stats
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClusterResult:
    """Output of HDBSCAN clustering."""
    labels: np.ndarray                     # (N,) int — -1 means noise
    probabilities: np.ndarray              # (N,) float — HDBSCAN soft membership
    n_clusters: int = 0
    n_noise: int = 0
    cluster_sizes: dict[int, int] = field(default_factory=dict)
    umap_coords: np.ndarray | None = None  # (N, 2) if UMAP was run

    @property
    def noise_mask(self) -> np.ndarray:
        """Boolean mask — True where image is noise/OOD."""
        return self.labels == -1

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean mask — True where image belongs to a real cluster."""
        return self.labels >= 0

    def cluster_indices(self, cluster_id: int) -> np.ndarray:
        """Return indices of all images in a given cluster."""
        return np.where(self.labels == cluster_id)[0]

    def all_cluster_ids(self) -> list[int]:
        return sorted(set(self.labels[self.valid_mask].tolist()))


def cluster(
    embeddings: np.ndarray,
    min_cluster_size: int = 15,
    min_samples: int | None = None,
    metric: str = "euclidean",
    umap_reduce: bool = True,
    umap_components: int = 50,
    umap_neighbors: int = 15,
    random_state: int = 42,
) -> ClusterResult:
    """
    Cluster embeddings with HDBSCAN, optionally pre-reducing with UMAP.

    Parameters
    ----------
    embeddings : np.ndarray
        (N, D) float32 L2-normalised CLIP embeddings.
    min_cluster_size : int
        Minimum images per cluster. Smaller → more, smaller clusters.
        Rule of thumb: sqrt(N) is a good starting point.
    min_samples : int, optional
        HDBSCAN min_samples. Defaults to min_cluster_size // 2.
    metric : str
        Distance metric for HDBSCAN. 'euclidean' works well with
        L2-normalised CLIP embeddings (equivalent to cosine distance).
    umap_reduce : bool
        Pre-reduce to umap_components dims before HDBSCAN.
        Strongly recommended for D > 100 (speeds up clustering 5-20x).
    umap_components : int
        UMAP output dimensions used for clustering (not visualisation).
    umap_neighbors : int
        UMAP n_neighbors parameter.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    ClusterResult
    """
    N = len(embeddings)
    if N == 0:
        raise ValueError("No embeddings to cluster.")

    # auto-tune min_cluster_size for small datasets
    min_cluster_size = min(min_cluster_size, max(N // 10, 2))
    if min_samples is None:
        min_samples = max(min_cluster_size // 2, 1)

    # ── UMAP pre-reduction ────────────────────────────────────────────────
    umap_2d = None
    reduced = embeddings

    if umap_reduce and N > 100:
        reduced, umap_2d = _umap_reduce(
            embeddings,
            n_components=min(umap_components, embeddings.shape[1], N - 1),
            n_neighbors=min(umap_neighbors, N - 1),
            random_state=random_state,
        )

    # ── HDBSCAN ──────────────────────────────────────────────────────────
    try:
        import hdbscan as hdbscan_lib
    except ImportError as e:
        raise ImportError(
            "hdbscan is required.\nInstall with: pip install hdbscan"
        ) from e

    clusterer = hdbscan_lib.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        core_dist_n_jobs=-1,         # use all CPU cores
        prediction_data=True,
    )
    clusterer.fit(reduced)

    labels      = clusterer.labels_.astype(np.int32)
    probs       = clusterer.probabilities_.astype(np.float32)
    n_noise     = int((labels == -1).sum())
    cluster_ids = sorted(set(labels[labels >= 0].tolist()))
    n_clusters  = len(cluster_ids)
    cluster_sizes = {cid: int((labels == cid).sum()) for cid in cluster_ids}

    # ── UMAP 2D for visualisation (separate from clustering reduction) ──
    if umap_2d is None and N > 10:
        # run a fresh 2D UMAP on the embeddings for plotting
        _, umap_2d = _umap_reduce(
            embeddings,
            n_components=2,
            n_neighbors=min(15, N - 1),
            random_state=random_state,
        )
    elif umap_2d is not None and umap_2d.shape[1] != 2:
        # we reduced to >2D for clustering — get 2D separately for viz
        _, umap_2d = _umap_reduce(
            embeddings,
            n_components=2,
            n_neighbors=min(15, N - 1),
            random_state=random_state,
        )

    return ClusterResult(
        labels=labels,
        probabilities=probs,
        n_clusters=n_clusters,
        n_noise=n_noise,
        cluster_sizes=cluster_sizes,
        umap_coords=umap_2d,
    )


# ── UMAP helper ───────────────────────────────────────────────────────────────

def _umap_reduce(
    embeddings: np.ndarray,
    n_components: int,
    n_neighbors: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (reduced_embeddings, coords) where coords is always 2D if
    n_components == 2, else it matches n_components.
    """
    try:
        import umap
    except ImportError as e:
        raise ImportError(
            "umap-learn is required.\nInstall with: pip install umap-learn"
        ) from e

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=random_state,
        low_memory=True,
    )
    reduced = reducer.fit_transform(embeddings).astype(np.float32)
    return reduced, reduced
