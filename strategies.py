"""
imgraft.strategies
------------------
Three curation strategies for selecting images from clusters.

centroid
  Keeps images closest to each cluster centroid.
  Best for: representative training sets, balanced class sampling.

diversity
  Maximises intra-cluster spread using greedy furthest-point sampling.
  Best for: removing near-duplicates, maximising visual variety.

text_query
  Uses CLIP zero-shot similarity to a text prompt to score and filter images.
  Best for: domain-specific filtering without manual labelling.
  E.g. query="a clear front-facing product photo on white background"

All strategies return a boolean keep mask (N,) over the full dataset.
"""

from __future__ import annotations

import numpy as np


def centroid_strategy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    keep_ratio: float,
) -> np.ndarray:
    """
    Per cluster, keep the top-K images closest to the cluster centroid.
    Noise images (label == -1) are always dropped.

    Parameters
    ----------
    embeddings : (N, D) float32
    labels     : (N,) int  — cluster labels, -1 = noise
    keep_ratio : float     — fraction of non-noise images to keep

    Returns
    -------
    keep_mask : (N,) bool
    """
    keep_mask = np.zeros(len(labels), dtype=bool)
    cluster_ids = sorted(set(labels[labels >= 0].tolist()))
    total_valid = int((labels >= 0).sum())
    target_total = max(1, int(total_valid * keep_ratio))

    # distribute target proportionally by cluster size
    cluster_sizes = {cid: int((labels == cid).sum()) for cid in cluster_ids}
    total_size = sum(cluster_sizes.values())

    for cid in cluster_ids:
        idxs = np.where(labels == cid)[0]
        cluster_embs = embeddings[idxs]

        centroid = cluster_embs.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(cluster_embs - centroid, axis=1)

        # proportional quota for this cluster
        quota = max(1, round(target_total * cluster_sizes[cid] / max(total_size, 1)))
        quota = min(quota, len(idxs))

        closest = np.argsort(dists)[:quota]
        keep_mask[idxs[closest]] = True

    return keep_mask


def diversity_strategy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    keep_ratio: float,
) -> np.ndarray:
    """
    Per cluster, keep images that maximise visual diversity using
    greedy furthest-point sampling. Effectively removes near-duplicates.

    Parameters
    ----------
    embeddings : (N, D) float32
    labels     : (N,) int
    keep_ratio : float

    Returns
    -------
    keep_mask : (N,) bool
    """
    keep_mask = np.zeros(len(labels), dtype=bool)
    cluster_ids = sorted(set(labels[labels >= 0].tolist()))
    total_valid = int((labels >= 0).sum())
    target_total = max(1, int(total_valid * keep_ratio))

    cluster_sizes = {cid: int((labels == cid).sum()) for cid in cluster_ids}
    total_size = sum(cluster_sizes.values())

    for cid in cluster_ids:
        idxs = np.where(labels == cid)[0]
        cluster_embs = embeddings[idxs]

        quota = max(1, round(target_total * cluster_sizes[cid] / max(total_size, 1)))
        quota = min(quota, len(idxs))

        selected = _greedy_furthest_point_sample(cluster_embs, quota)
        keep_mask[idxs[selected]] = True

    return keep_mask


def text_query_strategy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    text_embeddings: np.ndarray,
    keep_ratio: float,
    threshold: float | None = None,
) -> np.ndarray:
    """
    Score every image by cosine similarity to a CLIP text embedding.
    Keeps top-K globally (or those above threshold if provided).
    Noise images can be kept if they score high enough.

    Parameters
    ----------
    embeddings      : (N, D) image embeddings, L2-normalised
    labels          : (N,) cluster labels  (used for context only here)
    text_embeddings : (T, D) text query embeddings, L2-normalised
                      If multiple queries, scores are averaged.
    keep_ratio      : fraction of total images to keep
    threshold       : optional cosine similarity threshold (0-1).
                      If set, overrides keep_ratio.

    Returns
    -------
    keep_mask : (N,) bool
    """
    # cosine similarity (embeddings already L2-normalised)
    # shape: (N, T)
    sims = embeddings @ text_embeddings.T

    # average across multiple text queries
    scores = sims.mean(axis=1)   # (N,)

    if threshold is not None:
        keep_mask = scores >= threshold
    else:
        n_keep = max(1, int(len(scores) * keep_ratio))
        top_k = np.argsort(scores)[::-1][:n_keep]
        keep_mask = np.zeros(len(scores), dtype=bool)
        keep_mask[top_k] = True

    return keep_mask


def drop_noise_only(labels: np.ndarray) -> np.ndarray:
    """
    Minimal strategy: keep everything except HDBSCAN noise (label == -1).
    Useful as a first-pass clean without reducing dataset size much.
    """
    return labels >= 0


# ── Greedy furthest-point sampling ────────────────────────────────────────────

def _greedy_furthest_point_sample(points: np.ndarray, k: int) -> np.ndarray:
    """
    Greedy algorithm: start from centroid-nearest point, then iteratively
    pick the point furthest from all already-selected points.
    O(N * k) — fast enough for per-cluster sizes.
    """
    if k >= len(points):
        return np.arange(len(points))

    centroid = points.mean(axis=0)
    dists_to_centroid = np.linalg.norm(points - centroid, axis=1)
    selected = [int(np.argmin(dists_to_centroid))]

    # min-distance from each point to the selected set
    min_dists = np.linalg.norm(points - points[selected[0]], axis=1).astype(np.float64)

    for _ in range(k - 1):
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        new_dists = np.linalg.norm(points - points[next_idx], axis=1).astype(np.float64)
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[selected[-1]] = 0.0   # don't re-select

    return np.array(selected)
