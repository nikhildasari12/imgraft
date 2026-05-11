"""
Basic unit tests for imgraft.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest

from imgraft.cluster    import cluster, ClusterResult
from imgraft.strategies import (
    centroid_strategy,
    diversity_strategy,
    text_query_strategy,
    drop_noise_only,
)
from imgraft.embed import CLIPEmbedder


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_embeddings():
    """200 random L2-normalised 512-dim embeddings."""
    rng  = np.random.default_rng(42)
    embs = rng.standard_normal((200, 512)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    return embs


@pytest.fixture
def fake_labels():
    """200 labels: 4 clusters of 40 + 40 noise."""
    labels = np.array(
        [0] * 40 + [1] * 40 + [2] * 40 + [3] * 40 + [-1] * 40,
        dtype=np.int32,
    )
    return labels


# ── Cluster tests ─────────────────────────────────────────────────────────────

class TestCluster:
    def test_returns_cluster_result(self, fake_embeddings):
        result = cluster(fake_embeddings, min_cluster_size=10, umap_reduce=False)
        assert isinstance(result, ClusterResult)

    def test_labels_shape(self, fake_embeddings):
        result = cluster(fake_embeddings, min_cluster_size=10, umap_reduce=False)
        assert result.labels.shape == (len(fake_embeddings),)

    def test_noise_label_is_minus_one(self, fake_embeddings):
        result = cluster(fake_embeddings, min_cluster_size=10, umap_reduce=False)
        assert set(result.labels[result.noise_mask]) == {-1}

    def test_n_clusters_consistent(self, fake_embeddings):
        result = cluster(fake_embeddings, min_cluster_size=10, umap_reduce=False)
        assert result.n_clusters == len(result.cluster_sizes)

    def test_empty_input_raises(self):
        with pytest.raises(ValueError):
            cluster(np.zeros((0, 512), dtype=np.float32))


# ── Strategy tests ────────────────────────────────────────────────────────────

class TestStrategies:
    def test_centroid_keep_ratio(self, fake_embeddings, fake_labels):
        mask = centroid_strategy(fake_embeddings, fake_labels, keep_ratio=0.5)
        assert mask.dtype == bool
        assert mask.shape == (200,)
        n_valid = int((fake_labels >= 0).sum())
        n_kept  = int(mask.sum())
        # should be roughly 50% of non-noise images
        assert abs(n_kept - n_valid * 0.5) <= n_valid * 0.15

    def test_diversity_keep_ratio(self, fake_embeddings, fake_labels):
        mask = diversity_strategy(fake_embeddings, fake_labels, keep_ratio=0.25)
        assert mask.dtype == bool
        n_kept = int(mask.sum())
        assert n_kept > 0

    def test_diversity_no_noise_selected_unless_allowed(self, fake_embeddings, fake_labels):
        mask = diversity_strategy(fake_embeddings, fake_labels, keep_ratio=0.5)
        # noise indices 160-199 should NOT be selected by diversity strategy
        noise_idxs = np.where(fake_labels == -1)[0]
        assert not mask[noise_idxs].any()

    def test_drop_noise_removes_all_noise(self, fake_labels):
        mask = drop_noise_only(fake_labels)
        noise_idxs = np.where(fake_labels == -1)[0]
        assert not mask[noise_idxs].any()
        valid_idxs = np.where(fake_labels >= 0)[0]
        assert mask[valid_idxs].all()

    def test_text_query_returns_correct_shape(self, fake_embeddings, fake_labels):
        # fake text embedding (same dim as image)
        text_emb = np.random.default_rng(0).standard_normal((1, 512)).astype(np.float32)
        text_emb /= np.linalg.norm(text_emb, axis=1, keepdims=True)
        mask = text_query_strategy(
            fake_embeddings, fake_labels, text_emb, keep_ratio=0.3
        )
        assert mask.shape == (200,)
        assert int(mask.sum()) == int(200 * 0.3)

    def test_text_query_threshold(self, fake_embeddings, fake_labels):
        text_emb = np.random.default_rng(0).standard_normal((1, 512)).astype(np.float32)
        text_emb /= np.linalg.norm(text_emb, axis=1, keepdims=True)
        mask = text_query_strategy(
            fake_embeddings, fake_labels, text_emb,
            keep_ratio=0.5, threshold=0.0   # all sims > 0 (roughly)
        )
        assert mask.sum() > 0


# ── Embedder unit tests (no CLIP model loaded) ────────────────────────────────

class TestCLIPEmbedder:
    def test_unsupported_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            CLIPEmbedder(model="not-a-real-model")

    def test_embedding_dim_property(self):
        # just check the property returns correct int without loading model
        emb = object.__new__(CLIPEmbedder)
        emb.model_name = "ViT-B/32"
        assert emb.embedding_dim == 512

        emb.model_name = "ViT-L/14"
        assert emb.embedding_dim == 768
