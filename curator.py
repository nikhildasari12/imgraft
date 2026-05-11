"""
imgraft.curator
---------------
Curator: the primary public interface for imgraft.

Usage
-----
    from imgraft import Curator

    curator = Curator(model="ViT-B/32")

    # run curation on any image folder
    result = curator.run(
        image_dir="./raw_images/",
        keep_ratio=0.25,
        strategy="diversity",
        drop_noise=True,
    )

    result.save("./curated/")
    result.plot("clusters.html")
    print(result.stats())
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np

from imgraft.embed      import CLIPEmbedder
from imgraft.cluster    import cluster, ClusterResult
from imgraft.strategies import (
    centroid_strategy,
    diversity_strategy,
    text_query_strategy,
    drop_noise_only,
)


STRATEGIES = ("centroid", "diversity", "text-query", "drop-noise")


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class CurationResult:
    """
    Output of a Curator.run() call.

    Attributes
    ----------
    paths         : all image paths (N,)
    keep_mask     : boolean mask — True = kept (N,)
    labels        : HDBSCAN cluster labels (N,)
    umap_coords   : 2D UMAP coordinates (N, 2) or None
    embeddings    : CLIP embeddings (N, D)
    cluster_result: raw ClusterResult from HDBSCAN
    strategy      : strategy name used
    model         : CLIP model name used
    """
    paths: list[Path]
    keep_mask: np.ndarray
    labels: np.ndarray
    embeddings: np.ndarray
    cluster_result: ClusterResult
    strategy: str
    model: str
    umap_coords: Optional[np.ndarray] = None

    @property
    def kept_paths(self) -> list[Path]:
        return [p for p, k in zip(self.paths, self.keep_mask) if k]

    @property
    def dropped_paths(self) -> list[Path]:
        return [p for p, k in zip(self.paths, self.keep_mask) if not k]

    def stats(self) -> dict:
        n_total   = len(self.paths)
        n_kept    = int(self.keep_mask.sum())
        n_noise   = self.cluster_result.n_noise
        n_dropped = n_total - n_kept
        return {
            "total":      n_total,
            "kept":       n_kept,
            "dropped":    n_dropped,
            "noise":      n_noise,
            "clusters":   self.cluster_result.n_clusters,
            "keep_ratio": round(n_kept / max(n_total, 1), 4),
            "strategy":   self.strategy,
            "model":      self.model,
        }

    def save(
        self,
        output_dir: Union[str, Path],
        copy: bool = True,
        save_manifest: bool = True,
    ):
        """
        Copy kept images to output_dir and optionally save a JSON manifest.

        Parameters
        ----------
        output_dir    : destination directory
        copy          : if True copies files; if False creates symlinks
        save_manifest : saves manifest.json with metadata per image
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for path in self.kept_paths:
            dest = output_dir / path.name
            if copy:
                shutil.copy2(path, dest)
            else:
                if not dest.exists():
                    dest.symlink_to(path.resolve())

        if save_manifest:
            manifest = []
            for i, path in enumerate(self.paths):
                manifest.append({
                    "filename":   path.name,
                    "path":       str(path),
                    "kept":       bool(self.keep_mask[i]),
                    "cluster_id": int(self.labels[i]),
                    "is_noise":   bool(self.labels[i] == -1),
                })
            manifest_path = output_dir / "manifest.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            print(f"[imgraft] Manifest → {manifest_path}")

        s = self.stats()
        print(f"[imgraft] Saved {s['kept']}/{s['total']} images → {output_dir}")


    def inspect(
        self,
        output_dir = 'cluster_grids/',
        n_per_side: int = 5,
    ):
        """Save a PNG contact sheet per cluster — centroid vs random sample side by side."""
        from imgraft.inspector import cluster_grid
        cluster_grid(
            paths=self.paths,
            embeddings=self.embeddings,
            labels=self.labels,
            output_dir=output_dir,
            n_per_side=n_per_side,
        )

    def export_clusters(
        self,
        output_dir = 'dataset/',
        n_core: int = 50,
        n_diverse: int = 50,
        copy: bool = True,
    ):
        """Export images into cluster_NNN/core/ and cluster_NNN/diverse/ and noise/ folders."""
        from imgraft.inspector import export_by_cluster
        export_by_cluster(
            paths=self.paths,
            embeddings=self.embeddings,
            labels=self.labels,
            output_dir=output_dir,
            n_core=n_core,
            n_diverse=n_diverse,
            copy=copy,
        )

    def plot(
        self,
        output_path: Union[str, Path] = "clusters.html",
        png_path: Optional[Union[str, Path]] = None,
        thumbnail_size: int = 96,
    ):
        """
        Generate visualizations.

        Parameters
        ----------
        output_path    : path for interactive HTML (Plotly)
        png_path       : if provided, also saves a static PNG
        thumbnail_size : hover thumbnail size in HTML
        """
        if self.umap_coords is None:
            print("[imgraft] No UMAP coordinates available — skipping plot.")
            return

        from imgraft.visualize import umap_html, umap_png

        umap_html(
            umap_coords=self.umap_coords,
            labels=self.labels,
            paths=self.paths,
            output_path=output_path,
            keep_mask=self.keep_mask,
            thumbnail_size=thumbnail_size,
        )

        if png_path:
            umap_png(
                umap_coords=self.umap_coords,
                labels=self.labels,
                output_path=png_path,
            )


# ── Curator ───────────────────────────────────────────────────────────────────

class Curator:
    """
    Main entry point for imgraft dataset curation.

    Parameters
    ----------
    model : str
        CLIP backbone — 'ViT-B/32' (fast) or 'ViT-L/14' (accurate).
    device : str
        'auto', 'cpu', 'cuda', 'cuda:0', etc.
    batch_size : int
        Images per CLIP forward pass.
    min_cluster_size : int
        Minimum images per HDBSCAN cluster.
        Auto-tuned for small datasets.
    cache_dir : str, optional
        Directory to cache CLIP embeddings between runs.
    """

    def __init__(
        self,
        model: str = "ViT-B/32",
        device: str = "auto",
        batch_size: int = 64,
        min_cluster_size: int = 15,
        cache_dir: Optional[str] = None,
    ):
        self.embedder = CLIPEmbedder(
            model=model,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        self.min_cluster_size = min_cluster_size

    def run(
        self,
        image_dir: Union[str, Path],
        keep_ratio: float = 0.25,
        strategy: str = "diversity",
        drop_noise: bool = True,
        query: Optional[str] = None,
        query_threshold: Optional[float] = None,
        umap_reduce: bool = True,
    ) -> CurationResult:
        """
        Curate images in a directory.

        Parameters
        ----------
        image_dir       : path to folder of images
        keep_ratio      : fraction of (non-noise) images to keep [0-1]
        strategy        : 'centroid' | 'diversity' | 'text-query' | 'drop-noise'
        drop_noise      : always drop HDBSCAN noise regardless of strategy
        query           : text prompt for 'text-query' strategy
        query_threshold : cosine similarity threshold (overrides keep_ratio
                          when strategy='text-query')
        umap_reduce     : pre-reduce with UMAP before HDBSCAN (recommended)

        Returns
        -------
        CurationResult
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {STRATEGIES}")
        if strategy == "text-query" and not query:
            raise ValueError("strategy='text-query' requires a 'query' string.")

        image_dir = Path(image_dir)
        print(f"[imgraft] Embedding images in {image_dir} with {self.embedder.model_name}...")
        embeddings, paths = self.embedder.embed_dir(image_dir)
        N = len(paths)
        print(f"[imgraft] Embedded {N} images ({embeddings.shape[1]}D)")

        print("[imgraft] Clustering with HDBSCAN...")
        cluster_result = cluster(
            embeddings,
            min_cluster_size=self.min_cluster_size,
            umap_reduce=umap_reduce,
        )
        print(f"[imgraft] Found {cluster_result.n_clusters} clusters, "
              f"{cluster_result.n_noise} noise images")

        labels = cluster_result.labels

        # ── apply strategy ────────────────────────────────────────────────
        if strategy == "centroid":
            keep_mask = centroid_strategy(embeddings, labels, keep_ratio)

        elif strategy == "diversity":
            keep_mask = diversity_strategy(embeddings, labels, keep_ratio)

        elif strategy == "text-query":
            text_emb = self.embedder.embed_text([query])  # type: ignore[arg-type]
            keep_mask = text_query_strategy(
                embeddings, labels, text_emb,
                keep_ratio=keep_ratio,
                threshold=query_threshold,
            )

        elif strategy == "drop-noise":
            keep_mask = drop_noise_only(labels)

        else:
            keep_mask = diversity_strategy(embeddings, labels, keep_ratio)

        # always drop noise images if requested
        if drop_noise and strategy != "drop-noise":
            keep_mask = keep_mask & (labels >= 0)

        n_kept = int(keep_mask.sum())
        print(f"[imgraft] Strategy '{strategy}': keeping {n_kept}/{N} images "
              f"({n_kept/max(N,1)*100:.1f}%)")

        return CurationResult(
            paths=paths,
            keep_mask=keep_mask,
            labels=labels,
            embeddings=embeddings,
            cluster_result=cluster_result,
            strategy=strategy,
            model=self.embedder.model_name,
            umap_coords=cluster_result.umap_coords,
        )
