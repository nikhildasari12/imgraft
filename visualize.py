"""
imgraft.visualize
-----------------
Two visualization outputs:

1. umap_png   — static UMAP scatter plot saved as PNG (via matplotlib)
2. umap_html  — interactive Plotly scatter where hovering shows the image thumbnail

Both color points by cluster label; noise points shown in grey.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np


# ── Colour palette ────────────────────────────────────────────────────────────

NOISE_COLOR = "#9ca3af"   # grey for noise points

PALETTE = [
    "#e63946", "#2a9d8f", "#e9c46a", "#457b9d", "#f4a261",
    "#6a4c93", "#06d6a0", "#ef476f", "#ffd166", "#118ab2",
    "#d62828", "#023e8a", "#80b918", "#ff6b6b", "#4ecdc4",
    "#45b7d1", "#96ceb4", "#ffeaa7", "#dda0dd", "#98d8c8",
    "#ff9ff3", "#54a0ff", "#5f27cd", "#01aaa5", "#ff9f43",
]


def _cluster_color(label: int) -> str:
    if label < 0:
        return NOISE_COLOR
    return PALETTE[label % len(PALETTE)]


# ── Static PNG ────────────────────────────────────────────────────────────────

def umap_png(
    umap_coords: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
    title: str = "imgraft — UMAP cluster map",
    point_size: int = 8,
    figsize: tuple[int, int] = (14, 10),
    dpi: int = 150,
):
    """
    Save a static UMAP scatter plot as PNG.

    Parameters
    ----------
    umap_coords  : (N, 2) float32 UMAP coordinates
    labels       : (N,) int cluster labels (-1 = noise)
    output_path  : path to save .png
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for PNG output.\n"
            "Install with: pip install matplotlib"
        ) from e

    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    unique_labels = sorted(set(labels.tolist()))
    colors = np.array([_cluster_color(l) for l in labels])

    # plot noise first (behind clusters)
    noise_mask = labels == -1
    if noise_mask.any():
        ax.scatter(
            umap_coords[noise_mask, 0], umap_coords[noise_mask, 1],
            c=NOISE_COLOR, s=point_size * 0.6, alpha=0.25, linewidths=0,
            label="Noise / OOD",
        )

    # plot each cluster
    for cid in [l for l in unique_labels if l >= 0]:
        mask = labels == cid
        ax.scatter(
            umap_coords[mask, 0], umap_coords[mask, 1],
            c=_cluster_color(cid), s=point_size, alpha=0.75,
            linewidths=0, label=f"Cluster {cid}",
        )

    # styling
    ax.set_title(title, color="white", fontsize=14, pad=12)
    ax.set_xlabel("UMAP-1", color="#9ca3af", fontsize=10)
    ax.set_ylabel("UMAP-2", color="#9ca3af", fontsize=10)
    ax.tick_params(colors="#9ca3af")
    for spine in ax.spines.values():
        spine.set_edgecolor("#374151")

    # legend (cap at 20 clusters to avoid clutter)
    n_clusters = len([l for l in unique_labels if l >= 0])
    if n_clusters <= 20:
        ax.legend(
            loc="upper right", fontsize=7,
            facecolor="#1f2937", edgecolor="#374151", labelcolor="white",
            markerscale=1.5, ncol=2 if n_clusters > 10 else 1,
        )
    else:
        ax.text(
            0.98, 0.98, f"{n_clusters} clusters",
            transform=ax.transAxes, color="white", fontsize=9,
            ha="right", va="top",
        )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[imgraft] Saved PNG → {output_path}")


# ── Interactive Plotly HTML ───────────────────────────────────────────────────

def umap_html(
    umap_coords: np.ndarray,
    labels: np.ndarray,
    paths: list[Path],
    output_path: str | Path,
    title: str = "imgraft — Interactive Cluster Explorer",
    thumbnail_size: int = 96,
    keep_mask: np.ndarray | None = None,
):
    """
    Save an interactive Plotly HTML scatter where hovering shows
    the image thumbnail.

    Parameters
    ----------
    umap_coords    : (N, 2) UMAP coordinates
    labels         : (N,) cluster labels
    paths          : list of image paths (same order as embeddings)
    output_path    : path to save .html
    thumbnail_size : pixel size of hover thumbnails
    keep_mask      : optional (N,) bool — kept images shown with full opacity,
                     dropped images shown faded
    """
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError(
            "plotly is required for HTML output.\n"
            "Install with: pip install plotly"
        ) from e

    output_path = Path(output_path)
    N = len(paths)

    if keep_mask is None:
        keep_mask = np.ones(N, dtype=bool)

    # build hover text with base64 thumbnails
    hover_texts = []
    for i, p in enumerate(paths):
        try:
            b64 = _image_to_base64(p, thumbnail_size)
            kept_str = "✓ kept" if keep_mask[i] else "✗ dropped"
            cluster_str = f"Cluster {labels[i]}" if labels[i] >= 0 else "Noise"
            hover_texts.append(
                f"<b>{p.name}</b><br>"
                f"{cluster_str} | {kept_str}<br>"
                f"<img src='data:image/jpeg;base64,{b64}' width='{thumbnail_size}'>"
            )
        except Exception:
            hover_texts.append(f"<b>{p.name}</b><br>Preview unavailable")

    # separate traces per cluster for legend
    unique_labels = sorted(set(labels.tolist()))
    traces = []

    # noise trace
    noise_idx = np.where(labels == -1)[0]
    if len(noise_idx):
        traces.append(go.Scatter(
            x=umap_coords[noise_idx, 0],
            y=umap_coords[noise_idx, 1],
            mode="markers",
            name="Noise / OOD",
            marker=dict(
                color=NOISE_COLOR,
                size=5,
                opacity=np.where(keep_mask[noise_idx], 0.6, 0.15).tolist(),
            ),
            text=[hover_texts[i] for i in noise_idx],
            hoverinfo="text",
            hoverlabel=dict(bgcolor="#1f2937", bordercolor="#374151", font_color="white"),
        ))

    # cluster traces
    for cid in [l for l in unique_labels if l >= 0]:
        idx = np.where(labels == cid)[0]
        opacities = np.where(keep_mask[idx], 0.85, 0.2).tolist()
        traces.append(go.Scatter(
            x=umap_coords[idx, 0],
            y=umap_coords[idx, 1],
            mode="markers",
            name=f"Cluster {cid}",
            marker=dict(
                color=_cluster_color(cid),
                size=7,
                opacity=opacities,
                line=dict(width=0),
            ),
            text=[hover_texts[i] for i in idx],
            hoverinfo="text",
            hoverlabel=dict(bgcolor="#1f2937", bordercolor="#374151", font_color="white"),
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=16)),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="#9ca3af"),
        xaxis=dict(title="UMAP-1", gridcolor="#1f2937", zerolinecolor="#374151"),
        yaxis=dict(title="UMAP-2", gridcolor="#1f2937", zerolinecolor="#374151"),
        legend=dict(
            bgcolor="#1f2937", bordercolor="#374151",
            font=dict(color="white", size=10),
        ),
        hoverlabel=dict(namelength=0),
        hovermode="closest",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn",
        full_html=True,
    )
    print(f"[imgraft] Saved interactive HTML → {output_path}")


# ── Thumbnail helper ──────────────────────────────────────────────────────────

def _image_to_base64(path: Path, size: int) -> str:
    from PIL import Image
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
