"""
imgraft.inspect
---------------
Two tools for dataset preparation:

1. cluster_grid()
   Saves a PNG contact sheet for every cluster showing:
   - LEFT  : N images closest to centroid (core / representative)
   - RIGHT : N random images from the cluster (diversity check)
   Noise images get their own separate sheet.

2. export_by_cluster()
   Exports images into a structured folder layout:
     output/
       cluster_0/
         core/        ← centroid-closest images
         diverse/     ← furthest-point sampled images
       cluster_1/
         core/
         diverse/
       ...
       noise/         ← HDBSCAN outliers
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ── Layout constants ──────────────────────────────────────────────────────────

THUMB_W        = 160
THUMB_H        = 120
PADDING        = 8
HEADER_H       = 32
DIVIDER_W      = 4
COLS_PER_SIDE  = 5   # N thumbnails per side (centroid | random)

BG_COLOR       = (15,  17,  23)    # dark background
HEADER_COLOR   = (31,  41,  55)    # slightly lighter header
DIVIDER_COLOR  = (55,  65,  81)    # grey divider
TEXT_COLOR     = (209, 213, 219)   # light grey text
CENTROID_LABEL = (52,  211, 153)   # green  — core/centroid side
RANDOM_LABEL   = (96,  165, 250)   # blue   — random side
NOISE_LABEL    = (156, 163, 175)   # grey   — noise


# ── Public API ────────────────────────────────────────────────────────────────

def cluster_grid(
    paths: list[Path],
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    n_per_side: int = COLS_PER_SIDE,
    thumb_w: int = THUMB_W,
    thumb_h: int = THUMB_H,
):
    """
    Save one PNG grid per cluster + one for noise.

    Each grid has two sides:
      LEFT  — core images (closest to centroid)
      RIGHT — random sample from the cluster

    Parameters
    ----------
    paths      : list of image paths (N,)
    embeddings : (N, D) CLIP embeddings
    labels     : (N,) HDBSCAN cluster labels
    output_dir : folder to save grid PNGs
    n_per_side : number of thumbnails per side
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_ids = sorted(set(labels[labels >= 0].tolist()))

    print(f"[imgraft] Generating cluster grids → {output_dir}")

    # ── per-cluster grids ──
    for cid in cluster_ids:
        idxs = np.where(labels == cid)[0]
        cluster_paths = [paths[i] for i in idxs]
        cluster_embs  = embeddings[idxs]

        core_paths   = _centroid_sample(cluster_paths, cluster_embs, n_per_side)
        random_paths = _random_sample(cluster_paths, n_per_side, exclude=core_paths)

        grid = _make_grid(
            left_paths=core_paths,
            right_paths=random_paths,
            title=f"Cluster {cid}  ({len(idxs)} images)",
            left_label="◆ Core (centroid)",
            right_label="◇ Random sample",
            left_color=CENTROID_LABEL,
            right_color=RANDOM_LABEL,
            thumb_w=thumb_w,
            thumb_h=thumb_h,
        )
        out_path = output_dir / f"cluster_{cid:03d}.png"
        grid.save(out_path)
        print(f"  cluster_{cid:03d}.png  ({len(idxs)} imgs)")

    # ── noise grid ──
    noise_idxs = np.where(labels == -1)[0]
    if len(noise_idxs):
        noise_paths  = [paths[i] for i in noise_idxs]
        left_sample  = _random_sample(noise_paths, n_per_side)
        right_sample = _random_sample(noise_paths, n_per_side, exclude=left_sample)

        grid = _make_grid(
            left_paths=left_sample,
            right_paths=right_sample,
            title=f"Noise / OOD  ({len(noise_idxs)} images)",
            left_label="Sample A",
            right_label="Sample B",
            left_color=NOISE_LABEL,
            right_color=NOISE_LABEL,
            thumb_w=thumb_w,
            thumb_h=thumb_h,
        )
        out_path = output_dir / "noise.png"
        grid.save(out_path)
        print(f"  noise.png  ({len(noise_idxs)} imgs)")

    print(f"[imgraft] Saved {len(cluster_ids) + (1 if len(noise_idxs) else 0)} grids → {output_dir}")


def export_by_cluster(
    paths: list[Path],
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    n_core: int = 50,
    n_diverse: int = 50,
    copy: bool = True,
):
    """
    Export images into structured folders for dataset preparation.

    Output layout:
        output_dir/
          cluster_000/
            core/       ← n_core images closest to centroid
            diverse/    ← n_diverse images via furthest-point sampling
          cluster_001/
            core/
            diverse/
          ...
          noise/        ← all HDBSCAN noise images

    Parameters
    ----------
    paths      : list of image paths (N,)
    embeddings : (N, D) CLIP embeddings
    labels     : (N,) HDBSCAN cluster labels
    output_dir : root export directory
    n_core     : max images in each core/ subfolder
    n_diverse  : max images in each diverse/ subfolder
    copy       : True = copy files, False = symlink
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_ids = sorted(set(labels[labels >= 0].tolist()))
    print(f"[imgraft] Exporting {len(cluster_ids)} clusters → {output_dir}")

    for cid in cluster_ids:
        idxs          = np.where(labels == cid)[0]
        cluster_paths = [paths[i] for i in idxs]
        cluster_embs  = embeddings[idxs]

        core_dir    = output_dir / f"cluster_{cid:03d}" / "core"
        diverse_dir = output_dir / f"cluster_{cid:03d}" / "diverse"
        core_dir.mkdir(parents=True, exist_ok=True)
        diverse_dir.mkdir(parents=True, exist_ok=True)

        # core: centroid-closest
        core_paths = _centroid_sample(cluster_paths, cluster_embs, n_core)
        _copy_or_link(core_paths, core_dir, copy)

        # diverse: furthest-point sampled
        diverse_paths = _furthest_point_sample(cluster_paths, cluster_embs, n_diverse)
        _copy_or_link(diverse_paths, diverse_dir, copy)

        print(f"  cluster_{cid:03d}/  core={len(core_paths)}  diverse={len(diverse_paths)}")

    # noise folder
    noise_idxs = np.where(labels == -1)[0]
    if len(noise_idxs):
        noise_dir = output_dir / "noise"
        noise_dir.mkdir(parents=True, exist_ok=True)
        noise_paths = [paths[i] for i in noise_idxs]
        _copy_or_link(noise_paths, noise_dir, copy)
        print(f"  noise/  ({len(noise_idxs)} images)")

    # save a summary JSON
    _save_export_summary(output_dir, labels, paths, cluster_ids)
    print(f"[imgraft] Export complete → {output_dir}")


# ── Sampling helpers ──────────────────────────────────────────────────────────

def _centroid_sample(
    paths: list[Path],
    embeddings: np.ndarray,
    n: int,
) -> list[Path]:
    """Return up to n paths closest to the cluster centroid."""
    if len(paths) <= n:
        return list(paths)
    centroid = embeddings.mean(axis=0)
    dists    = np.linalg.norm(embeddings - centroid, axis=1)
    idxs     = np.argsort(dists)[:n]
    return [paths[i] for i in idxs]


def _random_sample(
    paths: list[Path],
    n: int,
    exclude: Optional[list[Path]] = None,
) -> list[Path]:
    """Return up to n random paths, excluding any in exclude list."""
    exclude_set = set(exclude) if exclude else set()
    pool = [p for p in paths if p not in exclude_set]
    return random.sample(pool, min(n, len(pool)))


def _furthest_point_sample(
    paths: list[Path],
    embeddings: np.ndarray,
    n: int,
) -> list[Path]:
    """Greedy furthest-point sampling for maximum diversity."""
    if len(paths) <= n:
        return list(paths)

    centroid = embeddings.mean(axis=0)
    selected = [int(np.argmin(np.linalg.norm(embeddings - centroid, axis=1)))]
    min_dists = np.linalg.norm(embeddings - embeddings[selected[0]], axis=1).astype(np.float64)

    while len(selected) < n:
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        new_dists = np.linalg.norm(embeddings - embeddings[next_idx], axis=1).astype(np.float64)
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[next_idx] = 0.0

    return [paths[i] for i in selected]


# ── Grid rendering ────────────────────────────────────────────────────────────

def _make_grid(
    left_paths: list[Path],
    right_paths: list[Path],
    title: str,
    left_label: str,
    right_label: str,
    left_color: tuple,
    right_color: tuple,
    thumb_w: int,
    thumb_h: int,
) -> Image.Image:
    """Render a two-sided contact sheet PNG."""
    n_left  = len(left_paths)
    n_right = len(right_paths)
    n_cols  = max(n_left, n_right, 1)

    total_w = (thumb_w + PADDING) * n_cols * 2 + DIVIDER_W + PADDING * 3
    total_h = HEADER_H * 2 + thumb_h + PADDING * 3

    img  = Image.new("RGB", (total_w, total_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # title bar
    draw.rectangle([0, 0, total_w, HEADER_H], fill=HEADER_COLOR)
    _draw_text(draw, title, (PADDING, HEADER_H // 2), TEXT_COLOR, anchor="lm")

    # section labels
    label_y = HEADER_H + PADDING // 2
    _draw_text(draw, left_label,  (PADDING, label_y + HEADER_H // 2), left_color,  anchor="lm")
    right_label_x = (thumb_w + PADDING) * n_cols + DIVIDER_W + PADDING * 2
    _draw_text(draw, right_label, (right_label_x, label_y + HEADER_H // 2), right_color, anchor="lm")

    # divider
    div_x = (thumb_w + PADDING) * n_cols + PADDING
    draw.rectangle([div_x, HEADER_H, div_x + DIVIDER_W, total_h], fill=DIVIDER_COLOR)

    # paste thumbnails
    thumb_y = HEADER_H * 2 + PADDING
    for col, path in enumerate(left_paths):
        x = PADDING + col * (thumb_w + PADDING)
        _paste_thumb(img, path, x, thumb_y, thumb_w, thumb_h)

    for col, path in enumerate(right_paths):
        x = div_x + DIVIDER_W + PADDING + col * (thumb_w + PADDING)
        _paste_thumb(img, path, x, thumb_y, thumb_w, thumb_h)

    return img


def _paste_thumb(img: Image.Image, path: Path, x: int, y: int, w: int, h: int):
    try:
        thumb = Image.open(path).convert("RGB")
        thumb.thumbnail((w, h), Image.LANCZOS)
        # center-crop to exact size
        tw, th = thumb.size
        paste_x = x + (w - tw) // 2
        paste_y = y + (h - th) // 2
        img.paste(thumb, (paste_x, paste_y))
    except Exception:
        # grey placeholder for unreadable images
        placeholder = Image.new("RGB", (w, h), (55, 65, 81))
        img.paste(placeholder, (x, y))


def _draw_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple,
    color: tuple,
    anchor: str = "lm",
):
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    draw.text(xy, text, fill=color, font=font, anchor=anchor)


# ── File helpers ──────────────────────────────────────────────────────────────

def _copy_or_link(paths: list[Path], dest_dir: Path, copy: bool):
    for p in paths:
        dest = dest_dir / p.name
        if copy:
            shutil.copy2(p, dest)
        else:
            if not dest.exists():
                dest.symlink_to(p.resolve())


def _save_export_summary(
    output_dir: Path,
    labels: np.ndarray,
    paths: list[Path],
    cluster_ids: list[int],
):
    import json
    summary = {
        "total_images": len(paths),
        "n_clusters": len(cluster_ids),
        "n_noise": int((labels == -1).sum()),
        "clusters": {
            str(cid): {
                "size": int((labels == cid).sum()),
                "core_dir": f"cluster_{cid:03d}/core",
                "diverse_dir": f"cluster_{cid:03d}/diverse",
            }
            for cid in cluster_ids
        },
    }
    with open(output_dir / "export_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
