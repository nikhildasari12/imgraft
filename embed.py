"""
imgraft.embed
-------------
CLIP embedding engine.

Supports:
  - ViT-B/32  (fast, good quality — default)
  - ViT-L/14  (slower, higher fidelity)
  - Any model name supported by open_clip

Features:
  - Batch inference with configurable batch size
  - GPU auto-detection
  - Optional embedding cache (saves to .npy) so you don't re-embed on reruns
  - Progress bar via tqdm
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# lazy imports to avoid hard crash if open_clip not installed
_open_clip = None
_tokenizer = None


def _get_open_clip():
    global _open_clip
    if _open_clip is None:
        try:
            import open_clip
            _open_clip = open_clip
        except ImportError as e:
            raise ImportError(
                "open-clip-torch is required.\n"
                "Install with: pip install open-clip-torch"
            ) from e
    return _open_clip


SUPPORTED_MODELS = {
    "ViT-B/32": ("ViT-B-32", "openai"),
    "ViT-L/14": ("ViT-L-14", "openai"),
    "ViT-B/16": ("ViT-B-16", "openai"),
    "ViT-H/14": ("ViT-H-14", "laion2b_s32b_b79k"),
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


class CLIPEmbedder:
    """
    Embeds images using CLIP and returns L2-normalised feature vectors.

    Parameters
    ----------
    model : str
        CLIP model name. One of: 'ViT-B/32', 'ViT-L/14', 'ViT-B/16', 'ViT-H/14'.
    device : str
        'auto' (default) — uses CUDA if available, else CPU.
    batch_size : int
        Number of images per forward pass.
    cache_dir : str, optional
        Directory to cache embeddings as .npy files. Skips re-embedding on reruns.
    """

    def __init__(
        self,
        model: str = "ViT-B/32",
        device: str = "auto",
        batch_size: int = 64,
        cache_dir: Optional[str] = None,
    ):
        open_clip = _get_open_clip()

        if model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model '{model}'. Choose from: {list(SUPPORTED_MODELS)}"
            )

        arch, pretrained = SUPPORTED_MODELS[model]
        self.model_name = model
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else device
        )
        self.batch_size = batch_size
        self.cache_dir  = Path(cache_dir) if cache_dir else None

        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained
        )
        self._model = self._model.to(self.device).eval()

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────

    def embed_dir(self, image_dir: str | Path) -> tuple[np.ndarray, list[Path]]:
        """
        Embed all images in a directory.

        Returns
        -------
        embeddings : np.ndarray  shape (N, D), float32, L2-normalised
        paths      : list[Path]  corresponding image paths (same order)
        """
        image_dir = Path(image_dir)
        paths = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No supported images found in {image_dir}")

        # check cache
        if self.cache_dir:
            cached_emb, cached_paths = self._load_cache(image_dir, paths)
            if cached_emb is not None:
                return cached_emb, cached_paths

        embeddings = self._embed_paths(paths)

        if self.cache_dir:
            self._save_cache(image_dir, paths, embeddings)

        return embeddings, paths

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Embed a list of PIL images. Returns (N, D) float32 array."""
        return self._embed_pil_batch(images)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """
        Embed text prompts with CLIP. Returns (N, D) float32 L2-normalised.
        Used by the text-query curation strategy.
        """
        open_clip = _get_open_clip()
        tokenizer = open_clip.get_tokenizer(SUPPORTED_MODELS[self.model_name][0])
        tokens = tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy()

    @property
    def embedding_dim(self) -> int:
        dims = {"ViT-B/32": 512, "ViT-L/14": 768, "ViT-B/16": 512, "ViT-H/14": 1024}
        return dims[self.model_name]

    # ── Internal ────────────────────────────────────────────────────────────

    def _embed_paths(self, paths: list[Path]) -> np.ndarray:
        all_embeddings = []
        batches = [paths[i:i + self.batch_size] for i in range(0, len(paths), self.batch_size)]

        for batch_paths in tqdm(batches, desc=f"Embedding [{self.model_name}]", unit="batch"):
            pil_images = []
            for p in batch_paths:
                try:
                    pil_images.append(Image.open(p).convert("RGB"))
                except Exception:
                    # replace unreadable image with a blank
                    pil_images.append(Image.new("RGB", (224, 224), color=0))

            batch_emb = self._embed_pil_batch(pil_images)
            all_embeddings.append(batch_emb)

        return np.vstack(all_embeddings)

    def _embed_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
        tensors = torch.stack([self._preprocess(img) for img in images]).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(tensors)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy()

    # ── Cache helpers ────────────────────────────────────────────────────────

    def _cache_key(self, image_dir: Path, paths: list[Path]) -> str:
        """Hash of: model name + sorted filenames + mtimes."""
        content = self.model_name + str(image_dir)
        for p in paths:
            content += p.name + str(p.stat().st_mtime)
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def _cache_path(self, image_dir: Path, paths: list[Path]) -> Path:
        key = self._cache_key(image_dir, paths)
        return self.cache_dir / f"embeddings_{key}.npy"  # type: ignore[operator]

    def _save_cache(self, image_dir: Path, paths: list[Path], embeddings: np.ndarray):
        cp = self._cache_path(image_dir, paths)
        np.save(str(cp), embeddings)
        # save path list alongside
        cp.with_suffix(".txt").write_text(
            "\n".join(str(p) for p in paths), encoding="utf-8"
        )

    def _load_cache(
        self, image_dir: Path, paths: list[Path]
    ) -> tuple[Optional[np.ndarray], Optional[list[Path]]]:
        cp = self._cache_path(image_dir, paths)
        if cp.exists() and cp.with_suffix(".txt").exists():
            embeddings = np.load(str(cp))
            cached_paths = [
                Path(line) for line in
                cp.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
            ]
            return embeddings, cached_paths
        return None, None
