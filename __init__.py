"""
imgraft — Semantic image dataset curation using CLIP + HDBSCAN

Quick start
-----------
    from imgraft import Curator

    curator = Curator(model="ViT-B/32")
    result  = curator.run("./raw_images/", keep_ratio=0.25)
    result.save("./curated/")
    result.plot("clusters.html")

CLI
---
    imgraft run ./images/ --keep 0.25 --visualize --out ./curated/
"""

__version__ = "0.1.0"

from imgraft.curator  import Curator, CurationResult
from imgraft.embed    import CLIPEmbedder
from imgraft.inspector import cluster_grid, export_by_cluster

__all__ = ["Curator", "CurationResult", "CLIPEmbedder", "cluster_grid", "export_by_cluster"]
