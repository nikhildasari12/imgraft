"""
imgraft CLI
-----------
    imgraft run ./images/ --keep 0.25 --strategy diversity --visualize
    imgraft run ./images/ --strategy text-query --query "clear product photo"
    imgraft run ./images/ --drop-noise --out ./cleaned/
    imgraft info ./images/
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app     = typer.Typer(name="imgraft", help="Semantic image dataset curation via CLIP + HDBSCAN")
console = Console()


@app.command()
def run(
    image_dir: Path = typer.Argument(..., help="Directory of images to curate"),
    out: Path       = typer.Option(Path("./curated"), "--out", "-o", help="Output directory"),
    keep: float     = typer.Option(0.25,  "--keep",     "-k", help="Fraction of images to keep [0-1]"),
    strategy: str   = typer.Option("diversity", "--strategy", "-s",
                                    help="Curation strategy: centroid | diversity | text-query | drop-noise"),
    query: Optional[str] = typer.Option(None, "--query", "-q",
                                         help="Text query for text-query strategy"),
    query_threshold: Optional[float] = typer.Option(None, "--threshold",
                                                      help="Cosine similarity threshold for text-query"),
    model: str      = typer.Option("ViT-B/32", "--model", "-m",
                                    help="CLIP backbone: ViT-B/32 | ViT-L/14 | ViT-B/16 | ViT-H/14"),
    min_cluster_size: int = typer.Option(15, "--min-cluster-size",
                                          help="Minimum images per HDBSCAN cluster"),
    drop_noise: bool      = typer.Option(True,  "--drop-noise/--keep-noise",
                                          help="Always drop HDBSCAN noise images"),
    visualize: bool       = typer.Option(False, "--visualize", "-v",
                                          help="Save interactive HTML and PNG visualizations"),
    png: bool             = typer.Option(False,  "--png",
                                          help="Also save static PNG (requires matplotlib)"),
    cache: Optional[str]  = typer.Option(None, "--cache",
                                          help="Directory to cache embeddings between runs"),
    no_copy: bool         = typer.Option(False, "--no-copy",
                                          help="Create symlinks instead of copying files"),
):
    """
    Curate an image dataset using CLIP embeddings + HDBSCAN clustering.
    """
    from imgraft import Curator

    if strategy == "text-query" and not query:
        console.print("[red]Error:[/red] --query is required when --strategy=text-query")
        raise typer.Exit(1)

    if not image_dir.is_dir():
        console.print(f"[red]Error:[/red] '{image_dir}' is not a directory.")
        raise typer.Exit(1)

    console.print(f"\n[bold]imgraft[/bold] — Semantic Dataset Curation")
    console.print(f"  Model     : [cyan]{model}[/cyan]")
    console.print(f"  Strategy  : [cyan]{strategy}[/cyan]")
    console.print(f"  Keep      : [cyan]{keep*100:.0f}%[/cyan]")
    if query:
        console.print(f"  Query     : [cyan]\"{query}\"[/cyan]")
    console.print(f"  Input     : [cyan]{image_dir}[/cyan]")
    console.print(f"  Output    : [cyan]{out}[/cyan]\n")

    curator = Curator(
        model=model,
        min_cluster_size=min_cluster_size,
        cache_dir=cache,
    )

    result = curator.run(
        image_dir=image_dir,
        keep_ratio=keep,
        strategy=strategy,
        drop_noise=drop_noise,
        query=query,
        query_threshold=query_threshold,
    )

    # save curated images
    result.save(out, copy=not no_copy)

    # visualizations
    if visualize:
        html_path = out / "clusters.html"
        png_path  = (out / "clusters.png") if png else None
        result.plot(output_path=html_path, png_path=png_path)

    # print stats table
    _print_stats(result.stats())


@app.command()
def info(
    image_dir: Path = typer.Argument(..., help="Directory of images to inspect"),
    model: str      = typer.Option("ViT-B/32", "--model", "-m"),
    min_cluster_size: int = typer.Option(15, "--min-cluster-size"),
    cache: Optional[str]  = typer.Option(None, "--cache"),
):
    """
    Embed and cluster a directory without curating — just report cluster stats.
    Useful for understanding dataset structure before committing to a strategy.
    """
    from imgraft import Curator

    if not image_dir.is_dir():
        console.print(f"[red]Error:[/red] '{image_dir}' is not a directory.")
        raise typer.Exit(1)

    curator = Curator(model=model, min_cluster_size=min_cluster_size, cache_dir=cache)
    result  = curator.run(image_dir=image_dir, keep_ratio=1.0, strategy="drop-noise", drop_noise=False)
    cr      = result.cluster_result

    console.print(f"\n[bold]Dataset info[/bold]: {image_dir}")
    console.print(f"  Total images : {len(result.paths)}")
    console.print(f"  Clusters     : {cr.n_clusters}")
    console.print(f"  Noise / OOD  : {cr.n_noise}")

    if cr.cluster_sizes:
        table = Table(title="Cluster breakdown", header_style="bold cyan")
        table.add_column("Cluster ID", justify="right")
        table.add_column("Size", justify="right")
        table.add_column("% of dataset", justify="right")
        N = len(result.paths)
        for cid, size in sorted(cr.cluster_sizes.items()):
            table.add_row(str(cid), str(size), f"{size/N*100:.1f}%")
        console.print(table)


def _print_stats(stats: dict):
    table = Table(title="Curation summary", header_style="bold green")
    table.add_column("Metric", style="dim")
    table.add_column("Value")
    for k, v in stats.items():
        table.add_row(str(k), str(v))
    console.print(table)


if __name__ == "__main__":
    app()
