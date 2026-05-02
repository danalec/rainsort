"""Main CLI entry point for Rainsort."""

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from rainsort.ingestion.csv_loader import CSVLoader
from rainsort.ingestion.url_analyzer import analyze_urls
from rainsort.embedding.encoder import encode_bookmarks_batch, EmbeddingEncoder
from rainsort.embedding.classifier import classify_bookmarks_batch
from rainsort.tagging.generator import generate_tags_batch
from rainsort.sync.sync_manager import sync_bookmarks_to_api
from rainsort.sync.raindrop_api import create_api_client
from rainsort.utils.config import Settings, get_settings, save_settings_template
from rainsort.utils.cache import CacheManager
from rainsort.utils.progress import ProgressTracker

app = typer.Typer(
    name="rainsort",
    help="Intelligent bookmark organization system for raindrop.io",
)
console = Console()


@app.command()
def run(
    input_file: Path = typer.Argument(
        ...,
        help="Path to CSV file exported from raindrop.io",
        exists=True,
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to config.yaml file",
    ),
    output: Path = typer.Option(
        Path("output"),
        "--output",
        "-o",
        help="Output directory for reports",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--apply",
        help="Dry run mode (preview changes without applying)",
    ),
    sample: int = typer.Option(
        0,
        "--sample",
        "-s",
        help="Process only a sample of N bookmarks for testing",
    ),
    batch_size: int = typer.Option(
        1000,
        "--batch-size",
        "-b",
        help="Batch size for processing",
    ),
    skip_analysis: bool = typer.Option(
        False,
        "--skip-analysis",
        help="Skip URL metadata extraction step",
    ),
    verbose: bool = typer.Option(
        True,
        "--verbose/--quiet",
        help="Verbose output",
    ),
):
    """Run the full bookmark organization pipeline."""
    # Load settings
    settings = get_settings(config) if config else Settings()
    settings.dry_run = dry_run
    settings.verbose = verbose
    settings.batch_size = batch_size

    # Initialize components
    output.mkdir(parents=True, exist_ok=True)
    cache = CacheManager(settings.cache_dir, settings.cache_expire_days)
    progress = ProgressTracker(verbose)

    console.print("[bold blue]Rainsort[/bold blue]")
    console.print(f"[dim]Input: {input_file}[/dim]")
    console.print(f"[dim]Mode: {'Dry Run' if dry_run else 'Live Sync'}[/dim]")

    # Load bookmarks
    console.print("\n[bold]Phase 1: Loading bookmarks[/bold]")
    loader = CSVLoader(input_file, batch_size, cache)
    df = loader.load()

    # Get sample or full
    if sample > 0:
        console.print(f"[yellow]Processing sample of {sample} bookmarks[/yellow]")
        df = loader.sample(sample)

    stats = loader.get_stats()
    console.print(f"[green]Loaded {stats['total']} bookmarks[/green]")
    console.print(f"[dim]Folders: {stats['folders']}, Has tags: {stats['has_tags']}[/dim]")

    # Parse into batches (use sampled df if sample was requested)
    if sample > 0:
        batches = list(loader.parse_bookmarks(df))
        all_bookmarks = [bm for bm in batches]
    else:
        batches = list(loader.parse_bookmarks_batch())
        all_bookmarks = [bm for batch in batches for bm in batch.bookmarks]

    # Phase 2: URL Analysis (optional)
    if not skip_analysis:
        console.print("\n[bold]Phase 2: Extracting URL metadata[/bold]")
        progress.start()
        progress.add_task("metadata", len(all_bookmarks), "Analyzing URLs...")

        # Run async analysis in single event loop
        async def _analyze_all():
            analyzed = await analyze_urls(all_bookmarks[:batch_size], settings, progress)
            # For large datasets, analyze in chunks
            for i in range(batch_size, len(all_bookmarks), batch_size):
                chunk = all_bookmarks[i:i + batch_size]
                analyzed_chunk = await analyze_urls(chunk, settings, progress)
                analyzed.extend(analyzed_chunk)
            return analyzed

        analyzed = asyncio.run(_analyze_all())

        progress.stop()
        broken_count = len([bm for bm in analyzed if bm.is_broken])
        console.print(f"[green]Metadata extracted for {len(analyzed) - broken_count} bookmarks[/green]")
        console.print(f"[yellow]{broken_count} broken URLs detected[/yellow]")
        all_bookmarks = analyzed
    else:
        console.print("[yellow]Skipping URL analysis[/yellow]")

    # Phase 3: Embedding
    console.print("\n[bold]Phase 3: Generating embeddings[/bold]")
    progress.start()
    progress.add_task("embedding", len(all_bookmarks), "Encoding bookmarks...")
    all_bookmarks, encoder = encode_bookmarks_batch(all_bookmarks, settings, progress)
    progress.stop()
    console.print(f"[green]Embeddings generated[/green]")

    # Phase 4: Classification
    console.print("\n[bold]Phase 4: Classifying bookmarks[/bold]")
    progress.start()
    progress.add_task("classification", len(all_bookmarks), "Classifying...")
    all_bookmarks = classify_bookmarks_batch(all_bookmarks, settings, progress, encoder)
    progress.stop()

    classified_count = len([bm for bm in all_bookmarks if bm.is_classified])
    console.print(f"[green]{classified_count} bookmarks classified[/green]")

    # Phase 5: Tag Generation
    console.print("\n[bold]Phase 5: Generating tags[/bold]")
    progress.start()
    progress.add_task("tagging", len(all_bookmarks), "Generating tags...")
    all_bookmarks = generate_tags_batch(all_bookmarks, settings, progress)
    progress.stop()

    tagged_count = len([bm for bm in all_bookmarks if bm.suggested_tags])
    console.print(f"[green]{tagged_count} bookmarks tagged[/green]")

    # Phase 6: Sync (if not dry run and token provided)
    if not dry_run and settings.raindrop_api_token:
        console.print("\n[bold]Phase 6: Syncing to Raindrop.io[/bold]")
        results = asyncio.run(
            sync_bookmarks_to_api(all_bookmarks, settings.raindrop_api_token, settings, cache, progress)
        )
    else:
        console.print("\n[yellow]Skipping sync (dry run or no API token)[/yellow]")

    # Generate reports
    console.print("\n[bold]Generating reports[/bold]")

    # Preview report
    from rainsort.sync.sync_manager import SyncManager
    from rainsort.sync.raindrop_api import RaindropClient

    # Create a dummy client for preview
    preview_output = output / "preview_report.html"
    if dry_run:
        sync_mgr = SyncManager(RaindropClient("dummy"), settings, cache, progress)
        sync_mgr.export_preview_report(all_bookmarks, preview_output)

    # Stats report
    cache.export_progress_report(output / "progress_report.json")

    # Final summary
    console.print("\n[bold green]Processing Complete![/bold green]")
    progress.print_summary()

    if dry_run:
        console.print(f"\n[cyan]Preview report saved to: {preview_output}[/cyan]")
        console.print("[yellow]Run with --apply and valid API token to sync changes[/yellow]")
    else:
        console.print("\n[cyan]Check output directory for detailed reports[/cyan]")


@app.command()
def ingest(
    input_file: Path = typer.Argument(..., exists=True),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
):
    """Load and analyze CSV structure without processing."""
    loader = CSVLoader(input_file)
    df = loader.load()
    stats = loader.get_stats()

    console.print("\n[bold]CSV Statistics[/bold]")
    from rich.table import Table
    table = Table(title="Bookmark Overview")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    for key, value in stats.items():
        if key != "folder_distribution":
            table.add_row(key.replace("_", " ").title(), str(value))

    console.print(table)

    # Folder distribution
    if "folder_distribution" in stats:
        console.print("\n[bold]Folder Distribution[/bold]")
        folder_table = Table(title="Top Folders")
        folder_table.add_column("Folder", style="cyan")
        folder_table.add_column("Count", style="green")

        for folder, count in sorted(
            stats["folder_distribution"].items(),
            key=lambda x: x[1],
            reverse=True,
        )[:20]:
            folder_table.add_row(folder or "Unsorted", str(count))

        console.print(folder_table)

    # Export sample if requested
    if output:
        loader.export_sample(output, 1000)


@app.command()
def analyze(
    input_file: Path = typer.Argument(..., exists=True),
    sample: int = typer.Option(100, "--sample", "-s"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Analyze URLs and extract metadata (testing mode)."""
    settings = get_settings(config) if config else Settings()
    loader = CSVLoader(input_file)

    console.print(f"[blue]Analyzing sample of {sample} bookmarks[/blue]")
    df = loader.sample(sample)

    bookmarks = list(loader.parse_bookmarks(df))
    progress = ProgressTracker(True)

    progress.start()
    analyzed = asyncio.run(analyze_urls(bookmarks, settings, progress))
    progress.stop()

    # Show results
    from rich.table import Table
    table = Table(title="URL Analysis Results")
    table.add_column("URL", style="cyan", max_width=40)
    table.add_column("Status", style="green")
    table.add_column("Title", style="blue", max_width=30)

    for bm in analyzed[:20]:
        status = "[red]BROKEN[/red]" if bm.is_broken else "[green]OK[/green]"
        title = bm.metadata.title[:30] if bm.metadata and bm.metadata.title else bm.title[:30]
        table.add_row(bm.url[:40], status, title)

    console.print(table)

    broken = len([bm for bm in analyzed if bm.is_broken])
    console.print(f"\n[yellow]{broken} broken URLs[/yellow]")
    console.print(f"[green]{len(analyzed) - broken} successful[/green]")


@app.command()
def classify(
    input_file: Path = typer.Argument(..., exists=True),
    sample: int = typer.Option(500, "--sample", "-s"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Classify bookmarks and show distribution (testing mode)."""
    settings = get_settings(config) if config else Settings()
    loader = CSVLoader(input_file)

    console.print(f"[blue]Classifying sample of {sample} bookmarks[/blue]")
    df = loader.sample(sample)

    bookmarks = list(loader.parse_bookmarks(df))
    progress = ProgressTracker(True)

    # Encode
    progress.start()
    progress.add_task("embedding", len(bookmarks))
    bookmarks, encoder = encode_bookmarks_batch(bookmarks, settings, progress)
    progress.complete_task("embedding")

    # Classify
    progress.add_task("classification", len(bookmarks))
    bookmarks = classify_bookmarks_batch(bookmarks, settings, progress, encoder)
    progress.complete_task("classification")

    # Tags
    bookmarks = generate_tags_batch(bookmarks, settings, progress)
    progress.stop()

    # Show classification results
    from rainsort.embedding.classifier import BookmarkClassifier
    classifier = BookmarkClassifier(settings)
    classifier.print_classification_summary(bookmarks)

    # Show tag results
    from rainsort.tagging.generator import TagGenerator
    tagger = TagGenerator(settings)
    tagger.print_tag_summary(bookmarks)


@app.command()
def sync(
    input_file: Path = typer.Argument(..., exists=True),
    api_token: str = typer.Option(
        ...,
        "--token",
        "-t",
        help="Raindrop.io API token (or set BOOKMARK_ORG_RAINDROP_API_TOKEN env var)",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    dry_run: bool = typer.Option(True, "--dry-run/--apply"),
    limit: int = typer.Option(0, "--limit", "-l", help="Limit number of bookmarks to sync"),
):
    """Sync classified bookmarks to Raindrop.io API."""
    settings = get_settings(config) if config else Settings()
    settings.raindrop_api_token = api_token
    settings.dry_run = dry_run

    # Load pre-processed bookmarks from cache
    cache = CacheManager(settings.cache_dir)
    loader = CSVLoader(input_file, cache=cache)

    df = loader.load()
    if limit > 0:
        df = df.head(limit)

    bookmarks = list(loader.parse_bookmarks(df))
    progress = ProgressTracker(True)

    console.print(f"[blue]Syncing {len(bookmarks)} bookmarks[/blue]")
    console.print(f"[dim]Mode: {'Dry Run' if dry_run else 'Live'}[/dim]")

    results = asyncio.run(
        sync_bookmarks_to_api(bookmarks, api_token, settings, cache, progress)
    )

    console.print(f"\n[green]Sync complete[/green]")


@app.command()
def report(
    cache_dir: Path = typer.Option(Path("data/cache"), "--cache", "-c"),
    output: Path = typer.Option(Path("output"), "--output", "-o"),
):
    """Generate progress reports from cache."""
    cache = CacheManager(cache_dir)
    stats = cache.get_stats()

    console.print("\n[bold]Cache Statistics[/bold]")
    from rich.table import Table
    table = Table(title="Processing Progress")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    for key, value in stats.items():
        table.add_row(key.replace("_", " ").title(), str(value))

    console.print(table)

    # Export reports
    output.mkdir(parents=True, exist_ok=True)
    cache.export_progress_report(output / "progress_report.json")
    console.print(f"\n[green]Report saved to {output / 'progress_report.json'}[/green]")


@app.command()
def config(
    output: Path = typer.Option(Path("config.yaml"), "--output", "-o"),
):
    """Generate a configuration template file."""
    save_settings_template(output)
    console.print(f"[green]Configuration template saved to {output}[/green]")
    console.print("[dim]Edit the file and customize settings[/dim]")


@app.command()
def broken(
    input_file: Path = typer.Argument(..., exists=True),
    output: Path = typer.Option(Path("broken_urls.csv"), "--output", "-o"),
):
    """Report broken URLs from previous analysis."""
    cache = CacheManager(Path("data/cache"))
    loader = CSVLoader(input_file, cache=cache)

    df = loader.load()
    bookmarks = list(loader.parse_bookmarks(df))

    broken_urls = []
    for bm in bookmarks:
        cached = cache.load_bookmark(bm.id)
        if cached and cached.is_broken:
            broken_urls.append({
                "id": cached.id,
                "url": cached.url,
                "title": cached.title,
                "error": cached.metadata.error if cached.metadata else "Unknown",
            })

    if broken_urls:
        import polars as pl
        broken_df = pl.from_dicts(broken_urls)
        broken_df.write_csv(output)
        console.print(f"[yellow]Found {len(broken_urls)} broken URLs[/yellow]")
        console.print(f"[green]Saved to {output}[/green]")
    else:
        console.print("[green]No broken URLs found[/green]")
        console.print("[dim]Run 'analyze' command first to detect broken URLs[/dim]")


@app.command()
def clear_cache(
    cache_dir: Path = typer.Option(Path("data/cache"), "--cache", "-c"),
    confirm: bool = typer.Option(False, "--confirm", "-y"),
):
    """Clear the processing cache."""
    if not confirm:
        console.print("[yellow]Use --confirm to actually clear the cache[/yellow]")
        return

    cache = CacheManager(cache_dir)
    cache.clear_all()
    console.print(f"[green]Cache cleared[/green]")


if __name__ == "__main__":
    app()