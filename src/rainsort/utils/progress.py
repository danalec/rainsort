"""Progress tracking with Rich library."""

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout


class ProgressTracker:
    """Rich-based progress tracking for bookmark processing."""

    def __init__(self, verbose: bool = True):
        # Use ASCII-safe console on Windows
        self.console = Console(force_terminal=False)
        self.verbose = verbose
        self.progress = Progress(
            TextColumn("[bold blue]•[/bold blue]"),  # ASCII bullet instead of spinner
            TextColumn("[bold blue]{task.description}[/bold blue]"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
        )
        self._tasks: dict[str, int] = {}
        self._stats: dict[str, int] = {
            "total": 0,
            "processed": 0,
            "broken": 0,
            "classified": 0,
            "tagged": 0,
            "synced": 0,
            "errors": 0,
        }

    def start(self) -> None:
        """Start progress display."""
        self.progress.start()

    def stop(self) -> None:
        """Stop progress display."""
        self.progress.stop()

    def add_task(
        self,
        name: str,
        total: int,
        description: str = "",
    ) -> None:
        """Add a new task to track."""
        task_id = self.progress.add_task(description or name, total=total)
        self._tasks[name] = task_id
        self._stats["total"] = total

    def update(self, task_name: str, advance: int = 1, description: Optional[str] = None) -> None:
        """Update task progress."""
        if task_name in self._tasks:
            task_id = self._tasks[task_name]
            self.progress.update(
                task_id,
                advance=advance,
                description=description,
            )

    def complete_task(self, task_name: str) -> None:
        """Mark task as complete."""
        if task_name in self._tasks:
            task_id = self._tasks[task_name]
            self.progress.update(task_id, completed=self.progress.tasks[task_id].total)

    def update_stats(
        self,
        processed: int = 0,
        broken: int = 0,
        classified: int = 0,
        tagged: int = 0,
        synced: int = 0,
        errors: int = 0,
    ) -> None:
        """Update statistics counters."""
        self._stats["processed"] += processed
        self._stats["broken"] += broken
        self._stats["classified"] += classified
        self._stats["tagged"] += tagged
        self._stats["synced"] += synced
        self._stats["errors"] += errors

    def print_summary(self) -> None:
        """Print final summary."""
        self.progress.stop()

        table = Table(title="Processing Summary", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Count", style="green")
        table.add_column("Percentage", style="yellow")

        total = self._stats["total"] or 1
        for key, value in self._stats.items():
            if key == "total":
                pct = "100%"
            elif key == "errors":
                pct = f"{value / total * 100:.1f}%"
            else:
                pct = f"{value / total * 100:.1f}%"
            table.add_row(key.replace("_", " ").title(), str(value), pct)

        self.console.print(table)

    def print_error(self, message: str) -> None:
        """Print error message."""
        self.console.print(f"[red bold]ERROR:[/red bold] {message}")
        self._stats["errors"] += 1

    def print_warning(self, message: str) -> None:
        """Print warning message."""
        self.console.print(f"[yellow bold]WARNING:[/yellow bold] {message}")

    def print_info(self, message: str) -> None:
        """Print info message."""
        if self.verbose:
            self.console.print(f"[blue]INFO:[/blue] {message}")

    def print_success(self, message: str) -> None:
        """Print success message."""
        self.console.print(f"[green bold]SUCCESS:[/green bold] {message}")

    def print_panel(self, title: str, content: str) -> None:
        """Print a panel with content."""
        self.console.print(Panel(content, title=title, border_style="blue"))

    def create_live_dashboard(self) -> Layout:
        """Create a live dashboard layout."""
        layout = Layout()

        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=3),
        )

        return layout

    def update_dashboard(self, layout: Layout) -> None:
        """Update dashboard content."""
        # Header
        header_table = Table(show_header=False, box=None)
        header_table.add_column("col1", style="bold blue")
        header_table.add_row("Rainsort - Processing Dashboard")
        layout["header"].update(header_table)

        # Body - stats table
        body_table = Table(show_header=True, box=None)
        body_table.add_column("Phase", style="cyan")
        body_table.add_column("Status", style="green")
        body_table.add_column("Count", justify="right")

        phases = [
            ("Ingestion", "Complete", self._stats["total"]),
            ("Metadata Extraction", "In Progress", self._stats["processed"]),
            ("Classification", "Pending", self._stats["classified"]),
            ("Tagging", "Pending", self._stats["tagged"]),
            ("Sync", "Pending", self._stats["synced"]),
        ]

        for phase, status, count in phases:
            body_table.add_row(phase, status, str(count))

        layout["body"].update(body_table)

        # Footer
        footer_table = Table(show_header=False, box=None)
        footer_table.add_column("col1", style="bold red")
        footer_table.add_row(f"Errors: {self._stats['errors']}")
        layout["footer"].update(footer_table)


def create_progress_report(
    cache_stats: dict,
    output_path: Path,
    format: str = "html",
) -> None:
    """Create a progress report file."""
    if format == "html":
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Rainsort Progress Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .progress {{ background: #e0e0e0; border-radius: 5px; }}
        .progress-bar {{ background: #27ae60; height: 20px; border-radius: 5px; }}
    </style>
</head>
<body>
    <h1>Rainsort Progress Report</h1>
    <p>Generated: {cache_stats.get('generated_at', 'N/A')}</p>

    <h2>Cache Statistics</h2>
    <table>
        <tr><th>Metric</th><th>Count</th></tr>
        <tr><td>Total Bookmarks Cached</td><td>{cache_stats.get('total_bookmarks_cached', 0)}</td></tr>
        <tr><td>Processed</td><td>{cache_stats.get('processed', 0)}</td></tr>
        <tr><td>Synced</td><td>{cache_stats.get('synced', 0)}</td></tr>
        <tr><td>Metadata Cached</td><td>{cache_stats.get('metadata_cached', 0)}</td></tr>
    </table>
</body>
</html>
"""
        output_path.write_text(html_content, encoding="utf-8")
    else:
        # JSON format
        import json
        output_path.write_text(json.dumps(cache_stats, indent=2), encoding="utf-8")