"""Sync manager for orchestrating API updates."""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import json
from rich.console import Console
from rich.table import Table

from rainsort.models.bookmark import Bookmark
from rainsort.models.collection import Collection
from rainsort.sync.raindrop_api import RaindropClient, create_api_client
from rainsort.utils.cache import CacheManager
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker


class SyncManager:
    """Orchestrate syncing bookmarks to Raindrop.io."""

    def __init__(
        self,
        client: RaindropClient,
        settings: Settings,
        cache: Optional[CacheManager] = None,
        progress: Optional[ProgressTracker] = None,
    ):
        self.client = client
        self.settings = settings
        self.cache = cache
        self.progress = progress
        self.console = Console()
        self._sync_log: list[dict] = []
        self._dry_run = settings.dry_run

    async def sync_bookmark(
        self,
        bookmark: Bookmark,
        create_collections: bool = True,
    ) -> dict:
        """Sync a single bookmark to API."""
        if self._dry_run:
            return self._dry_run_sync(bookmark)

        # Determine target collection
        collection_id = bookmark.suggested_collection_id
        if collection_id is None and bookmark.suggested_collection:
            # Find or create collection
            if create_collections:
                collection = await self.client.find_or_create_collection(
                    bookmark.suggested_collection
                )
                collection_id = collection.id
            else:
                collection_id = self.client.get_cached_collection_id(
                    bookmark.suggested_collection
                )

        # Prepare update
        updates = {}
        if collection_id is not None:
            updates["collection_id"] = collection_id

        if bookmark.suggested_tags:
            updates["tags"] = bookmark.suggested_tags

        if bookmark.is_broken:
            updates["broken"] = True

        if not updates:
            return {"status": "no_changes", "id": bookmark.id}

        # Perform update
        try:
            result = await self.client.update_bookmark(
                bookmark_id=bookmark.id,
                collection_id=updates.get("collection_id"),
                tags=updates.get("tags"),
                broken=updates.get("broken"),
            )

            # Log the sync
            log_entry = {
                "id": bookmark.id,
                "timestamp": datetime.now().isoformat(),
                "updates": updates,
                "status": "success",
            }
            self._sync_log.append(log_entry)

            # Update bookmark state
            bookmark.needs_sync = False

            # Cache the sync
            if self.cache:
                self.cache.save_bookmark(bookmark)

            return {"status": "success", "id": bookmark.id, "updates": updates}

        except httpx.HTTPStatusError as e:
            # Handle HTTP errors with proper status code detection
            if e.response.status_code == 404:
                status = "not_found"
                display_error = "Bookmark does not exist in Raindrop.io"
            elif e.response.status_code == 401:
                status = "auth_error"
                display_error = "API token invalid or expired"
            elif e.response.status_code == 403:
                status = "forbidden"
                display_error = "Access denied to this bookmark"
            elif e.response.status_code >= 500:
                status = "server_error"
                display_error = f"Server error ({e.response.status_code})"
            else:
                status = "http_error"
                display_error = f"HTTP error {e.response.status_code}: {e.response.text[:100]}"

            log_entry = {
                "id": bookmark.id,
                "timestamp": datetime.now().isoformat(),
                "error": display_error,
                "status": status,
                "status_code": e.response.status_code,
            }
            self._sync_log.append(log_entry)
            return {"status": status, "id": bookmark.id, "error": display_error}

        except httpx.RequestError as e:
            # Network-level errors (connection, timeout, etc.)
            log_entry = {
                "id": bookmark.id,
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "status": "network_error",
            }
            self._sync_log.append(log_entry)
            return {"status": "network_error", "id": bookmark.id, "error": str(e)}

        except Exception as e:
            # Unexpected errors
            log_entry = {
                "id": bookmark.id,
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "status": "error",
            }
            self._sync_log.append(log_entry)
            return {"status": "error", "id": bookmark.id, "error": str(e)}

    def _dry_run_sync(self, bookmark: Bookmark) -> dict:
        """Simulate sync without API call."""
        updates = {}
        if bookmark.suggested_collection_id is not None:
            updates["collection_id"] = bookmark.suggested_collection_id
            updates["collection_name"] = bookmark.suggested_collection

        if bookmark.suggested_tags:
            updates["tags"] = bookmark.suggested_tags

        if bookmark.is_broken:
            updates["broken"] = True

        return {"status": "dry_run", "id": bookmark.id, "updates": updates}

    async def sync_batch(
        self,
        bookmarks: list[Bookmark],
        create_collections: bool = True,
    ) -> list[dict]:
        """Sync a batch of bookmarks."""
        if self.progress:
            self.progress.add_task("sync", len(bookmarks), "Syncing to API...")

        results = []
        for bookmark in bookmarks:
            # Only sync if bookmark has actual changes
            if bookmark.has_actual_changes():
                result = await self.sync_bookmark(bookmark, create_collections)
                results.append(result)

                if self.progress:
                    self.progress.update("sync", 1)
                    if result["status"] == "success":
                        self.progress.update_stats(synced=1)
                    elif result["status"] == "error":
                        self.progress.update_stats(errors=1)

        if self.progress:
            self.progress.complete_task("sync")

        return results

    async def sync_all(
        self,
        bookmarks: list[Bookmark],
        batch_size: int = 100,
        create_collections: bool = True,
    ) -> list[dict]:
        """Sync all bookmarks in batches."""
        all_results = []
        total = len(bookmarks)

        # Filter bookmarks that have actual changes to sync
        # Only sync if suggested differs from current (collection, tags, or broken status)
        to_sync = [
            bm
            for bm in bookmarks
            if bm.has_actual_changes()
        ]

        skipped_count = total - len(to_sync)
        self.console.print(f"[blue]Syncing {len(to_sync)} of {total} bookmarks[/blue]")
        if skipped_count > 0:
            self.console.print(f"[green]Skipping {skipped_count} bookmarks with no changes[/green]")

        if not to_sync:
            self.console.print("[green]No bookmarks need syncing - all are already organized[/green]")
            return []

        # Process in batches
        for i in range(0, len(to_sync), batch_size):
            batch = to_sync[i:i + batch_size]
            results = await self.sync_batch(batch, create_collections)
            all_results.extend(results)

            # Progress update
            if self._dry_run:
                self.console.print(f"[dim]Processed {i + len(batch)}/{len(to_sync)} (dry run)[/dim]")
            else:
                self.console.print(f"[dim]Synced {i + len(batch)}/{len(to_sync)}[/dim]")

        return all_results

    def get_sync_stats(self) -> dict:
        """Get statistics from sync log."""
        success_count = sum(1 for e in self._sync_log if e["status"] == "success")
        error_count = sum(1 for e in self._sync_log if e["status"] == "error")
        not_found_count = sum(1 for e in self._sync_log if e["status"] == "not_found")
        no_changes_count = sum(1 for e in self._sync_log if e["status"] == "no_changes")
        auth_error_count = sum(1 for e in self._sync_log if e["status"] == "auth_error")
        network_error_count = sum(1 for e in self._sync_log if e["status"] == "network_error")
        server_error_count = sum(1 for e in self._sync_log if e["status"] == "server_error")

        # Collection distribution
        collection_counts = {}
        for entry in self._sync_log:
            if entry["status"] == "success" and "updates" in entry:
                coll_id = entry["updates"].get("collection_id")
                if coll_id:
                    collection_counts[coll_id] = collection_counts.get(coll_id, 0) + 1

        return {
            "total_synced": len(self._sync_log),
            "successful": success_count,
            "errors": error_count,
            "not_found": not_found_count,
            "no_changes": no_changes_count,
            "auth_errors": auth_error_count,
            "network_errors": network_error_count,
            "server_errors": server_error_count,
            "success_rate": success_count / len(self._sync_log) if self._sync_log else 0,
            "collection_distribution": collection_counts,
            "dry_run": self._dry_run,
        }

    def print_sync_summary(self) -> None:
        """Print sync summary."""
        stats = self.get_sync_stats()

        table = Table(title="Sync Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Mode", "Dry Run" if self._dry_run else "Live")
        table.add_row("Total Synced", str(stats["total_synced"]))
        table.add_row("Successful", str(stats["successful"]))
        table.add_row("Not Found", str(stats["not_found"]))
        table.add_row("No Changes", str(stats["no_changes"]))
        if stats["auth_errors"] > 0:
            table.add_row("Auth Errors", str(stats["auth_errors"]))
        if stats["network_errors"] > 0:
            table.add_row("Network Errors", str(stats["network_errors"]))
        if stats["server_errors"] > 0:
            table.add_row("Server Errors", str(stats["server_errors"]))
        table.add_row("Other Errors", str(stats["errors"]))
        if stats["total_synced"] > 0:
            effective_total = stats["total_synced"] - stats["not_found"]
            if effective_total > 0:
                table.add_row("Success Rate", f"{stats['successful'] / effective_total:.1%}")
            else:
                table.add_row("Success Rate", "N/A")

        self.console.print(table)

    def export_sync_log(self, output_path: Path) -> None:
        """Export sync log to file."""
        log_data = {
            "generated_at": datetime.now().isoformat(),
            "dry_run": self._dry_run,
            "stats": self.get_sync_stats(),
            "entries": self._sync_log,
        }
        output_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
        self.console.print(f"[green]Exported sync log to {output_path}[/green]")

    def prepare_update_preview(
        self,
        bookmarks: list[Bookmark],
    ) -> list[dict]:
        """Prepare preview of all updates (for dry run review)."""
        preview = []
        for bookmark in bookmarks:
            entry = {
                "id": bookmark.id,
                "url": bookmark.url,
                "title": bookmark.title[:50],
                "current_folder": bookmark.folder,
                "new_collection": bookmark.suggested_collection,
                "current_tags": bookmark.tags[:5],
                "new_tags": bookmark.suggested_tags,
                "broken": bookmark.is_broken,
            }
            preview.append(entry)
        return preview

    def export_preview_report(
        self,
        bookmarks: list[Bookmark],
        output_path: Path,
    ) -> None:
        """Export preview report as HTML."""
        preview = self.prepare_update_preview(bookmarks)

        html_content = """<!DOCTYPE html>
<html>
<head>
    <title>Bookmark Sync Preview</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #2c3e50; }
        table { border-collapse: collapse; width: 100%; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #3498db; color: white; }
        tr:nth-child(even) { background-color: #f2f2f2; }
        .broken { background-color: #ffebee; }
    </style>
</head>
<body>
    <h1>Bookmark Sync Preview</h1>
    <p>Generated: """ + datetime.now().isoformat() + """</p>
    <p>Total bookmarks: """ + str(len(preview)) + """</p>

    <table>
        <tr>
            <th>ID</th>
            <th>Title</th>
            <th>Current Folder</th>
            <th>New Collection</th>
            <th>New Tags</th>
            <th>Status</th>
        </tr>
"""

        for entry in preview:
            row_class = "broken" if entry["broken"] else ""
            html_content += f"""
        <tr class="{row_class}">
            <td>{entry['id']}</td>
            <td>{entry['title']}</td>
            <td>{entry['current_folder'] or 'Unsorted'}</td>
            <td>{entry['new_collection'] or 'uncategorized'}</td>
            <td>{', '.join(entry['new_tags'] or [])}</td>
            <td>{'BROKEN' if entry['broken'] else 'OK'}</td>
        </tr>
"""

        html_content += """
    </table>
</body>
</html>
"""
        output_path.write_text(html_content, encoding="utf-8")
        self.console.print(f"[green]Exported preview report to {output_path}[/green]")


async def sync_bookmarks_to_api(
    bookmarks: list[Bookmark],
    api_token: str,
    settings: Settings,
    cache: Optional[CacheManager] = None,
    progress: Optional[ProgressTracker] = None,
) -> list[dict]:
    """Convenience function to sync bookmarks."""
    client = await create_api_client(api_token, settings, progress)
    sync_manager = SyncManager(client, settings, cache, progress)

    try:
        results = await sync_manager.sync_all(bookmarks)
        sync_manager.print_sync_summary()
        return results
    finally:
        await client.__aexit__(None, None, None)