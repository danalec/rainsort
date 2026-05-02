"""Tag generator for bookmarks."""

import re
from collections import Counter
from typing import Optional

from rich.console import Console

from rainsort.models.bookmark import Bookmark
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker


class TagGenerator:
    """Generate clean, relevant tags for bookmarks."""

    # Technical patterns for programming/tech detection
    TECH_PATTERNS = [
        # Languages
        (r"\b(python|javascript|typescript|rust|go|golang|java|kotlin|swift|ruby|php|perl|c|cpp|c\+\+|rust|scala|clojure|elixir|lua|julia|r)\b", "language"),
        # Frameworks
        (r"\b(react|vue|angular|svelte|next\.?js|node\.?js|express|django|flask|fastapi|rails|spring|laravel|symfony|dotnet|asp)\b", "framework"),
        # DevOps
        (r"\b(docker|kubernetes|k8s|terraform|ansible|jenkins|github|gitlab|ci|cd|pipeline|devops)\b", "devops"),
        # AI/ML
        (r"\b(tensorflow|pytorch|keras|onnx|transformer|gpt|llm|ai|ml|machine.?learning|neural|deep.?learning|huggingface)\b", "ai-ml"),
        # Databases
        (r"\b(postgresql|postgres|mysql|mongodb|redis|sqlite|elasticsearch|cassandra|dynamodb|supabase)\b", "database"),
        # OS
        (r"\b(linux|ubuntu|debian|fedora|centos|redhat|windows|macos|mac|unix|bsd)\b", "os"),
        # Web
        (r"\b(html|css|sass|scss|tailwind|bootstrap|web|frontend|backend|api|rest|graphql|http|websocket)\b", "web"),
        # Security
        (r"\b(security|encryption|tls|ssl|oauth|jwt|auth|password|hash|cryptograph)\b", "security"),
        # Mobile
        (r"\b(android|ios|mobile|app|flutter|react.?native|swiftui|jetpack|compose)\b", "mobile"),
    ]

    # Domain-based tag mapping
    DOMAIN_TAGS = {
        "github.com": "github",
        "youtube.com": "video",
        "vimeo.com": "video",
        "medium.com": "article",
        "substack.com": "article",
        "arxiv.org": "paper",
        "papers.ssrn.com": "paper",
        "reddit.com": "discussion",
        "stackoverflow.com": "qa",
        "quora.com": "qa",
        "wikipedia.org": "reference",
        "twitter.com": "social",
        "x.com": "social",
        "linkedin.com": "professional",
        "spotify.com": "music",
        "soundcloud.com": "music",
        "bandcamp.com": "music",
        "netflix.com": "streaming",
        "twitch.tv": "streaming",
        "discord.com": "community",
        "slack.com": "communication",
    }

    # Content type patterns
    CONTENT_PATTERNS = [
        (r"(tutorial|guide|how.?to|learn|course|training|walkthrough)", "tutorial"),
        (r"(paper|research|arxiv|study|academic|citation)", "research"),
        (r"(documentation|docs|manual|reference|api.?doc)", "documentation"),
        (r"(blog|post|article|news|story)", "article"),
        (r"(tool|utility|software|app|application|service)", "tool"),
        (r"(library|package|module|sdk|framework)", "library"),
        (r"(template|starter|boilerplate|example|sample)", "template"),
        (r"(cheat.?sheet|quick.?reference|tips|tricks)", "reference"),
    ]

    def __init__(
        self,
        settings: Settings,
        progress: Optional[ProgressTracker] = None,
    ):
        self.settings = settings
        self.progress = progress
        self.console = Console()
        self.max_tags = settings.max_tags
        self.blacklist = set(settings.tag_blacklist)

    def generate_tags(
        self,
        bookmark: Bookmark,
        preserve_existing: bool = True,
    ) -> list[str]:
        """Generate tags for a bookmark."""
        tags = []
        seen = set()

        # Preserve valuable existing tags
        if preserve_existing and bookmark.tags:
            clean_existing = [
                t.lower().strip()
                for t in bookmark.tags
                if t.lower() not in self.blacklist and len(t) > 2
            ]
            for tag in clean_existing[:2]:
                if tag not in seen:
                    tags.append(tag)
                    seen.add(tag)

        # Add technical tags
        tech_tags = self._extract_technical_tags(bookmark)
        for tag in tech_tags:
            if tag not in seen and len(tags) < self.max_tags:
                tags.append(tag)
                seen.add(tag)

        # Add domain-based tags
        domain_tags = self._extract_domain_tags(bookmark)
        for tag in domain_tags:
            if tag not in seen and len(tags) < self.max_tags:
                tags.append(tag)
                seen.add(tag)

        # Add content-type tags
        content_tags = self._extract_content_tags(bookmark)
        for tag in content_tags:
            if tag not in seen and len(tags) < self.max_tags:
                tags.append(tag)
                seen.add(tag)

        # Add collection-based tag
        if bookmark.suggested_collection and bookmark.suggested_collection not in seen:
            if len(tags) < self.max_tags:
                tags.append(bookmark.suggested_collection)
                seen.add(bookmark.suggested_collection)

        return tags

    def _extract_technical_tags(self, bookmark: Bookmark) -> list[str]:
        """Extract technical/programming tags."""
        text = f"{bookmark.title} {bookmark.excerpt or ''}"

        tags = []
        for pattern, category in self.TECH_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                tag = match.lower().replace(".", "").replace("+", "p")
                if tag not in tags:
                    tags.append(tag)
                    if len(tags) >= 3:  # Max 3 technical tags
                        break

        return tags

    def _extract_domain_tags(self, bookmark: Bookmark) -> list[str]:
        """Extract tags based on domain."""
        domain_full = bookmark.domain_full or bookmark.domain or ""

        # Check known domains
        for known_domain, tag in self.DOMAIN_TAGS.items():
            if known_domain in domain_full:
                return [tag]

        return []

    def _extract_content_tags(self, bookmark: Bookmark) -> list[str]:
        """Extract content-type tags."""
        text = f"{bookmark.title} {bookmark.excerpt or ''}"

        for pattern, tag in self.CONTENT_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return [tag]

        return []

    def generate_tags_batch(
        self,
        bookmarks: list[Bookmark],
        preserve_existing: bool = True,
    ) -> list[Bookmark]:
        """Generate tags for all bookmarks."""
        if self.progress:
            self.progress.add_task("tagging", len(bookmarks), "Generating tags...")

        for bookmark in bookmarks:
            bookmark.suggested_tags = self.generate_tags(bookmark, preserve_existing)

        if self.progress:
            tagged_count = len([bm for bm in bookmarks if bm.suggested_tags])
            self.progress.update_stats(tagged=tagged_count)
            self.progress.complete_task("tagging")

        return bookmarks

    def get_tag_stats(
        self,
        bookmarks: list[Bookmark],
    ) -> dict:
        """Get statistics about generated tags."""
        all_tags = []
        for bm in bookmarks:
            all_tags.extend(bm.suggested_tags)

        tag_counts = Counter(all_tags)

        return {
            "total_bookmarks": len(bookmarks),
            "bookmarks_with_tags": len([bm for bm in bookmarks if bm.suggested_tags]),
            "unique_tags": len(tag_counts),
            "avg_tags_per_bookmark": len(all_tags) / len(bookmarks) if bookmarks else 0,
            "most_common_tags": dict(tag_counts.most_common(20)),
        }

    def print_tag_summary(
        self,
        bookmarks: list[Bookmark],
    ) -> None:
        """Print tag generation summary."""
        stats = self.get_tag_stats(bookmarks)

        from rich.table import Table

        table = Table(title="Tag Generation Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Total Bookmarks", str(stats["total_bookmarks"]))
        table.add_row("Bookmarks with Tags", str(stats["bookmarks_with_tags"]))
        table.add_row("Unique Tags", str(stats["unique_tags"]))
        table.add_row("Avg Tags/Bookmark", f"{stats['avg_tags_per_bookmark']:.1f}")

        self.console.print(table)

        # Print most common tags
        tag_table = Table(title="Most Common Tags")
        tag_table.add_column("Tag", style="cyan")
        tag_table.add_column("Count", style="green")

        for tag, count in stats["most_common_tags"].items():
            tag_table.add_row(tag, str(count))

        self.console.print(tag_table)

    def deduplicate_tags(
        self,
        bookmarks: list[Bookmark],
    ) -> list[Bookmark]:
        """Remove redundant/duplicate tags across bookmarks."""
        for bookmark in bookmarks:
            # Remove duplicates while preserving order
            unique_tags = []
            seen = set()
            for tag in bookmark.suggested_tags:
                normalized = tag.lower().replace("-", "").replace("_", "")
                if normalized not in seen:
                    unique_tags.append(tag)
                    seen.add(normalized)

            bookmark.suggested_tags = unique_tags[:self.max_tags]

        return bookmarks

    def merge_with_existing(
        self,
        bookmark: Bookmark,
        max_total: int = 8,
    ) -> list[str]:
        """Merge generated tags with existing tags."""
        # Start with new generated tags
        new_tags = bookmark.suggested_tags

        # Add existing clean tags
        existing_clean = [
            t.lower().strip()
            for t in bookmark.tags
            if t.lower() not in self.blacklist and len(t) > 2
        ]

        merged = new_tags.copy()
        seen = set(new_tags)

        for tag in existing_clean:
            if tag not in seen and len(merged) < max_total:
                merged.append(tag)
                seen.add(tag)

        return merged


def generate_tags_batch(
    bookmarks: list[Bookmark],
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
) -> list[Bookmark]:
    """Convenience function to generate tags."""
    generator = TagGenerator(settings, progress)
    tagged = generator.generate_tags_batch(bookmarks)
    return generator.deduplicate_tags(tagged)