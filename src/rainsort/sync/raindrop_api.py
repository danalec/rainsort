"""Raindrop.io API client."""

import asyncio
from datetime import datetime
from typing import Optional

import httpx
from rich.console import Console

from rainsort.models.bookmark import Bookmark
from rainsort.models.collection import Collection
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker


class RaindropClient:
    """Async Raindrop.io API client with rate limiting."""

    BASE_URL = "https://api.raindrop.io/rest/v1"
    RATE_LIMIT_PER_MINUTE = 120
    MIN_REQUEST_INTERVAL = 60 / RATE_LIMIT_PER_MINUTE  # ~0.5 seconds

    def __init__(
        self,
        api_token: str,
        settings: Optional[Settings] = None,
        progress: Optional[ProgressTracker] = None,
    ):
        self.api_token = api_token
        self.settings = settings or Settings()
        self.progress = progress
        self.console = Console()
        self._client: Optional[httpx.AsyncClient] = None
        self._last_request_time: float = 0
        self._rate_limit_lock = asyncio.Lock()  # Lock for atomic rate limit check+update
        self._collections_cache: dict[int, Collection] = {}
        self._collections_by_title: dict[str, Collection] = {}

    async def __aenter__(self) -> "RaindropClient":
        """Async context manager entry."""
        self._client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {self.api_token}"},
            timeout=30.0,
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()

    async def _rate_limit_wait(self) -> None:
        """Ensure rate limiting compliance with atomic check+update."""
        async with self._rate_limit_lock:
            now = datetime.now().timestamp()
            elapsed = now - self._last_request_time
            if elapsed < self.MIN_REQUEST_INTERVAL:
                await asyncio.sleep(self.MIN_REQUEST_INTERVAL - elapsed)
            self._last_request_time = datetime.now().timestamp()

    async def _request(
        self,
        method: str,
        path: str,
        json_data: Optional[dict] = None,
    ) -> dict:
        """Make rate-limited API request.

        Raises:
            httpx.HTTPStatusError: For HTTP errors (4xx, 5xx)
        """
        await self._rate_limit_wait()

        url = f"{self.BASE_URL}/{path}"
        response = await self._client.request(method, url, json=json_data)

        # Check rate limit headers
        remaining = response.headers.get("X-RateLimit-Remaining")
        if remaining and int(remaining) < 10:
            self.console.print(f"[yellow]Rate limit approaching: {remaining} requests remaining[/yellow]")

        if response.status_code == 429:
            # Rate limited - wait and retry
            reset_time = int(response.headers.get("X-RateLimit-Reset", 60))
            self.console.print(f"[yellow]Rate limited, waiting {reset_time}s[/yellow]")
            await asyncio.sleep(reset_time)
            return await self._request(method, path, json_data)

        # Raise HTTPStatusError for 4xx/5xx responses
        response.raise_for_status()
        return response.json()

    async def get_collections(self) -> list[Collection]:
        """Fetch all collections."""
        data = await self._request("GET", "collections")

        collections = []
        for item in data.get("items", []):
            collection = Collection(
                id=item["_id"],
                title=item["title"],
                parent_id=item.get("parent", {}).get("$id"),
                count=item.get("count", 0),
                created=item.get("created"),
                last_update=item.get("lastUpdate"),
                color=item.get("color"),
                cover=item.get("cover", []),
                public=item.get("public", False),
                expanded=item.get("expanded", False),
                sort=item.get("sort", 0),
            )
            collections.append(collection)
            self._collections_cache[collection.id] = collection
            self._collections_by_title[collection.title.lower()] = collection

        return collections

    async def get_collection_by_id(self, collection_id: int) -> Optional[Collection]:
        """Get collection by ID."""
        if collection_id in self._collections_cache:
            return self._collections_cache[collection_id]

        data = await self._request("GET", f"collection/{collection_id}")
        if data.get("item"):
            item = data["item"]
            collection = Collection(
                id=item["_id"],
                title=item["title"],
                parent_id=item.get("parent", {}).get("$id"),
            )
            self._collections_cache[collection.id] = collection
            return collection
        return None

    async def create_collection(
        self,
        title: str,
        parent_id: Optional[int] = None,
    ) -> Collection:
        """Create a new collection."""
        payload = {"title": title}
        if parent_id:
            payload["parent"] = {"$id": parent_id}

        data = await self._request("POST", "collection", payload)

        collection = Collection(
            id=data["item"]["_id"],
            title=data["item"]["title"],
            parent_id=parent_id,
        )
        self._collections_cache[collection.id] = collection
        self._collections_by_title[collection.title.lower()] = collection

        return collection

    async def find_or_create_collection(
        self,
        title: str,
        parent_id: Optional[int] = None,
    ) -> Collection:
        """Find existing collection or create new one."""
        # Check cache first
        existing = self._collections_by_title.get(title.lower())
        if existing:
            return existing

        # Check API
        collections = await self.get_collections()
        for c in collections:
            if c.title.lower() == title.lower():
                return c

        # Create new
        return await self.create_collection(title, parent_id)

    async def update_bookmark(
        self,
        bookmark_id: int,
        collection_id: Optional[int] = None,
        tags: Optional[list[str]] = None,
        broken: Optional[bool] = None,
    ) -> dict:
        """Update a bookmark."""
        payload = {}

        if collection_id is not None:
            payload["collection"] = {"$id": collection_id}

        if tags is not None:
            payload["tags"] = tags

        if broken is not None:
            payload["broken"] = broken

        if not payload:
            return {}  # No updates needed

        return await self._request("PUT", f"raindrop/{bookmark_id}", payload)

    async def move_bookmark(
        self,
        bookmark_id: int,
        collection_id: int,
    ) -> dict:
        """Move bookmark to a collection."""
        return await self.update_bookmark(bookmark_id, collection_id=collection_id)

    async def update_bookmark_tags(
        self,
        bookmark_id: int,
        tags: list[str],
    ) -> dict:
        """Update bookmark tags."""
        return await self.update_bookmark(bookmark_id, tags=tags)

    async def mark_broken(
        self,
        bookmark_id: int,
    ) -> dict:
        """Mark bookmark as broken."""
        return await self.update_bookmark(bookmark_id, broken=True)

    async def get_bookmark(self, bookmark_id: int) -> dict:
        """Get single bookmark details."""
        return await self._request("GET", f"raindrop/{bookmark_id}")

    async def get_bookmarks_by_collection(
        self,
        collection_id: int,
        page: int = 0,
        per_page: int = 50,
    ) -> list[dict]:
        """Get bookmarks in a collection."""
        data = await self._request(
            "GET",
            f"raindrops/{collection_id}?page={page}&perpage={per_page}",
        )
        return data.get("items", [])

    async def batch_update_bookmarks(
        self,
        updates: list[dict],
    ) -> list[dict]:
        """Batch update multiple bookmarks."""
        results = []
        for update in updates:
            result = await self.update_bookmark(
                bookmark_id=update["id"],
                collection_id=update.get("collection_id"),
                tags=update.get("tags"),
                broken=update.get("broken"),
            )
            results.append(result)
        return results

    async def health_check(self) -> bool:
        """Check API connectivity."""
        try:
            await self._request("GET", "user")
            return True
        except Exception as e:
            self.console.print(f"[red]API health check failed: {e}[/red]")
            return False

    def get_cached_collection_id(self, title: str) -> Optional[int]:
        """Get collection ID from cache."""
        collection = self._collections_by_title.get(title.lower())
        return collection.id if collection else None


async def create_api_client(
    api_token: str,
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
) -> RaindropClient:
    """Create and initialize API client."""
    client = RaindropClient(api_token, settings, progress)
    await client.__aenter__()

    # Verify connection
    if not await client.health_check():
        raise ConnectionError("Failed to connect to Raindrop.io API")

    # Load collections
    await client.get_collections()

    return client