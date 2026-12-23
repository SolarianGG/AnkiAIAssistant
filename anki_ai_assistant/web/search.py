"""Web and image search through Wikimedia and optional OpenSERP and Tavily services."""

from time import monotonic
from pathlib import PurePosixPath
from typing import Any

import httpx
from smolagents import Tool

from ..core.logs import log, short
from .net import MAX_DOWNLOAD_TIMEOUT, USER_AGENT, WebCache

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
TAVILY_API = "https://api.tavily.com/search"
# Big enough for a card; store_media shrinks it further
IMAGE_WIDTH = 800


class SearchCooldown:
    """Shared by page and image lookups against the same service."""

    def __init__(self):
        self.retry_at = 0.0

    def available(self):
        return monotonic() >= self.retry_at

    def pause(self, service):
        self.retry_at = monotonic() + 300
        log.warning("%s unavailable, skipping requests for 5 minutes", service)


def _clean(url: str) -> str:
    """Drop Wikimedia's tracking parameters (?utm_source=...): they would end up in the stored file name."""
    return url.split("?", 1)[0]


def wikipedia_images(cache: WebCache, query: str, limit: int) -> list[dict]:
    """The lead images of the Wikipedia articles found for the query: for a common noun (dog, apple) the article
    shows one typical example."""
    answer = cache.get_json(WIKIPEDIA_API, params={
        "action": "query", "format": "json", "redirects": 1, "generator": "search", "gsrsearch": query,
        "gsrlimit": limit, "prop": "pageimages", "piprop": "thumbnail|original", "pithumbsize": IMAGE_WIDTH})
    pages = sorted((answer.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    results = []
    for page in pages:
        original = (page.get("original") or {}).get("source", "")
        thumbnail = (page.get("thumbnail") or {}).get("source")
        # SVG lead images are mostly logos, maps and flags
        if not thumbnail or _clean(original).lower().endswith(".svg"):
            continue
        results.append({"title": f"Wikipedia article '{page['title']}'", "image_url": _clean(thumbnail),
                        "thumbnail_url": None})
    return results


def commons_images(cache: WebCache, query: str, limit: int) -> list[dict]:
    answer = cache.get_json(COMMONS_API, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": limit, "prop": "imageinfo", "iiprop": "url",
        "iiurlwidth": IMAGE_WIDTH})
    pages = sorted((answer.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    results = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("thumburl") or info.get("url")
        if url:
            title = PurePosixPath(page.get("title", "").removeprefix("File:")).stem
            results.append({"title": title, "image_url": _clean(url), "thumbnail_url": None})
    return results


def wikimedia_images(cache: WebCache, query: str, limit: int) -> list[dict]:
    return wikipedia_images(cache, query, limit) + commons_images(cache, query, limit)


class WebImageSearchTool(Tool):
    name = "web_image_search"
    description = ("Search images on the web. Returns a list of dicts with keys 'title', 'image_url' and "
                   "'thumbnail_url', e.g. results[0]['image_url']; an empty list if nothing was found. "
                   "The image_url may fail to download (403, hotlinking); the thumbnail_url is a small preview "
                   "that downloads reliably but may be None. Try the image_url first and fall back to the "
                   "thumbnail_url if the download fails.")
    inputs = {
        "query": {"type": "string", "description": "What to search for, in English, e.g. 'dog'."},
        "limit": {"type": "integer", "description": "How many results to return per source (default: 5).",
                  "nullable": True},
    }
    # A list of dicts instead of formatted text: agents index results as dicts and waste steps parsing text
    output_type = "array"

    def __init__(self, cache: WebCache, openserp: Any = None, cooldown: SearchCooldown | None = None, **kwargs):
        super().__init__(**kwargs)
        self.cache = cache
        self.openserp = openserp
        self.cooldown = cooldown or SearchCooldown()

    def forward(self, query: str, limit: int | None = None) -> list[dict]:
        limit = max(1, min(limit or 5, 10))
        if self.openserp is not None and self.cooldown.available():
            try:
                # Google image search hits captchas and DuckDuckGo times out on self-hosted OpenSERP
                resp = self.openserp.mega_image(engines=["bing", "yandex"], text=query, limit=limit, mode="balanced")
                results = [{"title": r.title, "image_url": r.image.url, "thumbnail_url": r.image.thumbnail or None}
                           for r in resp.results or [] if r.image and r.image.url]
                if results:
                    return results
                log.info("OpenSERP found no images for %r: searching Wikimedia", query)
            except Exception as e:
                self.cooldown.pause("OpenSERP")
                # OpenSERP is often not running: Wikimedia needs no server of its own.
                # The model sees only the Wikimedia results, so the failure is visible in the log alone
                log.warning("OpenSERP image search failed for %r (%s: %s): searching Wikimedia",
                            query, type(e).__name__, short(e, 500))
        return wikimedia_images(self.cache, query, limit)


class TavilyImageSearchTool(Tool):
    name = "tavily_image_search"
    description = ("Find additional image candidates when web_image_search did not yield a usable picture. "
                   "Returns the same title, image_url and thumbnail_url fields.")
    inputs = WebImageSearchTool.inputs
    output_type = "array"

    def __init__(self, cache: WebCache, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self.cache = cache
        self.api_key = api_key
        self.cooldown = SearchCooldown()

    def forward(self, query: str, limit: int | None = None) -> list[dict]:
        limit = max(1, min(limit or 5, 10))
        query = query.strip()
        cache_key = f"tavily-images:{limit}:{query}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        if not self.cooldown.available():
            return []
        try:
            response = httpx.post(
                TAVILY_API,
                headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT},
                json={"query": query, "search_depth": "basic", "max_results": limit,
                      "include_images": True, "include_image_descriptions": True, "safe_search": True},
                timeout=MAX_DOWNLOAD_TIMEOUT,
            )
            response.raise_for_status()
            images = response.json()["images"]
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 402, 403, 429) or e.response.status_code >= 500:
                self.cooldown.pause("Tavily")
            raise RuntimeError(f"Tavily image search failed (HTTP {e.response.status_code}).") from None
        except (httpx.RequestError, ValueError, KeyError, TypeError):
            self.cooldown.pause("Tavily")
            raise RuntimeError("Tavily image search could not retrieve a valid response.") from None
        if not isinstance(images, list):
            raise RuntimeError("Tavily image search returned an invalid images list.")

        results, seen = [], set()
        for image in images:
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url.startswith(("https://", "http://")) or url in seen:
                continue
            seen.add(url)
            description = image.get("description") if isinstance(image, dict) else None
            results.append({"title": description or "Tavily image", "image_url": url, "thumbnail_url": None})
            if len(results) == limit:
                break
        self.cache.put(cache_key, results)
        return results


class OpenSERPWebPageSearchTool(Tool):
    name = "web_page_search"
    description = "Search web pages using OpenSERP; returns a list of results (title, link, snippet)."
    inputs = {
        "query": {"type": "string", "description": "Search query."},
        "limit": {"type": "integer", "description": "How many results to return (default: 5).", "nullable": True},
    }
    output_type = "string"

    def __init__(self, client: Any, cooldown: SearchCooldown | None = None, **kwargs):
        super().__init__(**kwargs)
        self.client = client
        self.cooldown = cooldown or SearchCooldown()

    def forward(self, query: str, limit: int | None = None) -> str:
        if not self.cooldown.available():
            return "OpenSERP unavailable. Skip page search."
        from openserp import SERPError

        try:
            resp = self.client.mega_search(engines=["google", "duckduckgo"], text=query, limit=limit or 5,
                                           mode="balanced")
        except (SERPError, httpx.HTTPError, OSError) as e:
            self.cooldown.pause("OpenSERP")
            return f"Search error: {e}"

        if not resp.results:
            return "Nothing found."
        return "\n\n".join(
            f"{i}. [{r.title}]({r.url})\n{r.snippet or ''}"
            for i, r in enumerate(resp.results, 1)
        )

