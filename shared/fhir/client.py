"""Async FHIR R4 HTTP client — canonical v0.2 surface.

This module is the cross-product FHIR transport layer for both Lumen and
Vigil. The read-side surface (constructor signature, `get`, `iter_search`,
`request_count`, `DEFAULT_*` constants) is the **v0.1 contract pinned in
shared/INTERFACE_CONTRACTS.md** (decision log 2026-05-10) — Vigil's
V-CODE-101 cohort builder enforces a ≤500-GETs/build budget via
`request_count`, so the property is load-bearing across products.

v0.2 adds:
  - Write surface: `post`, `put`, `delete` with the same retry/throttle.
  - Bounded retry via tenacity (TinyDx pattern: ≤3 attempts on httpx
    transient errors and HTTP 5xx).
  - Inter-request throttle (`min_delay_s`, default 100 ms) — protects
    workspace HAPI servers from burst traffic.

The constructor accepts a custom `transport` for testing
(`httpx.MockTransport`). A new `httpx.AsyncClient` is created per call to
keep the client stateless and trivially mockable.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

# ---------------------------------------------------------------------------
# v0.1 pinned operational constants — see shared/INTERFACE_CONTRACTS.md.
# Removing or renaming any of these breaks Vigil's V-CODE-101 acceptance test.
# ---------------------------------------------------------------------------

DEFAULT_MIN_REQUEST_DELAY_S: float = 0.1
"""Minimum spacing between consecutive HTTP requests, in seconds."""

DEFAULT_MAX_RETRIES: int = 3
"""TinyDx pattern: bounded retry on transient errors."""

DEFAULT_TIMEOUT_S: float = 10.0
"""Per-request HTTP timeout, in seconds."""

DEFAULT_USER_AGENT: str = "SignalLoop-Lumen-Vigil/0.2 (+https://github.com/signal-loop)"
"""Project-identifying User-Agent header."""


_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})


def _is_retryable_exception(exc: BaseException) -> bool:
    """Retry on httpx transport errors and FHIR 5xx responses."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUSES
    return False


class FhirClient:
    """Async FHIR R4 client with bounded retry and throttle.

    The v0.1 pinned constructor signature is `(base_url, *, bearer_token,
    min_delay_s, max_retries, timeout_s, transport)`. Adding kwargs is OK;
    renaming or removing any of these breaks the cross-product contract.
    """

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        min_delay_s: float = DEFAULT_MIN_REQUEST_DELAY_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._bearer_token = bearer_token
        self._min_delay_s = min_delay_s
        self._max_retries = max_retries
        self._timeout_s = timeout_s
        self._transport = transport
        # Monotonic counter pinned by V-CODE-101 (≤500-GETs/build budget).
        self.request_count: int = 0
        self._last_request_monotonic: float = 0.0

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def max_retries(self) -> int:
        return self._max_retries

    # -- v0.1 read surface ------------------------------------------------

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Single GET against the FHIR server. Returns the parsed JSON body."""
        response = await self._request("GET", self._resolve(path), params=params)
        return self._json(response)

    async def iter_search(
        self, rtype: str, params: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        """Paged FHIR search. Yields each Bundle entry dict across pages.

        The yielded value is the full FHIR bundle entry (with `fullUrl`,
        `resource`, `search`, …) — callers reach the resource via
        `entry["resource"]`. This shape is pinned by V-CODE-101's cohort
        builder; do not strip the entry wrapper.

        Follows the Bundle's `link[rel=next]` URL exactly as the server
        returns it. Each page increments `request_count` once.
        """
        url: str | None = self._resolve(rtype)
        next_params: dict[str, Any] | None = dict(params)
        first_page = True
        while url is not None:
            try:
                response = await self._request("GET", url, params=next_params)
            except httpx.HTTPStatusError as exc:
                if _can_retry_search_without_total(exc, first_page, next_params):
                    retry_params = dict(next_params or {})
                    retry_params.pop("_total", None)
                    response = await self._request("GET", url, params=retry_params)
                else:
                    raise
            bundle = self._json(response)
            for entry in bundle.get("entry", []) or []:
                if isinstance(entry, dict):
                    yield entry
            url = _next_link(bundle)
            # Subsequent pages embed query in the link URL.
            next_params = None
            first_page = False

    # -- v0.2 write surface ----------------------------------------------

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Create a resource (FHIR POST)."""
        response = await self._request("POST", self._resolve(path), json=body)
        return self._json(response)

    async def put(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Update a resource (FHIR PUT)."""
        response = await self._request("PUT", self._resolve(path), json=body)
        return self._json(response)

    async def delete(self, path: str) -> dict[str, Any]:
        """Delete a resource. Returns parsed body if any, else empty dict
        (204 No Content is common for FHIR delete)."""
        response = await self._request("DELETE", self._resolve(path))
        if response.status_code == 204 or not response.content:
            return {}
        return self._json(response)

    # -- internals --------------------------------------------------------

    def _resolve(self, path_or_url: str) -> str:
        """Resolve a path against base_url, or pass an absolute URL through.

        FHIR pagination links return absolute URLs; relative paths are
        joined to base_url with a single slash.
        """
        if path_or_url.startswith(("http://", "https://")):
            return path_or_url
        return f"{self._base_url}/{path_or_url.lstrip('/')}"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/fhir+json",
            "User-Agent": DEFAULT_USER_AGENT,
        }
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        return headers

    async def _throttle(self) -> None:
        if self._min_delay_s <= 0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        wait = self._min_delay_s - elapsed
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_request_monotonic = time.monotonic()

    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Bounded-retry HTTP request. Increments request_count once per
        physical attempt (so the budget reflects load on the server)."""
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._max_retries),
                wait=wait_exponential(multiplier=1, min=1, max=4),
                retry=retry_if_exception(_is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    return await self._send_once(method, url, params=params, json=json)
        except RetryError as exc:  # pragma: no cover - reraise=True bypasses this
            last = exc.last_attempt.exception()
            if last is not None:
                raise last
            raise
        raise RuntimeError("AsyncRetrying terminated without yielding a response")

    async def _send_once(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None,
        json: dict[str, Any] | None,
    ) -> httpx.Response:
        await self._throttle()
        self.request_count += 1

        client_kwargs: dict[str, Any] = {"timeout": self._timeout_s}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        content_type = (
            {"Content-Type": "application/fhir+json"} if json is not None else {}
        )
        async with httpx.AsyncClient(**client_kwargs) as http:
            response = await http.request(
                method,
                url,
                params=params,
                json=json,
                headers={**self._headers(), **content_type},
            )
        response.raise_for_status()
        return response

    @staticmethod
    def _json(response: httpx.Response) -> dict[str, Any]:
        if not response.content:
            return {}
        body: Any = response.json()
        if not isinstance(body, dict):
            raise ValueError(f"FHIR response was not a JSON object: {type(body).__name__}")
        return body


def _next_link(bundle: dict[str, Any]) -> str | None:
    """Return the absolute URL for `link[rel=next]`, or None if absent."""
    for link in bundle.get("link", []) or []:
        if link.get("relation") == "next":
            url = link.get("url")
            if isinstance(url, str) and url:
                return _strip_fragment(url)
    return None


def _can_retry_search_without_total(
    exc: httpx.HTTPStatusError,
    first_page: bool,
    params: dict[str, Any] | None,
) -> bool:
    """Prompt Opinion's FHIR proxy currently rejects `_total=accurate`.

    `_total` is only an optimization for cohort sizing, not a semantic
    requirement for paged search. Retrying the first search page without it
    preserves the read contract while staying compatible with stricter FHIR
    proxies. Writes and subsequent `link[rel=next]` pages are intentionally
    untouched.
    """
    return (
        first_page
        and params is not None
        and "_total" in params
        and exc.response.status_code == 422
    )


def _strip_fragment(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.fragment:
        return url
    return urlunparse(parsed._replace(fragment=""))


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_REQUEST_DELAY_S",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_USER_AGENT",
    "FhirClient",
]
