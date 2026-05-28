"""HTTP / REST client tool — fetch URLs with retry logic and header control."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from langchain_core.tools import tool

from src.config import settings


def _build_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": settings.http_user_agent},
        timeout=settings.http_timeout,
        follow_redirects=True,
    )


async def _fetch_with_retry(url: str, headers: dict[str, str]) -> httpx.Response:
    async with _build_client() as client:
        for attempt in range(1, settings.http_max_retries + 1):
            try:
                response = await client.get(url, headers=headers)
                response.raise_for_status()
                return response
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                if attempt == settings.http_max_retries:
                    raise
                wait = 2**attempt
                await asyncio.sleep(wait)
                _ = exc  # suppress "assigned but unused" warning
    raise RuntimeError("unreachable")


@tool
async def fetch_url(url: str, extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Fetch the HTML content of a URL.

    Args:
        url: The full URL to GET.
        extra_headers: Optional additional HTTP headers (e.g. auth tokens).

    Returns:
        A dict with keys ``status_code``, ``html``, ``headers``, ``url``.
    """
    response = await _fetch_with_retry(url, extra_headers or {})
    return {
        "url": str(response.url),
        "status_code": response.status_code,
        "html": response.text,
        "headers": dict(response.headers),
    }


@tool
async def post_json(url: str, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
    """POST a JSON payload to a REST endpoint.

    Args:
        url: The endpoint URL.
        payload: The JSON body to send.
        extra_headers: Optional additional HTTP headers.

    Returns:
        A dict with keys ``status_code``, ``body`` (parsed JSON or raw text), ``url``.
    """
    merged_headers = {"Content-Type": "application/json", **(extra_headers or {})}
    async with _build_client() as client:
        response = await client.post(url, json=payload, headers=merged_headers)
        try:
            body: Any = response.json()
        except Exception:
            body = response.text
        return {
            "url": str(response.url),
            "status_code": response.status_code,
            "body": body,
        }
