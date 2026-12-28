"""Shared keep-alive httpx.AsyncClient pool keyed per running event loop.

Eliminates repeated TCP+TLS handshakes to Groq, Gemini, Deepgram, and Sarvam
while staying safe across pytest/multiple event loops.
"""

from __future__ import annotations

import asyncio
from weakref import WeakKeyDictionary

import httpx

_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def get_http_client(timeout_s: float = 25.0) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _CLIENTS.get(loop)
    if client is None or client.is_closed:
        limits = httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=60.0)
        client = httpx.AsyncClient(timeout=timeout_s, limits=limits)
        _CLIENTS[loop] = client
    return client
