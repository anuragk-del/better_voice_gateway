"""MongoDB-backed dynamic config with a TTL cache.

Stores operational flags (e.g. ``ENABLE_TRACEMALLOC``) in a ``config``
collection in the same database as call records, so operators can toggle
features in real time across all 13 connection containers without a
rolling restart.

Collection schema
-----------------
Database: same as call_details (``unleashx_calls``).
Collection: ``config``.
Each document:

    {
        "_id": "ENABLE_TRACEMALLOC",      # the flag name (string primary key)
        "value": true,                    # any JSON value (bool/int/str/float/dict/list)
        "updated_at": <ISO timestamp>,    # optional, for audit
        "description": "..."              # optional, for humans
    }

Usage
-----
    from agents.utils.dynamic_config import get_bool, get_config

    if await get_bool("ENABLE_TRACEMALLOC", default=False):
        ...

Semantics
---------
- The module maintains a process-local cache that refreshes every
  ``DYNAMIC_CONFIG_REFRESH_SECS`` (default 30 s). Reads are sub-microsecond
  from cache.
- If MongoDB is unreachable, the cache is kept stale instead of cleared —
  you keep your last-known-good values. If the cache is empty (startup
  before first refresh), ``default`` is returned.
- ``get_config`` also consults environment variables as a fallback layer
  after cache lookup so the existing env-var based pattern keeps working
  even before the ``config`` collection has been populated.
- No schema migration needed — just insert documents into the ``config``
  collection whenever you want a new flag.

Thread / async safety
---------------------
- ``get_config`` is safe to call concurrently from many coroutines.
- The refresh uses ``asyncio.to_thread`` to avoid blocking the event loop
  on the MongoDB query. Concurrent refresh calls are coalesced via a lock.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, Optional

from loguru import logger


_REFRESH_INTERVAL_SECS = float(os.getenv("DYNAMIC_CONFIG_REFRESH_SECS", "30"))
_QUERY_TIMEOUT_SECS = float(os.getenv("DYNAMIC_CONFIG_QUERY_TIMEOUT_SECS", "2"))
_COLLECTION_NAME = os.getenv("DYNAMIC_CONFIG_COLLECTION", "config")

_cache: Dict[str, Any] = {}
_last_refresh_ts: float = 0.0
_refresh_lock = asyncio.Lock()
_initialized: bool = False


def _truthy(value: Any, default: bool = False) -> bool:
    """Coerce any JSON-derived value into a bool the way ops would expect.

    ``True`` means: actual ``True``, ``"true"/"yes"/"1"/"on"/"enable"``
    (case-insensitive), non-zero number.
    Anything else is ``False``. ``None`` → ``default``.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "on", "enable", "enabled")
    return bool(value)


async def _refresh_cache_if_stale() -> None:
    """If the cache TTL has expired, try to refresh from MongoDB.

    On MongoDB failure, keeps the existing cache (stale reads >> crashed
    lookups). Concurrent callers are coalesced via a lock.
    """
    global _last_refresh_ts, _initialized
    now = time.monotonic()
    if _initialized and (now - _last_refresh_ts) < _REFRESH_INTERVAL_SECS:
        return

    # Serialize concurrent refreshes — otherwise 13 call-path coroutines
    # would all query MongoDB simultaneously on a cache expiry.
    async with _refresh_lock:
        # Re-check under lock (double-checked locking pattern).
        now = time.monotonic()
        if _initialized and (now - _last_refresh_ts) < _REFRESH_INTERVAL_SECS:
            return

        try:
            from agents.services.call_details import call_details_service
            if not call_details_service.is_connected():
                # Don't bother — keep cache stale, will retry next call.
                _last_refresh_ts = now
                return

            db = call_details_service.database
            if db is None:
                _last_refresh_ts = now
                return
            coll = db[_COLLECTION_NAME]

            def _fetch_all():
                # tiny collection (a few dozen docs max) — full scan is fine
                return list(coll.find({}))

            docs = await asyncio.wait_for(
                asyncio.to_thread(_fetch_all),
                timeout=_QUERY_TIMEOUT_SECS,
            )
            new_cache: Dict[str, Any] = {}
            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                key = doc.get("_id")
                if not isinstance(key, str) or not key:
                    continue
                new_cache[key] = doc.get("value")

            global _cache
            _cache = new_cache
            _last_refresh_ts = now
            if not _initialized:
                logger.info(
                    f"🧩 dynamic_config initialized from MongoDB "
                    f"(collection={_COLLECTION_NAME}, keys={len(new_cache)})"
                )
            else:
                logger.debug(f"🧩 dynamic_config refreshed ({len(new_cache)} keys)")
            _initialized = True
        except asyncio.TimeoutError:
            logger.debug(f"⚠️ dynamic_config refresh timed out after {_QUERY_TIMEOUT_SECS}s — keeping cache stale")
            _last_refresh_ts = now
        except Exception as e:
            logger.debug(f"⚠️ dynamic_config refresh failed: {e} — keeping cache stale")
            _last_refresh_ts = now


async def get_config(key: str, default: Any = None) -> Any:
    """Return the live value for ``key`` from MongoDB config, falling back to
    the matching environment variable, then to ``default``.

    Resolution order:
        1. MongoDB ``config`` collection (cached, TTL-refreshed).
        2. ``os.environ.get(key)`` — kept for backward compat with existing
           env-var toggles (``ENABLE_PERIODIC_GC`` etc.).
        3. ``default``.

    Example::

        enable = await get_config("ENABLE_TRACEMALLOC", default=False)
    """
    await _refresh_cache_if_stale()
    if key in _cache and _cache[key] is not None:
        return _cache[key]
    # Fallback: env var (backward compat).
    env_val = os.environ.get(key)
    if env_val is not None:
        return env_val
    return default


async def get_bool(key: str, default: bool = False) -> bool:
    """Bool-coerced variant. Handles ``true/false/1/0/yes/no/on/off`` strings
    from env vars as well as native bools from MongoDB."""
    raw = await get_config(key, default=None)
    if raw is None:
        return default
    return _truthy(raw, default=default)


async def get_int(key: str, default: int = 0) -> int:
    """Int-coerced variant."""
    raw = await get_config(key, default=None)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


async def get_float(key: str, default: float = 0.0) -> float:
    """Float-coerced variant."""
    raw = await get_config(key, default=None)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def get_cached(key: str, default: Any = None) -> Any:
    """SYNCHRONOUS read from the cache only — never triggers a refresh.

    Safe to call from non-async contexts (e.g. ``__init__``). Returns the
    default if the cache hasn't been populated yet at all.
    """
    if key in _cache and _cache[key] is not None:
        return _cache[key]
    env_val = os.environ.get(key)
    if env_val is not None:
        return env_val
    return default


def snapshot() -> Dict[str, Any]:
    """Return a shallow copy of the current cache — for diagnostics."""
    return dict(_cache)
