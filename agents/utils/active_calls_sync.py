"""Cross-container ``active_calls`` release propagation via Redis pub/sub.

Why this exists
---------------
With multiple connection containers behind an nginx load balancer, an Ozonetel
(provider 8) outbound call typically touches three different containers:

- **Trigger container**: receives ``POST /trigger-call``, writes the entry into
  its own local ``self.active_calls[call_session_id]`` and calls the Ozonetel
  API. Then returns. That entry is only in this container's memory.
- **Pipeline container**: receives the WebSocket audio stream (nginx load-balances
  it) and runs ``run_bot``. Its ``active_calls`` either has an entry (if same
  container as trigger) or doesn't.
- **Webhook container**: receives the Ozonetel status webhook at the end of
  the call and runs the explicit release. Pops from *its* ``active_calls``,
  which may not have the entry either.

Result: the trigger container's entry leaks because no one ever tells it the
call ended. The sweeper eventually reaps it, but only after 60-180 seconds.

What this module does
---------------------
When any container runs ``release_tracked_call_for_logger``, it also publishes
the call's candidate identifier keys to a Redis channel. Every connection
container subscribes to that channel. When it receives a release message, it
pops the matching keys from its own local ``active_calls`` mirror. That closes
the cross-container gap in real time.

Safety guarantees
-----------------
1. **Zero impact on the call path.** None of the call lifecycle code (trigger,
   WebSocket, STT/LLM/TTS, transcript, cost, final-log, recording) imports or
   awaits anything from this module. Publish calls are fire-and-forget; subscribe
   is a background task. If this module crashes entirely, calls still work.
2. **Redis down = transparent fallback.** Every Redis operation is wrapped in
   ``try/except`` + short timeout. If Redis is unreachable at startup or dies
   at runtime, the subscriber sleeps and retries. Publishes become no-ops. The
   existing local sweeper is still the safety net.
3. **No payload depends on agent_config or call content.** The only thing sent
   over Redis is a small JSON containing the call's identifier keys (strings
   like ``"ozonetel_abc123"``). No PII, no transcripts, no system prompts.
4. **Idempotent.** If the same release message is delivered twice, the second
   ``dict.pop(key, None)`` is a no-op. Pub/sub message delivery in Redis is
   at-most-once but we treat it as best-effort anyway.
5. **Per-call isolation preserved.** Each release message carries only the keys
   of the SPECIFIC call being released. Other calls' entries, even for the same
   agent, are never affected.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, Iterable, Optional

from loguru import logger

try:
    import redis.asyncio as aioredis
    _REDIS_LIB_AVAILABLE = True
except Exception:
    aioredis = None  # type: ignore[assignment]
    _REDIS_LIB_AVAILABLE = False


_CHANNEL = os.getenv("ACTIVE_CALLS_RELEASE_CHANNEL", "unleashx:call_released")
# Separate channel for lifecycle-status transitions (initiated → running →
# finalizing → terminal). Carries ``{"keys": [...], "status": "running",
# "reason": "...", "origin": "..."}`` messages so peer containers can update
# their local ``active_calls[key]["status"]`` even when the trigger and
# pipeline land on different containers.
_STATUS_CHANNEL = os.getenv("ACTIVE_CALLS_STATUS_CHANNEL", "unleashx:call_status")
_REDIS_URL = os.getenv("REDIS_URL", "redis://unleashx-redis:6379/0")
_CONNECT_TIMEOUT = float(os.getenv("REDIS_CONNECT_TIMEOUT_SECS", "3.0"))
_PUBLISH_TIMEOUT = float(os.getenv("REDIS_PUBLISH_TIMEOUT_SECS", "1.0"))
# Retry cadence for the subscriber loop when Redis is unreachable.
_SUBSCRIBER_RETRY_SECS = float(os.getenv("REDIS_SUBSCRIBER_RETRY_SECS", "5.0"))


_client: Optional["aioredis.Redis"] = None  # type: ignore[name-defined]
_subscriber_task: Optional[asyncio.Task] = None
# Weak-ish reference to the local active_calls dict. Set at init_redis() time
# by the connection process. The subscriber pops from this dict on receipt of
# a release message.
_local_active_calls: Optional[Dict[str, Any]] = None
_container_id = os.getenv("CONTAINER_ID", "unknown")


def is_enabled() -> bool:
    """Return True if a Redis client is currently connected and usable."""
    return _client is not None


async def init_redis(active_calls_dict: Dict[str, Any]) -> None:
    """Attempt a Redis connection and start the subscriber loop.

    Safe to call at most once per process; duplicate calls are no-ops.
    If Redis is unreachable, logs a warning and leaves the module disabled.
    The rest of the application continues to function normally — the local
    sweeper is the fallback.
    """
    global _client, _subscriber_task, _local_active_calls

    _local_active_calls = active_calls_dict

    if _client is not None:
        return
    if not _REDIS_LIB_AVAILABLE:
        logger.info(
            "🔌 redis.asyncio not installed; cross-container active_calls "
            "release is disabled (falling back to local sweeper only)"
        )
        return

    try:
        # IMPORTANT: explicitly set ``socket_timeout=None``. Pub/sub
        # subscribers block on the underlying socket waiting for messages,
        # and a finite socket_timeout causes ``pubsub.listen()`` to throw
        # ``TimeoutError: Timeout reading from ...`` every few seconds of
        # idle. NOTE: simply *omitting* socket_timeout is NOT enough — in
        # redis-py 8.x the default is ``DEFAULT_SOCKET_TIMEOUT = 5`` (not
        # ``None``), so an unset socket_timeout still aborts idle reads after
        # 5s and the subscriber loop reconnect-spams forever. ``None`` gives a
        # truly infinite blocking read. ``socket_connect_timeout`` still bounds
        # the initial TCP connect; ``publish()`` / ``ping()`` calls are
        # explicitly wrapped in ``asyncio.wait_for`` below, so we don't need a
        # blanket read timeout. TCP keepalive + ``health_check_interval``
        # handle dead-connection detection for the subscriber.
        client = aioredis.from_url(  # type: ignore[union-attr]
            _REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=_CONNECT_TIMEOUT,
            socket_timeout=None,
            socket_keepalive=True,
            health_check_interval=30,
        )
        await asyncio.wait_for(client.ping(), timeout=_CONNECT_TIMEOUT)
        _client = client
        logger.info(
            f"🔌 Redis connected for cross-container active_calls release "
            f"(url={_REDIS_URL}, channel={_CHANNEL}, container={_container_id})"
        )
        _subscriber_task = asyncio.create_task(_subscribe_loop())
    except Exception as e:
        logger.warning(
            f"🔌 Redis connect failed ({type(e).__name__}: {e}); "
            f"cross-container release disabled — falling back to local sweeper only"
        )
        _client = None


async def shutdown_redis() -> None:
    """Cancel subscriber and close the client. Safe on repeated calls.

    Uses ``aclose()`` on the async client when available (redis-py 5.x+) and
    falls back to ``close()`` on older versions. Never raises.
    """
    global _client, _subscriber_task
    task = _subscriber_task
    _subscriber_task = None
    if task and not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    client = _client
    _client = None
    if client is not None:
        try:
            aclose = getattr(client, "aclose", None)
            if callable(aclose):
                await aclose()
            else:
                await client.close()
        except Exception:
            pass


def publish_release_nowait(keys: Iterable[str], reason: str = "") -> None:
    """Fire-and-forget publish. Safe from sync or async context.

    The call completes instantly — the actual Redis write is scheduled on the
    event loop if one is running. If Redis is unavailable, the publish is
    silently dropped (local release still happened, sweeper still reaps).
    """
    if _client is None:
        return
    keys_list = [str(k) for k in keys if k]
    if not keys_list:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop (unusual for call-path code); skip.
        return
    loop.create_task(_publish_release_impl(keys_list, reason))


async def _publish_release_impl(keys_list: list, reason: str) -> None:
    """Internal: actually send the PUBLISH command with a short timeout."""
    client = _client
    if client is None:
        return
    try:
        payload = json.dumps({
            "keys": keys_list,
            "reason": reason,
            "origin": _container_id,
        })
        await asyncio.wait_for(
            client.publish(_CHANNEL, payload),
            timeout=_PUBLISH_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.debug(f"🔌 redis publish timed out for reason={reason}")
    except Exception as e:
        logger.debug(f"🔌 redis publish skipped ({type(e).__name__}: {e}); reason={reason}")


def publish_status_nowait(keys: Iterable[str], new_status: str, reason: str = "") -> None:
    """Fire-and-forget broadcast of a lifecycle status transition.

    In a multi-container setup the trigger container holds the
    ``active_calls`` entry at status "initiated", while the pipeline
    container (nginx-load-balanced WebSocket target) runs ``run_bot`` and
    flips CallLogger.status + MongoDB ``call_status`` through running →
    finalizing → terminal. Without a cross-container broadcast, the
    trigger container's dict entry is stuck at "initiated" forever —
    making the metrics dashboard show every call frozen in "initiated".

    This publish tells every peer container: "for any of these keys you
    hold in active_calls, update status to ``new_status``". It's additive
    — if no peer holds the key, the message is a no-op there. If peers
    hold it (e.g. trigger container), their dict entry moves in lockstep
    with the pipeline container's state.

    Safe from sync or async context. Fails silently if Redis is down —
    the MongoDB ``call_status`` remains authoritative for retry/recovery.
    """
    if _client is None:
        return
    keys_list = [str(k) for k in keys if k]
    if not keys_list or not new_status:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.create_task(_publish_status_impl(keys_list, str(new_status), reason))


async def _publish_status_impl(keys_list: list, new_status: str, reason: str) -> None:
    """Internal: send the PUBLISH for a lifecycle status update."""
    client = _client
    if client is None:
        return
    try:
        payload = json.dumps({
            "keys": keys_list,
            "status": new_status,
            "reason": reason,
            "origin": _container_id,
        })
        await asyncio.wait_for(
            client.publish(_STATUS_CHANNEL, payload),
            timeout=_PUBLISH_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.debug(f"🔌 redis status publish timed out for status={new_status} reason={reason}")
    except Exception as e:
        logger.debug(f"🔌 redis status publish skipped ({type(e).__name__}: {e}); status={new_status}")


async def _subscribe_loop() -> None:
    """Long-running coroutine: subscribes to both the release channel and the
    lifecycle-status channel, dispatches messages to the right handler.

    Release messages → pop matching local entries.
    Status messages  → update status field on matching local entries.

    On any transient error (connection lost, publish/subscribe protocol error),
    it sleeps and retries. Cancellation on shutdown is clean.
    """
    while True:
        if _client is None:
            await asyncio.sleep(_SUBSCRIBER_RETRY_SECS)
            continue

        pubsub = None
        try:
            pubsub = _client.pubsub()
            # Subscribe to BOTH channels in one pubsub connection.
            await pubsub.subscribe(_CHANNEL, _STATUS_CHANNEL)
            logger.info(
                f"🔌 active_calls Redis subscriber ready on channels "
                f"(release={_CHANNEL}, status={_STATUS_CHANNEL})"
            )
            async for message in pubsub.listen():
                if message is None:
                    continue
                if message.get("type") != "message":
                    continue
                # Dispatch based on which channel the message came from.
                channel = message.get("channel")
                if isinstance(channel, bytes):
                    channel = channel.decode("utf-8", errors="ignore")
                if channel == _CHANNEL:
                    _handle_release_message(message.get("data"))
                elif channel == _STATUS_CHANNEL:
                    _handle_status_message(message.get("data"))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning(
                f"🔌 active_calls subscriber error ({type(e).__name__}: {e}); "
                f"retrying in {_SUBSCRIBER_RETRY_SECS:.1f}s"
            )
            try:
                if pubsub is not None:
                    # Prefer aclose() (redis-py 5.x+); fall back to close() for older.
                    aclose = getattr(pubsub, "aclose", None)
                    if callable(aclose):
                        await aclose()
                    else:
                        await pubsub.close()
            except Exception:
                pass
            await asyncio.sleep(_SUBSCRIBER_RETRY_SECS)


def _handle_release_message(raw: Any) -> None:
    """Decode a single release message and pop matching keys from the local dict.

    Never raises. Any malformed payload is silently skipped.
    """
    local = _local_active_calls
    if local is None:
        return
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        data = json.loads(raw) if raw else {}
    except Exception:
        return
    if not isinstance(data, dict):
        return

    # Ignore our own messages — we've already popped locally in the release
    # path before publishing; receiving our own echo would be a no-op anyway
    # but we skip for cleanliness and to avoid log noise.
    origin = data.get("origin")
    if origin and origin == _container_id:
        return

    keys = data.get("keys")
    if not isinstance(keys, list):
        return

    popped_keys: list = []
    for k in keys:
        if not isinstance(k, str):
            continue
        if k in local:
            local.pop(k, None)
            popped_keys.append(k)
    if popped_keys:
        reason = data.get("reason") or "cross_container_release"
        logger.info(
            f"🔌 active_calls Redis release: popped {len(popped_keys)} local "
            f"key(s) sent by container={origin or '?'} reason={reason} "
            f"keys={popped_keys[:3]}{'...' if len(popped_keys) > 3 else ''}"
        )


def _handle_status_message(raw: Any) -> None:
    """Decode a single lifecycle-status message and update matching entries'
    ``status`` field in the local active_calls dict.

    Never raises. Messages for keys we don't hold locally are silently
    ignored (the common case — a peer container doesn't have the entry).
    """
    local = _local_active_calls
    if local is None:
        return
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        data = json.loads(raw) if raw else {}
    except Exception:
        return
    if not isinstance(data, dict):
        return

    # Skip our own echo — we already updated the local dict in the
    # mark_running/mark_finalizing/mark_terminal caller before publishing.
    origin = data.get("origin")
    if origin and origin == _container_id:
        return

    new_status = data.get("status")
    keys = data.get("keys")
    if not isinstance(keys, list) or not isinstance(new_status, str) or not new_status:
        return

    updated_keys: list = []
    for k in keys:
        if not isinstance(k, str):
            continue
        info = local.get(k)
        if isinstance(info, dict):
            prev = info.get("status")
            info["status"] = new_status
            updated_keys.append(k)
            if prev != new_status:
                logger.debug(
                    f"🔌 active_calls[{k}] status: {prev} → {new_status} "
                    f"(via peer container={origin or '?'})"
                )
    if updated_keys:
        reason = data.get("reason") or "cross_container_status"
        logger.info(
            f"🔌 active_calls Redis status update: {len(updated_keys)} local "
            f"entry/ies set to '{new_status}' by container={origin or '?'} "
            f"reason={reason} keys={updated_keys[:3]}{'...' if len(updated_keys) > 3 else ''}"
        )
