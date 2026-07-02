"""Bind process-local ``active_calls`` to CallLogger-driven cleanup after finalization.

``TelephonyConnection`` registers its ``active_calls`` dict at startup. When a call’s
pipeline finishes (``run_bot`` finally: logs + cost) or a standalone ``send_final_log``
completes (webhooks / retries), we remove every dict key that matches that call so
``GET /calls`` and metrics stay accurate across SAN, Twilio, Plivo, Ozonetel, etc.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from agents.services.call_logger import CallLogger

_active_calls_dict: Optional[Dict[str, Any]] = None


def bind_active_calls_dict(d: Optional[Dict[str, Any]]) -> None:
    """Register the shared active_calls map for this worker process."""
    global _active_calls_dict
    _active_calls_dict = d


def _candidate_string_keys(call_logger: "CallLogger") -> Set[str]:
    keys: Set[str] = set()
    for attr in (
        "internal_call_id",
        "call_id",
        "stream_id",
        "metadata_call_id",
        "original_call_id",
        "public_call_id",
    ):
        v = getattr(call_logger, attr, None)
        if v is not None and str(v).strip():
            keys.add(str(v))
    try:
        ac = getattr(call_logger, "agent_config", None) or {}
        if isinstance(ac, dict):
            cd = ac.get("callData") or {}
            if isinstance(cd, dict):
                for k in ("call_session_id", "session_id"):
                    sid = cd.get(k)
                    if sid:
                        keys.add(str(sid))
    except Exception:
        pass
    return keys


def release_tracked_call_for_logger(call_logger: "CallLogger", reason: str = "") -> int:
    """Pop all ``active_calls`` entries that belong to this logger (idempotent).

    Also publishes a fire-and-forget release to Redis so peer connection
    containers pop their local copies in real time. This closes the multi-
    container leak where a call triggered on Container X ends up cleaned
    on Container Y but Container X's mirror entry never gets notified.
    Redis publish is best-effort — if Redis is down, only the local pop
    happens (existing behavior preserved).

    Returns the number of dict keys removed from THIS container's local
    active_calls dict (unchanged return semantics — unaffected by the
    cross-container broadcast).
    """
    d = _active_calls_dict
    if not d or not isinstance(d, dict):
        # Still broadcast — peer containers may have the entry even if we don't.
        _broadcast_release(call_logger, reason)
        return 0
    removed = 0
    keys = _candidate_string_keys(call_logger)
    for k in list(keys):
        if k in d:
            d.pop(k, None)
            removed += 1

    meta = getattr(call_logger, "metadata_call_id", None)
    if meta:
        meta_s = str(meta)
        for sid, info in list(d.items()):
            if sid in keys:
                continue
            if not isinstance(info, dict):
                continue
            fac = info.get("full_agent_config") or {}
            if not isinstance(fac, dict):
                continue
            cd = fac.get("callData") or {}
            if not isinstance(cd, dict):
                continue
            md = cd.get("metadata") or {}
            if isinstance(md, dict) and str(md.get("call_id") or "") == meta_s:
                d.pop(sid, None)
                removed += 1
    if removed and reason:
        logger.debug("active_calls release {} key(s) ({})", removed, reason)

    # Peer notification (always — regardless of local pop outcome). The call
    # we're releasing may have its active_calls entry on a DIFFERENT container
    # than the one running this code (trigger vs pipeline vs webhook split).
    # Publish is fire-and-forget, instant return, no effect on call latency.
    _broadcast_release(call_logger, reason)
    return removed


def _broadcast_release(call_logger: "CallLogger", reason: str) -> None:
    """Publish the call's identifier keys on the Redis release channel.

    Isolated in its own function so an import / publish failure never
    propagates back to the release path. The local pop above MUST succeed
    independent of Redis.
    """
    try:
        from agents.utils.active_calls_sync import publish_release_nowait
        keys = _candidate_string_keys(call_logger)
        if keys:
            publish_release_nowait(keys, reason=reason or "release_tracked_call_for_logger")
    except Exception:
        # Swallow everything — the local release already happened above,
        # and the peer-container sweeper is the final safety net.
        pass
