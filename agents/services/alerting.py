"""Google Chat alerting for provider errors (STT / TTS / LLM / Telephony).

Sends a notification to a Google Chat space (via an *incoming webhook*) whenever
a provider error is detected, including the ``call_id`` and error details so the
on-call engineer can jump straight to the affected call.

The two error paths in this codebase both funnel through here:

* In-pipeline STT/TTS/LLM errors  -> ``ErrorAlertObserver`` in ``agents/agent.py``
  observes every ``ErrorFrame`` pushed upstream and calls :func:`fire_alert`.
* Telephony provider API failures -> ``send_telephony_failure_log`` in
  ``agents/services/call_logger.py`` calls :func:`fire_alert` directly.

Design notes:
* **Never raises.** Alerting must not affect call handling. Every public
  entry-point swallows its own exceptions.
* **Rate-limited / de-duplicated.** A flapping STT stream can emit the same error
  many times a second; identical alerts are suppressed within a window and each
  call is capped, so the chat room never gets flooded.
* **Env-gated.** A no-op when ``GOOGLE_CHAT_WEBHOOK_URL`` is unset or alerting is
  disabled, so it is safe to ship before the webhook exists.

Configuration (read from ``agents/.env`` / environment):
    GOOGLE_CHAT_WEBHOOK_URL   Incoming-webhook URL of the target space. Required;
                              alerting is a no-op when empty.
    ALERT_ENABLED             "true"/"false" master switch (default: true).
    ALERT_MIN_SEVERITY        "WARNING" | "ERROR" | "FATAL" (default: WARNING).
    ALERT_DEDUP_WINDOW_SECS   Suppress identical alerts within this window
                              (default: 60).
    ALERT_MAX_PER_CALL        Max alerts per call_id for the process lifetime
                              (default: 25).
    ALERT_ENV                 Free-text environment label shown in the alert
                              (e.g. "prod" / "staging"). Default: "".
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from loguru import logger

# Severity ordering -- alerts below ALERT_MIN_SEVERITY are dropped.
_SEVERITY_RANK = {"WARNING": 10, "ERROR": 20, "FATAL": 30}


def _env(name: str, default: str = "") -> str:
    return str(os.getenv(name, default) or "").strip()


def _is_enabled() -> bool:
    return _env("ALERT_ENABLED", "true").lower() in ("true", "1", "yes", "on")


def _webhook_url() -> str:
    return _env("GOOGLE_CHAT_WEBHOOK_URL")


def _min_severity_rank() -> int:
    return _SEVERITY_RANK.get(_env("ALERT_MIN_SEVERITY", "WARNING").upper(), 10)


def _dedup_window_secs() -> float:
    try:
        return float(_env("ALERT_DEDUP_WINDOW_SECS", "60") or 60)
    except (TypeError, ValueError):
        return 60.0


def _max_per_call() -> int:
    try:
        return int(_env("ALERT_MAX_PER_CALL", "25") or 25)
    except (TypeError, ValueError):
        return 25


# ---------------------------------------------------------------------------
# Rate limiting / de-duplication (in-process, best-effort)
# ---------------------------------------------------------------------------
# Maps a dedup key -> monotonic timestamp of the last send.
_last_sent: Dict[str, float] = {}
# Maps call_id -> number of alerts sent for that call this process lifetime.
_per_call_count: Dict[str, int] = {}
# Throttle housekeeping so _last_sent can't grow unbounded on a long-lived worker.
_last_gc: float = 0.0


def _gc(now: float, window: float) -> None:
    """Drop dedup entries older than the window so the map stays small."""
    global _last_gc
    if now - _last_gc < max(window, 30.0):
        return
    _last_gc = now
    stale = [k for k, ts in _last_sent.items() if now - ts > window]
    for k in stale:
        _last_sent.pop(k, None)


def _should_send(call_id: str, dedup_key: str) -> bool:
    """Return True if this alert passes the dedup + per-call-cap gates."""
    now = time.monotonic()
    window = _dedup_window_secs()
    _gc(now, window)

    last = _last_sent.get(dedup_key)
    if last is not None and (now - last) < window:
        return False

    if call_id:
        count = _per_call_count.get(call_id, 0)
        cap = _max_per_call()
        if count >= cap:
            # Emit one suppression notice exactly at the cap, then go quiet.
            if count == cap:
                _per_call_count[call_id] = count + 1
                logger.warning(
                    f"🔔 Alert cap ({cap}) reached for call {call_id}; "
                    "further alerts for this call suppressed."
                )
            return False
        _per_call_count[call_id] = count + 1

    _last_sent[dedup_key] = now
    return True


def _build_message(
    *,
    component: str,
    provider: str,
    severity: str,
    error: str,
    call_id: str,
    from_number: str,
    to_number: str,
    assistant_id: str,
    organization_id: str,
    extra: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build the Google Chat payload (text message with simple formatting)."""
    icon = "🛑" if severity == "FATAL" else ("❌" if severity == "ERROR" else "⚠️")
    env_label = _env("ALERT_ENV")
    header = f"{icon} *{severity} — {component}*"
    if env_label:
        header += f"  `[{env_label}]`"

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [header]
    lines.append(f"*Provider:* {provider or 'unknown'}")
    lines.append(f"*Call ID:* `{call_id or 'unknown'}`")
    if from_number or to_number:
        lines.append(f"*From → To:* {from_number or '-'} → {to_number or '-'}")
    if assistant_id:
        lines.append(f"*Assistant:* `{assistant_id}`")
    if organization_id:
        lines.append(f"*Org:* `{organization_id}`")
    lines.append(f"*Time:* {ts}")
    # Truncate the error so we never blow Google Chat's 4096-char text limit.
    err = (error or "").strip()
    if len(err) > 1500:
        err = err[:1500] + " …(truncated)"
    lines.append(f"*Error:*\n```\n{err}\n```")

    if extra:
        for k, v in extra.items():
            sval = str(v)
            if len(sval) > 300:
                sval = sval[:300] + "…"
            lines.append(f"*{k}:* {sval}")

    return {"text": "\n".join(lines)}


async def send_google_chat_alert(
    *,
    component: str,
    error: str,
    severity: str = "ERROR",
    provider: str = "",
    call_id: str = "",
    from_number: str = "",
    to_number: str = "",
    assistant_id: str = "",
    organization_id: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> bool:
    """Post a single alert to Google Chat. Returns True iff a message was sent.

    Never raises. Applies severity filtering and dedup/rate-limiting before
    sending. Safe to ``await`` from any async context.

    Args:
        component: High-level category, e.g. "STT", "TTS", "LLM", "Telephony".
        error: The error message / reason.
        severity: "WARNING" | "ERROR" | "FATAL".
        provider: Concrete provider/service label (e.g. "DeepgramSTTService").
        call_id: The call identifier (the headline of the alert).
        from_number, to_number, assistant_id, organization_id: Call context.
        extra: Optional extra key/value pairs appended to the message.
    """
    try:
        severity = (severity or "ERROR").upper()
        if severity not in _SEVERITY_RANK:
            severity = "ERROR"

        if not _is_enabled():
            return False

        webhook = _webhook_url()
        if not webhook:
            # Configured off / not wired up yet -- stay quiet (logged once below).
            return False

        if _SEVERITY_RANK[severity] < _min_severity_rank():
            return False

        dedup_key = f"{call_id}|{component}|{provider}|{(error or '')[:200]}"
        if not _should_send(call_id, dedup_key):
            return False

        payload = _build_message(
            component=component,
            provider=provider,
            severity=severity,
            error=error,
            call_id=call_id,
            from_number=from_number,
            to_number=to_number,
            assistant_id=assistant_id,
            organization_id=organization_id,
            extra=extra,
        )

        # Reuse the shared pooled httpx client (same pattern as call_logger).
        from agents.utils.http_client_pool import HTTPClientPool

        http_pool = await HTTPClientPool.get_instance()
        client = http_pool.get_httpx_client()
        resp = await client.post(webhook, json=payload, timeout=10.0)
        if resp.status_code >= 300:
            logger.warning(
                f"🔔 Google Chat alert returned {resp.status_code} for call "
                f"{call_id}: {resp.text[:200]}"
            )
            return False
        logger.info(f"🔔 Sent {severity} {component} alert for call {call_id or 'unknown'}")
        return True
    except Exception as exc:  # pragma: no cover - alerting must never break a call
        logger.debug(f"🔔 send_google_chat_alert failed (suppressed): {exc}")
        return False


def fire_alert(**kwargs: Any) -> None:
    """Fire-and-forget wrapper around :func:`send_google_chat_alert`.

    Schedules the send on the running event loop without awaiting it, so hot
    paths (observers, webhook handlers) are never blocked on the network. Falls
    back to a blocking send if there is no running loop. Never raises.
    """
    try:
        if not _is_enabled() or not _webhook_url():
            return
        loop = asyncio.get_running_loop()
        loop.create_task(send_google_chat_alert(**kwargs))
    except RuntimeError:
        # No running loop (rare for our async services) -- send synchronously.
        try:
            asyncio.run(send_google_chat_alert(**kwargs))
        except Exception as exc:  # pragma: no cover
            logger.debug(f"🔔 fire_alert sync fallback failed (suppressed): {exc}")
    except Exception as exc:  # pragma: no cover
        logger.debug(f"🔔 fire_alert failed (suppressed): {exc}")


if __name__ == "__main__":  # Manual smoke test: `python agents/services/alerting.py`
    import sys

    msg = sys.argv[1] if len(sys.argv) > 1 else "Test alert from alerting.py"
    ok = asyncio.run(
        send_google_chat_alert(
            component="Test",
            provider="manual",
            severity="ERROR",
            error=msg,
            call_id="manual-test-call",
        )
    )
    print("sent" if ok else "NOT sent (check GOOGLE_CHAT_WEBHOOK_URL / ALERT_ENABLED / severity)")
