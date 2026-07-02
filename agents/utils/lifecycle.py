"""Canonical 4-stage call lifecycle and transition helpers.

Stages
------
1. ``initiated``  — call has been triggered (e.g. Ozonetel API accepted the
   outbound request, or an inbound webhook just arrived) but the audio path
   is not yet established.
2. ``running``    — audio is flowing and the pipeline is live.
   - Provider 3  (SAN direct): set when the /outbound WebSocket accepts
   - Provider 8  (Ozonetel + Asterisk): set when the AudioSocket WS connects
   - Provider 9  (Ozonetel CPaaS): set when the CPaaS WebSocket connects
   - Provider 10 (Twilio WS): set when the media-stream WS connects
   - Provider 13 (Twilio): set when the stream is bound
   - Provider 0  (websocket-front): set when the WebSocket accepts
3. ``finalizing`` — audio has stopped and the ``run_bot`` finally block has
   begun the post-call work: sending cost webhooks, sending the status
   callback (``send_final_log``), uploading transcript + logs to S3,
   releasing active_calls entries, etc.
4. ``<terminal>`` — post-call work finished. One of the existing terminal
   values:
     user-ended, agent-ended, completed, failed, busy, noanswer, no-answer,
     cancel, cancelled.

Where state lives
-----------------
Three mirrors need to stay in sync for a given call:

* ``connection.active_calls[call_key]["status"]`` — per-container in-memory
  dict exposed on ``/calls``. The metrics dashboard aggregates these.
* ``CallLogger.status`` — per-call in-memory attribute on the pipeline's
  CallLogger instance. Also forwards to MongoDB via ``set_status``.
* ``unleashx_calls.calls.<call>.call_status`` — persisted source of truth
  used by retry / reconciliation paths.

The helpers below update all three mirrors in the right order and swallow
errors defensively so a status-update failure NEVER breaks the call path.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from loguru import logger


# Canonical stage names. These are the exact strings written to active_calls,
# CallLogger.status, and MongoDB call_status so the dashboard can group on them.
STAGE_INITIATED = "initiated"
STAGE_RUNNING = "running"
STAGE_FINALIZING = "finalizing"

# "active" and "answer" are historical aliases that older code wrote for the
# running stage. Keep them in this set so status-based guards / sweepers
# treat them the same as the canonical "running".
RUNNING_ALIASES = frozenset({STAGE_RUNNING, "active", "answer"})

# "triggered" is a historical alias some provider trigger paths still emit.
INITIATED_ALIASES = frozenset({STAGE_INITIATED, "triggered"})

# Terminal states are post-call, set after all finalizing work is done.
TERMINAL_STATUSES = frozenset({
    "user-ended", "agent-ended", "completed", "failed",
    "busy", "noanswer", "no-answer", "cancel", "cancelled",
    "ended", "hangup", "voicemail",
})


def is_running_stage(status: Optional[str]) -> bool:
    """True if the given status means the pipeline is actively running."""
    return bool(status) and str(status).strip().lower() in RUNNING_ALIASES


def is_initiated_stage(status: Optional[str]) -> bool:
    """True if the given status means the call was triggered but not yet connected."""
    return bool(status) and str(status).strip().lower() in INITIATED_ALIASES


def is_finalizing_stage(status: Optional[str]) -> bool:
    """True if the given status means post-call work is in progress."""
    return bool(status) and str(status).strip().lower() == STAGE_FINALIZING


def is_terminal_stage(status: Optional[str]) -> bool:
    """True if the given status is one of the terminal (post-work) values."""
    return bool(status) and str(status).strip().lower() in TERMINAL_STATUSES


def classify_lifecycle_stage(status: Optional[str]) -> str:
    """Bucket any status string into one of the 4 canonical stages.

    Used by the metrics dashboard to count active_calls entries per stage.
    Unknown statuses fall into 'initiated' as the safest default (the entry
    exists but we can't confidently say more about it).
    """
    s = (status or "").strip().lower()
    if s in TERMINAL_STATUSES:
        return "terminal"
    if s == STAGE_FINALIZING:
        return "finalizing"
    if s in RUNNING_ALIASES:
        return "running"
    if s in INITIATED_ALIASES:
        return "initiated"
    # Anything else (e.g. "webhook_received") behaves like initiated — it's an
    # early-lifecycle state where the call hasn't yet produced audio.
    return "initiated"


def _update_active_calls_entry(active_calls_dict: Optional[Dict[str, Any]], keys, new_status: str) -> int:
    """Set ``status`` on every active_calls entry matching any of the given keys.

    Returns how many entries were updated. Never raises.
    """
    if not isinstance(active_calls_dict, dict):
        return 0
    updated = 0
    seen: set = set()
    for k in keys:
        if not k:
            continue
        s = str(k)
        if s in seen:
            continue
        seen.add(s)
        info = active_calls_dict.get(s)
        if isinstance(info, dict):
            info["status"] = new_status
            updated += 1
    return updated


def _candidate_keys_from_call_logger(call_logger: Any) -> list:
    """Collect every string id that might key this call in active_calls.

    Mirrors the logic used by ``active_call_tracker.release_tracked_call_for_logger``
    so a lifecycle update touches the same entries.
    """
    keys = []
    if call_logger is None:
        return keys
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
            keys.append(str(v))
    try:
        ac = getattr(call_logger, "agent_config", None) or {}
        if isinstance(ac, dict):
            cd = ac.get("callData") or {}
            if isinstance(cd, dict):
                for k in ("call_session_id", "session_id"):
                    sid = cd.get(k)
                    if sid:
                        keys.append(str(sid))
    except Exception:
        pass
    return keys


async def mark_running(call_logger: Any, extra_keys=()) -> None:
    """Transition the call to the ``running`` lifecycle stage.

    Updates (best effort, in this order):
    1. The CallLogger's ``lifecycle_status`` attribute + MongoDB
       ``lifecycle_status`` (via ``CallLogger.set_lifecycle_status``).
       NOTE: we DO NOT touch ``CallLogger.status`` / MongoDB ``call_status``
       — that field's contract is "terminal disposition" (user-ended /
       agent-ended / noanswer / etc.), which the call_logs webhook payload
       relies on. Lifecycle state has its own sidecar field.
    2. Every active_calls entry across candidate keys on this container.
    3. Broadcasts to all peer containers via Redis so containers that
       hold this call's entry (e.g. the trigger container in the multi-
       container / load-balanced case, whose dict is otherwise stuck at
       ``initiated`` forever) can update their local status to ``running``.

    Idempotent: if already in ``running``, does nothing heavy.
    """
    if call_logger is None:
        return
    try:
        # Use set_lifecycle_status — separate sidecar field that does NOT
        # overwrite ``call_status``.
        current = (getattr(call_logger, "lifecycle_status", None) or "").strip().lower()
        if current != STAGE_RUNNING:
            try:
                call_logger.set_lifecycle_status(STAGE_RUNNING)
            except Exception as e:
                logger.debug(f"⚠️ mark_running: set_lifecycle_status failed: {e}")

        # Also sync the connection-local active_calls dict.
        keys = _candidate_keys_from_call_logger(call_logger)
        if extra_keys:
            keys.extend(str(k) for k in extra_keys if k)
        try:
            from agents.utils.active_call_tracker import _active_calls_dict
            updated = _update_active_calls_entry(_active_calls_dict, keys, STAGE_RUNNING)
            if updated:
                logger.debug(f"🛰️ lifecycle: marked {updated} active_calls entry/ies as running")
        except Exception as e:
            logger.debug(f"⚠️ mark_running: active_calls sync failed: {e}")

        # Broadcast to peer containers via Redis so the trigger container
        # (or any other container holding this call's ``active_calls``
        # entry at status "initiated") moves to "running" in lockstep.
        # Without this, the metrics dashboard's per-stage breakdown stays
        # stuck at "initiated" in a multi-container production setup.
        try:
            from agents.utils.active_calls_sync import publish_status_nowait
            publish_status_nowait(keys, STAGE_RUNNING, reason="mark_running")
        except Exception as e:
            logger.debug(f"⚠️ mark_running: peer status broadcast failed: {e}")
    except Exception as e:
        # Defensive outer-catch — lifecycle should never break the call path.
        logger.debug(f"⚠️ mark_running outer failure: {e}")


async def mark_finalizing(call_logger: Any) -> None:
    """Transition the call to the ``finalizing`` lifecycle stage.

    Called at the start of ``run_bot``'s finally block, before any post-call
    work begins (cost webhooks, send_final_log, log upload, etc.). Updates:
    1. CallLogger.status + MongoDB call_status.
    2. active_calls entries on this container.
    3. Broadcasts to peer containers via Redis so the trigger container's
       (or other remote holders') in-memory entry also reflects "finalizing"
       while the pipeline container is doing post-call work. Required for
       the multi-container metrics dashboard to show the call in the
       "finalizing" bucket during post-call work.
    """
    if call_logger is None:
        return
    try:
        # Use set_lifecycle_status — separate sidecar field. Do NOT touch
        # ``call_status``: that preserves the terminal disposition that any
        # earlier disposition handler (set_status_from_disposition for
        # user-ended / agent-ended / noanswer / etc.) already set, which the
        # call_logs webhook's ``call_status`` field depends on.
        try:
            call_logger.set_lifecycle_status(STAGE_FINALIZING)
        except Exception as e:
            logger.debug(f"⚠️ mark_finalizing: set_lifecycle_status failed: {e}")

        keys = _candidate_keys_from_call_logger(call_logger)
        try:
            from agents.utils.active_call_tracker import _active_calls_dict
            updated = _update_active_calls_entry(_active_calls_dict, keys, STAGE_FINALIZING)
            if updated:
                logger.debug(f"🛰️ lifecycle: marked {updated} active_calls entry/ies as finalizing")
        except Exception as e:
            logger.debug(f"⚠️ mark_finalizing: active_calls sync failed: {e}")

        # Broadcast to peers so their local dict's status column advances.
        try:
            from agents.utils.active_calls_sync import publish_status_nowait
            publish_status_nowait(keys, STAGE_FINALIZING, reason="mark_finalizing")
        except Exception as e:
            logger.debug(f"⚠️ mark_finalizing: peer status broadcast failed: {e}")
    except Exception as e:
        logger.debug(f"⚠️ mark_finalizing outer failure: {e}")


def capture_pre_finalize_status(call_logger: Any) -> Optional[str]:
    """Snapshot the status *before* mark_finalizing overwrites it.

    The existing call-end flow (set_status_from_disposition, mark_user_idle_end,
    etc.) may have already set a terminal value like ``user-ended`` before
    run_bot's finally block runs. We capture that so we can restore it after
    the finalizing window closes. Returns the captured status string (lowercased)
    or None if there was no meaningful prior status.
    """
    if call_logger is None:
        return None
    current = (getattr(call_logger, "status", None) or "").strip().lower()
    if not current:
        return None
    # Ignore non-terminal pre-values — we only want to restore if a terminal
    # was already determined. If it wasn't, the run_bot exit will emit one.
    if current in TERMINAL_STATUSES:
        return current
    return None


async def mark_terminal(call_logger: Any, terminal_status: Optional[str]) -> None:
    """Apply the terminal status after finalizing work completes.

    If a terminal was captured before finalizing started, restore it. If not,
    fall back to 'completed'. Also syncs active_calls (though entries will
    typically be released moments later, the short window between this
    transition and the explicit release is what makes the dashboard show
    accurate counts without 'finalizing' lingering).

    Broadcasts the terminal status to peer containers too, so any
    remote container holding the entry transitions through finalizing →
    terminal correctly before the release broadcast finally pops the key.
    """
    if call_logger is None:
        return
    target = terminal_status if terminal_status in TERMINAL_STATUSES else "completed"
    try:
        # For terminal: mirror the disposition in BOTH fields.
        #   - ``call_status`` (legacy field, goes into the webhook payload) —
        #     only set if not already at this value, so we don't clobber a
        #     more-specific disposition (e.g. set_status_from_disposition
        #     may have already stored "user-ended"; if ``target`` here is
        #     the same captured value, the write is a no-op).
        #   - ``lifecycle_status`` (new sidecar field, drives the dashboard
        #     4-stage breakdown and the cross-container peer broadcast).
        try:
            current_call_status = (getattr(call_logger, "status", None) or "").strip().lower()
            if current_call_status != target:
                call_logger.set_status(target)
        except Exception as e:
            logger.debug(f"⚠️ mark_terminal: set_status failed: {e}")
        try:
            call_logger.set_lifecycle_status(target)
        except Exception as e:
            logger.debug(f"⚠️ mark_terminal: set_lifecycle_status failed: {e}")

        keys = _candidate_keys_from_call_logger(call_logger)
        try:
            from agents.utils.active_call_tracker import _active_calls_dict
            updated = _update_active_calls_entry(_active_calls_dict, keys, target)
            if updated:
                logger.debug(f"🛰️ lifecycle: marked {updated} active_calls entry/ies as {target}")
        except Exception as e:
            logger.debug(f"⚠️ mark_terminal: active_calls sync failed: {e}")

        # Broadcast terminal status — peers briefly show it before the
        # release broadcast (which fires next) removes the entry entirely.
        try:
            from agents.utils.active_calls_sync import publish_status_nowait
            publish_status_nowait(keys, target, reason="mark_terminal")
        except Exception as e:
            logger.debug(f"⚠️ mark_terminal: peer status broadcast failed: {e}")
    except Exception as e:
        logger.debug(f"⚠️ mark_terminal outer failure: {e}")
