"""Max-call-duration watcher.

Spawns an async task that hangs up a live call once it exceeds the
configured `call_settings.max_call_duration` (seconds). Mirrors the
agent-initiated hangup path used by the LLM `hangup_call` tool, so the
final webhook arrives with `call_status="agent-ended"`.

Typical use:

    watcher = start_max_duration_watcher(
        call_logger=call_logger,
        transport=transport,
        call_id=call_id,
        provider=provider,
        max_duration_seconds=1800,
    )
    try:
        await runner.run(task)
    finally:
        cancel_watcher(watcher)
"""

import asyncio
import os
from typing import Optional

from loguru import logger

# Poll interval — coarse on purpose. With a 30-minute limit, 5s is plenty
# accurate and near-zero CPU. Override with env if needed.
POLL_INTERVAL_SECONDS = float(os.getenv("MAX_CALL_DURATION_POLL_SECONDS", "5.0"))

# Hard ceiling. Even if a config sends something ridiculous, cap it. 4h.
HARD_CEILING_SECONDS = float(os.getenv("MAX_CALL_DURATION_CEILING_SECONDS", "14400"))


def _resolve_max_duration(agent_config: Optional[dict]) -> Optional[float]:
    """Pull max_call_duration from assistant.call_settings.

    Returns None if missing, zero, negative, or non-numeric — meaning
    "no limit, do not start a watcher".
    """
    if not isinstance(agent_config, dict):
        return None
    assistant = agent_config.get("assistant")
    if not isinstance(assistant, dict):
        return None
    call_settings = assistant.get("call_settings")
    if not isinstance(call_settings, dict):
        return None
    raw = call_settings.get("max_call_duration")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        logger.warning(f"⚠️ Ignoring non-numeric max_call_duration={raw!r}")
        return None
    if seconds <= 0:
        return None
    if seconds > HARD_CEILING_SECONDS:
        logger.warning(
            f"⚠️ max_call_duration={seconds}s exceeds ceiling, clamping to {HARD_CEILING_SECONDS}s"
        )
        seconds = HARD_CEILING_SECONDS
    return seconds


async def _watcher(
    call_logger,
    transport,
    call_id: str,
    provider: int,
    max_duration_seconds: float,
) -> None:
    """Sleep until the call exceeds its duration, then hang it up."""
    loop = asyncio.get_event_loop()
    started_monotonic = loop.time()

    try:
        while True:
            await asyncio.sleep(POLL_INTERVAL_SECONDS)

            # Bail early if call already ended through the normal path —
            # cleanup() clears registries but cancellation should beat us
            # to it. This is a belt-and-suspenders check.
            if getattr(call_logger, "end_time", None) is not None:
                return

            elapsed = loop.time() - started_monotonic
            if elapsed < max_duration_seconds:
                continue

            logger.warning(
                f"⏰ Max call duration reached for call {call_id}: "
                f"elapsed={elapsed:.1f}s limit={max_duration_seconds}s "
                f"(provider={provider}) — initiating agent-ended hangup"
            )

            # Mark agent-ended FIRST so set_status_from_disposition()
            # resolves to "agent-ended" when the provider webhook arrives.
            try:
                call_logger.mark_hangup_call_triggered()
            except Exception as mark_err:
                logger.warning(f"⚠️ mark_hangup_call_triggered failed: {mark_err}")

            # Provider-aware hangup. Same path used by the LLM tool.
            try:
                from agents.utils.hangup_call import hangup_call as _hangup
                result = await _hangup(
                    call_id,
                    transport=transport,
                    wait_for_bot=False,  # don't wait — we're force-ending, not finishing a sentence
                    provider=provider,
                )
                if result.get("success"):
                    logger.info(f"✅ Max-duration hangup succeeded for call {call_id}")
                else:
                    logger.error(
                        f"❌ Max-duration hangup failed for call {call_id}: "
                        f"{result.get('error', 'unknown')}"
                    )
            except Exception as hangup_err:
                logger.error(f"❌ Max-duration hangup raised for call {call_id}: {hangup_err}")
                import traceback
                logger.error(traceback.format_exc())

            return
    except asyncio.CancelledError:
        # Normal cancellation when the call ends through any other path.
        raise


def start_max_duration_watcher(
    call_logger,
    transport,
    call_id: str,
    provider: int,
    agent_config: Optional[dict],
) -> Optional[asyncio.Task]:
    """Start the watcher if `max_call_duration` is configured.

    Returns the asyncio.Task (so the caller can cancel it on normal
    call end) or None if no limit is configured.
    """
    max_duration = _resolve_max_duration(agent_config)
    if max_duration is None:
        logger.debug(f"📏 No max_call_duration configured for call {call_id}; watcher skipped")
        return None

    if call_logger is None:
        logger.warning(f"⚠️ Cannot start max-duration watcher for {call_id}: call_logger is None")
        return None

    if provider is None:
        logger.warning(f"⚠️ Cannot start max-duration watcher for {call_id}: provider is None")
        return None

    logger.info(
        f"⏱️ Max-duration watcher armed for call {call_id} "
        f"(limit={max_duration:.0f}s, provider={provider})"
    )
    task = asyncio.create_task(
        _watcher(call_logger, transport, call_id, provider, max_duration),
        name=f"max-duration-watcher:{call_id}",
    )
    return task


async def cancel_watcher(task: Optional[asyncio.Task]) -> None:
    """Cancel a watcher task created by start_max_duration_watcher.

    Safe to call with None or a task that's already done.
    """
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.debug(f"⚠️ Watcher task raised on cancel (non-fatal): {exc}")
