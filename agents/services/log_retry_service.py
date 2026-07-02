"""
Background service to retry sending logs for calls that didn't send initially.
This handles cases where webhooks arrive after the call handler container has cleaned up.
"""

import asyncio
import os
import socket
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone, timedelta
from loguru import logger

from .call_details import call_details_service
from .call_logger import CallLogger, cleanup_stale_call_loggers
from agents.utils.cost import resend_cost_webhooks_from_persisted_data
from agents.utils.mongo_executor import mongo_to_thread
from agents.utils.call_context import cleanup_stale_call_logs


def parse_san_timestamp(value: Optional[str]) -> Optional[datetime]:
    """Parse SAN-provided timestamps (which may be in multiple formats)."""
    if not value:
        return None
    value = value.strip()
    if not value:
        return None
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%f",
    ]
    for fmt in formats:
        try:
            parsed = datetime.strptime(value, fmt)
            return parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    logger.debug(f"⚠️ Unable to parse SAN timestamp: {value}")
    return None


class LogRetryService:
    """Background service to retry sending logs for calls that didn't send initially.
    
    This service uses distributed locking to ensure only one container processes each call,
    preventing duplicate webhook sends and race conditions.
    """
    
    def __init__(self, check_interval: int = 300, enabled: bool = True):
        """
        Args:
            check_interval: How often to check for pending logs (seconds). Connection service
                sets this from ``LOG_RETRY_CHECK_INTERVAL_SECONDS`` (default 300).
            enabled: Whether retry logic is enabled (default: True). If False, retry service will not process any calls.
        """
        self.check_interval = check_interval
        self.enabled = enabled
        self.running = False
        self.task: Optional[asyncio.Task] = None
        # Fast, lightweight reconciliation pass for recently ended calls.
        self.reconcile_enabled = os.getenv("ENABLE_LOG_RECONCILIATION", "true").lower() in ("true", "1", "yes")
        self.reconcile_interval = int(os.getenv("LOG_RECONCILIATION_INTERVAL_SECONDS", "60"))
        self.reconcile_limit = int(os.getenv("LOG_RECONCILIATION_LIMIT", "20"))
        self.cost_reconcile_enabled = os.getenv("ENABLE_COST_RECONCILIATION", "true").lower() in ("true", "1", "yes")
        self.cost_reconcile_interval = int(os.getenv("COST_RECONCILIATION_INTERVAL_SECONDS", "120"))
        self.cost_reconcile_limit = int(os.getenv("COST_RECONCILIATION_LIMIT", "25"))
        self._last_pending_retry_at: Optional[datetime] = None
        self._last_reconcile_at: Optional[datetime] = None
        self._last_cost_reconcile_at: Optional[datetime] = None
        # tracemalloc baseline snapshot, captured on first sweep after
        # tracing is turned on via MongoDB config. Used to compute "top
        # memory growers since last sweep" diffs for leak-hunting.
        self._tracemalloc_baseline: Any = None
        self.loop_sleep_seconds = max(
            1,
            min(
                self.check_interval,
                self.reconcile_interval if self.reconcile_enabled else self.check_interval,
                self.cost_reconcile_interval if self.cost_reconcile_enabled else self.check_interval,
            ),
        )
        # Generate unique container ID for distributed locking
        self.container_id = self._get_container_id()
        if self.enabled:
            logger.info(f"🆔 Log retry service container ID: {self.container_id} (enabled)")
        else:
            logger.info(f"🆔 Log retry service container ID: {self.container_id} (DISABLED)")
    
    def _get_container_id(self) -> str:
        """Generate a unique identifier for this container instance."""
        # Try to get container/hostname from environment or system
        container_id = os.getenv("HOSTNAME") or os.getenv("CONTAINER_ID") or socket.gethostname()
        # Add process ID to ensure uniqueness
        pid = os.getpid()
        return f"{container_id}-{pid}"
    
    async def start(self):
        """Start the background retry service."""
        if self.running:
            logger.warning("⚠️ Log retry service already running")
            return
        
        self.running = True
        self.task = asyncio.create_task(self._retry_loop())
        logger.info(
            f"🔄 Started log retry service "
            f"(retry interval: {self.check_interval}s, reconcile interval: {self.reconcile_interval}s, loop sleep: {self.loop_sleep_seconds}s)"
        )
    
    async def stop(self):
        """Stop the background retry service."""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        logger.info("🛑 Stopped log retry service")
    
    async def _retry_loop(self):
        """Main loop that periodically checks for and retries pending logs."""
        while self.running:
            try:
                # Clean up in-memory call logs that were never uploaded (prevents OOM).
                # Tightened from 7200s (2h) → 1800s (30 min). Per-call log buffers
                # in _call_logs can be 200-500 KB each (thousands of log lines per
                # call). At 100 concurrent calls × 500 KB × 2h TTL, that's multi-GB
                # of stale log buffers sitting in RAM. 30 min is ample for any
                # post-call recovery path while capping the backlog.
                # Run all sync cleanup scans + gc.collect off the event loop.
                # These are CPU-bound dict scans / a full gen-2 GC sweep that
                # — when run inline on the audio event loop — can stall it for
                # 50–300 ms on a busy connection container, dropping audio
                # frames on every active call. asyncio.to_thread keeps timing
                # and behavior identical while freeing the loop.
                try:
                    _call_logs_stale_secs = float(os.getenv("CALL_LOGS_STALE_SECS", "1800"))
                    removed = await asyncio.to_thread(
                        cleanup_stale_call_logs, _call_logs_stale_secs
                    )
                    if removed:
                        logger.info(
                            f"🧹 Cleaned {removed} stale call log buffer(s) from memory "
                            f"(older than {_call_logs_stale_secs:.0f}s)"
                        )
                except Exception as cleanup_err:
                    logger.warning(f"⚠️ Stale call log cleanup failed: {cleanup_err}")
                # Also prune abandoned in-memory CallLogger instances.
                # send_final_log() now has a try/finally guaranteeing cleanup,
                # so the only survivors here are true leaks (e.g. a CallLogger
                # whose call never reaches send_final_log at all). Reap fast:
                # 1 h hard cap covers the longest expected call duration, and
                # 2 min ended-grace covers brief webhook-arrival lag without
                # letting leaked terminal-state loggers linger.
                try:
                    removed_loggers = await asyncio.to_thread(
                        cleanup_stale_call_loggers, 3600, 120
                    )
                    if removed_loggers:
                        logger.warning(
                            f"🧹 Reaped {removed_loggers} leaked CallLogger instance(s) from memory — "
                            f"investigate why send_final_log did not run for them"
                        )
                except Exception as cleanup_err:
                    logger.warning(f"⚠️ Stale call logger cleanup failed: {cleanup_err}")

                # Stale MCP response buckets — multi-container / session-id
                # mismatches can leave these held forever otherwise.
                try:
                    from core.mcp_calling import cleanup_stale_mcp_responses
                    _mcp_stale_secs = float(os.getenv("MCP_RESPONSES_STALE_SECS", "1800"))
                    removed_mcp = await asyncio.to_thread(
                        cleanup_stale_mcp_responses, _mcp_stale_secs
                    )
                    if removed_mcp:
                        logger.info(f"🧹 Cleaned {removed_mcp} stale MCP response(s) from memory")
                except Exception as mcp_cleanup_err:
                    logger.debug(f"⚠️ MCP response cleanup skipped: {mcp_cleanup_err}")

                # Periodic garbage collection.
                #
                # Originally this ran a full gc.collect() (all generations)
                # every loop tick. Even when wrapped in asyncio.to_thread,
                # this stalls the audio event loop — CPython's gen-2 sweep
                # holds the GIL through most of the object-graph mark phase,
                # so no other coroutine (including the audio sender) can
                # run during it. On a busy connection container this was
                # observed to pause audio for 200–300 ms every 60 seconds,
                # producing audible breaks on every active call.
                #
                # Mitigations:
                # 1. Default disabled. Python's automatic gc still runs
                #    based on allocation thresholds (gc.get_threshold()),
                #    so memory is still reclaimed — we just stop forcing
                #    a guaranteed full sweep on a fixed schedule.
                # 2. When explicitly enabled, only collect generation 0
                #    (young objects). Gen-0 sweeps typically take <5 ms,
                #    well within a 20 ms audio frame tick.
                #
                # Set ENABLE_PERIODIC_GC=true to opt back in to a *small*
                # gen-0 sweep per tick. The old full-sweep behavior is
                # intentionally not exposed because it directly causes
                # the audio breaks this service used to produce.
                if os.getenv("ENABLE_PERIODIC_GC", "false").lower() in ("true", "1", "yes"):
                    try:
                        import gc
                        # Gen-0 only: cheap, releases quickly. Still in a
                        # worker thread so even that small cost is off
                        # the event loop's coroutine scheduling path.
                        gc_removed = await asyncio.to_thread(gc.collect, 0)
                        if gc_removed:
                            logger.debug(f"🧹 gc.collect(0) reclaimed {gc_removed} object(s)")
                    except Exception as gc_err:
                        logger.debug(f"⚠️ periodic gc failed: {gc_err}")

                # CRITICAL FOR MEMORY RECLAIM: glibc's malloc holds freed
                # pages in per-arena free-lists indefinitely, even after
                # Python's ``gc.collect()``. The process's RSS stays high
                # long after peak load subsides, because the OS still thinks
                # the heap is in use. ``malloc_trim(0)`` walks every arena
                # and munmap()s any contiguous free run at the top of the
                # heap, returning pages to the kernel. This is the single
                # biggest knob for "memory went up during a spike and never
                # came back down" in long-running Python on Linux.
                #
                # Cost: ~10-40ms per call, runs on the log-retry loop (not
                # call-path). Skip gated behind env var in case anyone ever
                # sees a latency side-effect.
                # ENABLE_PERIODIC_MALLOC_TRIM flag now comes from the MongoDB
                # ``config`` collection (with env-var fallback for backward
                # compatibility). Flip it in Mongo without restarting.
                try:
                    from agents.utils.dynamic_config import get_bool as _dc_get_bool
                    _trim_enabled = await _dc_get_bool("ENABLE_PERIODIC_MALLOC_TRIM", default=True)
                except Exception:
                    _trim_enabled = os.getenv("ENABLE_PERIODIC_MALLOC_TRIM", "true").lower() in ("true", "1", "yes")

                if _trim_enabled:
                    try:
                        import ctypes
                        import ctypes.util
                        _libc_path = ctypes.util.find_library("c") or "libc.so.6"
                        _libc = ctypes.CDLL(_libc_path, use_errno=True)
                        # malloc_trim returns 1 if memory was actually released, 0 otherwise.
                        # Signature: int malloc_trim(size_t pad) — argtype must be size_t.
                        _libc.malloc_trim.argtypes = [ctypes.c_size_t]
                        _libc.malloc_trim.restype = ctypes.c_int
                        if _libc.malloc_trim(0):
                            logger.debug("🧹 malloc_trim(0) returned free heap pages to the OS")
                    except (OSError, AttributeError, TypeError) as trim_err:
                        # Not on Linux / glibc (mac/alpine-musl), or libc has
                        # no malloc_trim symbol. Silently skip — other OSes
                        # typically reclaim more aggressively on their own.
                        logger.debug(f"⚠️ malloc_trim unavailable on this platform: {trim_err}")
                    except Exception as trim_err:
                        logger.debug(f"⚠️ malloc_trim failed: {trim_err}")

                # ------------------------------------------------------------
                # Tracemalloc — leak-hunting tool, toggled live via MongoDB.
                #
                # Flip ENABLE_TRACEMALLOC = true in the ``config`` collection
                # and within ~30s every container starts tracing and emits
                # periodic snapshot diffs to logs, plus exposes top-allocators
                # via /internal/memory-diagnostics. Flip back to false and
                # tracemalloc stops cleanly.
                #
                # Cost when running: ~10-20% CPU overhead, +30-80 MB RSS
                # (for the traceback table). Cost when off: zero.
                # ------------------------------------------------------------
                try:
                    import tracemalloc
                    from agents.utils.dynamic_config import get_bool as _dc_get_bool

                    _tm_wanted = await _dc_get_bool("ENABLE_TRACEMALLOC", default=False)
                    _tm_running = tracemalloc.is_tracing()

                    if _tm_wanted and not _tm_running:
                        # Start tracing — frames=25 captures a useful stack depth
                        # without being overly expensive.
                        tracemalloc.start(25)
                        # Reset any stashed baseline so first diff-snapshot
                        # starts fresh.
                        self._tracemalloc_baseline = None
                        logger.warning(
                            "🔬 tracemalloc STARTED (live via MongoDB config). "
                            "Expect ~10-20% CPU overhead until ENABLE_TRACEMALLOC=false."
                        )
                    elif not _tm_wanted and _tm_running:
                        tracemalloc.stop()
                        self._tracemalloc_baseline = None
                        logger.warning("🔬 tracemalloc STOPPED (live via MongoDB config).")
                    elif _tm_running:
                        # Take a snapshot and compare to the baseline (or
                        # initialize the baseline on first run).
                        current_snap = tracemalloc.take_snapshot()
                        baseline = getattr(self, "_tracemalloc_baseline", None)
                        if baseline is None:
                            self._tracemalloc_baseline = current_snap
                            logger.info(
                                "🔬 tracemalloc baseline captured — next sweep will report top growers."
                            )
                        else:
                            diff = current_snap.compare_to(baseline, "lineno")
                            top_growers = [
                                d for d in diff if d.size_diff > 100 * 1024  # only show >100 KB growers
                            ][:15]
                            if top_growers:
                                lines = ["🔬 tracemalloc top growers since baseline (size_diff, count_diff, location):"]
                                for d in top_growers:
                                    frame = d.traceback[0] if d.traceback else None
                                    loc = f"{frame.filename}:{frame.lineno}" if frame else "<unknown>"
                                    lines.append(
                                        f"    +{d.size_diff / (1024*1024):.2f} MB   "
                                        f"+{d.count_diff:>6d} objs   {loc}"
                                    )
                                logger.info("\n".join(lines))
                            else:
                                logger.debug("🔬 tracemalloc: no significant growers since baseline")
                            # Roll the baseline forward so each report shows
                            # growth SINCE THE LAST sweep, not since start —
                            # makes per-iteration signal easier to read.
                            self._tracemalloc_baseline = current_snap
                except Exception as _tm_err:
                    logger.debug(f"⚠️ tracemalloc periodic step failed: {_tm_err}")
                # Skip processing if retry is disabled
                if not self.enabled:
                    logger.debug("⏭️ Log retry service is disabled, skipping processing")
                else:
                    now = datetime.now(timezone.utc)
                    should_run_pending = (
                        self._last_pending_retry_at is None
                        or (now - self._last_pending_retry_at).total_seconds() >= self.check_interval
                    )
                    if should_run_pending:
                        await self._process_pending_logs()
                        self._last_pending_retry_at = now
                    if self.reconcile_enabled:
                        should_run_reconcile = (
                            self._last_reconcile_at is None
                            or (now - self._last_reconcile_at).total_seconds() >= self.reconcile_interval
                        )
                        if should_run_reconcile:
                            await self._process_reconciliation_candidates()
                            self._last_reconcile_at = now
                    if self.cost_reconcile_enabled:
                        should_run_cost_reconcile = (
                            self._last_cost_reconcile_at is None
                            or (now - self._last_cost_reconcile_at).total_seconds() >= self.cost_reconcile_interval
                        )
                        if should_run_cost_reconcile:
                            await self._process_cost_reconciliation_candidates()
                            self._last_cost_reconcile_at = now
            except Exception as e:
                logger.error(f"❌ Error in log retry loop: {e}")
                import traceback
                logger.error(traceback.format_exc())
            
            # Wait before next check
            try:
                await asyncio.sleep(self.loop_sleep_seconds)
            except asyncio.CancelledError:
                break
    
    def _recreate_call_logger_from_mongodb(self, call_details: Dict[str, Any]) -> Optional[CallLogger]:
        """
        Recreate CallLogger instance from MongoDB call details.
        
        Args:
            call_details: Complete call details document from MongoDB
            
        Returns:
            CallLogger instance or None if recreation fails
        """
        try:
            call_id = call_details.get("call_id", "")
            session_id = call_details.get("session_id", "")
            
            # Get agent config from call_details
            full_agent_config = call_details.get("full_agent_config", {})
            if not full_agent_config:
                # Fallback to call_data structure
                call_data = call_details.get("call_data", {})
                if call_data:
                    full_agent_config = {"callData": call_data}
            
            # Extract phone numbers
            from_phone = call_details.get("from_phone", "")
            to_phone = call_details.get("to_phone", "")
            
            # Get webhook URL from config
            webhook_url = None
            if full_agent_config:
                call_data = full_agent_config.get("callData", {})
                if isinstance(call_data, dict):
                    webhook_url = call_data.get("status_callback")
            
            # Create CallLogger from agent config if available
            if full_agent_config:
                call_logger = CallLogger.from_agent_config(
                    agent_config=full_agent_config,
                    call_id=call_id,
                    webhook_url=webhook_url
                )
            else:
                # Fallback: create basic CallLogger
                call_logger = CallLogger(
                    call_id=call_id,
                    from_number=from_phone,
                    to_number=to_phone,
                    stream_id=session_id or call_id,
                    assistant_id=str(call_details.get("agent_id", "unknown")),
                    organization_id="unleashx",
                    webhook_url=webhook_url
                )

            # Restore transcript from MongoDB
            transcript = call_details.get("transcript", [])
            duration = call_details.get("duration", 0)
            persisted_cost_data = call_details.get("cost_data", {})
            
            # If transcript is empty but duration > 0 and conversation exists, parse conversation back to transcript
            if (not transcript or len(transcript) == 0) and duration > 0:
                conversation = call_details.get("conversation", "")
                if conversation and isinstance(conversation, str) and conversation.strip():
                    try:
                        # Parse conversation string back to transcript format
                        # Format: "Speaker: text\nSpeaker: text\n..."
                        parsed_transcript = []
                        conversation_lines = conversation.strip().split("\n")
                        
                        for line in conversation_lines:
                            line = line.strip()
                            if not line:
                                continue
                            
                            # Split on first colon to separate speaker from text
                            if ":" in line:
                                parts = line.split(":", 1)
                                speaker = parts[0].strip()
                                text = parts[1].strip() if len(parts) > 1 else ""
                                
                                if text:  # Only add non-empty entries
                                    # Use start_time as timestamp (will be set later if available)
                                    timestamp = call_logger.start_time.isoformat() if call_logger.start_time else datetime.now(timezone.utc).isoformat()
                                    parsed_transcript.append({
                                        "timestamp": timestamp,
                                        "speaker": speaker,
                                        "text": text
                                    })
                        
                        if parsed_transcript:
                            transcript = parsed_transcript
                            logger.info(f"📝 Parsed {len(transcript)} transcript entries from conversation field for call {call_id} (duration={duration}s)")
                    except Exception as parse_err:
                        logger.warning(f"⚠️ Failed to parse conversation field for call {call_id}: {parse_err}")
            
            if transcript and isinstance(transcript, list):
                call_logger.transcript = transcript
                logger.info(f"📝 Restored {len(transcript)} transcript entries for call {call_id}")

            # Seed persisted cost snapshot for final-log payload construction.
            # This avoids empty cost_data when retry runs after the original call task is gone.
            if isinstance(persisted_cost_data, dict) and persisted_cost_data:
                call_logger.set_final_cost_data(persisted_cost_data)
                logger.info(f"💰 Restored persisted cost_data for call {call_id}")
            
            # Restore status
            call_status = call_details.get("call_status", "ANSWER")
            call_logger.set_status(call_status)
            
            # Restore timing information
            timestamp_str = call_details.get("timestamp")
            if timestamp_str:
                try:
                    call_logger.start_time = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                except Exception:
                    pass
            
            # CRITICAL: Add telephony webhooks FIRST to enable Ozonetel field mapping
            # add_telephony_webhook maps Ozonetel fields (AudioFile, Duration, Status, EndTime) 
            # to SAN format (recfile, billsec, disposition, end_time)
            telephony_webhooks = call_details.get("telephony_webhooks", [])
            if telephony_webhooks and isinstance(telephony_webhooks, list):
                # Deduplicate webhooks by webhook_received_at timestamp to avoid processing duplicates
                seen_timestamps = set()
                unique_webhooks = []
                for webhook in telephony_webhooks:
                    timestamp = webhook.get("webhook_received_at")
                    if timestamp and timestamp not in seen_timestamps:
                        seen_timestamps.add(timestamp)
                        unique_webhooks.append(webhook)
                    elif not timestamp:  # Include webhooks without timestamp (backward compat)
                        # Use a hash of the webhook content as fallback deduplication key
                        webhook_hash = hash(str(sorted(webhook.items())))
                        if webhook_hash not in seen_timestamps:
                            seen_timestamps.add(webhook_hash)
                            unique_webhooks.append(webhook)
                
                if len(unique_webhooks) < len(telephony_webhooks):
                    logger.debug(f"📊 Deduplicated webhooks: {len(unique_webhooks)} unique from {len(telephony_webhooks)} total for call {call_id}")
                
                for webhook in unique_webhooks:
                    call_logger.add_telephony_webhook(webhook)
                
                # After mapping, extract fields from the mapped webhook payloads
                # The latest webhook in telephony_webhooks will have mapped fields
                if call_logger.telephony_webhooks:
                    latest_mapped_webhook = call_logger.telephony_webhooks[-1]
                    
                    # Extract end_time from mapped webhook (Ozonetel EndTime -> end_time)
                    end_time_value = latest_mapped_webhook.get("end_time")
                    if end_time_value and not call_logger.end_time:
                        end_time_parsed = parse_san_timestamp(end_time_value)
                        if end_time_parsed:
                            call_logger.end_time = end_time_parsed
                            logger.info(f"🕒 Restored end_time from webhook: {end_time_parsed}")
                        else:
                            # Try Ozonetel format: "YYYY-MM-DD HH:MM:SS" (fallback)
                            try:
                                end_time_parsed = datetime.strptime(str(end_time_value), "%Y-%m-%d %H:%M:%S")
                                end_time_parsed = end_time_parsed.replace(tzinfo=timezone.utc)
                                call_logger.end_time = end_time_parsed
                                logger.info(f"🕒 Restored end_time from webhook (Ozonetel format): {end_time_parsed}")
                            except (ValueError, TypeError):
                                pass
                    
                    # billsec is already set by add_telephony_webhook (from mapped payload)
                    # provider_billsec is set during add_telephony_webhook for both SAN and Ozonetel
                    
                    # recording URL is already set by add_telephony_webhook (set_san_recording_url called)
                    # san_recording_url is set during add_telephony_webhook for both SAN and Ozonetel
                    
                    # disposition is already set by add_telephony_webhook (set_status_from_disposition called)
                    # _san_disposition is set during add_telephony_webhook for both SAN and Ozonetel
                    
                    logger.info(f"✅ Restored webhook data: billsec={call_logger.provider_billsec}, "
                              f"recording={call_logger.san_recording_url}, "
                              f"disposition={call_logger._san_disposition}, "
                              f"end_time={call_logger.end_time}")
            
            # Restore recording URLs if available (may have been set from other sources)
            recording_urls = call_details.get("recording_urls", {})
            if recording_urls and isinstance(recording_urls, dict):
                call_logger.recording_urls = recording_urls
                logger.info(f"📹 Restored recording URLs: {recording_urls}")
            
            # Mark call as ended (since we have end_time)
            if call_logger.end_time:
                call_logger.mark_call_ended_via_san_stop()

            # Align internal_call_id with session_id (SAN Linkedid) and fix global registry keys.
            # __init__ registered under call_id; cleanup() only deletes self.internal_call_id.
            sid = str(session_id).strip() if session_id else ""
            if sid and sid != call_logger.internal_call_id:
                call_logger.internal_call_id = sid
                call_logger.reregister_in_global_registry()
            
            logger.info(f"✅ Recreated CallLogger for call {call_id} (session_id: {session_id})")
            return call_logger
            
        except Exception as e:
            logger.error(f"❌ Error recreating CallLogger from MongoDB: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    async def _process_pending_logs(self):
        """Process calls with pending logs.
        
        Retries ANY call that has call_logs_status_code != 200, regardless of
        call status or disposition (including "agent ended", "ANSWER", "FAILED", etc).
        For "initiated" calls, only retries if they are older than 10 minutes (likely stuck/failed).
        """
        # Get calls that need retry (5 minutes to 2 hours old)
        # Note: For "initiated" calls, only retries if older than 10 minutes (default)
        pending_calls = await call_details_service.get_calls_with_pending_logs(
            limit=50,  # Process up to 50 at a time
            min_age_minutes=5,  # Wait 5 minutes before retrying (for non-initiated calls)
            max_age_hours=2,  # Don't retry calls older than 2 hours
            initiated_min_age_minutes=10  # Wait 10 minutes before retrying "initiated" calls
        )
        
        if not pending_calls:
            logger.debug("📊 No calls with pending logs found")
            return
        
        logger.info(f"🔄 Processing {len(pending_calls)} calls with pending logs")
        
        successful, failed = await self._retry_calls_batch(
            pending_calls,
            reason="pending-log-retry"
        )
        
        logger.info(f"📊 Retry batch complete: {successful} successful, {failed} failed")

    def _get_reconciliation_candidates_sync(self, query: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
        """Synchronous helper for lightweight reconciliation query."""
        if not call_details_service.is_connected():
            call_details_service._reconnect()
            if not call_details_service.is_connected():
                logger.error("❌ Cannot retrieve reconciliation candidates - MongoDB not connected")
                return []
        cursor = call_details_service.calls_collection.find(query).sort("timestamp", 1).limit(limit)
        results = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            results.append(doc)
        return results

    async def _get_reconciliation_candidates(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Lightweight reconciliation candidates:
        recently ended answered/user-ended calls where delivery/finalization is incomplete.
        """
        now = datetime.now(timezone.utc)
        min_cutoff = now - timedelta(minutes=2)
        max_cutoff = now - timedelta(minutes=90)
        stale_lock_cutoff = now - timedelta(minutes=5)
        query: Dict[str, Any] = {
            "$and": [
                {"timestamp": {"$gte": max_cutoff.isoformat(), "$lt": min_cutoff.isoformat()}},
                {"duration": {"$gte": 5}},
                {
                    "$or": [
                        {"call_status": {"$in": ["user-ended", "agent-ended", "completed", "ANSWER"]}},
                        {"disposition": "ANSWER"},
                    ]
                },
                {
                    "$or": [
                        {"call_logs_status_code": {"$ne": 200}},
                        {"call_logs_status_code": None},
                        {"call_logs_status_code": {"$exists": False}},
                    ]
                },
                {
                    "$or": [
                        {"stored_at": None},
                        {"stored_at": {"$exists": False}},
                        {"final_call_log": None},
                        {"final_call_log": {"$exists": False}},
                    ]
                },
                {
                    "$or": [
                        {"log_retry_processing": {"$exists": False}},
                        {"log_retry_processing.started_at": {"$lt": stale_lock_cutoff.isoformat()}},
                        {"log_retry_processing": None},
                    ]
                },
            ]
        }
        try:
            return await mongo_to_thread(
                self._get_reconciliation_candidates_sync,
                query,
                limit,
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB timeout while fetching reconciliation candidates")
            return []
        except Exception as exc:
            logger.warning(f"⚠️ Failed fetching reconciliation candidates: {exc}")
            return []

    async def _retry_calls_batch(self, calls: List[Dict[str, Any]], reason: str) -> tuple[int, int]:
        """Shared retry executor with distributed lock and safe finalization."""
        successful = 0
        failed = 0
        for call_details in calls:
            call_id = str(call_details.get("call_id") or call_details.get("session_id") or "").strip()
            if not call_id:
                continue
            claimed = await call_details_service.claim_call_for_retry(call_id, self.container_id)
            if not claimed:
                logger.debug(f"⏭️ Call {call_id} already being processed by another container, skipping ({reason})")
                continue
            try:
                try:
                    call_logger = await mongo_to_thread(
                        self._recreate_call_logger_from_mongodb,
                        call_details,
                        timeout=10.0
                    )
                except asyncio.TimeoutError:
                    logger.warning(f"⚠️ Timeout recreating CallLogger for call {call_id}, skipping ({reason})")
                    await call_details_service.release_call_retry_lock(call_id, self.container_id)
                    failed += 1
                    continue
                if not call_logger:
                    logger.warning(f"⚠️ Failed to recreate CallLogger for call {call_id}, skipping ({reason})")
                    await call_details_service.release_call_retry_lock(call_id, self.container_id)
                    failed += 1
                    continue
                logger.info(f"📤 Sending final log for call {call_id} ({reason}, container: {self.container_id})")
                await call_logger.send_final_log(force=True)
                updated_call = await call_details_service.get_call_by_id(call_id)
                if not updated_call:
                    updated_call = await call_details_service.get_call_by_session_id(call_id)
                if updated_call and updated_call.get("call_logs_status_code") == 200:
                    successful += 1
                else:
                    failed += 1
                await call_details_service.release_call_retry_lock(call_id, self.container_id)
            except Exception as exc:
                logger.error(f"❌ Error processing call {call_id} ({reason}): {exc}")
                await call_details_service.release_call_retry_lock(call_id, self.container_id)
                failed += 1
        return successful, failed

    async def _process_reconciliation_candidates(self):
        """Fast reconciliation pass for recently ended calls."""
        candidates = await self._get_reconciliation_candidates(limit=max(1, self.reconcile_limit))
        if not candidates:
            logger.debug("📊 No reconciliation candidates found")
            return
        logger.info(f"🧩 Reconciling {len(candidates)} recently ended calls")
        successful, failed = await self._retry_calls_batch(
            candidates,
            reason="lightweight-reconciliation"
        )
        logger.info(f"🧩 Reconciliation batch complete: {successful} successful, {failed} failed")

    async def _get_cost_reconciliation_candidates(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Fetch calls that have cost_data but missing/failed cost webhook delivery."""
        now = datetime.now(timezone.utc)
        min_cutoff = now - timedelta(minutes=2)
        max_cutoff = now - timedelta(hours=24)
        query: Dict[str, Any] = {
            "$and": [
                {"timestamp": {"$gte": max_cutoff.isoformat(), "$lt": min_cutoff.isoformat()}},
                {"duration": {"$gte": 5}},
                {"cost_data": {"$exists": True}},
                {"cost_data": {"$ne": {}}},
                {
                    "$or": [
                        {"cost_webhooks_sent": {"$ne": True}},
                        {"cost_webhook_results": {"$exists": False}},
                        {"cost_webhook_results.stt.sent": {"$ne": True}},
                        {"cost_webhook_results.llm.sent": {"$ne": True}},
                        {"cost_webhook_results.tts.sent": {"$ne": True}},
                    ]
                },
            ]
        }
        try:
            return await mongo_to_thread(
                self._get_reconciliation_candidates_sync,
                query,
                max(1, limit),
                timeout=5.0,
            )
        except Exception as exc:
            logger.warning(f"⚠️ Failed fetching cost reconciliation candidates: {exc}")
            return []

    async def _process_cost_reconciliation_candidates(self):
        """Retry cost webhooks for calls with persisted cost_data."""
        candidates = await self._get_cost_reconciliation_candidates(limit=self.cost_reconcile_limit)
        if not candidates:
            logger.debug("💰 No cost reconciliation candidates found")
            return
        logger.info(f"💰 Reconciling cost webhooks for {len(candidates)} calls")
        successful = 0
        failed = 0
        for call_record in candidates:
            call_id = str(call_record.get("call_id") or "")
            if not call_id:
                continue
            claimed = await call_details_service.claim_call_for_retry(call_id, self.container_id)
            if not claimed:
                continue
            try:
                results = await resend_cost_webhooks_from_persisted_data(call_record)
                ok = bool(results) and all((results.get(k) or {}).get("sent") is True for k in ("stt", "llm", "tts"))
                if ok:
                    successful += 1
                else:
                    failed += 1
            except Exception as exc:
                logger.warning(f"⚠️ Cost reconciliation failed for {call_id}: {exc}")
                failed += 1
            finally:
                await call_details_service.release_call_retry_lock(call_id, self.container_id)
        logger.info(f"💰 Cost reconciliation batch complete: {successful} successful, {failed} failed")

