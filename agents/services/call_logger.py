import asyncio
import json
import os
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import httpx

from loguru import logger
from .call_details import (
    call_details_service,
    create_initial_call_record,
    store_complete_transcript,
    update_call_status,
    update_call_log_status_code,
    update_recording_info,
    update_latency_metrics,
    update_final_call_log,
    update_call_times,
    update_time_record,
    update_voicemail_flag,
    claim_final_log_processing,
    release_final_log_processing,
)
from .transcript_regeneration import regenerate_transcript_if_missing
from agents.utils.http_client_pool import HTTPClientPool

# Global registries to store active call_logger instances
# `_active_call_loggers` keeps a unique mapping by internal call_id so
# concurrent calls never clobber each other.
# `_metadata_call_loggers` tracks metadata-provided call IDs (which may be
# reused across calls) and maps them back to the internal IDs.
_active_call_loggers: Dict[str, 'CallLogger'] = {}
_metadata_call_loggers: Dict[str, Dict[str, 'CallLogger']] = {}


class CallLogger:
    """Dynamic call logger for unleashx agents that captures and logs call transcripts immediately."""
    
    def __init__(self, call_id: str, from_number: str = "", to_number: str = "", 
                 stream_id: str = "", assistant_id: str = "", organization_id: str = "",
                 agent_config: Dict[str, Any] = None, webhook_url: str = None, 
                 recording_url: str = None):
        self.original_call_id = call_id
        self.internal_call_id = call_id
        self.call_id = call_id
        self.from_number = str(from_number).strip() if from_number is not None and str(from_number).strip() else None
        self.to_number = str(to_number).strip() if to_number is not None and str(to_number).strip() else None

        call_data_for_provider = agent_config.get("callData", {}) if isinstance(agent_config, dict) else {}
        provider = call_data_for_provider.get("provider", 3) if isinstance(call_data_for_provider, dict) else 3
        is_websocket_front_call = provider == 0
        
        # Validate: Do not create CallLogger if both phone numbers are missing
        if not self.from_number and not self.to_number and not is_websocket_front_call:
            logger.error(f"❌ Cannot create CallLogger for call {call_id}: both from_number and to_number are missing")
            raise ValueError("CallLogger requires at least one phone number (from_number or to_number) - cannot create logger without phone numbers")
        
        self.stream_id = stream_id or call_id
        self.assistant_id = assistant_id or "unleashx-agent"
        self.organization_id = organization_id or "unleashx"
        self.agent_config = agent_config or {}
        call_data = self.agent_config.get("callData", {}) if self.agent_config else {}
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
        if not metadata and isinstance(self.agent_config, dict):
            metadata = self.agent_config.get("metadata", {})
        self.metadata_call_id = None
        if isinstance(metadata, dict):
            metadata_call_id = metadata.get("call_id")
            if metadata_call_id:
                self.metadata_call_id = str(metadata_call_id)
                logger.debug(f"🆔 Metadata call_id detected: {self.metadata_call_id}")
                if not self.internal_call_id:
                    logger.info("🆔 Using metadata call_id as public identifier because internal ID was empty")
                if self.metadata_call_id != (self.internal_call_id or ""):
                    logger.info(
                        f"🆔 Recording metadata call_id '{self.metadata_call_id}' for external reference"
                    )
        
        # Extract webhook URL from agent config if available, otherwise use provided or default
        if agent_config and agent_config.get("callData", {}).get("status_callback"):
            self.webhook_url = agent_config["callData"]["status_callback"]
        else:
            self.webhook_url = webhook_url or "https://ai.tryunleashx.com/call-analysis/session_data_webhook"
        self.recording_url = recording_url
        # Multiple recording URLs for different types
        self.recording_urls = {
            "mixed": recording_url,
            "human": None,
            "assistant": None
        }
        # SAN recording URL from webhook (preferred for mixed recording)
        self.san_recording_url = None
        self.start_time = datetime.now(timezone.utc)
        self.answer_time = None  # When call was actually answered (from SAN ANSWER event)
        self.end_time = None
        self.transcript = []
        self.unused_transcript = []
        self.is_transferred = False
        self.transfer_number = None
        self.status = "completed"
        # Human-readable description shown on the call_logs webhook. Defaults to
        # the telephony-trigger success message; the failure path overrides via
        # ``set_description()`` (or via the module-level
        # ``send_telephony_failure_log`` helper for triggers that never created
        # a CallLogger).
        self.description: Optional[str] = None
        # Lifecycle stage (separate from ``self.status`` / ``call_status``).
        # Holds one of: initiated / running / finalizing / <terminal>.
        # Used by the metrics dashboard's 4-stage breakdown and by the
        # cross-container Redis status broadcast. NEVER merged with
        # ``self.status`` — that field preserves the terminal disposition
        # (user-ended / agent-ended / noanswer / busy / failed / etc.) that
        # the call_logs webhook's ``call_status`` field is contracted to
        # carry.
        self.lifecycle_status = "initiated"
        self._recording_waiters: List[asyncio.Future] = []
        self._recording_ready = bool(recording_url)
        if not self._recording_ready and not self._is_recording_enabled():
            self._recording_ready = True
        self.telephony_webhooks: List[Dict[str, Any]] = []
        self.provider_billsec: Optional[int] = None
        
        # End call reason tracking
        self._hangup_call_triggered = False
        self._user_idle_end = False
        self._san_disposition = None  # Store original SAN disposition
        self._is_voicemail = False  # Track if voicemail was detected
        self.final_cost_data: Dict[str, Any] = {}
        
        # Track if call has actually ended (SAN stop event received)
        # This prevents premature final log sending when client disconnects mid-call
        self._call_ended_via_san_stop = False
        
        # Extract call direction from agent_config, default to "outbound"
        # Check callData.direction first (set when inbound API is called)
        # Also check metadata.inbound_call as fallback
        self.call_direction = "outbound"
        if isinstance(call_data, dict):
            direction = call_data.get("direction", "").strip().lower()
            if direction == "inbound":
                self.call_direction = "inbound"
            elif not direction:  # If direction not set, check metadata.inbound_call flag
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("inbound_call") is True:
                    self.call_direction = "inbound"
        
        # Lock for preventing duplicate send_final_log calls
        self._log_send_lock = asyncio.Lock()
        self._log_sent = False

        # Debouncing for frequent MongoDB updates (prevents task spam under high concurrency)
        self._status_update_task: Optional[asyncio.Task] = None
        self._latency_update_task: Optional[asyncio.Task] = None
        self._pending_status: Optional[str] = None
        self._pending_latency: Optional[Dict[str, Any]] = None

        # Incremental transcript flush — debounced background write to MongoDB
        # after every add_transcript() so the transcript survives worker crash,
        # SIGTERM during deploy, or a webhook arriving on a different container.
        # store_complete_transcript() already preserves existing data when called
        # with an empty list, so partial in-flight snapshots are safe.
        self._incremental_flush_task: Optional[asyncio.Task] = None
        self._INCREMENTAL_FLUSH_DEBOUNCE_SECS = float(
            os.environ.get("TRANSCRIPT_INCREMENTAL_FLUSH_DEBOUNCE_SECS", "2.0")
        )
        
        # TTFB latency tracking. Each list holds ONE entry per turn per
        # component (the min sample that arrived within the turn window),
        # so `mean(list)` produces the correct "average of per-turn TTFBs"
        # for the webhook payload.
        self.stt_ttfb_values = []
        self.tts_ttfb_values = []
        self.llm_ttfb_values = []

        # Per-turn TOTAL LATENCY (VAD end → first TTS audio frame), fed by
        # ``DetailedLatencyObserver`` once per turn. The webhook payload's
        # ``latency_metrics.avg_latency`` is the mean of the 3 SMALLEST values
        # (or fewer if fewer turns were captured), which represents the
        # best-case end-to-end latency the user experienced on this call.
        self.total_latency_values: List[float] = []

        # Track recorded TTFB to prevent EXACT duplicates (same processor,
        # same rounded value) — these come from the MetricsFrame flowing
        # through the pipeline multiple times and aren't real duplicates.
        self._seen_ttfb_records = set()  # Set of (processor_base, rounded_value) tuples

        # Per-turn dedup: track when we last saw a TTFB sample for each
        # processor_base. If the next sample for the same processor arrives
        # within ``_TTFB_TURN_WINDOW_SECS``, treat it as SAME turn and keep
        # only the MIN (in-place update of the list entry). If the gap
        # exceeds the window, it's a new turn → append a fresh entry.
        #
        # This correctly collapses bursts of same-turn samples to their min
        # while still allowing the webhook payload's ``average_ttfb`` to be
        # a true average of per-turn best TTFBs.
        #
        # Map: processor_base -> (last_seen_monotonic_ts, target_list_ref, index_in_list)
        self._ttfb_last_write: Dict[str, Any] = {}
        self._TTFB_TURN_WINDOW_SECS = float(os.environ.get("TTFB_TURN_WINDOW_SECS", "3.0"))
         
        # Use session_id from SAN data (callData) as fallback if call_id is not provided
        # Never generate call_id - always use existing identifiers
        if not self.internal_call_id:
            # Try to get session_id from callData (SAN data)
            # For Ozonetel: call_session_id, for SAN: could be in callData
            session_id_from_call_data = None
            if isinstance(call_data, dict):
                session_id_from_call_data = call_data.get("call_session_id") or call_data.get("session_id")
            
            if session_id_from_call_data:
                self.internal_call_id = str(session_id_from_call_data)
                logger.info(f"🆔 Using session_id from callData (SAN data) as call_id: {self.internal_call_id}")
            else:
                logger.error("❌ CallLogger initialized without call_id and no session_id found in callData (SAN data)")
                raise ValueError("CallLogger requires either call_id parameter or session_id in callData - cannot generate call_id")
        if not self.original_call_id:
            self.original_call_id = self.internal_call_id

        # Ensure stream_id fallback keeps original value for recordings
        if not self.stream_id:
            self.stream_id = self.original_call_id

        # Decide public call identifier exposed to external systems
        if self.metadata_call_id:
            self.call_id = self.metadata_call_id
        else:
            self.call_id = self.internal_call_id
        self.public_call_id = self.call_id

        # Register this call_logger instance globally using the internal ID
        _active_call_loggers[self.internal_call_id] = self

        # Also index by metadata call_id -> internal call_id mapping (supports multiple concurrent calls)
        if self.metadata_call_id:
            meta_map = _metadata_call_loggers.setdefault(self.metadata_call_id, {})
            meta_map[self.internal_call_id] = self
        
        logger.info(
            f"📊 Call logger initialized for call: {self.call_id} (internal_id={self.internal_call_id})"
        )
        logger.info(f"📊 From: {self.from_number} -> To: {self.to_number}")
        logger.info(f"📊 Assistant: {self.assistant_id} | Organization: {self.organization_id}")
        logger.info(f"📊 Webhook URL: {self.webhook_url}")

    def mark_call_ended_via_san_stop(self):
        """Mark that the call has ended.
        
        This should be called when:
        - SAN stop event is received (for ANSWER calls that connected)
        - Disposition is set to BUSY/NOANSWER/FAILED/CANCEL (for failed calls that never connected)
        """
        self._call_ended_via_san_stop = True

    def ensure_end_time(self, reason: str = "unknown") -> datetime:
        """Set end_time once and return it."""
        if not self.end_time:
            self.end_time = datetime.now(timezone.utc)
            logger.info(f"🕒 end_time set for call {self.call_id} ({reason}): {self.end_time}")
        return self.end_time

    def set_answer_time(self, answer_dt: datetime) -> None:
        """Record the call answer time and persist it as the IST ``start_time``.

        Called when the provider signals the call was answered (SAN ANSWER
        event / websocket-front connect). Persists ``start_time`` incrementally
        so it is available even before the call ends.
        """
        self.answer_time = answer_dt
        if not self.start_time or self.start_time > answer_dt:
            self.start_time = answer_dt
        self._schedule_persist_call_times(start=True)

    def _schedule_persist_call_times(self, *, start: bool = False, end: bool = False) -> None:
        """Fire-and-forget persist of top-level IST start_time/end_time.

        ``start_time`` is sourced from ``answer_time`` (call was answered) and
        ``end_time`` from ``end_time`` (hangup). Non-blocking: schedules a
        background task and never raises into the caller. If no event loop is
        running (sync context), the incremental write is skipped — the final
        log path persists both fields anyway.
        """
        mongo_call_id = self.metadata_call_id or self.call_id
        if not mongo_call_id:
            return
        start_dt = self.answer_time if start else None
        end_dt = self.end_time if end else None
        if start_dt is None and end_dt is None:
            return

        async def _do_persist():
            try:
                await update_call_times(mongo_call_id, start_time=start_dt, end_time=end_dt)
            except Exception as e:
                logger.warning(f"⚠️ Failed to persist call times for {mongo_call_id} (non-critical): {e}")

        try:
            asyncio.create_task(_do_persist())
        except RuntimeError:
            # No running event loop — final log path will persist these fields.
            pass

    def _build_audiosocket_recording_urls(self) -> Optional[Dict[str, str]]:
        """Build deterministic AudioSocket recording URLs from session id + env."""
        session_id = self.internal_call_id or self.call_id
        if not session_id:
            return None

        rec_cloudfront = os.getenv("REC_CLOUDFRONT", "").strip()
        s3_prefix = os.getenv("S3_PREFIX", "recordings/").strip()
        s3_bucket = os.getenv("S3_BUCKET", "").strip()
        aws_region = os.getenv("AWS_REGION", "ap-south-1").strip()

        if rec_cloudfront:
            base_url = rec_cloudfront.rstrip("/")
        elif s3_bucket:
            base_url = f"https://{s3_bucket}.s3.{aws_region}.amazonaws.com"
        else:
            return None

        base_key = f"{s3_prefix.rstrip('/')}/{session_id}"
        return {
            "mixed": f"{base_url}/{(base_key + '.wav').lstrip('/')}",
            "human": f"{base_url}/{(base_key + '_human.wav').lstrip('/')}",
            "assistant": f"{base_url}/{(base_key + '_assistant.wav').lstrip('/')}",
        }

    def _apply_ozonetel_recording_url_fallback(self, context: str = "unknown") -> None:
        """Populate mixed/human/assistant URLs for Ozonetel inbound when missing."""
        if not self._is_ozonetel_inbound_call():
            return
        if self.san_recording_url and self.recording_urls.get("human") and self.recording_urls.get("assistant"):
            return

        urls = self._build_audiosocket_recording_urls()
        if not urls:
            return

        if not self.san_recording_url:
            self.set_san_recording_url(urls["mixed"])
        if not self.recording_urls.get("human"):
            self.recording_urls["human"] = urls["human"]
        if not self.recording_urls.get("assistant"):
            self.recording_urls["assistant"] = urls["assistant"]

        logger.info(
            f"📹 Applied Ozonetel recording URL fallback ({context}) for call {self.call_id}: "
            f"mixed={self.recording_urls.get('mixed')}, "
            f"human={self.recording_urls.get('human')}, "
            f"assistant={self.recording_urls.get('assistant')}"
        )
    
    def _is_ozonetel_call(self) -> bool:
        """Check if this is an Ozonetel call (provider == 8 or 9).
        
        Returns:
            True if provider is Ozonetel (8/9), False otherwise
        """
        if isinstance(self.agent_config, dict):
            call_data = self.agent_config.get("callData", {})
            if isinstance(call_data, dict):
                provider = call_data.get("provider", 3)
                return provider in (8, 9)
        return False

    def _is_twilio_ws_call(self) -> bool:
        """Check if this is a Twilio WebSocket Media Streams call (provider == 10).

        Returns:
            True if provider is Twilio WebSocket (10), False otherwise
        """
        if isinstance(self.agent_config, dict):
            call_data = self.agent_config.get("callData", {})
            if isinstance(call_data, dict):
                provider = call_data.get("provider", 3)
                return provider == 10
        return False

    def _is_twilio_ws_inbound_call(self, call_record: Optional[Dict[str, Any]] = None) -> bool:
        """Check if this is a Twilio WebSocket inbound call (provider == 10, direction == inbound).

        For inbound calls the recording webhook may arrive late or not at all
        (depends on REST-API recording setup).  Like Ozonetel inbound, we skip
        the webhook retry loop and compute duration from timestamps.
        """
        for source in [
            (call_record or {}).get("full_agent_config", {}),
            self.agent_config if isinstance(self.agent_config, dict) else {},
        ]:
            cd = source.get("callData", {}) if isinstance(source, dict) else {}
            if isinstance(cd, dict):
                if cd.get("provider") == 10 and (cd.get("direction") or "").strip().lower() == "inbound":
                    return True
        return False

    def _is_ozonetel_inbound_call(self, call_record: Optional[Dict[str, Any]] = None) -> bool:
        """Check if this is an OzonTel inbound call (provider == 8 and direction == inbound).
        
        For inbound calls we don't wait for telephony webhooks; we send final log immediately
        and compute duration from AudioSocket start/end.
        
        Args:
            call_record: Optional MongoDB call record; if provided, use full_agent_config from it
                         (more reliable since agent_config may not have direction set).
        
        Returns:
            True if OzonTel (provider 8) and inbound, False otherwise
        """
        if call_record and isinstance(call_record.get("full_agent_config"), dict):
            cd = call_record["full_agent_config"].get("callData", {}) or {}
            if isinstance(cd, dict):
                provider = cd.get("provider", 3)
                direction = (cd.get("direction") or "").strip().lower()
                if provider == 8 and direction == "inbound":
                    return True
        if isinstance(self.agent_config, dict):
            call_data = self.agent_config.get("callData", {})
            if isinstance(call_data, dict):
                provider = call_data.get("provider", 3)
                direction = (call_data.get("direction") or "").strip().lower()
                if provider == 8 and direction == "inbound":
                    return True
        return False

    def _is_ozonetel_cpass_call(self, call_record: Optional[Dict[str, Any]] = None) -> bool:
        """Check if this is an Ozonetel CPaaS call (provider == 9)."""
        if call_record and isinstance(call_record.get("full_agent_config"), dict):
            cd = call_record["full_agent_config"].get("callData", {}) or {}
            if isinstance(cd, dict):
                provider = cd.get("provider", 3)
                return provider == 9
        if isinstance(self.agent_config, dict):
            call_data = self.agent_config.get("callData", {})
            if isinstance(call_data, dict):
                provider = call_data.get("provider", 3)
                return provider == 9
        return False

    @classmethod
    def from_agent_config(cls, agent_config: Dict[str, Any], call_id: str = None, 
                         webhook_url: str = None, recording_url: str = None) -> 'CallLogger':
        """Create CallLogger instance from agent config."""
        call_data = agent_config.get("callData", {})
        
        # Extract phone numbers
        from_number = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
        to_number = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
        
        # Validate: Do not create CallLogger if both phone numbers are missing
        provider = call_data.get("provider", 3) if isinstance(call_data, dict) else 3
        is_websocket_front_call = provider == 0

        if not from_number and not to_number and not is_websocket_front_call:
            logger.error(f"❌ Cannot create CallLogger.from_agent_config for call {call_id}: both from_phone and to_phone are missing in callData")
            raise ValueError("CallLogger.from_agent_config requires at least one phone number (from_phone or to_phone) in callData - cannot create logger without phone numbers")
        
        # Extract agent details
        agent_details = call_data.get("agent_details", {})
        assistant_config = agent_details.get("assistant", {})
        
        # Extract webhook URL from config, use provided webhook_url as fallback
        config_webhook_url = call_data.get("status_callback")
        final_webhook_url = config_webhook_url or webhook_url
        
        # Use provided call_id or session_id from callData as fallback
        # Never generate call_id - always use existing identifiers
        if not call_id:
            # Try to get session_id from callData (call_session_id for Ozonetel, or other session_id fields)
            session_id = call_data.get("call_session_id") or call_data.get("session_id")
            if session_id:
                call_id = str(session_id)
                logger.info(f"🆔 Using session_id from callData as call_id: {call_id}")
            else:
                logger.error("❌ CallLogger.from_agent_config called without call_id and no session_id in callData")
                raise ValueError("CallLogger.from_agent_config requires either call_id parameter or session_id in callData - cannot generate call_id")
        
        # Extract call direction from callData, default to "outbound"
        # Check callData.direction first (set when inbound API is called)
        # Also check metadata.inbound_call as fallback
        call_direction = "outbound"
        if isinstance(call_data, dict):
            direction = call_data.get("direction", "").strip().lower()
            if direction == "inbound":
                call_direction = "inbound"
            elif not direction:  # If direction not set, check metadata.inbound_call flag
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("inbound_call") is True:
                    call_direction = "inbound"
        
        instance = cls(
            call_id=call_id,
            from_number=from_number,
            to_number=to_number,
            stream_id=call_id,
            assistant_id=str(call_data.get("agent_id", "unknown")),
            organization_id="unleashx",
            agent_config=agent_config,
            webhook_url=final_webhook_url,
            recording_url=recording_url
        )
        
        # Set call_direction explicitly (since it's extracted from callData)
        instance.call_direction = call_direction
        
        return instance

    def add_transcript(self, speaker: str, text: str, is_initial_message: bool = False):
        """Add transcript entry with duplicate prevention."""
        text_trimmed = text.strip()
        
        if not text_trimmed:
            logger.debug(f"📝 Skipping empty transcript entry")
            return
        
        # Check for duplicates - exact match
        for entry in self.transcript:
            if entry["speaker"] == speaker and entry["text"].strip() == text_trimmed:
                logger.debug(f"📝 Skipping duplicate transcript entry: {speaker} - {text_trimmed[:50]}...")
                return
        
        # Determine timestamp first (needed for duplicate checking logic)
        if is_initial_message:
            timestamp = self.start_time.isoformat()
            logger.debug(f"📝 Using call start time for initial message: {timestamp}")
        else:
            timestamp = datetime.now(timezone.utc).isoformat()
        
        # Check if this text is a substring of the last entry (prevent partial duplicates)
        # Only do this if timestamps are close (within 2 seconds) to avoid merging separate utterances
        if self.transcript:
            last_entry = self.transcript[-1]
            if last_entry["speaker"] == speaker:
                last_text = last_entry["text"].strip()
                last_timestamp_str = last_entry.get("timestamp", "")
                
                # Check timestamp proximity - only merge if within 2 seconds
                timestamps_close = False
                try:
                    if last_timestamp_str:
                        try:
                            # Parse last timestamp
                            if 'T' in last_timestamp_str:
                                last_ts = datetime.fromisoformat(last_timestamp_str.replace('Z', '+00:00'))
                            else:
                                last_ts = datetime.now(timezone.utc)
                            
                            # Parse current timestamp
                            if 'T' in timestamp:
                                current_ts = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                            else:
                                current_ts = datetime.now(timezone.utc)
                            
                            time_diff = abs((current_ts - last_ts).total_seconds())
                            timestamps_close = time_diff <= 2.0
                        except Exception:
                            # If timestamp parsing fails, assume not close to be safe
                            timestamps_close = False
                except Exception:
                    timestamps_close = False
                
                # Only merge if timestamps are close (likely same utterance being streamed)
                if timestamps_close:
                    # If new text is contained in last entry, skip it
                    if text_trimmed in last_text and len(text_trimmed) < len(last_text):
                        logger.debug(f"📝 Skipping partial duplicate (substring): {speaker} - {text_trimmed[:50]}... (contained in: {last_text[:50]}...)")
                        return
                    # If last entry is contained in new text, replace last entry instead of adding new one
                    if last_text in text_trimmed and len(last_text) < len(text_trimmed):
                        logger.debug(f"📝 Replacing last entry with complete text: {speaker} - {text_trimmed[:50]}...")
                        self.transcript[-1]["text"] = text_trimmed
                        # Update timestamp to latest
                        self.transcript[-1]["timestamp"] = timestamp
                        return
        
        transcript_entry = {
            "timestamp": timestamp,
            "speaker": speaker,
            "text": text,
        }
        
        # Add initial message at beginning, others at end
        if is_initial_message:
            self.transcript.insert(0, transcript_entry)
            logger.debug(f"📝 Added initial transcript entry at beginning: {speaker} - {text_trimmed[:50]}...")
        else:
            self.transcript.append(transcript_entry)
            logger.debug(f"📝 Added transcript entry: {speaker} - {text_trimmed[:50]}...")
        
        # Log immediately after each addition
        self.log_transcript_entry(transcript_entry)

        # Schedule a debounced background flush to MongoDB. Survives worker
        # crash / SIGTERM / cross-container webhook delivery — the recovery
        # path in _send_final_log_impl and the webhook rehydration both read
        # from MongoDB, so the transcript must be there before the live
        # process is gone.
        self._schedule_incremental_transcript_flush()

    def _schedule_incremental_transcript_flush(self) -> None:
        """Schedule (or coalesce) a debounced background flush of self.transcript to MongoDB."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop (e.g. called from a sync test harness).
            # The end-of-call store_complete_transcript will still cover us.
            return

        existing = self._incremental_flush_task
        if existing is not None and not existing.done():
            # A flush is already pending; it will snapshot self.transcript
            # when it fires, so this new entry will be included.
            return

        self._incremental_flush_task = loop.create_task(self._incremental_flush_runner())

    async def _incremental_flush_runner(self) -> None:
        """Wait out the debounce window, then write the current transcript snapshot to MongoDB."""
        try:
            await asyncio.sleep(self._INCREMENTAL_FLUSH_DEBOUNCE_SECS)

            transcript_snapshot = list(self.transcript or [])
            if not transcript_snapshot:
                return

            mongo_call_id = self.metadata_call_id or self.call_id
            if not mongo_call_id:
                return

            chars_used = sum(len(entry.get("text", "") or "") for entry in transcript_snapshot)
            await store_complete_transcript(
                mongo_call_id,
                transcript_snapshot,
                chars_used=chars_used,
            )
            logger.debug(
                f"📝 Incremental flush stored {len(transcript_snapshot)} transcript entries for call {self.call_id}"
            )
        except asyncio.CancelledError:
            raise
        except Exception as flush_err:
            # Never let a background flush failure crash anything else.
            logger.debug(
                f"📝 Incremental transcript flush failed (non-fatal) for call {self.call_id}: {flush_err}"
            )

    def add_unused_transcript(self, text: str, reason: str = "stt_muted"):
        """Store transcriptions generated while muted and excluded from main processing."""
        text_trimmed = (text or "").strip()
        if not text_trimmed:
            return

        # Prevent duplicate entries across the full list to avoid noisy payloads.
        for entry in self.unused_transcript:
            if entry.get("text", "").strip() == text_trimmed and entry.get("reason") == reason:
                return

        self.unused_transcript.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "speaker": "user",
                "text": text_trimmed,
                "reason": reason,
            }
        )
        logger.debug(f"📝 Stored unused transcript ({reason}): {text_trimmed[:60]}...")

    def reconstruct_transcript_from_messages(self, messages: List[Dict[str, Any]]) -> int:
        """Rebuild transcript from a list of context messages (e.g. context.messages).
        
        Use when transcript is empty but we have conversation in context (e.g. transcript
        capture task failed). Only user/assistant messages with content are added.
        
        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            
        Returns:
            Number of transcript entries added.
        """
        from datetime import datetime, timezone
        if not messages or not isinstance(messages, list):
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        added = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role.lower() not in ("user", "assistant") or not content or not str(content).strip():
                continue
            speaker = "user" if role.lower() == "user" else "assistant"
            self.transcript.append({
                "timestamp": now_iso,
                "speaker": speaker,
                "text": str(content).strip(),
            })
            added += 1
        if added:
            logger.info(f"📝 Reconstructed {added} transcript entries from fallback messages for call {self.call_id}")
        return added

    def log_transcript_entry(self, entry: Dict[str, Any]):
        """Log a single transcript entry immediately."""
        try:
            speaker = entry.get("speaker", "unknown")
            text = entry.get("text", "")
            timestamp = entry.get("timestamp", "")
            
            # Format speaker for better readability
            speaker_emoji = {
                "user": "👤",
                "assistant": "🤖", 
                "system": "💡",
                "agent": "🤖"
            }.get(speaker.lower(), "👤")
            
            logger.info(f"📝 {speaker_emoji} [{speaker.upper()}]: {text}")
            logger.debug(f"📝 Timestamp: {timestamp}")
            
        except Exception as e:
            logger.error(f"❌ Error logging transcript entry: {e}")

    def mark_transfer(self, transfer_number: str):
        """Mark call as transferred."""
        self.is_transferred = True
        self.transfer_number = transfer_number
        logger.info(f"📞 Call marked as transferred to: {transfer_number}")

    def mark_failed(self):
        """Mark call as failed."""
        self.status = "failed"
        logger.info("📞 Call marked as failed")

    def set_description(self, description: str):
        """Set the human-readable description sent on the call_logs webhook."""
        self.description = str(description).strip() if description else None

    def mark_hangup_call_triggered(self):
        """Mark that hangup_call function was triggered (agent ended the call)."""
        self._hangup_call_triggered = True
    
    def mark_voicemail_detected(self):
        """Mark that voicemail was detected."""
        self._is_voicemail = True
        logger.info(f"📞 Voicemail detected marked for call {self.call_id}")
        logger.info(f"📞 Hangup call function triggered for call {self.call_id} (agent-ended)")
        # Persist immediately so rehydrated/recovery loggers keep voicemail=true.
        mongo_call_id = self.metadata_call_id or self.call_id
        async def _safe_update_voicemail():
            try:
                await update_voicemail_flag(
                    is_voicemail=True,
                    call_id=mongo_call_id,
                    session_id=self.internal_call_id,
                )
            except Exception as e:
                logger.debug(f"⚠️ Failed to persist voicemail flag for {self.call_id}: {e}")
        try:
            asyncio.get_running_loop().create_task(_safe_update_voicemail())
        except RuntimeError:
            pass
    
    def mark_user_idle_end(self):
        """Mark that call ended due to user idle (agent ended the call)."""
        self._user_idle_end = True
        logger.info(f"📞 User idle end detected for call {self.call_id} (agent-ended)")
    
    def set_status(self, status: str):
        """Set custom call status."""
        self.status = status
        logger.info(f"📞 Call status set to: {status}")

        # Update call status in MongoDB immediately (non-blocking)
        # Add small delay to stagger operations and avoid overwhelming MongoDB at call start
        # Skip scheduling when no running event loop (e.g. called from thread during log retry)
        mongo_call_id = self.metadata_call_id or self.call_id
        if mongo_call_id:
            async def _safe_update_status():
                try:
                    # Use 0.2s delay to stagger concurrent status updates
                    await update_call_status(mongo_call_id, status, delay=0.2)
                except Exception as e:
                    logger.debug(f"⚠️ Failed to update call status in MongoDB (non-critical): {e}")

            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_safe_update_status())
            except RuntimeError:
                # No running event loop (e.g. called from thread during log retry)
                pass

    def set_lifecycle_status(self, lifecycle_stage: str):
        """Set the lifecycle stage — INDEPENDENT of ``self.status`` / ``call_status``.

        The lifecycle stage is one of: ``initiated``, ``running``, ``finalizing``,
        or a terminal disposition mirror (``user-ended`` / ``agent-ended`` /
        ``noanswer`` / etc.). Used by the metrics dashboard's 4-stage
        breakdown and by the cross-container Redis status broadcast.

        Importantly: this method does NOT touch ``self.status`` or the
        ``call_status`` field in MongoDB. Those retain the terminal
        disposition exactly as the pre-existing call flow set it, so the
        call_logs webhook's ``call_status`` field keeps its contract
        (e.g. ``user-ended``, not ``finalizing``).

        MongoDB write target: ``lifecycle_status`` (new field, sidecar to
        ``call_status``).
        """
        if not lifecycle_stage:
            return
        self.lifecycle_status = lifecycle_stage
        logger.debug(f"🛰️  Call lifecycle stage set to: {lifecycle_stage}")

        mongo_call_id = self.metadata_call_id or self.call_id
        if mongo_call_id:
            async def _safe_update_lifecycle():
                try:
                    from agents.services.call_details import update_lifecycle_status
                    await update_lifecycle_status(mongo_call_id, lifecycle_stage, delay=0.2)
                except Exception as e:
                    logger.debug(f"⚠️ Failed to update lifecycle_status in MongoDB (non-critical): {e}")

            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_safe_update_lifecycle())
            except RuntimeError:
                pass


    @staticmethod
    def is_failed_disposition(disposition: str) -> bool:
        """Check if a disposition represents a failed call.
        
        Any disposition that is not "ANSWER" is considered a failed call.
        This includes: BUSY, NOANSWER, CONGESTION, FAILED, CANCEL, and any other non-ANSWER values.
        
        Args:
            disposition: Disposition value from SAN webhook
            
        Returns:
            True if the disposition represents a failed call, False if ANSWER (successful)
        """
        if not disposition:
            return True  # Empty disposition is considered failed
        
        disposition_upper = disposition.upper()
        # Only ANSWER is successful, everything else is failed
        return disposition_upper != "ANSWER"
    
    def set_status_from_disposition(self, disposition: str):
        """Set call status based on SAN webhook disposition value.
        
        Determines end call reason:
        - If hangup_call was triggered → "agent-ended"
        - If user idle ended the call → "agent-ended"
        - Otherwise → "user-ended" (user hung up)
        - For non-ANSWER dispositions (BUSY, NOANSWER, CONGESTION, etc.), preserve original disposition
        
        Args:
            disposition: Disposition value from SAN webhook (ANSWER, BUSY, NOANSWER, CONGESTION, etc.)
        """
        disposition_upper = disposition.upper() if disposition else ""
        
        # Store original SAN disposition
        self._san_disposition = disposition_upper
        
        # Map SAN disposition values to call status
        status_mapping = {
            "ANSWER": "ANSWER",      # Call was answered and agent worked
            "BUSY": "BUSY",          # User was busy/didn't answer
            "NOANSWER": "NOANSWER",  # User didn't answer
            "NORESPONSE": "NOANSWER",  # Ozonetel CPaaS no-answer variant
            "CONGESTION": "CONGESTION",  # Network congestion/out of order
            "FAILED": "failed",      # Call failed
            "CANCEL": "cancelled",   # Call was cancelled
        }
        
        # Get base status from disposition mapping (use disposition_upper as fallback for unknown dispositions)
        base_status = status_mapping.get(disposition_upper, disposition_upper.lower() if disposition_upper else "failed")
        
        # Determine final status based on end call reason
        # Only apply end call reason logic for ANSWER calls (completed calls)
        if base_status == "ANSWER":
            # Check if agent ended the call (hangup_call or user idle)
            if self._hangup_call_triggered or self._user_idle_end:
                final_status = "agent-ended"
                logger.info(f"📞 Call ended by agent (hangup_call={self._hangup_call_triggered}, user_idle={self._user_idle_end}) for call {self.call_id}")
            else:
                # User ended the call (hung up)
                final_status = "user-ended"
                logger.info(f"📞 Call ended by user for call {self.call_id}")
        else:
            # For non-ANSWER dispositions (BUSY, NOANSWER, CONGESTION, etc.), use the original disposition status
            final_status = base_status
            # These calls never connect, so mark them as ended to allow final log sending
            # (no SAN stop event will come for these failed calls)
            # All non-ANSWER dispositions are failed calls
            if self.is_failed_disposition(disposition):
                self.mark_call_ended_via_san_stop()

        # Voicemail wins over the provider disposition: if an answering machine
        # was detected, the call_status is always "voicemail". (_san_disposition
        # above is still preserved for duration/side-effect logic.)
        if getattr(self, "_is_voicemail", False):
            final_status = "voicemail"

        self.set_status(final_status)
    
    def cleanup(self):
        """Clean up this call_logger instance from global registry."""
        # Cancel pending debounced tasks to prevent task buildup.
        for pending_task in (self._status_update_task, self._latency_update_task):
            if pending_task and not pending_task.done():
                pending_task.cancel()

        # Resolve any waiting futures and release per-call in-memory buffers.
        for waiter in list(self._recording_waiters):
            if not waiter.done():
                waiter.cancel()
        self._recording_waiters.clear()
        self._pending_status = None
        self._pending_latency = None
        self._seen_ttfb_records.clear()
        self.stt_ttfb_values.clear()
        self.tts_ttfb_values.clear()
        self.llm_ttfb_values.clear()
        self.total_latency_values.clear()
        if hasattr(self, "_ttfb_last_write"):
            self._ttfb_last_write.clear()

        # Free potentially large per-call structures.
        self.transcript.clear()
        self.unused_transcript.clear()
        self.telephony_webhooks.clear()
        self.recording_urls.clear()

        # Walk the registries and remove every entry that points at THIS
        # CallLogger instance, regardless of which key it's stored under.
        # ``internal_call_id`` can drift mid-call (e.g. when log_retry_service
        # restores a stale logger and calls ``reregister_in_global_registry``
        # after the original __init__ already inserted under a different
        # internal id), so a key-equality cleanup occasionally misses
        # entries — observed as ``_active_call_loggers=1`` at 0 active_calls.
        removed_ids = set()
        for k, v in list(_active_call_loggers.items()):
            if v is self:
                del _active_call_loggers[k]
                removed_ids.add(k)

        for meta_key, meta_map in list(_metadata_call_loggers.items()):
            for ik, v in list(meta_map.items()):
                if v is self:
                    del meta_map[ik]
                    removed_ids.add(f"{meta_key}:{ik}")
            if not meta_map:
                del _metadata_call_loggers[meta_key]
        if removed_ids:
            logger.debug(f"🧹 Cleaned up call_logger from registry for IDs: {', '.join(removed_ids)}")

        # Proactively release the per-call log buffer in ``agents.utils.call_context``.
        # Normally ``save_and_upload_call_logs`` clears these after successful S3
        # upload. But on failure paths (S3 down, upload timeout, early return)
        # the 200-500 KB buffer was lingering until the 30-min stale sweep.
        # Doing it here collapses that to the moment the CallLogger cleans up,
        # matching the invariant "no per-call state outlives cleanup()".
        try:
            from agents.utils.call_context import clear_call_logs as _cc_clear_logs
            for _k in (self.internal_call_id, self.call_id, self.metadata_call_id, self.original_call_id, self.public_call_id):
                if _k:
                    _cc_clear_logs(str(_k))
        except Exception as _cc_err:
            logger.debug(f"⚠️ call_context log clear failed (non-fatal): {_cc_err}")

        # Proactively release any MCP response bodies held for this call.
        # ``_mcp_responses`` / ``_mcp_base_urls`` at ``core/mcp_calling.py`` are
        # popped when the call matches, but multi-container / session-id races
        # can leave orphans that otherwise sit for the process lifetime.
        try:
            from core import mcp_calling as _mcp
            for _k in (self.internal_call_id, self.call_id, self.metadata_call_id, self.original_call_id, self.public_call_id):
                if not _k:
                    continue
                sk = str(_k)
                if isinstance(getattr(_mcp, "_mcp_responses", None), dict):
                    _mcp._mcp_responses.pop(sk, None)
                if isinstance(getattr(_mcp, "_mcp_base_urls", None), dict):
                    _mcp._mcp_base_urls.pop(sk, None)
        except Exception as _mcp_err:
            logger.debug(f"⚠️ mcp response clear failed (non-fatal): {_mcp_err}")

    def reregister_in_global_registry(self) -> None:
        """Re-sync global registries after ``internal_call_id`` changes.

        ``__init__`` registers using the initial internal id. Mongo log-retry restore
        may set ``internal_call_id`` to ``session_id`` afterward; without re-registering,
        :meth:`cleanup` would fail to remove the stale dict key and instances leak.
        """
        stale_active = [k for k, v in list(_active_call_loggers.items()) if v is self]
        for k in stale_active:
            del _active_call_loggers[k]
        if self.internal_call_id:
            _active_call_loggers[self.internal_call_id] = self

        if self.metadata_call_id:
            meta_map = _metadata_call_loggers.setdefault(self.metadata_call_id, {})
            stale_meta = [k for k, v in list(meta_map.items()) if v is self]
            for k in stale_meta:
                del meta_map[k]
            if self.internal_call_id:
                meta_map[self.internal_call_id] = self
            if not meta_map:
                del _metadata_call_loggers[self.metadata_call_id]
    
    def record_ttfb(self, processor_name: str, ttfb_value: float):
        """Record TTFB latency for a processor with per-turn dedup.

        Per-turn policy: if another TTFB sample for the SAME processor_base
        arrives within ``_TTFB_TURN_WINDOW_SECS`` of the previous one, treat
        them as belonging to the same turn and keep only the MIN (update the
        existing list entry in place). If the gap exceeds the window, treat
        as a new turn and append a fresh entry.

        Net result: ``stt_ttfb_values`` / ``llm_ttfb_values`` /
        ``tts_ttfb_values`` each hold exactly ONE sample per turn per
        component — the lowest observed in that turn. The webhook payload's
        ``average_ttfb`` is then a true average across per-turn best
        measurements, not inflated by duplicate or re-routed samples.

        Args:
            processor_name: Name of the processor (e.g., 'DeepgramSTTService#0',
                'ElevenLabsTTSService#1', 'OpenAILLMService#0').
            ttfb_value: TTFB latency in seconds.
        """
        try:
            import time as _t
            # Remove instance number (#0, #1, etc.) for classification.
            processor_base = processor_name.split('#')[0] if '#' in processor_name else processor_name
            processor_lower = processor_base.lower()

            # Round value to 4 decimal places for exact-duplicate suppression.
            # MetricsFrame flows through every downstream processor so the same
            # metric fires multiple times with identical value — always skip.
            rounded_value = round(ttfb_value, 4)
            dedup_key = (processor_base, rounded_value)
            if dedup_key in self._seen_ttfb_records:
                return
            self._seen_ttfb_records.add(dedup_key)

            # Identify the target list for this processor type.
            # STT is intentionally NOT recorded from MetricsFrame TTFB anymore
            # because streaming-STT services (Deepgram, etc.) report near-zero
            # TTFB values that don't reflect real STT latency. The true STT
            # latency is fed separately via ``record_stt_pipeline_latency``
            # from the DetailedLatencyObserver (frame-level Turn→Transcript
            # timing, which matches user-experienced STT delay).
            target_list: Optional[list] = None
            service_tag = ""
            if processor_lower.endswith("ttsservice"):
                target_list, service_tag = self.tts_ttfb_values, "TTS"
            elif processor_lower.endswith("sttservice"):
                # Skip — observer-fed stt_pipeline_latency is authoritative.
                return
            elif any(keyword in processor_lower for keyword in ["llm", "gpt", "claude", "openai", "anthropic", "azurellm", "cerebras"]):
                target_list, service_tag = self.llm_ttfb_values, "LLM"
            elif "tts" in processor_lower and "stt" not in processor_lower:
                target_list, service_tag = self.tts_ttfb_values, "TTS"
            elif ("stt" in processor_lower or "speech" in processor_lower or "transcription" in processor_lower) and "tts" not in processor_lower:
                # Skip — see note above.
                return
            elif "speak" in processor_lower:
                target_list, service_tag = self.tts_ttfb_values, "TTS (speak)"
            else:
                logger.debug(f"📊 Unknown processor type for TTFB: {processor_name}, skipping")
                return

            # Per-turn dedup: if same processor produced a sample within the
            # turn window, MERGE it with the previous entry by keeping min.
            now = _t.monotonic()
            prev = self._ttfb_last_write.get(processor_base)
            if prev is not None:
                prev_ts, prev_list, prev_idx = prev
                within_turn = (now - prev_ts) <= self._TTFB_TURN_WINDOW_SECS
                if within_turn and prev_list is target_list and 0 <= prev_idx < len(prev_list):
                    old_value = prev_list[prev_idx]
                    if ttfb_value < old_value:
                        prev_list[prev_idx] = ttfb_value
                        logger.debug(
                            f"📊 {service_tag} TTFB updated to min {ttfb_value:.4f}s "
                            f"(was {old_value:.4f}s, same-turn sample) from {processor_name}"
                        )
                    else:
                        logger.debug(
                            f"📊 {service_tag} TTFB same-turn sample {ttfb_value:.4f}s ignored "
                            f"(keeping min={old_value:.4f}s) from {processor_name}"
                        )
                    # Refresh timestamp so the window extends on continued samples.
                    self._ttfb_last_write[processor_base] = (now, target_list, prev_idx)
                    # Continue to MongoDB sync path below (no recurring log spam).
                    new_value_final = prev_list[prev_idx]
                else:
                    # Gap exceeded the turn window → new turn, append fresh entry.
                    target_list.append(ttfb_value)
                    self._ttfb_last_write[processor_base] = (now, target_list, len(target_list) - 1)
                    logger.debug(
                        f"📊 Recorded {service_tag} TTFB: {ttfb_value:.4f}s from {processor_name} "
                        f"(turn #{len(target_list)})"
                    )
                    new_value_final = ttfb_value
            else:
                # First sample ever for this processor → append.
                target_list.append(ttfb_value)
                self._ttfb_last_write[processor_base] = (now, target_list, len(target_list) - 1)
                logger.debug(
                    f"📊 Recorded {service_tag} TTFB: {ttfb_value:.4f}s from {processor_name} "
                    f"(turn #{len(target_list)})"
                )
                new_value_final = ttfb_value
            
            # Update latency metrics in MongoDB after recording TTFB (non-blocking)
            # Debounced to avoid overwhelming MongoDB with frequent updates
            # Calculate current averages and update MongoDB
            avg_latencies = self.get_average_latencies()
            ttfb_counts = self.get_ttfb_counts()
            latency_metrics = {
                "average_ttfb": {
                    "stt": round(avg_latencies["stt"], 4),
                    "tts": round(avg_latencies["tts"], 4),
                    "llm": round(avg_latencies["llm"], 4)
                },
                "ttfb_count": {
                    "stt": ttfb_counts["stt"],
                    "tts": ttfb_counts["tts"],
                    "llm": ttfb_counts["llm"]
                },
                "avg_latency": round(self.get_avg_latency_lowest_n(3), 4)
            }
            mongo_call_id = self.metadata_call_id or self.call_id
            if mongo_call_id:
                try:
                    loop = asyncio.get_running_loop()
                    # Store pending latency for debounced update
                    self._pending_latency = latency_metrics
                    
                    # Cancel existing update task if any
                    if self._latency_update_task and not self._latency_update_task.done():
                        self._latency_update_task.cancel()
                    
                    # Create debounced update task (waits 2s before updating to batch rapid updates)
                    async def _debounced_update_latency():
                        await asyncio.sleep(2.0)  # Debounce delay (longer for latency metrics)
                        if self._pending_latency:
                            try:
                                await update_latency_metrics(mongo_call_id, self._pending_latency, delay=0.0)
                                self._pending_latency = None
                            except Exception as e:
                                logger.debug(f"⚠️ Failed to update latency metrics in MongoDB (non-critical): {e}")
                    
                    self._latency_update_task = loop.create_task(_debounced_update_latency())
                except RuntimeError:
                    # No running event loop - skip update
                    pass
        except Exception as e:
            logger.warning(f"⚠️ Error recording TTFB: {e}")
    
    def record_stt_pipeline_latency(self, stt_latency_seconds: float) -> None:
        """Record a per-turn STT pipeline latency (Turn Decision → Transcript).

        Called from the ``DetailedLatencyObserver`` at STT completion time
        for each turn. This measurement — time from VAD end to final
        transcript — is the user-experienced STT delay and is what the
        webhook payload's ``average_ttfb.stt`` should reflect. It REPLACES
        the per-turn values previously sourced from UnleashX's MetricsFrame
        TTFB, which for streaming STT services like Deepgram reports
        effectively-zero values (since partials are returned continuously
        during the utterance, so "first byte after silence" is ~ms, not
        the full utterance-to-transcript time the user cares about).

        One entry appended per turn (shared turn-dedup timestamp with other
        STT entries so a later MetricsFrame-based STT TTFB sample within
        the same turn window won't double-append).
        """
        try:
            if stt_latency_seconds is None or stt_latency_seconds < 0:
                return
            import time as _t
            now = _t.monotonic()
            # Route into the STT list with per-turn dedup. Use a dedicated
            # synthetic processor_base key so MetricsFrame samples for real
            # STT processors don't collide with this one.
            processor_base = "stt_pipeline_latency"
            prev = self._ttfb_last_write.get(processor_base)
            target_list = self.stt_ttfb_values
            if prev is not None:
                prev_ts, prev_list, prev_idx = prev
                if (now - prev_ts) <= self._TTFB_TURN_WINDOW_SECS and prev_list is target_list and 0 <= prev_idx < len(prev_list):
                    # Same turn — keep the MIN.
                    if stt_latency_seconds < prev_list[prev_idx]:
                        prev_list[prev_idx] = stt_latency_seconds
                    self._ttfb_last_write[processor_base] = (now, target_list, prev_idx)
                    return
            target_list.append(stt_latency_seconds)
            self._ttfb_last_write[processor_base] = (now, target_list, len(target_list) - 1)
            logger.debug(
                f"📊 Recorded STT pipeline latency: {stt_latency_seconds:.4f}s "
                f"(turn #{len(target_list)}) — feeds call_logs webhook's average_ttfb.stt"
            )
        except Exception as e:
            logger.debug(f"⚠️ record_stt_pipeline_latency failed (non-fatal): {e}")

    def record_total_latency(self, total_latency_seconds: float) -> None:
        """Record a per-turn TOTAL LATENCY (VAD end → first TTS audio frame).

        Called from ``DetailedLatencyObserver`` once per turn, when the bot's
        first audio frame is emitted. Feeds the webhook's
        ``latency_metrics.avg_latency`` field, computed via
        ``get_avg_latency_lowest_n`` as the mean of the 3 smallest per-turn
        totals (or fewer if the call ended sooner).
        """
        try:
            if total_latency_seconds is None or total_latency_seconds < 0:
                return
            self.total_latency_values.append(total_latency_seconds)
            logger.debug(
                f"📊 Recorded total latency: {total_latency_seconds:.4f}s "
                f"(turn #{len(self.total_latency_values)}) — feeds avg_latency"
            )
        except Exception as e:
            logger.debug(f"⚠️ record_total_latency failed (non-fatal): {e}")

    def get_avg_latency_lowest_n(self, n: int = 3) -> float:
        """Return the mean of the ``n`` smallest per-turn total latencies.

        If fewer than ``n`` turns were captured, average whatever is there
        (so a 1-turn call returns its single latency, a 2-turn call returns
        the mean of both, etc.). Returns 0.0 if no turns were captured.
        """
        if not self.total_latency_values:
            return 0.0
        smallest = sorted(self.total_latency_values)[:max(1, n)]
        return sum(smallest) / len(smallest)

    def get_average_latencies(self) -> Dict[str, float]:
        """Compute the average TTFB latency per service type for this call.

        By the time we're here, the per-service lists already contain ONE
        sample per turn per component — the MIN observed in that turn —
        because ``record_ttfb`` performs per-turn dedup using a time-window
        heuristic. So arithmetic mean across the list gives the correct
        "average TTFB of per-turn best samples" value that the webhook's
        ``average_ttfb`` field is supposed to carry.

        The first measurement is skipped because it reflects WebSocket
        connection / warm-up cost (e.g. initial Deepgram / OpenAI / ElevenLabs
        handshake) rather than steady-state in-call TTFB.

        Returns:
            Dictionary: ``{'stt': float_mean, 'tts': float_mean, 'llm': float_mean}``.
        """
        # Exclude first measurement (skip [0], calculate from [1:]) —
        # the first sample is startup/warm-up latency for the
        # STT/TTS/LLM socket, not representative of call-time TTFB.
        stt_vals = self.stt_ttfb_values[1:] if len(self.stt_ttfb_values) > 1 else []
        tts_vals = self.tts_ttfb_values[1:] if len(self.tts_ttfb_values) > 1 else []
        llm_vals = self.llm_ttfb_values[1:] if len(self.llm_ttfb_values) > 1 else []

        return {
            "stt": sum(stt_vals) / len(stt_vals) if stt_vals else 0.0,
            "tts": sum(tts_vals) / len(tts_vals) if tts_vals else 0.0,
            "llm": sum(llm_vals) / len(llm_vals) if llm_vals else 0.0,
        }
    
    def get_ttfb_counts(self) -> Dict[str, int]:
        """Get TTFB counts excluding the first measurement (count - 1).
        
        Returns:
            Dictionary with counts: {'stt': int, 'tts': int, 'llm': int}
        """
        return {
            "stt": max(0, len(self.stt_ttfb_values) - 1),
            "tts": max(0, len(self.tts_ttfb_values) - 1),
            "llm": max(0, len(self.llm_ttfb_values) - 1),
        }

    def set_recording_url(self, recording_url: str):
        """Set the recording URL from AWS after upload."""
        self.recording_url = recording_url
        self.recording_urls["mixed"] = recording_url
        logger.info(f"📹 Recording URL set: {recording_url}")
        self._notify_recording_available()
        
        # Update recording info in MongoDB immediately (non-blocking)
        mongo_call_id = self.metadata_call_id or self.call_id
        if mongo_call_id:
            async def _safe_update_recording():
                try:
                    await update_recording_info(
                        mongo_call_id,
                        recording=True,
                        recording_url=recording_url,
                        recording_urls=self.recording_urls.copy()
                    )
                except Exception as e:
                    logger.debug(f"⚠️ Failed to update recording info in MongoDB (non-critical): {e}")
            
            asyncio.create_task(_safe_update_recording())
    
    def set_recording_link(self, recording_link: str):
        """Set the recording link from recording service."""
        self.recording_link = recording_link
        self.recording_urls["mixed"] = recording_link
        logger.info(f"📹 Recording link set: {recording_link}")
        self._notify_recording_available()
    
    def set_recording_urls(self, recording_urls: Dict[str, str]):
        """Set multiple recording URLs for different types.
        
        Note: If SAN recording URL is already set, it will NOT be overwritten for the "mixed" recording.
        This ensures the SAN recording from webhook takes precedence.
        """
        # If SAN recording URL is set, don't overwrite mixed recording
        # Keep human and assistant recordings as they are separate
        if self.san_recording_url and "mixed" in recording_urls:
            # Don't overwrite mixed if SAN recording is set
            # Create a copy without mixed to preserve SAN recording
            recording_urls_copy = recording_urls.copy()
            recording_urls_copy.pop("mixed", None)
            self.recording_urls.update(recording_urls_copy)
            logger.info(f"📹 Recording URLs set (preserving SAN mixed recording): {recording_urls_copy}")
        else:
            # No SAN recording set, update normally
            self.recording_urls.update(recording_urls)
            # Update the main recording_url for backward compatibility
            if recording_urls.get("mixed"):
                self.recording_url = recording_urls["mixed"]
            logger.info(f"📹 Recording URLs set: {recording_urls}")
        if any(url for url in self.recording_urls.values()):
            self._notify_recording_available()
        
        # Update recording info in MongoDB immediately (non-blocking)
        mongo_call_id = self.metadata_call_id or self.call_id
        if mongo_call_id:
            async def _safe_update_recording():
                try:
                    await update_recording_info(
                        mongo_call_id,
                        recording=True,
                        recording_url=self.recording_url,
                        recording_urls=self.recording_urls.copy()
                    )
                except Exception as e:
                    logger.debug(f"⚠️ Failed to update recording info in MongoDB (non-critical): {e}")
            
            asyncio.create_task(_safe_update_recording())
    
    def set_san_recording_url(self, san_recording_url: str):
        """Set the SAN recording URL from webhook (preferred for mixed recording)."""
        logger.info(f"📹 Setting SAN recording URL: {san_recording_url}")
        logger.info(f"📹 Current recording_urls before: {self.recording_urls}")
        self.san_recording_url = san_recording_url
        # Update mixed recording URL to use SAN recording
        self.recording_urls["mixed"] = san_recording_url
        # Also update recording_url for backward compatibility
        self.recording_url = san_recording_url
        logger.info(f"📹 ✅ SAN recording URL set (mixed): {san_recording_url}")
        logger.info(f"📹 Current recording_urls after: {self.recording_urls}")
        self._notify_recording_available()
        
        # Update recording info in MongoDB immediately (non-blocking)
        # Note: This is called from webhook handler, but we still update MongoDB here
        # to ensure the recording URL is available immediately
        mongo_call_id = self.metadata_call_id or self.call_id
        if mongo_call_id:
            async def _safe_update_recording():
                try:
                    await update_recording_info(
                        mongo_call_id,
                        recording=True,
                        recording_url=san_recording_url,
                        recording_urls=self.recording_urls.copy()
                    )
                except Exception as e:
                    logger.debug(f"⚠️ Failed to update recording info in MongoDB (non-critical): {e}")
            
            asyncio.create_task(_safe_update_recording())
    
    def set_final_cost_data(self, cost_data: Optional[Dict[str, Any]]):
        """Set finalized cost data for webhook payload and Mongo call details."""
        self.final_cost_data = cost_data.copy() if isinstance(cost_data, dict) else {}
    
    def get_recording_url(self) -> Optional[str]:
        """Get the recording URL, checking both recording_url and recording_link attributes.
        Returns None if no recording exists (for failed calls).
        """
        # Check SAN recording URL first (preferred for mixed recording)
        if self.san_recording_url:
            logger.debug(f"📹 Using SAN recording URL: {self.san_recording_url}")
            return self.san_recording_url
        # Check if recording_link was set by recording service
        if hasattr(self, 'recording_link') and self.recording_link:
            logger.debug(f"📹 Using recording_link: {self.recording_link}")
            return self.recording_link
        # Check if recording_url was set manually
        if self.recording_url:
            logger.debug(f"📹 Using recording_url: {self.recording_url}")
            return self.recording_url
        # Return None for failed calls (no recording available)
        logger.debug("📹 No recording URL found, returning None")
        return None

    def add_telephony_webhook(self, webhook_data: Optional[Dict[str, Any]]):
        """Attach raw telephony webhook payload for storage."""
        if not webhook_data:
            return
        try:
            if isinstance(webhook_data, dict):
                payload = webhook_data.copy()
            else:
                payload = {"_raw": webhook_data}
            
            # Detect provider from agent_config
            provider = 3  # Default to SAN
            if isinstance(self.agent_config, dict):
                call_data = self.agent_config.get("callData", {})
                if isinstance(call_data, dict):
                    provider = call_data.get("provider", 3)
            
            # If provider is Ozonetel (8 campaign or 9 CPaaS), map to SAN-compatible fields
            if provider in (8, 9):
                # Map Ozonetel AudioFile to recfile (for recording URL)
                audio_file = payload.get("AudioFile") or payload.get("audioFile")
                if audio_file and audio_file != "":
                    payload["recfile"] = audio_file  # Map to SAN recfile format
                    # Also set recording URL directly
                    self.set_san_recording_url(audio_file)
                    logger.info(f"📹 Mapped Ozonetel AudioFile to recording URL: {audio_file}")
                
                # Map Ozonetel Duration/CallDuration to billsec
                ozonetel_duration = payload.get("Duration") or payload.get("duration")
                if not ozonetel_duration or ozonetel_duration == "":
                    ozonetel_duration = payload.get("CallDuration") or payload.get("callDuration")
                
                if ozonetel_duration and ozonetel_duration != "":
                    try:
                        # Parse Ozonetel duration format ("00:00:28" or "00:28")
                        parts = str(ozonetel_duration).split(":")
                        if len(parts) == 3:
                            hours, minutes, seconds = map(int, parts)
                            billsec_value = hours * 3600 + minutes * 60 + seconds
                        elif len(parts) == 2:
                            minutes, seconds = map(int, parts)
                            billsec_value = minutes * 60 + seconds
                        else:
                            billsec_value = int(float(ozonetel_duration))
                        # Map to SAN billsec format
                        payload["billsec"] = billsec_value
                        logger.debug(f"📊 Mapped Ozonetel Duration '{ozonetel_duration}' to billsec: {billsec_value}s")
                    except (TypeError, ValueError) as e:
                        logger.debug(f"⚠️ Could not parse Ozonetel Duration '{ozonetel_duration}': {e}")
                
                # Map Ozonetel status fields to disposition
                # Priority: CustomerStatus > DialStatus > Status
                disposition = None
                customer_status = payload.get("CustomerStatus") or payload.get("customerStatus")
                dial_status = payload.get("DialStatus") or payload.get("dialStatus")
                ozonetel_status = payload.get("Status") or payload.get("status")
                
                if customer_status:
                    customer_status_upper = customer_status.upper()
                    if customer_status_upper == "ANSWERED":
                        disposition = "ANSWER"
                    elif customer_status_upper in ["BUSY", "NOANSWER", "NOTANSWERED", "NORMALUNSPECIFIED", "NORESPONSE"]:
                        disposition = "NOANSWER"
                elif dial_status:
                    dial_status_upper = dial_status.upper()
                    if dial_status_upper == "ANSWERED":
                        disposition = "ANSWER"
                    elif dial_status_upper in ["BUSY", "NOANSWER", "NOTANSWERED", "NORMALUNSPECIFIED", "NORESPONSE"]:
                        disposition = "NOANSWER"
                elif ozonetel_status:
                    status_upper = ozonetel_status.upper()
                    if status_upper == "ANSWERED":
                        disposition = "ANSWER"
                    elif status_upper in ["NOTANSWERED", "NOANSWER", "NORESPONSE"]:
                        disposition = "NOANSWER"
                    elif status_upper in ["BUSY", "FAILED", "CANCEL"]:
                        disposition = status_upper
                
                if disposition:
                    payload["disposition"] = disposition
                    logger.debug(f"📊 Mapped Ozonetel status to disposition: {disposition}")
                
                # Map Ozonetel EndTime to end_time
                end_time = payload.get("EndTime") or payload.get("endTime")
                if end_time and end_time != "":
                    payload["end_time"] = end_time

            # If provider is Twilio (1 = SIP, 10 = WebSocket Media Streams), map Twilio fields
            if provider in (1, 10):
                recording_url = payload.get("RecordingUrl")
                if recording_url and str(recording_url).strip() != "":
                    payload["recfile"] = recording_url
                    self.set_san_recording_url(recording_url)
                    self.recording_urls["twilio_recording"] = recording_url
                    logger.info(f"📹 Mapped Twilio RecordingUrl to recording URL: {recording_url[:80]}...")
                call_duration = payload.get("CallDuration")
                if call_duration is None or str(call_duration).strip() == "":
                    call_duration = payload.get("RecordingDuration")
                if call_duration is not None and str(call_duration).strip() != "":
                    try:
                        billsec_value = int(float(str(call_duration)))
                        if billsec_value >= 0:
                            payload["billsec"] = billsec_value
                            logger.debug(f"📊 Mapped Twilio duration '{call_duration}' to billsec: {billsec_value}s")
                    except (TypeError, ValueError) as e:
                        logger.debug(f"⚠️ Could not parse Twilio duration '{call_duration}': {e}")
                call_status = (payload.get("CallStatus") or "").strip().lower()
                if call_status:
                    if call_status == "completed":
                        payload["disposition"] = "ANSWER"
                    elif call_status == "busy":
                        payload["disposition"] = "BUSY"
                    elif call_status in ("canceled", "cancelled"):
                        payload["disposition"] = "CANCEL"
                    elif call_status in ("no-answer", "failed"):
                        payload["disposition"] = "NOANSWER"
                    else:
                        payload["disposition"] = "ANSWER" if call_status == "in-progress" else call_status.upper()
                    logger.debug(f"📊 Mapped Twilio CallStatus to disposition: {payload.get('disposition')}")
                twilio_timestamp = payload.get("Timestamp")
                if twilio_timestamp and str(twilio_timestamp).strip() != "":
                    payload["end_time"] = twilio_timestamp

            self.telephony_webhooks.append(payload)

            # Capture billable duration if present (now in SAN format after mapping)
            # NOTE: Do NOT use "duration" as fallback - in SAN webhooks, "duration" is total call time,
            # not billable seconds. Only use explicit billsec fields.
            billsec_value = (
                payload.get("billsec")
                or payload.get("bill_sec")
                or payload.get("bill_seconds")
            )
            if billsec_value is not None:
                try:
                    billsec_int = int(float(billsec_value))
                    if billsec_int >= 0:
                        # Only log if value changed to avoid duplicate logs
                        if self.provider_billsec != billsec_int:
                            self.provider_billsec = billsec_int
                            logger.info(f"⏱️ Captured billsec {billsec_int}s for call {self.call_id} (from webhook)")
                        else:
                            # Value unchanged, just update silently
                            self.provider_billsec = billsec_int
                except (TypeError, ValueError):
                    logger.warning(f"⚠️ Could not parse billsec value '{billsec_value}' for call {self.call_id}")
            else:
                logger.debug(f"📊 No billsec value found in webhook payload for call {self.call_id}")
        except Exception as exc:
            logger.debug(f"⚠️ Could not store telephony webhook payload: {exc}")

    def _extract_assistant_config(self) -> Dict[str, Any]:
        """Extract assistant config from available agent config blocks."""
        if not isinstance(self.agent_config, dict):
            return {}
        # Prefer callData agent_details if present
        call_data = self.agent_config.get("callData", {})
        if isinstance(call_data, dict):
            agent_details = call_data.get("agent_details", {})
            if isinstance(agent_details, dict):
                assistant_cfg = agent_details.get("assistant")
                if isinstance(assistant_cfg, dict):
                    return assistant_cfg
        # Fallback to top-level agent_details
        agent_details = self.agent_config.get("agent_details", {})
        if isinstance(agent_details, dict):
            assistant_cfg = agent_details.get("assistant")
            if isinstance(assistant_cfg, dict):
                return assistant_cfg
        # Direct assistant config fallback
        assistant_cfg = self.agent_config.get("assistant")
        if isinstance(assistant_cfg, dict):
            return assistant_cfg
        return {}

    def _is_recording_enabled(self) -> bool:
        """Determine if recording is enabled in assistant settings."""
        assistant_cfg = self._extract_assistant_config()
        call_settings = assistant_cfg.get("call_settings", {})
        if isinstance(call_settings, dict):
            return call_settings.get("call_recording", True)
        return True

    def _should_wait_for_recording(self) -> bool:
        """Decide if send_final_log should pause for external recordings."""
        if not self._is_recording_enabled():
            return False
        status = (self.status or "").lower()
        if status in {"failed", "busy", "noanswer", "cancel", "cancelled"}:
            return False
        return not self._recording_ready

    def _notify_recording_available(self):
        """Notify any pending waiters that recording URLs are ready."""
        if self._recording_ready:
            return
        self._recording_ready = True
        for waiter in list(self._recording_waiters):
            if not waiter.done():
                waiter.set_result(True)
        self._recording_waiters.clear()

    async def _wait_for_recording(self, timeout: float):
        """Await recording availability for up to timeout seconds."""
        if self._recording_ready:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop; cannot wait
            logger.debug("📹 No running event loop; skipping recording wait")
            return
        waiter = loop.create_future()
        self._recording_waiters.append(waiter)
        try:
            await asyncio.wait_for(waiter, timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                f"⏱️ Timed out waiting {timeout}s for recording for call {self.call_id}"
            )
        finally:
            if waiter in self._recording_waiters:
                self._recording_waiters.remove(waiter)

    def print_transcript_summary(self):
        """Print a complete transcript summary."""
        try:
            logger.info("=" * 80)
            logger.info(f"📝 CALL TRANSCRIPT SUMMARY FOR: {self.call_id}")
            logger.info("=" * 80)
            
            if self.transcript and len(self.transcript) > 0:
                for idx, entry in enumerate(self.transcript, 1):
                    speaker = entry.get("speaker", "unknown")
                    text = entry.get("text", "")
                    timestamp = entry.get("timestamp", "")
                    
                    speaker_emoji = {
                        "user": "👤",
                        "assistant": "🤖", 
                        "system": "💡",
                        "agent": "🤖"
                    }.get(speaker.lower(), "👤")
                    
                    logger.info(f"{idx:2d}. {speaker_emoji} [{speaker.upper()}]: {text}")
                    logger.debug(f"    Timestamp: {timestamp}")
                
                logger.info("=" * 80)
                user_count = sum(1 for entry in self.transcript if entry.get('speaker').lower() in ['user', 'customer'])
                assistant_count = sum(1 for entry in self.transcript if entry.get('speaker').lower() in ['assistant', 'agent', 'system'])
                logger.info(f"📊 CALL SUMMARY - Total: {len(self.transcript)} | User: {user_count} | Assistant: {assistant_count}")
                logger.info("=" * 80)
            else:
                logger.warning("⚠️ No transcript available - no messages recorded")
                
        except Exception as e:
            logger.error(f"❌ Error printing transcript summary: {e}")
            import traceback
            logger.error(traceback.format_exc())

    def _determine_final_status(self) -> str:
        """Determine final call status based on end call reason and SAN disposition.

        Returns:
            Final status string: "agent-ended", "user-ended", "answer", or original disposition status
        """
        current_status = self.status
        current_status_lower = (current_status or "").strip().lower()

        # Voicemail takes precedence over every other disposition: if the call
        # hit an answering machine, the terminal call_status is always "voicemail".
        if getattr(self, "_is_voicemail", False):
            return "voicemail"

        # "finalizing" is a lifecycle stage, not a call status. If it ever leaks
        # into self.status (e.g. via MongoDB rehydration or cross-container
        # active_calls sync), treat the call as answered and resolve to a real
        # terminal value below.
        answered_states = {"answer", "completed", "finalizing"}

        if current_status_lower in answered_states:
            if self._hangup_call_triggered or self._user_idle_end:
                return "agent-ended"
            # Recovery / rehydrated loggers don't have reliable end-reason flags
            # (hangup_call / user_idle_end aren't replayed). Fall back to
            # "answer" so we don't falsely report "user-ended".
            if current_status_lower == "finalizing" or getattr(self, "_created_from_mongodb", False):
                return "answer"
            return "user-ended"

        # For other statuses (BUSY, NOANSWER, failed, etc.), return as-is
        return current_status
    
    def _build_transcript_array(self) -> List[Dict[str, str]]:
        """Build merged {role, content} transcript array from self.transcript.

        Consecutive entries from the same role are merged into a single content
        string — matches the format the customer's session_data_webhook expects.
        """
        transcript_array: List[Dict[str, str]] = []
        if not self.transcript:
            return transcript_array
        current_role = None
        current_content_parts: List[str] = []
        for entry in self.transcript:
            role = "assistant" if entry.get("speaker", "").lower() in ["assistant", "agent", "system"] else "user"
            content = entry.get("text", "")
            if role == current_role and current_role is not None:
                current_content_parts.append(content)
                transcript_array[-1]["content"] = " ".join(current_content_parts)
            else:
                current_role = role
                current_content_parts = [content]
                transcript_array.append({"role": role, "content": content})
        return transcript_array

    def _build_chat_array(self) -> List[Dict[str, str]]:
        """Build merged {timestamp, speaker, text} chat array from self.transcript."""
        chat: List[Dict[str, str]] = []
        if not self.transcript:
            return chat
        current_speaker = None
        current_text_parts: List[str] = []
        for entry in self.transcript:
            speaker = entry.get("speaker", "")
            text = entry.get("text", "")
            timestamp = entry.get("timestamp", "")
            speaker_lower = speaker.lower()
            if speaker_lower == current_speaker and current_speaker is not None:
                current_text_parts.append(text)
                chat[-1]["text"] = " ".join(current_text_parts)
            else:
                current_speaker = speaker_lower
                current_text_parts = [text]
                chat.append({"timestamp": timestamp, "speaker": speaker, "text": text})
        return chat

    def _refresh_transcript_in_payload(self, webhook_payload: Dict[str, Any]) -> None:
        """Re-read self.transcript into webhook_payload's transcript/chat/chars_used.

        Why: _prepare_webhook_payload snapshots transcript early; STT callbacks
        (especially the final user utterance on a user-ended call) can still
        append entries to self.transcript during the awaits between payload
        prep and the outbound POST. Calling this immediately before the POST
        closes that race so the customer's webhook receives the same transcript
        we later persist to Mongo.
        """
        if not webhook_payload:
            return
        webhook_payload["transcript"] = self._build_transcript_array()
        webhook_payload["chat"] = self._build_chat_array()
        webhook_payload["chars_used"] = sum(len(entry.get("text", "")) for entry in self.transcript or [])

    def _prepare_webhook_payload(self, time_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Prepare webhook payload according to the specified format."""
        # Only set end_time if not already set
        self.ensure_end_time("prepare_webhook_payload")
        call_data = self.agent_config.get("callData", {})
        is_websocket_front_call = isinstance(call_data, dict) and call_data.get("provider", 3) == 0
        
        # Determine final status based on end call reason
        final_status = self._determine_final_status()
        # Update self.status if it needs to be changed
        if final_status != self.status:
            self.status = final_status
            logger.info(f"📞 Final call status determined: {final_status} for call {self.call_id}")
        
        # Calculate duration - prefer SAN billsec, fallback to timestamps, else 0
        # For failed calls (any non-ANSWER), duration is always 0 since call never connected
        duration = 0
        duration_source = "none"
        # Primary signal: SAN/telephony disposition. Fallback to final status so retry
        # flows still keep failed calls at duration=0 even if disposition wasn't restored.
        # NOTE: "user-ended"/"agent-ended" represent answered calls and should not
        # be treated as failed when disposition is missing.
        is_failed_call = False
        if self._san_disposition:
            is_failed_call = self.is_failed_disposition(self._san_disposition)
        elif self.status:
            status_upper = str(self.status).upper()
            answered_like_statuses = {"ANSWER", "USER-ENDED", "AGENT-ENDED", "COMPLETED"}
            is_failed_call = status_upper not in answered_like_statuses
        
        # A "failed" disposition (anything not ANSWER, e.g. voicemail) normally means
        # the call never connected → duration 0. BUT if answer_time is set, audio
        # actually flowed (answered call that hit voicemail / early hangup), so report
        # the real connected duration from the branches below instead of forcing 0.
        if is_failed_call and not self.answer_time:
            # Failed calls that never connected have no duration
            duration = 0
            duration_source = "failed_call"
        else:
            # Try to get billsec from provider_billsec first
            billsec = self.provider_billsec
            
            # If provider_billsec is not set, try to extract from stored webhooks
            if billsec is None and self.telephony_webhooks:
                for webhook in reversed(self.telephony_webhooks):  # Check most recent first
                    if isinstance(webhook, dict):
                        billsec_value = (
                            webhook.get("billsec")
                            or webhook.get("bill_sec")
                            or webhook.get("bill_seconds")
                            or webhook.get("CallDuration")
                            or webhook.get("RecordingDuration")
                        )
                        if billsec_value is not None:
                            try:
                                billsec = int(float(billsec_value))
                                if billsec >= 0:
                                    self.provider_billsec = billsec
                                    break
                            except (TypeError, ValueError):
                                continue
            
            if billsec is not None:
                duration = max(0, int(billsec))
                duration_source = "provider_billsec"
            elif self.end_time and self.answer_time:
                # Use answer_time to end_time for duration (when call was actually answered to when it ended)
                # This is more accurate than start_time (which could be initialization time hours earlier)
                # Only calculate duration if answer_time is available - don't fall back to start_time
                timestamp_diff = (self.end_time - self.answer_time).total_seconds()
                # Only use timestamp difference if it's reasonable (0 to 24 hours)
                # This prevents incorrect calculations from timezone issues or initialization time
                if 0 <= timestamp_diff <= 86400:  # 0 to 24 hours
                    duration = max(0, int(timestamp_diff))
                    duration_source = "end_minus_answer"
                else:
                    # Timestamp difference is unreasonable, likely due to initialization time
                    # or timezone mismatch - don't use it
                    duration = 0
                    duration_source = "invalid_end_minus_answer"
            elif is_websocket_front_call and self.end_time and self.start_time:
                timestamp_diff = (self.end_time - self.start_time).total_seconds()
                if 0 <= timestamp_diff <= 86400:
                    duration = max(0, int(timestamp_diff))
                    duration_source = "end_minus_start_websocket_front"
                else:
                    duration = 0
                    duration_source = "invalid_end_minus_start_websocket_front"
            else:
                # If billsec is not available and answer_time is also not available, set duration to 0
                # We don't use start_time as fallback because it could be set hours before the call actually started
                duration = 0
                duration_source = "missing_billsec_and_answer_time"
        logger.info(f"⏱️ Duration resolved for call {self.call_id}: {duration}s (source={duration_source})")
        
        # Don't update duration incrementally - it will be set via store_call_details()
        # with the final billsec-based value from webhook payload
        # This ensures we only store duration once with the authoritative billsec value
        
        # Get agent details from config
        agent_details = self.agent_config.get("agent_details", {})
        assistant_config = agent_details.get("assistant", {})
        
        # Prepare transcript as array with role and content, merging consecutive entries with the same role
        transcript_array = self._build_transcript_array()

        # Keep muted/generated user text separately from main transcript.
        unused_transcript_array = []
        if self.unused_transcript:
            for entry in self.unused_transcript:
                content = str(entry.get("text", "")).strip()
                if not content:
                    continue
                unused_transcript_array.append(
                    {
                        "role": "user",
                        "content": content,
                        "timestamp": entry.get("timestamp", ""),
                        "reason": entry.get("reason", "stt_muted"),
                    }
                )
        
        # Prepare chat array (matching transcript format with timestamp and speaker)
        # Also merge consecutive entries with the same speaker
        chat = self._build_chat_array()
        
        # Get agent ID from config
        agent_id = str(call_data.get("agent_id", "unknown"))
        platform_agent_id = str(call_data.get("agent_id", "-OayDxcAPpMu6nIfW_8w"))
        
        # Prepare metadata
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
        if not metadata and isinstance(self.agent_config, dict):
            metadata = self.agent_config.get("metadata", {})
        
        if not self.metadata_call_id and isinstance(metadata, dict):
            metadata_call_id_from_metadata = metadata.get("call_id")
            if metadata_call_id_from_metadata:
                self.metadata_call_id = str(metadata_call_id_from_metadata)
                logger.info(f"📊 Set metadata_call_id from agent_config metadata in _prepare_webhook_payload: {self.metadata_call_id}")
        
        agent_details_meta = {
            "name": assistant_config.get("name", "Assistant"),
            "company": "Unleash X"
        }
        
        # Prepare agent config for webhook
        agent_config_webhook = {
            "voice": assistant_config.get("tts", {}).get("voice_name", "alloy"),
            "temperature": assistant_config.get("llm", {}).get("temperature", 0.7)
        }
        
        # Prepare VoIP info
        voip_info = {
            "provider": "san",
            "call_sid": self.stream_id or self.original_call_id or self.call_id
        }
        if isinstance(call_data, dict):
            provider = call_data.get("provider", 3)
            if provider == 0:
                voip_info["provider"] = "websocket-front"
            elif provider == 1:
                voip_info["provider"] = "twilio"
            elif provider in (8, 9):
                voip_info["provider"] = "ozonetel"
        
        # Calculate characters used
        chars_used = sum(len(entry.get("text", "")) for entry in self.transcript)
        
        # Calculate average TTFB latencies (excluding first measurement)
        avg_latencies = self.get_average_latencies()
        ttfb_counts = self.get_ttfb_counts()
        
        # Log latency metrics summary
        logger.info(f"📊 TTFB Metrics Summary - STT: {avg_latencies['stt']:.4f}s ({ttfb_counts['stt']} calls), "
                   f"TTS: {avg_latencies['tts']:.4f}s ({ttfb_counts['tts']} calls), "
                   f"LLM: {avg_latencies['llm']:.4f}s ({ttfb_counts['llm']} calls)")
        
        recording_url = self.get_recording_url()
        
        # Prepare recording_urls with SAN recording URL for mixed if available
        recording_urls_for_payload = self.recording_urls.copy()
        if self.san_recording_url:
            # Override mixed recording with SAN recording URL
            recording_urls_for_payload["mixed"] = self.san_recording_url
            logger.debug(f"📹 Using SAN recording URL for mixed recording in webhook payload")
        
        # Determine call_id for webhook payload
        # Priority: 1) metadata_call_id, 2) metadata.call_id from agent_config, 3) internal_call_id
        webhook_call_id = self.metadata_call_id
        if not webhook_call_id and isinstance(metadata, dict):
            metadata_call_id_from_dict = metadata.get("call_id")
            if metadata_call_id_from_dict:
                webhook_call_id = str(metadata_call_id_from_dict)
                logger.info(f"📊 Using call_id from metadata dict in webhook payload: {webhook_call_id}")
        if not webhook_call_id:
            webhook_call_id = self.internal_call_id
            logger.warning(f"⚠️ Using internal_call_id as call_id in webhook payload: {webhook_call_id} (metadata_call_id was not set)")
        
        logger.info(f"📊 Webhook payload call_id: {webhook_call_id}, metadata_call_id: {self.metadata_call_id}, internal_call_id: {self.internal_call_id}")
        
        webhook_payload = {
            "call_id": webhook_call_id,
            # Use internal_call_id (SAN Linkedid) for session_id, not stream_id
            # stream_id is the WebSocket streamId which is different from SAN call_id
            # For consistency with BUSY/NOANSWER/FAILED calls, use SAN call_id
            "session_id": self.internal_call_id,
            "agent_id": str(agent_id),
            "platform_agent_id": str(platform_agent_id),
            "call_status": self.status,
            "description": self.description or "call triggered to telephony successfully.",
            # ``error_message`` mirrors ``description`` only for failed calls; the
            # success path leaves it empty so downstream consumers can branch on
            # presence/value alone.
            "error_message": (self.description or "") if str(self.status or "").lower() == "failed" else "",
            "duration": duration,
            "call_direction": self.call_direction,  # Include call direction (inbound/outbound)
            "transcript": transcript_array,
            "unused_transcript": unused_transcript_array,
            "recording": assistant_config.get("call_settings", {}).get("call_recording", True),
            "recording_url": recording_url,  # Use actual recording URL (prefers SAN if available)
            "recording_urls": recording_urls_for_payload,  # All recording types (mixed uses SAN if available)
            "chars_used": chars_used,
            "chat": chat,
            "function_calls": [],
            "is_voicemail": self._is_voicemail,  # Include voicemail detection status
            "metadata": {
                "track_id": metadata.get("track_id", "track_456"),
                "phone_number": self.from_number,
                "agent_details": agent_details_meta
            },
            "agent_config": agent_config_webhook,
            "voip": voip_info,
            "time_record": time_record if isinstance(time_record, dict) else {},
            "webhook_source": "unleashx_analysis",
            "latency_metrics": {
                "average_ttfb": {
                    "stt": round(avg_latencies["stt"], 4),
                    "tts": round(avg_latencies["tts"], 4),
                    "llm": round(avg_latencies["llm"], 4)
                },
                "ttfb_count": {
                    "stt": ttfb_counts["stt"],
                    "tts": ttfb_counts["tts"],
                    "llm": ttfb_counts["llm"]
                },
                "avg_latency": round(self.get_avg_latency_lowest_n(3), 4)
            },
            "cost_data": self.final_cost_data if isinstance(self.final_cost_data, dict) else {}
        }
        
        return webhook_payload

    async def send_final_log(self, *args, **kwargs):
        """Public entry that GUARANTEES the CallLogger is removed from
        ``_active_call_loggers`` after final-log processing — regardless of
        early returns, exceptions, or background-task failures.

        Also handles the lifecycle stage transition around post-call work:
        every call that executes this method is doing ``finalizing`` work
        (sending cost webhooks, sending the status-callback webhook,
        uploading logs + context to S3, etc.). So the wrapper:

        1. Snapshots any pre-existing terminal status (e.g. ``noanswer`` set
           by ``set_status_from_disposition`` before ``send_final_log`` was
           spawned — common on no-answer / busy / failed dispositions).
        2. Marks the call as ``finalizing`` so the metrics dashboard shows
           it in the "finalizing" bucket for the duration of post-call work.
        3. Runs the impl.
        4. Restores the captured terminal (or falls back to ``completed``)
           so the final MongoDB ``call_status`` reflects the disposition.

        Why this matters: previously only ``run_bot``'s finally block marked
        ``finalizing``. That covered calls that actually answered. For the
        no-answer / busy / failed paths the pipeline never ran, the flow
        went ``initiated → <terminal>`` directly with no ``finalizing``
        window — even though all the post-call webhooks + uploads still
        happened, they were just invisible on the dashboard.

        Why: ``_send_final_log_impl`` has many early-return paths (idempotency
        guards, lock-claim failures, missing phone numbers, duplicate runners)
        and is also spawned via ``asyncio.create_task`` from many call sites
        without exception handling. Either situation used to leave the
        instance stuck in the global registry, growing RAM until the 2-hour
        stale-GC ran. The ``finally`` below collapses every exit path to the
        same cleanup, so memory is released the moment processing completes.

        The wrapper forwards via ``*args, **kwargs`` so any future parameter
        added to ``_send_final_log_impl`` (e.g. ``defer_active_call_release``)
        flows through without needing a matching signature edit here. This
        prevents the NameError class of bug where the wrapper drops a kwarg.
        """
        # --- Lifecycle: enter "finalizing" stage. Capture any pre-existing
        # terminal status so we can restore it after post-call work completes.
        # All exceptions here are swallowed so lifecycle wiring NEVER blocks
        # the actual post-call work.
        _pre_terminal_status: Optional[str] = None
        try:
            from agents.utils.lifecycle import (
                capture_pre_finalize_status as _lifecycle_capture,
                mark_finalizing as _lifecycle_mark_finalizing,
            )
            _pre_terminal_status = _lifecycle_capture(self)
            await _lifecycle_mark_finalizing(self)
        except Exception as _fin_err:
            logger.debug(f"⚠️ send_final_log: lifecycle mark_finalizing failed (non-fatal): {_fin_err}")

        try:
            await self._send_final_log_impl(*args, **kwargs)
        except Exception as send_err:
            logger.error(
                f"❌ send_final_log raised for {self.call_id}: {send_err}"
            )
            import traceback
            logger.error(traceback.format_exc())
        finally:
            # --- Lifecycle: leave "finalizing" stage by restoring the
            # captured terminal (or defaulting to "completed"). This runs
            # BEFORE cleanup so the final MongoDB write carries the right
            # disposition.
            try:
                from agents.utils.lifecycle import mark_terminal as _lifecycle_mark_terminal
                # Voicemail wins over any captured terminal: if the call hit an
                # answering machine, persist call_status "voicemail". (_is_voicemail
                # is recovered from Mongo inside the impl above if not observed live.)
                _terminal_to_apply = "voicemail" if getattr(self, "_is_voicemail", False) else _pre_terminal_status
                await _lifecycle_mark_terminal(self, _terminal_to_apply)
            except Exception as _term_err:
                logger.debug(f"⚠️ send_final_log: lifecycle mark_terminal failed (non-fatal): {_term_err}")

            try:
                self.cleanup()
            except Exception as cleanup_err:
                logger.error(
                    f"❌ cleanup() failed for {self.call_id} in send_final_log finally: {cleanup_err}"
                )

    async def _send_final_log_impl(self, wait_for_recording: bool = True, recording_wait_timeout: float = 15.0, force: bool = False, fallback_messages: Optional[List[Dict[str, Any]]] = None, defer_active_call_release: bool = False):
        """Internal final-log implementation. Do not call directly — use
        :meth:`send_final_log` so the guaranteed-cleanup wrapper runs.

        Args:
            defer_active_call_release: If True, do not pop the connection
                ``active_calls`` dict here; the caller (e.g. ``run_bot`` in
                ``agent.py``) releases it explicitly after awaiting this plus
                any post-send work (cost webhooks, etc.).
        """

        def _release_active_call_if_applicable(reason: str) -> None:
            """Pop this call from ``connection.active_calls`` unless the
            caller deferred it. Shared by every early-return path below so
            the FastAPI-level tracking dict stays consistent with the
            in-memory CallLogger registry."""
            if defer_active_call_release:
                return
            try:
                from agents.utils.active_call_tracker import release_tracked_call_for_logger
                n = release_tracked_call_for_logger(self, reason=reason)
                if n:
                    logger.info(f"🧹 active_calls: cleared {n} key(s) ({reason}) for {self.call_id}")
            except Exception as rel_err:
                logger.debug(f"active_calls release skipped: {rel_err}")

        # Cancel any pending debounced incremental flush — the canonical
        # store_complete_transcript below writes the full transcript and
        # we don't want a stale debounce to race with it after we return.
        pending_flush = self._incremental_flush_task
        if pending_flush is not None and not pending_flush.done():
            pending_flush.cancel()

        finalize_owner_id = f"{os.getpid()}:{id(self)}:{int(time.time() * 1000)}"
        lock_call_id = self.metadata_call_id or self.call_id
        lock_session_id = self.internal_call_id
        lock_claimed = False
        try:
            from agents.services.call_details import get_call_by_id as _precheck_get_call_by_id
            if lock_call_id:
                precheck_record = await _precheck_get_call_by_id(lock_call_id)
                if (precheck_record or {}).get("call_logs_status_code") == 200:
                    logger.info(
                        f"📊 Early idempotency guard: webhook already sent for {lock_call_id} "
                        f"(call_logs_status_code=200). Skipping send_final_log entry."
                    )
                    _release_active_call_if_applicable("early_idempotency_precheck")
                    return
        except Exception as precheck_err:
            logger.debug(f"⚠️ Early idempotency precheck failed for {self.call_id}: {precheck_err}")
        try:
            lock_claimed = await claim_final_log_processing(
                owner_id=finalize_owner_id,
                call_id=lock_call_id,
                session_id=lock_session_id,
                stale_after_seconds=60,
            )
            if not lock_claimed:
                try:
                    from agents.services.call_details import get_call_by_id as _claim_fail_get_call_by_id
                    claim_fail_record = await _claim_fail_get_call_by_id(lock_call_id) if lock_call_id else None
                    if (claim_fail_record or {}).get("call_logs_status_code") == 200:
                        logger.info(
                            f"📊 Final-log claim denied: webhook already sent for {lock_call_id} "
                            f"(call_logs_status_code=200). Skipping duplicate runner."
                        )
                        _release_active_call_if_applicable("claim_denied_webhook_already_sent")
                        return
                    else:
                        logger.info(
                            f"📊 Final-log processing already claimed for call_id={lock_call_id} "
                            f"session_id={lock_session_id}; skipping duplicate runner."
                        )
                except Exception:
                    logger.info(
                        f"📊 Final-log processing already claimed for call_id={lock_call_id} "
                        f"session_id={lock_session_id}; skipping duplicate runner."
                    )
                return
        except Exception as lock_err:
            logger.warning(f"⚠️ Failed to claim final-log processing lock for {self.call_id}: {lock_err}")
            return

        # Fetch webhook data from MongoDB (multi-container support)
        # This ensures we get billsec, SAN recording URL, disposition, and end_time
        # even if webhook arrived at different container
        # Retry fetching with exponential backoff to handle webhook arrival delays
        # Webhooks can arrive up to 10-15 seconds after call ends in multi-container setups
        max_fetch_attempts = 10  # Increased to 6 attempts to handle delayed webhooks
        fetch_delay = 1.0  # Start with 1 second (increased from 0.5s)
        call_record = None
        webhook_fetched = False
        is_twilio_call = False  # Set when we detect provider == 1 (Twilio sends recording webhook after call-completion)
        is_websocket_front_provider = False
        if isinstance(self.agent_config, dict):
            call_data = self.agent_config.get("callData", {})
            if isinstance(call_data, dict):
                is_websocket_front_provider = call_data.get("provider", 3) == 0

        # Always fetch webhook data to check if call has ended (not  just when billsec/recording is missing)
        # This is critical for multi-container setups where webhook arrives at different container
        cpass_webhook_wait_seconds = 5.0
        cpass_wait_start = time.monotonic()
        for attempt in range(max_fetch_attempts):
            try:
                from agents.services.call_details import get_call_by_session_id, get_call_by_id
                
                # Try fetching by session_id (Linkedid) first, then by call_id
                if self.internal_call_id:
                    # internal_call_id is the SAN Linkedid (session_id)
                    call_record = await get_call_by_session_id(self.internal_call_id)
                    if call_record:
                        logger.info(f"📡 Fetched call record from MongoDB by session_id: {self.internal_call_id} (attempt {attempt + 1})")
                
                # If not found by session_id, try by call_id
                if not call_record and self.call_id:
                    call_record = await get_call_by_id(self.call_id)
                    if call_record:
                        logger.info(f"📡 Fetched call record from MongoDB by call_id: {self.call_id} (attempt {attempt + 1})")
                
                if call_record:
                    # OzonTel inbound: don't wait for webhooks; use duration from AudioSocket start to end
                    if self._is_ozonetel_inbound_call(call_record):
                        self.ensure_end_time("ozonetel_inbound_final_log")
                        if self.start_time:
                            self.provider_billsec = max(0, int((self.end_time - self.start_time).total_seconds()))
                            logger.info(
                                f"📞 OzonTel inbound call {self.call_id}: skipping webhook wait, "
                                f"duration from AudioSocket life: {self.provider_billsec}s"
                            )
                        
                        # Construct AudioSocket adapter recording URL (uploaded to S3 by adapter)
                        # Adapter uses the session_id we send via control message (connect.py) for S3 key (idForFile).
                        # Use internal_call_id (session_id) so URL matches adapter; do NOT use call_id which may be metadata call_id.
                        try:
                            self._apply_ozonetel_recording_url_fallback("ozonetel_inbound_fetch")
                        except Exception as rec_url_err:
                            logger.debug(f"⚠️ Failed to construct AudioSocket recording URL: {rec_url_err}")
                        
                        webhook_fetched = True  # So we don't retry
                        break

                    # Twilio WS inbound: compute duration from timestamps then
                    # wait a few seconds for the recording webhook to land in MongoDB.
                    if self._is_twilio_ws_inbound_call(call_record):
                        self.ensure_end_time("twilio_ws_inbound_final_log")
                        if self.start_time:
                            self.provider_billsec = max(0, int((self.end_time - self.start_time).total_seconds()))
                            logger.info(
                                f"📞 Twilio WS inbound call {self.call_id}: "
                                f"duration from WS life: {self.provider_billsec}s"
                            )

                        # Short wait for the Twilio recording webhook to arrive
                        rec_found = False
                        for rec_attempt in range(4):
                            existing_webhooks = call_record.get("telephony_webhooks", [])
                            if existing_webhooks and isinstance(existing_webhooks, list):
                                latest = existing_webhooks[-1] if isinstance(existing_webhooks[-1], dict) else {}
                                if latest and latest.get("RecordingUrl"):
                                    self.add_telephony_webhook(latest)
                                    rec_url = str(latest["RecordingUrl"])
                                    self.set_san_recording_url(rec_url)
                                    self.recording_urls["twilio_recording"] = rec_url
                                    logger.info(f"📹 Twilio inbound recording URL found (attempt {rec_attempt + 1}): {rec_url[:80]}...")
                                    rec_dur = latest.get("RecordingDuration") or latest.get("CallDuration")
                                    if rec_dur:
                                        try:
                                            self.provider_billsec = int(float(str(rec_dur)))
                                        except (TypeError, ValueError):
                                            pass
                                    rec_found = True
                                    break
                            if rec_attempt < 3:
                                logger.debug(
                                    f"📹 Twilio inbound: no recording webhook yet for {self.call_id} "
                                    f"(attempt {rec_attempt + 1}/4, waiting 3s...)"
                                )
                                await asyncio.sleep(3)
                                # Re-fetch call record for fresh webhook data
                                call_record = await get_call_by_session_id(self.internal_call_id)
                                if not call_record and self.call_id:
                                    call_record = await get_call_by_id(self.call_id)
                                if not call_record:
                                    break

                        if not rec_found:
                            logger.info(
                                f"📹 Twilio inbound: no recording webhook arrived for {self.call_id} "
                                f"after ~9s — proceeding without recording URL"
                            )

                        webhook_fetched = True
                        break
                    # Ozonetel CPaaS: wait only a short time for webhook.
                    # If webhook is delayed/missing, finalize from local AudioSocket timing + recording.
                    if self._is_ozonetel_cpass_call(call_record):
                        telephony_webhooks = call_record.get("telephony_webhooks", [])
                        if not telephony_webhooks:
                            elapsed = time.monotonic() - cpass_wait_start
                            if elapsed >= cpass_webhook_wait_seconds:
                                self.ensure_end_time("ozonetel_cpass_webhook_timeout_fallback")
                                if self.start_time:
                                    self.provider_billsec = max(
                                        0,
                                        int((self.end_time - self.start_time).total_seconds())
                                    )
                                    logger.info(
                                        f"📞 Ozonetel CPaaS call {self.call_id}: webhook not received within "
                                        f"{cpass_webhook_wait_seconds:.0f}s, using AudioSocket duration "
                                        f"fallback: {self.provider_billsec}s"
                                    )
                                try:
                                    urls = self._build_audiosocket_recording_urls()
                                    if urls:
                                        if not self.san_recording_url:
                                            self.set_san_recording_url(urls["mixed"])
                                        if not self.recording_urls.get("human"):
                                            self.recording_urls["human"] = urls["human"]
                                        if not self.recording_urls.get("assistant"):
                                            self.recording_urls["assistant"] = urls["assistant"]
                                        logger.info(
                                            f"📹 Applied Ozonetel CPaaS recording fallback for call {self.call_id}: "
                                            f"mixed={self.recording_urls.get('mixed')}, "
                                            f"human={self.recording_urls.get('human')}, "
                                            f"assistant={self.recording_urls.get('assistant')}"
                                        )
                                except Exception as cpass_rec_err:
                                    logger.debug(f"⚠️ Failed to apply CPaaS recording fallback: {cpass_rec_err}")
                                webhook_fetched = True
                                break

                    telephony_webhooks = call_record.get("telephony_webhooks", [])
                    if telephony_webhooks and isinstance(telephony_webhooks, list):
                        provider = 3
                        if isinstance(call_record.get("full_agent_config"), dict):
                            cd = call_record["full_agent_config"].get("callData", {})
                            if isinstance(cd, dict):
                                provider = cd.get("provider", 3)
                        if provider == 1:
                            is_twilio_call = True
                        if provider == 1 and len(telephony_webhooks) > 1:
                            merged = {}
                            for w in telephony_webhooks:
                                if isinstance(w, dict):
                                    for k, v in w.items():
                                        if v is not None and (str(v).strip() != "" if isinstance(v, str) else True):
                                            merged[k] = v
                            webhook_payload = merged
                            logger.info(f"📡 Found {len(telephony_webhooks)} Twilio webhook(s), merged into one payload")
                        else:
                            # Pick the most relevant webhook from newest->oldest.
                            # Some providers append multiple webhook-like payloads where the latest
                            # entry may not include final call fields (billsec/recording/disposition).
                            def _is_relevant_telephony_webhook(w: Dict[str, Any]) -> bool:
                                if not isinstance(w, dict):
                                    return False
                                return any(
                                    w.get(k) not in (None, "")
                                    for k in (
                                        # Normalized/SAN-like keys
                                        "billsec", "recfile", "disposition", "end_time",
                                        # Ozonetel/CPaaS raw keys
                                        "Duration", "duration", "AudioFile", "audioFile", "Status", "status",
                                        # Twilio keys
                                        "CallDuration", "RecordingUrl", "CallStatus",
                                    )
                                )

                            webhook_payload = None
                            for candidate in reversed(telephony_webhooks):
                                if _is_relevant_telephony_webhook(candidate):
                                    webhook_payload = candidate
                                    break
                            if webhook_payload is None:
                                webhook_payload = telephony_webhooks[-1]
                                logger.info(
                                    f"📡 Found {len(telephony_webhooks)} webhook(s) in MongoDB, "
                                    f"no enriched payload found; using most recent"
                                )
                            else:
                                logger.info(
                                    f"📡 Found {len(telephony_webhooks)} webhook(s) in MongoDB, "
                                    f"using latest relevant payload"
                                )
                        
                        if webhook_payload:
                            webhook_fetched = True
                            self.add_telephony_webhook(webhook_payload)
                            
                            # Extract and set recording URL from webhook if present
                            # Always set SAN recording URL if present in webhook (overwrites S3 recording)
                            # Note: Ozonetel fields are already mapped to SAN format in add_telephony_webhook
                            recfile = webhook_payload.get("recfile")
                            if recfile:
                                try:
                                    recfile_str = str(recfile).strip()
                                    if recfile_str.startswith("http://") or recfile_str.startswith("https://"):
                                        self.set_san_recording_url(recfile_str)
                                        logger.info(f"📹 Set recording URL from fetched webhook (full URL): {recfile_str[:80]}...")
                                    else:
                                        provider = 3
                                        if isinstance(self.agent_config, dict):
                                            call_data = self.agent_config.get("callData", {})
                                            if isinstance(call_data, dict):
                                                provider = call_data.get("provider", 3)
                                        from agents.connection import get_provider_config, SAN_REC_PRE
                                        provider_config = get_provider_config(provider)
                                        rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                        san_recording_url = f"{rec_pre.rstrip('/')}/{recfile_str.lstrip('/')}"
                                        self.set_san_recording_url(san_recording_url)
                                        logger.info(f"📹 Set recording URL from fetched webhook: {san_recording_url}")
                                except Exception as rec_err:
                                    logger.warning(f"⚠️ Failed to extract recording URL from webhook: {rec_err}")
                            
                            # Extract disposition and update call status if webhook indicates call ended
                            # Note: Ozonetel fields are already mapped to SAN format in add_telephony_webhook
                            disposition = webhook_payload.get("disposition")
                            if disposition:
                                # Update status from disposition (this also marks failed calls as ended)
                                self.set_status_from_disposition(disposition)
                                logger.info(f"📊 Updated call status from webhook disposition: {disposition}")
                            
                            # Extract end_time from webhook if available
                            # Note: Ozonetel EndTime is already mapped to end_time in add_telephony_webhook
                            end_time_value = webhook_payload.get("end_time")
                            if end_time_value and not self.end_time:
                                try:
                                    from agents.connection import parse_san_timestamp
                                    end_time_parsed = parse_san_timestamp(end_time_value)
                                    if end_time_parsed:
                                        self.end_time = end_time_parsed
                                        logger.info(f"🕒 Set end_time from fetched webhook: {end_time_parsed}")
                                    else:
                                        # Try Ozonetel format: "YYYY-MM-DD HH:MM:SS" (fallback)
                                        try:
                                            end_time_parsed = datetime.strptime(str(end_time_value), "%Y-%m-%d %H:%M:%S")
                                            end_time_parsed = end_time_parsed.replace(tzinfo=timezone.utc)
                                            self.end_time = end_time_parsed
                                            logger.info(f"🕒 Set end_time from fetched webhook (Ozonetel format): {end_time_parsed}")
                                        except (ValueError, TypeError):
                                            pass
                                        if not self.end_time:
                                            try:
                                                end_time_parsed = datetime.strptime(str(end_time_value).strip(), "%a, %d %b %Y %H:%M:%S %z")
                                                self.end_time = end_time_parsed
                                                logger.info(f"🕒 Set end_time from fetched webhook (Twilio format): {end_time_parsed}")
                                            except (ValueError, TypeError):
                                                pass
                                except Exception as time_err:
                                    logger.warning(f"⚠️ Failed to parse end_time from webhook: {time_err}")
                            
                            # CRITICAL: If webhook has recfile and end_time, it means call has completed
                            # Mark call as ended via SAN stop even if we didn't receive the stop event locally
                            # This handles the case where webhook arrives at different container
                            if recfile and end_time_value:
                                if not self._call_ended_via_san_stop:
                                    self.mark_call_ended_via_san_stop()
                                    logger.info(f"📊 Marked call as ended via SAN stop (webhook has recfile and end_time) - call completed in different container")
                            
                            logger.info(f"✅ Applied webhook data from MongoDB (billsec: {self.provider_billsec}, recording: {self.san_recording_url}, disposition: {disposition}, end_time: {bool(end_time_value)})")
                            
                            # Merge recording_urls from call record (e.g. twilio_recording set by update_recording_info when recording webhook arrived)
                            record_recording_urls = call_record.get("recording_urls") or {}
                            if isinstance(record_recording_urls, dict) and record_recording_urls:
                                for key, url in record_recording_urls.items():
                                    if url and str(url).strip():
                                        self.recording_urls[key] = url
                                        if key == "twilio_recording" and not self.san_recording_url:
                                            self.san_recording_url = url
                                            self.recording_urls["mixed"] = url
                                            self.recording_url = url
                                            logger.info(f"📹 Set recording URL from call record (e.g. Twilio late webhook): {url[:80]}...")
                            
                            # If we got both billsec and recording, we can break early
                            # But continue if we need to wait for webhook to arrive
                            if self.provider_billsec and self.san_recording_url:
                                # Got all critical data, but wait a bit more if this is early attempt
                                # to ensure we have the latest webhook data
                                if attempt >= 2:  # After 2 attempts (1s + 2s = 3s), we likely have latest data
                                    break
                    else:
                        if is_websocket_front_provider:
                            # Websocket-front (provider 0) does not depend on telephony_webhooks.
                            # Once initial Mongo record exists, continue without waiting for webhook payloads.
                            webhook_fetched = True
                            logger.info(
                                f"📡 Websocket-front call {self.call_id}: initial Mongo record found; "
                                f"skipping telephony_webhook wait"
                            )
                            break
                        if attempt < max_fetch_attempts - 1:
                            logger.debug(f"⚠️ No telephony_webhooks found in MongoDB for call_id: {self.call_id}, session_id: {self.internal_call_id} (attempt {attempt + 1}, retrying...)")
                else:
                    if attempt < max_fetch_attempts - 1:
                        logger.debug(f"⚠️ Call record not found in MongoDB for call_id: {self.call_id}, session_id: {self.internal_call_id} (attempt {attempt + 1}, retrying...)")
                
                # If we found webhook data and got critical info, we can break
                # But continue retrying if webhook hasn't arrived yet (for up to max attempts)
                if webhook_fetched and (self.provider_billsec or attempt >= 2):
                    # Got webhook data, break if we have billsec or after 2 attempts
                    break
                elif attempt >= 5:
                    # If no webhook found after 5 attempts, log warning but continue
                    # This handles edge cases where webhook might be delayed or missing
                    logger.warning(f"⚠️ No webhook found after {attempt + 1} attempts for call {self.call_id}")
                    # Continue to max attempts to give webhook more time
                
                # Wait before retrying (exponential backoff)
                if attempt < max_fetch_attempts - 1:
                    await asyncio.sleep(fetch_delay)
                    fetch_delay *= 2  # Exponential backoff: 1s, 2s, 4s, 8s
                    
            except Exception as mongo_err:
                logger.warning(f"⚠️ Failed to fetch webhook data from MongoDB (attempt {attempt + 1}): {mongo_err}")
                if attempt < max_fetch_attempts - 1:
                    await asyncio.sleep(fetch_delay)
                    fetch_delay *= 2
                else:
                    import traceback
                    logger.debug(traceback.format_exc())

        # Defensive fallback: even if Mongo fetch fails, derive deterministic Ozonetel recording URLs.
        self._apply_ozonetel_recording_url_fallback("post_fetch_loop")

        # Outbound Ozonetel (provider 8, AudioSocket) webhook-absent fallback.
        # The disposition webhook is the PRIMARY source of duration + recording, and
        # the loop above already waited for it. If it still never arrived, finalize
        # from our own AudioSocket data instead of leaving the call without a duration
        # or recording (which is what left such calls stuck at call_status "initiated").
        # Inbound/CPaaS already finalize from local data in the loop (webhook_fetched=True),
        # so this only fires for outbound 8 where no webhook was found.
        if (
            not webhook_fetched
            and self.provider_billsec is None
            and self._is_ozonetel_call()
            and not self._is_ozonetel_cpass_call()
            and not self._is_ozonetel_inbound_call()
        ):
            self.ensure_end_time("ozonetel_outbound_webhook_absent_fallback")
            # Compute duration ONLY from answer_time (set when the AudioSocket WS
            # connected). A call that never connected has no answer_time → its
            # duration stays 0; we must NOT fall back to start_time (init time),
            # which would yield a bogus large duration. answer_time present means
            # audio actually flowed, so the local recording also exists.
            if self.answer_time and self.end_time:
                self.provider_billsec = max(0, int((self.end_time - self.answer_time).total_seconds()))
                logger.warning(
                    f"⚠️ Ozonetel outbound call {self.call_id}: disposition webhook never arrived "
                    f"after {max_fetch_attempts} attempts — using local AudioSocket fallback "
                    f"(duration={self.provider_billsec}s)"
                )
                try:
                    urls = self._build_audiosocket_recording_urls()
                    if urls:
                        if not self.san_recording_url:
                            self.set_san_recording_url(urls["mixed"])
                        if not self.recording_urls.get("human"):
                            self.recording_urls["human"] = urls["human"]
                        if not self.recording_urls.get("assistant"):
                            self.recording_urls["assistant"] = urls["assistant"]
                        logger.info(
                            f"📹 Applied Ozonetel outbound recording fallback for call {self.call_id}: "
                            f"mixed={self.recording_urls.get('mixed')}, "
                            f"human={self.recording_urls.get('human')}, "
                            f"assistant={self.recording_urls.get('assistant')}"
                        )
                except Exception as rec_err:
                    logger.debug(f"⚠️ Failed to apply Ozonetel outbound recording fallback: {rec_err}")
            else:
                # Never connected (no answer_time): genuine no-answer/failed call.
                self.provider_billsec = 0
                logger.warning(
                    f"⚠️ Ozonetel outbound call {self.call_id}: no disposition webhook and no "
                    f"answer_time — treating as never-connected (duration=0)"
                )

        # If Twilio: recording webhook arrives after call-completion webhook. Wait for it so final log includes Twilio recording URL.
        if not is_twilio_call and isinstance(self.agent_config, dict):
            cd = self.agent_config.get("callData", {})
            if isinstance(cd, dict) and cd.get("provider") == 1:
                is_twilio_call = True
        if (
            is_twilio_call
            and not self.san_recording_url
            and wait_for_recording
            and self._is_recording_enabled()
            and recording_wait_timeout > 0
        ):
            logger.info(
                f"📹 Twilio call {self.call_id}: waiting up to {recording_wait_timeout}s for recording webhook before sending final log"
            )
            poll_interval = 1.5
            waited = 0.0
            from agents.services.call_details import get_call_by_session_id, get_call_by_id
            while waited < recording_wait_timeout:
                await asyncio.sleep(poll_interval)
                waited += poll_interval
                try:
                    cr = None
                    if self.internal_call_id:
                        cr = await get_call_by_session_id(self.internal_call_id)
                    if not cr and self.call_id:
                        cr = await get_call_by_id(self.call_id)
                    if not cr:
                        continue
                    # Check telephony_webhooks for a webhook with RecordingUrl (recording-completed event)
                    webhooks = cr.get("telephony_webhooks") or []
                    for w in webhooks:
                        if isinstance(w, dict) and w.get("RecordingUrl"):
                            self.add_telephony_webhook(w)
                            logger.info(f"📹 Twilio recording webhook found after {waited:.1f}s wait - applied for call {self.call_id}")
                            break
                    if self.san_recording_url:
                        break
                    # Also check recording_urls on call record (set by update_recording_info when recording webhook was stored)
                    rec_urls = cr.get("recording_urls") or {}
                    twilio_url = rec_urls.get("twilio_recording") or rec_urls.get("recfile")
                    if twilio_url and str(twilio_url).strip():
                        self.san_recording_url = twilio_url
                        self.recording_urls["mixed"] = twilio_url
                        self.recording_urls["twilio_recording"] = twilio_url
                        self.recording_url = twilio_url
                        logger.info(f"📹 Twilio recording URL from call record after {waited:.1f}s wait - applied for call {self.call_id}")
                        break
                except Exception as poll_err:
                    logger.debug(f"⚠️ Error polling for Twilio recording: {poll_err}")
            if not self.san_recording_url:
                logger.warning(
                    f"⏱️ Twilio: no recording URL after {recording_wait_timeout}s wait for call {self.call_id}; sending final log with available data"
                )
        
        # Use lock to prevent concurrent calls from sending duplicate webhooks
        async with self._log_send_lock:
            # Check if already sent (double-check after acquiring lock)
            # Check both instance flag AND MongoDB to prevent duplicates across different CallLogger instances
            if hasattr(self, "_log_sent") and self._log_sent:
                logger.info(f"📊 Call log already sent for {self.call_id}, skipping duplicate (instance flag)")
                _release_active_call_if_applicable("instance_log_sent_flag")
                return
            
            # CRITICAL: Also check MongoDB to prevent duplicates across different CallLogger instances
            # This is essential when webhook handler creates a new CallLogger instance
                # Only skip if call_logs_status_code == 200 (webhook was successfully sent)
            # Having final_call_log alone doesn't mean webhook was sent - it could be from a failed attempt
            try:
                from agents.services.call_details import get_call_by_id
                mongo_call_record = await get_call_by_id(self.call_id)
                if mongo_call_record:
                    call_logs_status_code = mongo_call_record.get("call_logs_status_code")
                    final_call_log = mongo_call_record.get("final_call_log")
                    
                    # Only skip if webhook was successfully sent (status_code == 200)
                    # Don't skip just because final_call_log exists - it might be from a failed attempt
                    if call_logs_status_code == 200:
                        # Mark instance flag to prevent future checks
                        self._log_sent = True
                        logger.info(
                            f"📊 Call log already sent for {self.call_id}, skipping duplicate (MongoDB check - "
                            f"call_logs_status_code={call_logs_status_code})"
                        )
                        _release_active_call_if_applicable("mongo_duplicate_call_logs_200")
                        return
                    elif final_call_log and call_logs_status_code is None:
                        # Log warning if final_call_log exists but status_code is None (failed previous attempt)
                        logger.debug(
                            f"📊 Found final_call_log but call_logs_status_code is None for {self.call_id}, "
                            f"will retry sending webhook"
                        )
            except Exception as mongo_check_err:
                logger.debug(f"⚠️ Error checking MongoDB for duplicate log in send_final_log: {mongo_check_err}, proceeding anyway")
            
            # CRITICAL: Only allow final log to be sent if:
            # 1. SAN stop event has been received (call actually ended), OR
            # 2. Force flag is set (for edge cases like websocket cleanup after confirmed end), OR
            # 3. Call has a failed disposition (any non-ANSWER) - these never connect so no SAN stop event, OR
            # 4. Call has end_time set (indicates call has ended even if SAN stop event wasn't received), OR
            # 5. Call has been active for a reasonable duration (>30 seconds) - indicates call likely completed, OR
            # 6. This is an Ozonetel call (provider == 8) - Ozonetel doesn't send SAN stop events
            is_failed_call = self._san_disposition and self.is_failed_disposition(self._san_disposition)
            is_ozonetel_call = self._is_ozonetel_call()
            is_twilio_ws_call = self._is_twilio_ws_call()
            is_websocket_front_call = False
            if isinstance(self.agent_config, dict):
                call_data = self.agent_config.get("callData", {})
                if isinstance(call_data, dict):
                    is_websocket_front_call = call_data.get("provider", 3) == 0
            
            # Check if call has end_time set (indicates call has ended)
            has_end_time = self.end_time is not None
            
            # Check if call has been active for a reasonable duration (>30 seconds)
            # This handles cases where SAN stop event is never received but call has clearly completed
            call_duration_seconds = 0
            if self.end_time and self.start_time:
                call_duration_seconds = (self.end_time - self.start_time).total_seconds()
            elif self.start_time:
                # If no end_time but start_time exists, calculate from start to now
                call_duration_seconds = (datetime.now(timezone.utc) - self.start_time).total_seconds()
            
            # Consider call as likely completed if it's been active for >30 seconds
            # This is a reasonable threshold - most calls that last this long have completed
            likely_completed = call_duration_seconds > 30.0
            
            # Allow sending if any of these conditions are met
            should_allow_send = (
                force or 
                self._call_ended_via_san_stop or 
                is_failed_call or 
                has_end_time or 
                likely_completed or
                is_ozonetel_call or  # Ozonetel calls don't send SAN stop events
                is_twilio_ws_call or  # Twilio WS calls don't send SAN stop events
                is_websocket_front_call  # Websocket-front calls don't use SAN stop events
            )
            
            if not should_allow_send:
                logger.warning(
                    f"⚠️ Attempted to send final log for {self.call_id} before SAN stop event. "
                    f"Call duration: {call_duration_seconds:.1f}s, has_end_time: {has_end_time}, "
                    f"is_failed: {is_failed_call}, san_stop: {self._call_ended_via_san_stop}. "
                    f"Skipping to prevent incomplete data."
                )
                return
            
            # If we're allowing send due to timeout/duration but SAN stop wasn't received,
            # log this for monitoring purposes (but not for providers that don't use SAN stop events)
            if not self._call_ended_via_san_stop and not is_failed_call and not force and not is_ozonetel_call and not is_twilio_ws_call and not is_websocket_front_call:
                logger.info(
                    f"📊 Sending final log for {self.call_id} without SAN stop event "
                    f"(duration: {call_duration_seconds:.1f}s, has_end_time: {has_end_time}). "
                    f"This may indicate SAN stop event was missed."
                )
            elif is_ozonetel_call and not self._call_ended_via_san_stop:
                logger.info(
                    f"📊 Sending final log for Ozonetel call {self.call_id} "
                    f"(duration: {call_duration_seconds:.1f}s, has_end_time: {has_end_time}). "
                    f"Ozonetel calls don't send SAN stop events."
                )
            elif is_twilio_ws_call and not self._call_ended_via_san_stop:
                logger.info(
                    f"📊 Sending final log for Twilio WS call {self.call_id} "
                    f"(duration: {call_duration_seconds:.1f}s, has_end_time: {has_end_time}). "
                    f"Twilio WS calls don't send SAN stop events."
                )
            elif is_websocket_front_call and not self._call_ended_via_san_stop:
                logger.info(
                    f"📊 Sending final log for websocket-front call {self.call_id} "
                    f"(duration: {call_duration_seconds:.1f}s, has_end_time: {has_end_time}). "
                    f"Websocket-front calls don't use SAN stop events."
                )
            
            # Set flag immediately to prevent concurrent calls from proceeding
            self._log_sent = True
            
            # Wait for webhook data to be processed (billsec, recording URLs, etc.)
            # Under high concurrency, webhooks may arrive out of order or be delayed
            # Also wait for human and assistant recordings to be uploaded
            # Actively poll for webhook data instead of fixed wait
            max_wait_billsec = 3.0  # Maximum wait for billsec (3 seconds)
            max_wait_recordings = 12.0  # Maximum wait for recordings (12 seconds - uploads can take time, especially under high concurrency)
            wait_interval = 0.1  # Check every 100ms for faster response
            waited = 0.0
            needs_billsec = self.provider_billsec is None
            needs_mixed_recording = not self.san_recording_url
            needs_human_recording = not self.recording_urls.get("human")
            needs_assistant_recording = not self.recording_urls.get("assistant")
            
            # For answered calls, we need billsec and recording URLs
            is_answered = self._san_disposition and self._san_disposition.upper() == "ANSWER"
            
            # Wait for billsec first (critical for duration)
            # Note: Ozonetel fields are already mapped to SAN format in add_telephony_webhook
            while waited < max_wait_billsec and needs_billsec:
                if self.telephony_webhooks:
                    for webhook in reversed(self.telephony_webhooks):
                        if isinstance(webhook, dict):
                            billsec_value = (
                                webhook.get("billsec")
                                or webhook.get("bill_sec")
                                or webhook.get("bill_seconds")
                            )
                            if billsec_value is not None:
                                try:
                                    billsec = int(float(billsec_value))
                                    if billsec >= 0:
                                        self.provider_billsec = billsec
                                        needs_billsec = False
                                        break
                                except (TypeError, ValueError):
                                    continue
                
                if not needs_billsec:
                    break
                
                await asyncio.sleep(wait_interval)
                waited += wait_interval
            
            # Now wait for recordings (for answered calls only)
            # Recordings take longer to upload, so we wait longer
            if is_answered and (needs_mixed_recording or needs_human_recording or needs_assistant_recording):
                recording_wait_start = waited
                while (waited - recording_wait_start) < max_wait_recordings:
                    # Check if mixed recording URL has been set (connection.py sets it from webhook)
                    if needs_mixed_recording and self.san_recording_url:
                        needs_mixed_recording = False
                    
                    # Check if human and assistant recordings have been uploaded
                    if needs_human_recording and self.recording_urls.get("human"):
                        needs_human_recording = False
                    
                    if needs_assistant_recording and self.recording_urls.get("assistant"):
                        needs_assistant_recording = False
                    
                    # If we have all recordings, break early
                    if not needs_mixed_recording and not needs_human_recording and not needs_assistant_recording:
                        break
                    
                    await asyncio.sleep(wait_interval)
                    waited += wait_interval
            
            # Final extraction: ensure billsec is extracted from webhooks before preparing payload
            # This is critical for accurate duration calculation
            # Note: Ozonetel fields are already mapped to SAN format in add_telephony_webhook
            if self.provider_billsec is None and self.telephony_webhooks:
                for webhook in reversed(self.telephony_webhooks):
                    if isinstance(webhook, dict):
                        billsec_value = (
                            webhook.get("billsec")
                            or webhook.get("bill_sec")
                            or webhook.get("bill_seconds")
                        )
                        if billsec_value is not None:
                            try:
                                billsec = int(float(billsec_value))
                                if billsec >= 0:
                                    self.provider_billsec = billsec
                                    logger.info(f"⏱️ Final extraction: Set billsec {billsec}s from webhook")
                                    break
                            except (TypeError, ValueError):
                                continue
            
            # Final check: Extended wait for recordings right before preparing payload
            # The finally block in agent.py uploads recordings asynchronously, which can take time
            # We need to wait longer to ensure recordings are uploaded before sending the webhook
            if is_answered:
                # Wait longer if recordings are still missing
                # Recordings are uploaded in the finally block which runs after bot task completes
                # This can take several seconds, especially under high concurrency
                if not self.recording_urls.get("human") or not self.recording_urls.get("assistant"):
                    # Wait up to 10 more seconds for recordings to be uploaded
                    # This accounts for the time it takes for:
                    # 1. Bot task to complete and enter finally block
                    # 2. Recording service to stop and prepare audio
                    # 3. Upload to cloud storage (S3/Azure)
                    final_wait = 0.0
                    max_final_wait = 10.0  # 10 seconds for uploads to complete
                    check_interval = 0.1  # Check every 100ms
                    
                    while final_wait < max_final_wait:
                        # Check if both recordings are now available
                        if self.recording_urls.get("human") and self.recording_urls.get("assistant"):
                            break
                        
                        await asyncio.sleep(check_interval)
                        final_wait += check_interval
                    
                    # Log if we're still missing recordings after extended wait
                    if not self.recording_urls.get("human") or not self.recording_urls.get("assistant"):
                        logger.warning(
                            f"⚠️ Recordings still missing after {max_final_wait}s wait for call {self.call_id}. "
                            f"Human: {bool(self.recording_urls.get('human'))}, "
                            f"Assistant: {bool(self.recording_urls.get('assistant'))}. "
                            f"Proceeding with webhook send."
                        )
            
            # CRITICAL: For answered calls, wait for transcript to be populated before sending final log
            # This handles cases where webhook arrives before transcript is fully populated (especially for short calls)
            # Only check for answered calls - failed calls (NOANSWER, BUSY, etc.) are expected to have empty transcript
            is_answered_call = self._san_disposition and self._san_disposition.upper() == "ANSWER"
            transcript_empty = not self.transcript or len(self.transcript) == 0
            
            # Recover transcript from fallback (e.g. context.messages) when empty - no local/cache storage, so use in-memory source
            if transcript_empty and fallback_messages:
                try:
                    n = self.reconstruct_transcript_from_messages(fallback_messages)
                    if n > 0:
                        transcript_empty = False
                        logger.info(f"📝 Recovered transcript from fallback_messages ({n} entries) for call {self.call_id}")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to recover transcript from fallback_messages for call {self.call_id}: {e}")
            
            if is_answered_call and transcript_empty:
                logger.info(f"📝 Transcript is empty for answered call {self.call_id}, attempting to fetch from MongoDB with retries")
                
                # First, try to fetch transcript from MongoDB (it might have been stored by another process/container)
                # Use retry logic with exponential backoff to handle delayed transcript storage
                transcript_fetched = False
                mongo_call_id = self.metadata_call_id or self.call_id
                max_fetch_attempts = 10  # Increased from implicit 1 to 10 attempts
                fetch_delay = 0.5  # Start with 500ms
                
                if mongo_call_id or self.internal_call_id:
                    for fetch_attempt in range(max_fetch_attempts):
                        try:
                            from agents.services.call_details import get_call_by_id, get_call_by_session_id
                            
                            # CRITICAL: Try fetching by session_id (internal_call_id) FIRST, as it's the most reliable identifier
                            # This ensures we get the correct call record even if call_id doesn't match
                            call_record = None
                            if self.internal_call_id:
                                call_record = await get_call_by_session_id(self.internal_call_id)
                                if call_record:
                                    logger.debug(f"📡 Fetched call record by session_id (internal_call_id): {self.internal_call_id} (attempt {fetch_attempt + 1})")
                            
                            # If not found by session_id, try by call_id
                            if not call_record and mongo_call_id:
                                call_record = await get_call_by_id(mongo_call_id)
                                if call_record:
                                    logger.debug(f"📡 Fetched call record by call_id: {mongo_call_id} (attempt {fetch_attempt + 1})")
                            
                            if call_record:
                                # CRITICAL: Verify we got the correct call record by checking session_id matches
                                # This prevents getting transcript from wrong call if call_id lookup returns wrong record
                                call_record_session_id = call_record.get("session_id")
                                if call_record_session_id and self.internal_call_id:
                                    if call_record_session_id != self.internal_call_id:
                                        # Recovery-friendly fallback:
                                        # if call_id matches, adopt Mongo session_id and continue.
                                        # This avoids false mismatches for rehydrated loggers.
                                        call_record_call_id = str(call_record.get("call_id", ""))
                                        current_public_call_id = str(self.metadata_call_id or self.call_id or "")
                                        if call_record_call_id and current_public_call_id and call_record_call_id == current_public_call_id:
                                            logger.info(
                                                f"📡 Session mismatch resolved by call_id match for {current_public_call_id}: "
                                                f"updating internal_call_id {self.internal_call_id} -> {call_record_session_id}"
                                            )
                                            self.internal_call_id = str(call_record_session_id)
                                        else:
                                            logger.warning(
                                                f"⚠️ Call record session_id mismatch: expected {self.internal_call_id}, "
                                                f"got {call_record_session_id}. Skipping transcript fetch to prevent wrong data."
                                            )
                                            call_record = None
                                
                                if call_record:
                                    # Try to get transcript from MongoDB call record
                                    mongo_transcript = call_record.get("transcript")
                                    if mongo_transcript and isinstance(mongo_transcript, list) and len(mongo_transcript) > 0:
                                        self.transcript = mongo_transcript
                                        transcript_fetched = True
                                        logger.info(f"✅ Fetched {len(mongo_transcript)} transcript entries from MongoDB for call {self.call_id} (session_id: {self.internal_call_id}) after {fetch_attempt + 1} attempts")
                                        
                                        # Also try to get chat if available
                                        mongo_chat = call_record.get("chat")
                                        if mongo_chat and isinstance(mongo_chat, list):
                                            # Chat will be regenerated from transcript in _prepare_webhook_payload, so not critical
                                            logger.debug(f"📊 Found {len(mongo_chat)} chat entries in MongoDB for call {self.call_id}")
                                        
                                        # CRITICAL: Update the in-memory transcript so it's used in webhook payload
                                        # This ensures the fetched transcript is included in the final_call_log
                                        logger.info(f"📝 Updated in-memory transcript with {len(self.transcript)} entries from MongoDB for call {self.call_id}")
                                        break  # Successfully fetched, exit retry loop
                                    else:
                                        # Transcript not available yet in MongoDB, retry after delay
                                        if fetch_attempt < max_fetch_attempts - 1:
                                            logger.debug(f"📝 Transcript not found in MongoDB for call {self.call_id} (attempt {fetch_attempt + 1}/{max_fetch_attempts}), retrying after {fetch_delay}s...")
                                            await asyncio.sleep(fetch_delay)
                                            fetch_delay = min(fetch_delay * 1.5, 3.0)  # Exponential backoff, max 3s
                        except Exception as fetch_err:
                            logger.debug(f"⚠️ Error fetching transcript from MongoDB for call {self.call_id} (attempt {fetch_attempt + 1}): {fetch_err}")
                            if fetch_attempt < max_fetch_attempts - 1:
                                await asyncio.sleep(fetch_delay)
                                fetch_delay = min(fetch_delay * 1.5, 3.0)
                
                # If transcript wasn't fetched from MongoDB, wait a bit for it to be populated in self.transcript
                # This handles cases where transcript is still being added to call_logger
                if not transcript_fetched:
                    max_wait_transcript = 5.0  # Increased from 3.0 to 5.0 seconds for transcript
                    wait_interval = 0.1  # Check every 100ms
                    transcript_wait_time = 0.0
                    
                    logger.info(f"📝 Transcript not found in MongoDB, waiting for it to be populated in memory for call {self.call_id}")
                    while transcript_wait_time < max_wait_transcript:
                        if self.transcript and len(self.transcript) > 0:
                            logger.info(f"✅ Transcript populated after {transcript_wait_time:.1f}s wait ({len(self.transcript)} entries) for call {self.call_id}")
                            break
                        
                        await asyncio.sleep(wait_interval)
                        transcript_wait_time += wait_interval
                    
                    # Final check after waiting - log more detailed warning
                    if not self.transcript or len(self.transcript) == 0:
                        logger.error(
                            f"❌ CRITICAL: Transcript still empty after {max_wait_transcript}s wait and {max_fetch_attempts} MongoDB fetch attempts "
                            f"for answered call {self.call_id} (session_id: {self.internal_call_id}). "
                            f"Duration: {self.provider_billsec}s, disposition: {self._san_disposition}. "
                            f"This indicates a problem with STT or transcript capture. "
                            f"Proceeding with empty transcript - WEBHOOK WILL HAVE NO TRANSCRIPT!"
                        )
                else:
                    logger.info(f"✅ Transcript was fetched from MongoDB for call {self.call_id}")
            elif is_answered_call and not transcript_empty:
                logger.debug(f"📝 Transcript already populated for call {self.call_id} ({len(self.transcript)} entries)")
            
            # Progress logs during finalization are demoted to DEBUG. They
            # fire in tight succession (10+ INFO lines in <50ms per call) and
            # the resulting stdout burst can back-pressure other containers'
            # log writes, slipping the audio sender's 20ms cadence. The
            # surviving INFO line is the "✅ Webhook sent successfully" below.
            logger.debug(f"📊 Sending final log to webhook for call: {self.call_id}")

            # CRITICAL: Log transcript state before preparing webhook payload
            # This helps diagnose transcript missing issues
            transcript_count = len(self.transcript) if self.transcript else 0
            logger.debug(f"📝 Transcript state before webhook preparation: {transcript_count} entries, is_answered: {is_answered_call}, disposition: {self._san_disposition}")
            if transcript_count > 0:
                logger.debug(f"📝 Transcript sample (first entry): speaker={self.transcript[0].get('speaker')}, text={self.transcript[0].get('text', '')[:50]}...")
            else:
                if is_answered_call:
                    logger.error(f"❌ CRITICAL: Transcript is EMPTY for answered call {self.call_id} right before sending webhook! This will result in empty transcript in webhook.")
                    
                    # CRITICAL: For answered calls with duration > 10 seconds and empty transcript, this is a serious issue
                    # Log all relevant state for debugging
                    if self.provider_billsec and self.provider_billsec > 10:
                        logger.error(
                            f"❌ CRITICAL TRANSCRIPT FAILURE: Answered call {self.call_id} lasted {self.provider_billsec}s but has NO TRANSCRIPT. "
                            f"session_id: {self.internal_call_id}, "
                            f"disposition: {self._san_disposition}, "
                            f"from: {self.from_number}, "
                            f"to: {self.to_number}, "
                            f"provider_billsec: {self.provider_billsec}, "
                            f"answer_time: {self.answer_time}, "
                            f"end_time: {self.end_time}. "
                            f"This indicates STT failure, transcript capture task crash, or LLM context not updating."
                        )
            
            # Validate: Do not send webhook if both phone numbers are missing
            if not self.from_number and not self.to_number and not is_websocket_front_call:
                logger.error(f"❌ Cannot send webhook for call {self.call_id}: both from_number and to_number are missing - skipping webhook send")
                logger.warning(f"⚠️ Call {self.call_id} will not be sent to webhook - missing phone numbers. Data will still be stored in MongoDB if available.")
                _release_active_call_if_applicable("missing_phone_numbers_abort")
                return  # Exit early - do not retry or send webhook
            
            webhook_payload = None
            webhook_status_code = None
            payload_time_record: Dict[str, Any] = {}
            
            # CRITICAL SAFEGUARD: Final check - if transcript is still empty for answered call with duration > 5s,
            # do one more aggressive MongoDB fetch before preparing webhook
            # This is a last-resort check to catch any edge cases
            if is_answered_call and transcript_count == 0 and self.provider_billsec and self.provider_billsec > 5:
                logger.warning(f"⚠️ FINAL SAFEGUARD: Attempting one final MongoDB transcript fetch for answered call {self.call_id} with {self.provider_billsec}s duration")
                try:
                    from agents.services.call_details import get_call_by_id, get_call_by_session_id
                    
                    # Try by session_id first (most reliable)
                    final_call_record = None
                    if self.internal_call_id:
                        final_call_record = await get_call_by_session_id(self.internal_call_id)
                        logger.debug(f"📡 Final safeguard: fetched by session_id {self.internal_call_id}")
                    
                    # Fallback to call_id
                    if not final_call_record:
                        mongo_call_id = self.metadata_call_id or self.call_id
                        if mongo_call_id:
                            final_call_record = await get_call_by_id(mongo_call_id)
                            logger.debug(f"📡 Final safeguard: fetched by call_id {mongo_call_id}")
                    
                    if final_call_record:
                        existing_time_record = final_call_record.get("time_record")
                        if isinstance(existing_time_record, dict):
                            payload_time_record = existing_time_record.copy()
                        final_transcript = final_call_record.get("transcript")
                        if final_transcript and isinstance(final_transcript, list) and len(final_transcript) > 0:
                            self.transcript = final_transcript
                            transcript_count = len(self.transcript)
                            logger.info(f"✅ FINAL SAFEGUARD SUCCESS: Fetched {transcript_count} transcript entries from MongoDB at last moment for call {self.call_id}")
                        else:
                            logger.error(f"❌ FINAL SAFEGUARD FAILED: No transcript in MongoDB for answered call {self.call_id} - transcript will be missing in webhook")
                    else:
                        logger.error(f"❌ FINAL SAFEGUARD FAILED: No call record found in MongoDB for {self.call_id}")
                except Exception as final_fetch_err:
                    logger.error(f"❌ FINAL SAFEGUARD ERROR: Failed to fetch transcript for {self.call_id}: {final_fetch_err}")

            # Last fallback: regenerate transcript using Amazon Transcribe when still missing.
            if is_answered_call and transcript_count == 0 and self.provider_billsec and self.provider_billsec > 5:
                try:
                    regenerated = await regenerate_transcript_if_missing(self.call_id)
                    if regenerated:
                        from agents.services.call_details import get_call_by_id, get_call_by_session_id
                        refreshed = None
                        if self.internal_call_id:
                            refreshed = await get_call_by_session_id(self.internal_call_id)
                        if not refreshed and self.call_id:
                            refreshed = await get_call_by_id(self.call_id)
                        regen_transcript = (refreshed or {}).get("transcript", []) if refreshed else []
                        if regen_transcript and isinstance(regen_transcript, list):
                            self.transcript = regen_transcript
                            transcript_count = len(self.transcript)
                            logger.info(
                                f"✅ Transcript regenerated via Amazon STT for {self.call_id} "
                                f"({transcript_count} entries) before webhook send"
                            )
                except Exception as regen_err:
                    logger.warning(f"⚠️ Transcript regeneration fallback failed for {self.call_id}: {regen_err}")

            # Cost recovery fallback:
            # if in-memory final_cost_data is empty, recover latest incremental snapshot from call record.
            if not (isinstance(self.final_cost_data, dict) and self.final_cost_data):
                try:
                    from agents.services.call_details import get_call_by_id, get_call_by_session_id
                    cost_call_record = call_record
                    if not cost_call_record and self.internal_call_id:
                        cost_call_record = await get_call_by_session_id(self.internal_call_id)
                    if not cost_call_record and self.call_id:
                        cost_call_record = await get_call_by_id(self.call_id)
                    recovered_cost = (cost_call_record or {}).get("cost_data", {}) if cost_call_record else {}
                    if isinstance(recovered_cost, dict) and recovered_cost:
                        self.final_cost_data = recovered_cost
                        logger.info(f"💰 Recovered cost_data from MongoDB for call {self.call_id}")
                except Exception as cost_recover_err:
                    logger.warning(f"⚠️ Failed to recover cost_data for {self.call_id}: {cost_recover_err}")

            # Voicemail recovery fallback:
            # if this runner did not observe detector event, recover persisted voicemail flag.
            if not self._is_voicemail:
                try:
                    voicemail_record = call_record
                    if not voicemail_record and self.internal_call_id:
                        from agents.services.call_details import get_call_by_session_id
                        voicemail_record = await get_call_by_session_id(self.internal_call_id)
                    if not voicemail_record and self.call_id:
                        from agents.services.call_details import get_call_by_id
                        voicemail_record = await get_call_by_id(self.call_id)
                    if (voicemail_record or {}).get("is_voicemail") is True:
                        self._is_voicemail = True
                        logger.info(f"📞 Recovered voicemail=true from MongoDB for call {self.call_id}")
                except Exception as voicemail_recover_err:
                    logger.debug(f"⚠️ Failed voicemail recovery for {self.call_id}: {voicemail_recover_err}")
            
            # Prepare webhook payload (outside retry loop since it shouldn't fail)
            try:
                self._apply_ozonetel_recording_url_fallback("pre_payload")
                if not payload_time_record and call_record and isinstance(call_record.get("time_record"), dict):
                    payload_time_record = call_record.get("time_record", {}).copy()
                webhook_payload = self._prepare_webhook_payload(time_record=payload_time_record)
                
                # Include finalized in-memory cost data (independent of cost webhook status/storage).
                webhook_payload["cost_data"] = self.final_cost_data if isinstance(self.final_cost_data, dict) else {}
                
                # Full webhook payload dump is multi-KB JSON per call. When
                # many calls finalize at once it floods the host log pipe and
                # back-pressures other containers' stdout writes — the same
                # class of problem the agent-api EXACT RAW PAYLOAD log had.
                # Gate behind the same env flag for opt-in debugging; emit a
                # short summary at DEBUG by default.
                if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                    logger.info(f"📊 Complete Webhook Payload (JSON):\n{json.dumps(webhook_payload, indent=2, ensure_ascii=False)}")
                else:
                    logger.debug(
                        f"📊 Webhook payload prepared call={self.call_id} "
                        f"transcript_entries={len(webhook_payload.get('transcript', []))} "
                        f"duration={webhook_payload.get('duration')} "
                        f"status={webhook_payload.get('call_status')} "
                        f"(set LOG_FULL_AGENT_PAYLOAD=true to dump full payload)"
                    )
                
                # Store final_call_log immediately in MongoDB as soon as it's generated
                mongo_call_id = self.metadata_call_id or self.call_id
                if mongo_call_id:
                    async def _safe_update_final_call_log():
                        try:
                            await update_final_call_log(mongo_call_id, webhook_payload)
                        except Exception as e:
                            logger.warning(f"⚠️ Failed to update final_call_log in MongoDB (non-critical): {e}")
                    
                    asyncio.create_task(_safe_update_final_call_log())
                    logger.debug(f"📊 Storing final_call_log in MongoDB for call: {mongo_call_id}")

                    # Persist final IST start_time (answer) + end_time (hangup) so the
                    # cost-webhook resend job can filter "completed >= N min ago".
                    self._schedule_persist_call_times(start=True, end=True)
            except Exception as e:
                logger.error(f"❌ Error preparing webhook payload for call {self.call_id}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                # If payload preparation fails, we can't send webhook, but still try to store in MongoDB
                webhook_payload = None
            
            # Retry webhook sending with exponential backoff (similar to call_log_api.py)
            # This ensures logs are sent even if there are temporary network issues
            max_retries = 3
            retry_delay = 1.0  # Start with 1 second
            webhook_sent = False

            # CRITICAL LATE IDEMPOTENCY CHECK:
            # Another container/task may have sent the webhook while this instance was still
            # fetching transcript/recording and preparing payload. Re-check right before send.
            try:
                from agents.services.call_details import get_call_by_id as _get_call_by_id_late
                late_check_call_id = self.metadata_call_id or self.call_id
                if late_check_call_id:
                    late_call_record = await _get_call_by_id_late(late_check_call_id)
                    late_status_code = (late_call_record or {}).get("call_logs_status_code")
                    if late_status_code == 200:
                        self._log_sent = True
                        logger.info(
                            f"📊 Late idempotency guard: webhook already sent for {late_check_call_id} "
                            f"(call_logs_status_code=200). Skipping duplicate send."
                        )
                        try:
                            await release_final_log_processing(
                                owner_id=finalize_owner_id,
                                call_id=lock_call_id,
                                session_id=lock_session_id,
                            )
                        except Exception as release_err:
                            logger.debug(f"⚠️ Failed to release final-log processing lock for {self.call_id}: {release_err}")
                        # Skip the rest of finalization for this stale concurrent runner.
                        _release_active_call_if_applicable("late_idempotency_guard")
                        self.cleanup()
                        return
            except Exception as late_idem_err:
                logger.debug(f"⚠️ Late idempotency check failed for {self.call_id}: {late_idem_err}")
            
            # Skip webhook sending if:
            # 1. No webhook payload was prepared
            # 2. Webhook URL is the default one and we don't have proper agent_config (orphaned call)
            default_webhook_url = "https://ai.tryunleashx.com/call-analysis/session_data_webhook"
            is_orphaned_call = (self.webhook_url == default_webhook_url and not self.agent_config)
            
            if is_orphaned_call:
                # Allow forced no-answer/failed finalization (e.g., CPaaS no-response)
                # to still post call logs to default callback URL even without agent_config.
                status_lower = str(self.status or "").lower()
                allow_orphaned_send = force and status_lower in {
                    "noanswer",
                    "busy",
                    "failed",
                    "cancel",
                    "cancelled",
                }
                if allow_orphaned_send:
                    logger.info(
                        f"📊 Orphaned call {self.call_id} allowed for forced failed-call webhook send "
                        f"(status={self.status}, force={force})"
                    )
                else:
                    logger.warning(
                        f"⚠️ Skipping webhook send for orphaned call {self.call_id}: "
                        f"no agent_config and using default webhook URL. "
                        f"This call likely came from a webhook without matched_call_info."
                    )
                    webhook_status_code = None
            if (not is_orphaned_call or ('allow_orphaned_send' in locals() and allow_orphaned_send)) and webhook_payload:
                # Refresh transcript/chat/chars_used from live self.transcript right
                # before the outbound POST. The payload was built earlier and there
                # are several awaits in between (idempotency check, MongoDB writes)
                # during which late STT callbacks can append the final utterance.
                # Without this, the customer's webhook receives a stale snapshot
                # even though Mongo eventually stores the complete transcript.
                self._refresh_transcript_in_payload(webhook_payload)
                logger.debug(
                    f"📊 Refreshed transcript in webhook_payload pre-POST for call {self.call_id} "
                    f"({len(webhook_payload.get('transcript', []))} entries)"
                )
                for attempt in range(max_retries):
                    try:
                        # Send to webhook using shared HTTP client pool
                        http_pool = await HTTPClientPool.get_instance()
                        client = http_pool.get_httpx_client()

                        # Use a more reasonable timeout (30 seconds instead of 300)
                        # This prevents long hangs when webhook endpoint is slow or unreachable
                        response = await client.post(
                            self.webhook_url,
                            json=webhook_payload,
                            headers={"Content-Type": "application/json"},
                            timeout=30.0
                        )
                        
                        # Capture webhook status code
                        webhook_status_code = response.status_code
                        # Demoted: the surviving INFO on the success path below
                        # already carries the call_id+attempt; this is duplicate
                        # noise on every finalization.
                        logger.debug(f"📊 Webhook status code captured: {webhook_status_code} for call {self.call_id} (attempt {attempt + 1})")

                        if response.status_code == 200:
                            # KEEP this INFO: the one canonical "finalization
                            # succeeded" signal per call. All other progress
                            # logs in this function are now DEBUG.
                            logger.info(f"✅ Webhook sent successfully for call {self.call_id} (attempt {attempt + 1})")
                            logger.debug(f"📊 Webhook response: {response.text}")
                            try:
                                await update_time_record(
                                    event_key="call_logs_send",
                                    call_id=self.metadata_call_id or self.call_id,
                                )
                            except Exception as time_record_err:
                                logger.debug(f"⚠️ Failed to set time_record.call_logs_send for {self.call_id}: {time_record_err}")
                            webhook_sent = True
                            break
                        else:
                            # For non-200 status codes, retry if it's a server error (5xx) and not the last attempt
                            if response.status_code >= 500 and attempt < max_retries - 1:
                                logger.warning(f"⚠️ Server error {response.status_code} sending webhook for call {self.call_id} (attempt {attempt + 1}/{max_retries}), retrying...")
                                await asyncio.sleep(retry_delay)
                                retry_delay *= 2  # Exponential backoff
                                continue
                            else:
                                logger.error(f"❌ Webhook failed with status {response.status_code}: {response.text}")
                                # Don't retry for client errors (4xx) - they won't succeed on retry
                                break
                                
                    except asyncio.TimeoutError:
                        if attempt < max_retries - 1:
                            logger.warning(f"⚠️ Timeout sending webhook for call {self.call_id} (attempt {attempt + 1}/{max_retries}), retrying...")
                            await asyncio.sleep(retry_delay)
                            retry_delay *= 2
                            continue
                        else:
                            logger.error(f"❌ Timeout error sending webhook for call {self.call_id} after {max_retries} attempts")
                            webhook_status_code = 0  # Indicate timeout
                    except Exception as e:
                        if attempt < max_retries - 1:
                            logger.warning(f"⚠️ Error sending webhook for call {self.call_id} (attempt {attempt + 1}/{max_retries}): {e}, retrying...")
                            await asyncio.sleep(retry_delay)
                            retry_delay *= 2
                            continue
                        else:
                            logger.error(f"❌ Error sending webhook for call {self.call_id} after {max_retries} attempts: {e}")
                            import traceback
                            logger.error(traceback.format_exc())
                            webhook_status_code = None  # Indicate error
                
                if not webhook_sent:
                    logger.warning(f"⚠️ Webhook not sent successfully for call {self.call_id} after {max_retries} attempts. Status code: {webhook_status_code}. Data will still be stored in MongoDB.")
            else:
                logger.warning(f"⚠️ Cannot send webhook for call {self.call_id} - webhook payload not created")
            
            # Store complete call details in MongoDB (only if webhook_payload was created)
            if webhook_payload:
                # Ensure transcript is always included, even if empty
                if "transcript" not in webhook_payload or not webhook_payload["transcript"]:
                    webhook_payload["transcript"] = self.transcript if hasattr(self, 'transcript') and self.transcript else []
                    logger.info(f"📝 Ensured transcript is included in webhook payload for call {self.call_id} ({len(webhook_payload['transcript'])} entries)")
                
                # Store complete transcript and chat in MongoDB before final storage
                # This ensures transcript is available immediately after call ends
                mongo_call_id = self.metadata_call_id or self.call_id
                
                # Check transcript status for better debugging
                has_transcript = hasattr(self, 'transcript') and self.transcript
                transcript_length = len(self.transcript) if hasattr(self, 'transcript') and self.transcript else 0
                
                if not mongo_call_id:
                    logger.warning(f"⚠️ Skipping transcript storage for call {self.call_id} - mongo_call_id is missing")
                elif not has_transcript:
                    # Log when transcript is missing - this helps debug why transcripts are empty
                    is_answered = self._san_disposition and self._san_disposition.upper() == "ANSWER"
                    logger.warning(
                        f"⚠️ Skipping transcript storage for call {self.call_id} - transcript is empty "
                        f"(length: {transcript_length}, answered: {is_answered}, disposition: {self._san_disposition})"
                    )
                else:
                    try:
                        # Prepare chat array from transcript (matching webhook format)
                        chat = []
                        if self.transcript:
                            current_speaker = None
                            current_text_parts = []
                            current_timestamp = None
                            
                            for entry in self.transcript:
                                speaker = entry.get("speaker", "")
                                text = entry.get("text", "")
                                timestamp = entry.get("timestamp", "")
                                
                                speaker_lower = speaker.lower()
                                if speaker_lower == current_speaker and current_speaker is not None:
                                    # Same speaker as previous - merge text
                                    current_text_parts.append(text)
                                    chat[-1]["text"] = " ".join(current_text_parts)
                                else:
                                    # Different speaker or first entry - start new entry
                                    current_speaker = speaker_lower
                                    current_text_parts = [text]
                                    current_timestamp = timestamp
                                    chat.append({
                                        "timestamp": timestamp,
                                        "speaker": speaker,
                                        "text": text
                                    })
                        
                        # Calculate chars_used
                        chars_used = sum(len(entry.get("text", "")) for entry in self.transcript)
                        
                        # Store complete transcript and chat (non-blocking).
                        # Progress + success logs demoted to DEBUG; failures
                        # still surface at ERROR below.
                        logger.debug(f"📝 Storing complete transcript ({len(self.transcript)} entries) and chat ({len(chat)} entries) for call {self.call_id}")
                        transcript_stored = await store_complete_transcript(
                            mongo_call_id,
                            self.transcript,
                            chat=chat,
                            chars_used=chars_used
                        )
                        if transcript_stored:
                            logger.debug(f"✅ Complete transcript stored successfully for call {self.call_id}")
                        else:
                            logger.error(f"❌ Failed to store complete transcript for call {self.call_id} - store_complete_transcript returned False")
                    except Exception as transcript_err:
                        # Don't fail final storage if transcript storage fails - log and continue
                        logger.error(f"❌ Failed to store complete transcript for call {self.call_id} (non-critical): {transcript_err}")
                        import traceback
                        logger.debug(traceback.format_exc())
                
                # CRITICAL: Ensure webhook_payload has the latest transcript before storing call details
                # This provides a fallback in case MongoDB read doesn't see the transcript due to replication lag
                # The webhook_payload was created before transcript storage, so update it with latest transcript
                if webhook_payload and hasattr(self, 'transcript') and self.transcript and len(self.transcript) > 0:
                    webhook_payload["transcript"] = self.transcript
                    # Also update chat if transcript was updated
                    try:
                        from agents.agent import _prepare_chat_from_transcript
                        chat = _prepare_chat_from_transcript(self.transcript)
                        if chat:
                            webhook_payload["chat"] = chat
                    except Exception:
                        pass  # Non-critical, chat will be regenerated from transcript if needed
                    logger.debug(f"📝 Updated webhook_payload with latest transcript ({len(self.transcript)} entries) before storing call details for call {self.call_id}")

                logger.debug(f"📊 Storing call details in MongoDB with webhook_status_code: {webhook_status_code} for call {self.call_id}")
                await self._store_call_details(webhook_payload, self.telephony_webhooks, webhook_status_code=webhook_status_code)
            else:
                logger.warning(f"⚠️ Skipping MongoDB storage for call {self.call_id} - webhook payload not created")
            
            # Save and upload call logs to S3 (for all call types including BUSY, NOANSWER, CONGESTION)
            # This ensures logs are uploaded even for failed calls that never start the bot task
            # Note: Logs are only uploaded if they were captured during the call lifecycle
            try:
                from agents.utils.call_context import save_and_upload_call_logs
                
                # Extract agent_id from agent_config
                agent_id = None
                if self.agent_config:
                    call_data = self.agent_config.get("callData", {})
                    if isinstance(call_data, dict):
                        agent_id = call_data.get("agent_id")
                        if not agent_id:
                            agent_details = call_data.get("agent_details", {})
                            if isinstance(agent_details, dict):
                                assistant = agent_details.get("assistant", {})
                                if isinstance(assistant, dict):
                                    agent_id = assistant.get("agent_id")
                
                # Use the call_id that was used for log capture
                # For successful calls, this is typically set via set_call_id in connection.py
                # For failed calls, we need to try both metadata_call_id and internal_call_id
                # since logs might have been captured with either ID depending on when set_call_id was called
                log_call_ids_to_try = []
                if self.metadata_call_id:
                    log_call_ids_to_try.append(self.metadata_call_id)
                if self.internal_call_id and self.internal_call_id != self.metadata_call_id:
                    log_call_ids_to_try.append(self.internal_call_id)
                if self.call_id and self.call_id not in log_call_ids_to_try:
                    log_call_ids_to_try.append(self.call_id)
                
                # If no specific IDs, just try the main call_id
                if not log_call_ids_to_try:
                    log_call_ids_to_try = [self.call_id or self.internal_call_id]
                
                # Try to upload logs for each potential call_id (logs might be captured under any of these)
                log_uploaded = False
                for log_call_id in log_call_ids_to_try:
                    if not log_call_id:
                        continue
                    logger.info(f"📝 Attempting to save and upload call logs for call {log_call_id} (status: {self.status})")
                    log_url = await save_and_upload_call_logs(
                        call_id=log_call_id,
                        agent_id=str(agent_id) if agent_id else None
                    )
                    if log_url:
                        logger.info(f"📝 ✅ Call logs uploaded to S3: {log_url}")
                        log_uploaded = True
                        break  # Successfully uploaded, no need to try other IDs
                    else:
                        logger.debug(f"📝 No logs found for call_id {log_call_id}")
                
                if not log_uploaded:
                    logger.debug(f"📝 No logs to upload for call {self.call_id} (logs may have been cleared or not captured)")
                    
            except Exception as log_error:
                logger.warning(f"📝 ⚠️ Error saving call logs for {self.call_id}: {log_error}")
                import traceback
                logger.debug(traceback.format_exc())

            if not defer_active_call_release:
                if webhook_sent or webhook_status_code == 200 or is_orphaned_call:
                    _release_active_call_if_applicable("send_final_log_completed")
            
            # Clean up from global registry after sending final log
            try:
                await release_final_log_processing(
                    owner_id=finalize_owner_id,
                    call_id=lock_call_id,
                    session_id=lock_session_id,
                )
            except Exception as release_err:
                logger.debug(f"⚠️ Failed to release final-log processing lock for {self.call_id}: {release_err}")
            self.cleanup()
    async def _store_call_details(self, webhook_payload: Dict[str, Any], telephony_webhooks: Optional[List[Dict[str, Any]]] = None, webhook_status_code: Optional[int] = None):
        """Store complete call details in MongoDB.
        
        Args:
            webhook_payload: The webhook payload sent to the status callback
            telephony_webhooks: List of telephony webhook payloads
            webhook_status_code: HTTP status code from the webhook response (None if webhook wasn't sent or failed)
        """
        try:
            # Check if we have agent config available
            if not self.agent_config:
                logger.warning(f"⚠️ No agent config available for call {self.call_id}, skipping MongoDB storage")
                return
            
            # Store in MongoDB using the call_details service
            success = await call_details_service.store_call_details(
                self.agent_config,
                webhook_payload,
                telephony_webhooks=telephony_webhooks,
                webhook_status_code=webhook_status_code,
            )
            
            if success:
                logger.info(f"✅ Call details stored in MongoDB for call: {self.call_id}")
                if webhook_status_code is not None:
                    logger.info(f"📊 Webhook status code stored: {webhook_status_code}")
                else:
                    logger.warning(f"⚠️ Webhook status code is None for call: {self.call_id}")
            else:
                logger.error(f"❌ Failed to store call details in MongoDB for call: {self.call_id}")
                
        except Exception as e:
            logger.error(f"❌ Error storing call details in MongoDB for call {self.call_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())

    def get_transcript_stats(self) -> Dict[str, Any]:
        """Get transcript statistics."""
        if not self.transcript:
            return {"total": 0, "user": 0, "assistant": 0, "other": 0}
        
        stats = {
            "total": len(self.transcript),
            "user": 0,
            "assistant": 0,
            "other": 0
        }
        
        for entry in self.transcript:
            speaker = entry.get("speaker", "").lower()
            if speaker in ["user", "customer"]:
                stats["user"] += 1
            elif speaker in ["assistant", "agent", "system"]:
                stats["assistant"] += 1
            else:
                stats["other"] += 1
        
        return stats

    def get_duration(self) -> float:
        """Get call duration in seconds."""
        end_time = self.end_time or datetime.now(timezone.utc)
        return (end_time - self.start_time).total_seconds()

    def __str__(self) -> str:
        """String representation of the call logger."""
        duration = self.get_duration()
        stats = self.get_transcript_stats()
        return (f"CallLogger(call_id='{self.call_id}', duration={duration:.2f}s, "
                f"transcripts={stats['total']}, status='{self.status}')")


def get_call_logger_by_id(call_id: str) -> Optional['CallLogger']:
    """Get active call_logger instance by call_id.
    
    Args:
        call_id: The call ID to look up
        
    Returns:
        CallLogger instance if found, None otherwise
    """
    # First look up by internal call_id
    call_logger = _active_call_loggers.get(call_id)
    if call_logger:
        return call_logger

    # Next, see if the supplied ID matches a metadata call_id. In case multiple
    # concurrent calls share the same metadata call_id, return the most recent
    # (latest start_time).
    meta_map = _metadata_call_loggers.get(call_id)
    if meta_map:
        return max(meta_map.values(), key=lambda logger: logger.start_time)

    return None


def get_call_logger_by_stream_id(stream_id: str) -> Optional['CallLogger']:
    """Get active call_logger instance by stream_id/session_id.
    
    The stream_id is used as session_id in webhook payloads and may appear
    in SAN webhook recfile paths.
    
    Args:
        stream_id: The stream_id or session_id to match
        
    Returns:
        CallLogger instance if found, None otherwise
    """
    if not stream_id:
        return None
    
    # Search for call_logger with matching stream_id
    for logger_instance in _active_call_loggers.values():
        if logger_instance.stream_id == stream_id:
            return logger_instance
    
    return None


def get_call_logger_by_linkedid(linkedid: str) -> Optional['CallLogger']:
    """Get active call_logger instance by SAN Linkedid.
    
    The Linkedid from SAN webhook (e.g., "api-9-07860722131-1762243410061")
    may contain the phone number which can be used to match with call_id.
    
    Args:
        linkedid: The SAN Linkedid from webhook
        
    Returns:
        CallLogger instance if found, None otherwise
    """
    # Try direct lookup (will cover both internal and metadata IDs)
    direct_match = get_call_logger_by_id(linkedid)
    if direct_match:
        return direct_match
    
    # Try to match by phone number in Linkedid
    # Linkedid format: "api-9-07860722131-1762243410061"
    # Extract phone number part (remove "api-", app_id, and timestamp)
    try:
        # Split by "-" and try to find phone number pattern
        parts = linkedid.split("-")
        if len(parts) >= 3:
            # Phone number is typically in the middle part
            phone_number = parts[2] if len(parts) > 2 else None
            
            # Search for call_logger with matching phone number in call_id
            if phone_number:
                for logger_instance in _active_call_loggers.values():
                    # Check if phone number is in call_id (call_id might be like "call_07860722131_...")
                    if phone_number in logger_instance.internal_call_id or (
                        logger_instance.metadata_call_id and phone_number in logger_instance.metadata_call_id
                    ):
                        return logger_instance
    except Exception as e:
        logger.debug(f"⚠️ Error matching Linkedid {linkedid}: {e}")
    
    return None


def update_call_status_from_disposition(linkedid: str, disposition: str, call_id: str = None) -> bool:
    """Update call status from SAN webhook disposition.
    
    Args:
        linkedid: The SAN Linkedid from webhook
        disposition: The disposition value (ANSWER, BUSY, NOANSWER, etc.)
        call_id: Optional direct call_id to use (if known)
        
    Returns:
        True if status was updated, False otherwise
    """
    call_logger = None
    
    # Try direct call_id first if provided
    if call_id:
        call_logger = get_call_logger_by_id(call_id)
    
    # Try Linkedid lookup if not found
    if not call_logger:
        call_logger = get_call_logger_by_linkedid(linkedid)
    
    if call_logger:
        call_logger.set_status_from_disposition(disposition)
        logger.info(f"✅ Updated call status from webhook for Linkedid {linkedid} (call_id: {call_logger.call_id})")
        return True
    else:
        logger.warning(f"⚠️ Could not find call_logger for Linkedid {linkedid} or call_id {call_id}")
        return False


def cleanup_stale_call_loggers(max_age_seconds: int = 7200, ended_grace_seconds: int = 600) -> int:
    """Best-effort GC for leaked/abandoned call loggers.

    Args:
        max_age_seconds: Hard cap age for any logger.
        ended_grace_seconds: Grace period before cleaning ended/failed calls.

    Returns:
        Number of logger instances cleaned.
    """
    now = datetime.now(timezone.utc)
    cleaned = 0

    terminal_statuses = {"failed", "busy", "noanswer", "cancel", "cancelled", "agent-ended", "user-ended"}

    for logger_instance in list(_active_call_loggers.values()):
        try:
            started = logger_instance.start_time if isinstance(logger_instance.start_time, datetime) else now
            age_seconds = max(0.0, (now - started).total_seconds())

            status = (logger_instance.status or "").strip().lower()
            ended = bool(logger_instance.end_time) or bool(getattr(logger_instance, "_call_ended_via_san_stop", False))
            terminal = status in terminal_statuses

            should_cleanup = age_seconds >= max_age_seconds or ((ended or terminal) and age_seconds >= ended_grace_seconds)
            if should_cleanup:
                logger_instance.cleanup()
                cleaned += 1
        except Exception as cleanup_err:  # noqa: BLE001
            logger.debug(f"⚠️ Failed stale call_logger cleanup entry: {cleanup_err}")
    return cleaned


_DEFAULT_FAILURE_WEBHOOK_URL = "https://ai.tryunleashx.com/call-analysis/session_data_webhook"


def _resolve_failure_call_ids(
    agent_config: Optional[Dict[str, Any]],
    call_id: Optional[str],
) -> tuple[str, str]:
    """Resolve (public call_id, session_id) for the failure webhook payload.

    Mirrors the priority used elsewhere: metadata.call_id is the customer-facing
    ID, the session_id is whatever telephony identifier we have (or a fallback).
    """
    metadata_call_id = None
    session_id = call_id or ""
    if isinstance(agent_config, dict):
        call_data = agent_config.get("callData", {}) if isinstance(agent_config.get("callData"), dict) else {}
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
        if not metadata and isinstance(agent_config, dict):
            metadata = agent_config.get("metadata", {}) if isinstance(agent_config.get("metadata"), dict) else {}
        if isinstance(metadata, dict) and metadata.get("call_id"):
            metadata_call_id = str(metadata["call_id"])
        if not session_id and isinstance(call_data, dict):
            session_id = (
                call_data.get("call_session_id")
                or call_data.get("session_id")
                or ""
            )
            if session_id:
                session_id = str(session_id)
    public_call_id = metadata_call_id or session_id or f"failed_{int(time.time() * 1000)}"
    if not session_id:
        session_id = public_call_id
    return public_call_id, session_id


async def send_telephony_failure_log(
    *,
    agent_config: Optional[Dict[str, Any]],
    error_reason: str,
    from_phone: str = "",
    to_phone: str = "",
    provider: Optional[int] = None,
    call_id: Optional[str] = None,
    time_record: Optional[Dict[str, Any]] = None,
) -> bool:
    """Post a one-shot ``call_logs`` webhook + create the MongoDB record when
    the telephony provider's API fails to initiate the call.

    The normal CallLogger lifecycle never fires for these calls because the
    WebSocket pipeline never connects, so without this the call would be
    silently lost (no status, no row in MongoDB).

    Args:
        agent_config: Full agent config (with ``callData.status_callback``).
        error_reason: Provider error message — surfaced as ``description``.
        from_phone, to_phone: Call participants (for the MongoDB record).
        provider: Provider numeric code (3 SAN, 6 BAJAJ, 8 Ozonetel,
            9 Ozonetel-CPaaS, 10 Twilio, 13 Plivo).
        call_id: Optional telephony identifier (CallSid / call_session_id /
            request_uuid). If absent, falls back to metadata.call_id or a
            timestamp-based fallback so the row still gets indexed.
        time_record: Optional partial ``time_record`` (e.g. ``config_received``,
            ``telephony_triggered``) captured before the API call failed.

    Returns:
        True if the webhook returned 200; False otherwise (including when
        no callback URL was usable). All exceptions are swallowed — the
        caller's failure response must not depend on this succeeding.
    """
    try:
        cfg = agent_config if isinstance(agent_config, dict) else {}
        call_data = cfg.get("callData", {}) if isinstance(cfg.get("callData"), dict) else {}
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}

        webhook_url = ""
        if isinstance(call_data, dict):
            webhook_url = str(call_data.get("status_callback", "") or "").strip()
        if not webhook_url:
            webhook_url = _DEFAULT_FAILURE_WEBHOOK_URL

        if not from_phone and isinstance(call_data, dict):
            from_phone = str(call_data.get("from_phone", "") or "")
        if not to_phone and isinstance(call_data, dict):
            to_phone = str(call_data.get("to_phone", "") or "")
        if provider is None and isinstance(call_data, dict):
            provider = call_data.get("provider")

        public_call_id, session_id = _resolve_failure_call_ids(cfg, call_id)

        provider_label_map = {
            0: "websocket-front",
            1: "twilio",
            3: "san",
            6: "bajaj",
            8: "ozonetel",
            9: "ozonetel-cpass",
            10: "twilio",
            13: "plivo",
        }
        provider_label = provider_label_map.get(provider, "unknown")

        agent_details = call_data.get("agent_details", {}) if isinstance(call_data, dict) else {}
        assistant_config = agent_details.get("assistant", {}) if isinstance(agent_details, dict) else {}
        agent_id = str(call_data.get("agent_id", "unknown")) if isinstance(call_data, dict) else "unknown"

        description = (error_reason or "Telephony provider failed to initiate the call.").strip()

        # Fire a Google Chat alert for the telephony failure (fire-and-forget;
        # never affects the webhook/return path below).
        try:
            from agents.services.alerting import fire_alert

            fire_alert(
                component="Telephony",
                provider=provider_label,
                severity="ERROR",
                error=description,
                call_id=public_call_id,
                from_number=from_phone,
                to_number=to_phone,
                organization_id=str(call_data.get("organization_id", "") or "") if isinstance(call_data, dict) else "",
            )
        except Exception:
            pass

        webhook_payload: Dict[str, Any] = {
            "call_id": public_call_id,
            "session_id": session_id,
            "agent_id": agent_id,
            "platform_agent_id": agent_id,
            "call_status": "failed",
            "description": description,
            "error_message": description,
            "duration": 0,
            "call_direction": (call_data.get("direction") or "outbound") if isinstance(call_data, dict) else "outbound",
            "transcript": [],
            "unused_transcript": [],
            "recording": False,
            "recording_url": None,
            "recording_urls": {},
            "chars_used": 0,
            "chat": [],
            "function_calls": [],
            "is_voicemail": False,
            "metadata": {
                "track_id": metadata.get("track_id", "") if isinstance(metadata, dict) else "",
                "phone_number": from_phone,
                "agent_details": {
                    "name": assistant_config.get("name", "Assistant") if isinstance(assistant_config, dict) else "Assistant",
                    "company": "Unleash X",
                },
            },
            "agent_config": {
                "voice": assistant_config.get("tts", {}).get("voice_name", "alloy") if isinstance(assistant_config, dict) else "alloy",
                "temperature": assistant_config.get("llm", {}).get("temperature", 0.7) if isinstance(assistant_config, dict) else 0.7,
            },
            "voip": {"provider": provider_label, "call_sid": session_id},
            "time_record": time_record if isinstance(time_record, dict) else {},
            "webhook_source": "unleashx_analysis",
            "latency_metrics": {
                "average_ttfb": {"stt": 0.0, "tts": 0.0, "llm": 0.0},
                "ttfb_count": {"stt": 0, "tts": 0, "llm": 0},
                "avg_latency": 0.0,
            },
            "cost_data": {},
        }

        # Create the MongoDB record so the call surfaces in DB queries even
        # though the pipeline never ran. Best-effort — webhook still fires
        # even if Mongo is unreachable.
        if cfg:
            try:
                call_info_for_db = {
                    "to_phone": to_phone,
                    "from_phone": from_phone,
                    "provider": provider if provider is not None else 0,
                    "status": "failed",
                    "time_record": time_record if isinstance(time_record, dict) else {},
                }
                await create_initial_call_record(
                    call_id=session_id,
                    agent_config=cfg,
                    call_info=call_info_for_db,
                )
            except Exception as db_err:
                logger.warning(
                    f"⚠️ send_telephony_failure_log: failed to create initial MongoDB record "
                    f"for {public_call_id}: {db_err}"
                )
            try:
                await update_call_status(public_call_id, "failed", delay=0.0)
            except Exception as status_err:
                logger.debug(
                    f"⚠️ send_telephony_failure_log: status update failed for {public_call_id}: {status_err}"
                )
            try:
                await update_final_call_log(public_call_id, webhook_payload)
            except Exception as final_err:
                logger.debug(
                    f"⚠️ send_telephony_failure_log: final_call_log update failed for {public_call_id}: {final_err}"
                )

        webhook_ok = False
        webhook_status_code: Optional[int] = None
        try:
            http_pool = await HTTPClientPool.get_instance()
            client = http_pool.get_httpx_client()
            response = await client.post(
                webhook_url,
                json=webhook_payload,
                headers={"Content-Type": "application/json"},
                timeout=15.0,
            )
            webhook_status_code = response.status_code
            if response.status_code == 200:
                webhook_ok = True
                logger.info(
                    f"📊 ✅ Telephony-failure call_logs webhook delivered for {public_call_id} "
                    f"(provider={provider_label}, reason={description[:120]})"
                )
            else:
                logger.error(
                    f"📊 ❌ Telephony-failure webhook returned {response.status_code} for {public_call_id}: "
                    f"{response.text[:300]}"
                )
        except Exception as post_err:
            logger.error(
                f"📊 ❌ Failed to POST telephony-failure webhook for {public_call_id} to {webhook_url}: {post_err}"
            )

        if webhook_status_code is not None and cfg:
            try:
                await update_call_log_status_code(public_call_id, webhook_status_code)
            except Exception as code_err:
                logger.debug(
                    f"⚠️ send_telephony_failure_log: status_code update failed for {public_call_id}: {code_err}"
                )

        return webhook_ok
    except Exception as outer_err:
        logger.error(
            f"📊 ❌ send_telephony_failure_log encountered unexpected error: {outer_err}"
        )
        import traceback
        logger.debug(traceback.format_exc())
        return False