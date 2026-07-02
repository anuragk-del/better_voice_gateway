"""
Call context management using contextvars for async-safe call_id tracking.

This module provides a way to track call_id across all async operations within a call,
allowing logs to be automatically tagged with the call_id for easy debugging and filtering.
It also captures logs for each call and uploads them to S3 after the call ends.
"""

import contextvars
import os
import re
import time
import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any
from contextlib import contextmanager
from collections import defaultdict
import threading


# Context variable to store the current call_id
# This is async-safe and will be properly propagated across async tasks
_current_call_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'current_call_id',
    default=None
)

# Thread-safe storage for call logs
# Maps call_id -> list of log entries
_call_logs: Dict[str, List[str]] = defaultdict(list)
_call_logs_lock = threading.Lock()

# When each call_id was first seen (for stale cleanup to prevent memory leak)
_call_logs_first_seen: Dict[str, float] = {}

# Store agent_id for each call (for S3 path)
_call_agent_ids: Dict[str, str] = {}
_call_agent_ids_lock = threading.Lock()

# Regex pattern to extract call_id from log messages (e.g., "call_8508ec2e4522 | message")
_CALL_ID_PATTERN = re.compile(r'^(call_[a-zA-Z0-9]+)\s*\|\s*(.*)$')

# Module path prefixes whose logs are emitted only by post-call webhook /
# finalization paths. When the entire log buffer for a call_id matches these,
# this container did NOT handle the actual call (the buffer is webhook-only)
# and uploading would overwrite the real log produced by the call-handling
# container with near-empty bookkeeping.
_FINALIZATION_ONLY_PREFIXES = (
    "agents.telephony.ozonetel.webhook:",
    "agents.telephony.twilio.webhook:",
    "agents.telephony.exotel.webhook:",
    "agents.telephony.plivo.webhook:",
    "agents.telephony.san.webhook:",
    "agents.services.call_logger:",
    "agents.services.call_details:",
    "san_status_webhook",
    "san-status-webhook",
)


class CallLogCaptureHandler(logging.Handler):
    """
    Custom logging handler that captures logs with call_id prefix from standard Python logging.
    This captures logs from modules like agent_config.py that use standard logging.
    """
    
    def emit(self, record: logging.LogRecord):
        try:
            # Get the raw message content
            msg = record.getMessage()
            
            # Try to extract call_id from the message (format: "call_xxx | actual message")
            match = _CALL_ID_PATTERN.match(msg)
            if match:
                call_id = match.group(1)
                actual_message = match.group(2)
                
                # Format as a complete log entry
                log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                level = record.levelname
                name = record.name
                func = record.funcName or "unknown"
                line = record.lineno or 0
                
                log_entry = f"{call_id} | {log_time} | {level: <8} | {name}:{func}:{line} - {actual_message}"
                
                with _call_logs_lock:
                    if call_id not in _call_logs_first_seen:
                        _call_logs_first_seen[call_id] = time.monotonic()
                    _call_logs[call_id].append(log_entry)
        except Exception:
            pass  # Don't fail logging if capture fails


def add_log_to_call(call_id: str, log_entry: str) -> None:
    """
    Manually add a log entry to a call's log buffer.
    Useful for capturing logs from external sources.
    
    Args:
        call_id: The call identifier
        log_entry: The formatted log entry string
    """
    if call_id and log_entry:
        with _call_logs_lock:
            if call_id not in _call_logs_first_seen:
                _call_logs_first_seen[call_id] = time.monotonic()
            _call_logs[call_id].append(log_entry)


# Install the capture handler on the root logger to capture all standard logging
_capture_handler = CallLogCaptureHandler()
_capture_handler.setLevel(logging.DEBUG)
logging.getLogger().addHandler(_capture_handler)


def set_call_id(call_id: str, agent_id: str = None) -> contextvars.Token:
    """
    Set the call_id for the current async context.
    
    Args:
        call_id: The call identifier to associate with logs
        agent_id: Optional agent ID for S3 path organization
        
    Returns:
        Token that can be used to reset the context later
    """
    if agent_id:
        with _call_agent_ids_lock:
            _call_agent_ids[call_id] = str(agent_id)
    return _current_call_id.set(call_id)


def get_call_id() -> Optional[str]:
    """
    Get the current call_id from context.
    
    Returns:
        The call_id for the current context, or None if not set
    """
    return _current_call_id.get()


def clear_call_id(token: Optional[contextvars.Token] = None) -> None:
    """
    Clear the call_id from the current context.
    
    Args:
        token: If provided, reset to the previous value using this token
    """
    if token is not None:
        _current_call_id.reset(token)
    else:
        _current_call_id.set(None)


@contextmanager
def call_context(call_id: str, agent_id: str = None):
    """
    Context manager to set call_id for a block of code.
    
    Usage:
        with call_context("call_123", "agent_456"):
            # All logs here will have call_id = "call_123"
            logger.info("Processing call...")
    """
    token = set_call_id(call_id, agent_id)
    try:
        yield
    finally:
        clear_call_id(token)


def call_id_filter(record: dict) -> bool:
    """
    Loguru filter/patcher to add call_id to log records and capture logs.
    
    This function adds the current call_id to the log record's extra dict,
    which can then be used in the log format string.
    It also captures the log entry for later upload to S3.
    """
    call_id = get_call_id() or ""
    record["extra"]["call_id"] = call_id
    
    # Add formatted call_id with separator (used in LOG_FORMAT)
    if call_id:
        record["extra"]["formatted_call_id"] = f"{call_id} | "
    else:
        record["extra"]["formatted_call_id"] = ""
    
    # Capture log for this call if call_id is set
    if call_id:
        try:
            # Format the log entry for storage
            log_time = record["time"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            level = record["level"].name
            name = record["name"]
            function = record["function"]
            line = record["line"]
            message = record["message"]

            log_entry = f"{call_id} | {log_time} | {level: <8} | {name}:{function}:{line} - {message}"

            with _call_logs_lock:
                # IMPORTANT: every writer must also stamp ``_call_logs_first_seen``
                # so the TTL sweeper (``cleanup_stale_call_logs``) can reap
                # orphan entries. Previously this writer only appended to
                # ``_call_logs[call_id]``; if a log line for a stale call_id
                # arrived AFTER ``clear_call_logs`` had cleaned both dicts
                # (e.g. from a long-running background task that still had
                # the call_id ContextVar), it would silently re-create an
                # entry in ``_call_logs`` with no first_seen timestamp.
                # Such orphans were never reaped until process restart —
                # exactly the pattern observed in /internal/memory-diagnostics
                # (``_call_logs=7`` vs ``_call_logs_first_seen=0``).
                if call_id not in _call_logs_first_seen:
                    _call_logs_first_seen[call_id] = time.monotonic()
                _call_logs[call_id].append(log_entry)
        except Exception:
            pass  # Don't fail logging if capture fails

    return True


def get_call_logs(call_id: str) -> List[str]:
    """
    Get all captured logs for a specific call.
    
    Args:
        call_id: The call identifier
        
    Returns:
        List of log entries for the call
    """
    with _call_logs_lock:
        return list(_call_logs.get(call_id, []))


def get_call_agent_id(call_id: str) -> Optional[str]:
    """
    Get the agent_id associated with a call.
    
    Args:
        call_id: The call identifier
        
    Returns:
        The agent_id or None if not set
    """
    with _call_agent_ids_lock:
        return _call_agent_ids.get(call_id)


def clear_call_logs(call_id: str) -> None:
    """
    Clear captured logs for a specific call.
    
    Args:
        call_id: The call identifier
    """
    with _call_logs_lock:
        if call_id in _call_logs:
            del _call_logs[call_id]
        if call_id in _call_logs_first_seen:
            del _call_logs_first_seen[call_id]

    with _call_agent_ids_lock:
        if call_id in _call_agent_ids:
            del _call_agent_ids[call_id]


def cleanup_stale_call_logs(max_age_seconds: float = 7200.0) -> int:
    """
    Remove in-memory logs and agent_ids for calls that were never cleaned up
    (e.g. send_final_log never ran). Prevents unbounded memory growth.
    
    Args:
        max_age_seconds: Remove entries older than this (default 2 hours).
    
    Returns:
        Number of call_ids removed.
    """
    now = time.monotonic()
    to_remove = []
    with _call_logs_lock:
        for call_id, first_seen in list(_call_logs_first_seen.items()):
            if now - first_seen > max_age_seconds:
                to_remove.append(call_id)
        for call_id in to_remove:
            _call_logs.pop(call_id, None)
            _call_logs_first_seen.pop(call_id, None)
    with _call_agent_ids_lock:
        for call_id in to_remove:
            _call_agent_ids.pop(call_id, None)
    if to_remove:
        logging.getLogger(__name__).debug(
            "🧹 Cleaned up %d stale call log buffers (older than %.0fs)", len(to_remove), max_age_seconds
        )
    return len(to_remove)


async def save_and_upload_call_logs(
    call_id: str,
    agent_id: str = None,
    s3_bucket: str = "telephonicagent-recordings",
    local_dir: str = "call_logs"
) -> Optional[str]:
    """
    Save call logs to a file and upload to S3.
    
    S3 path structure: {bucket}/call_logs/{DD-MM-YY}/{agent_id}/{call_id}_{YYYYmmddTHHMMSSZ}.log
    
    Args:
        call_id: The call identifier
        agent_id: The agent ID (optional, will try to get from stored mapping)
        s3_bucket: S3 bucket name (defaults to telephonicagent-recordings)
        local_dir: Local directory to save logs before upload
        
    Returns:
        S3 URL if uploaded successfully, local path otherwise, None if no logs
    """
    from loguru import logger
    
    # Get logs for this call
    logs = get_call_logs(call_id)
    if not logs:
        logger.debug(f"📝 No logs captured for call {call_id}, skipping log upload")
        return None

    # Skip if the buffer contains only post-call webhook / finalization entries.
    # In multi-container deployments the Ozonetel/Twilio post-call webhook is
    # load-balanced to any container; if it lands on a container that did NOT
    # handle the actual call, that container's _call_logs[call_id] only holds
    # webhook bookkeeping. Uploading it would clobber the real log already
    # written by the call-handling container.
    if all(
        any(prefix in entry for prefix in _FINALIZATION_ONLY_PREFIXES)
        for entry in logs
    ):
        logger.info(
            f"📝 Skipping S3 upload for call {call_id}: buffer contains only "
            f"webhook/finalization entries ({len(logs)} lines) — the real call "
            f"log was uploaded by the call-handling container."
        )
        clear_call_logs(call_id)
        return None

    # Get agent_id if not provided
    if not agent_id:
        agent_id = get_call_agent_id(call_id) or "unknown"
    
    # Create local file - use DD-MM-YY format for date folder
    date_str = datetime.now(timezone.utc).strftime("%d-%m-%y")
    os.makedirs(local_dir, exist_ok=True)
    
    local_filename = f"{call_id}.log"
    local_path = os.path.join(local_dir, local_filename)
    
    try:
        # Filter out webhook handler logs (san_status_webhook, san-status-webhook)
        # These logs are from status callbacks and not part of the actual call pipeline
        filtered_logs = [
            log_entry for log_entry in logs
            if "san_status_webhook" not in log_entry
            and "san-status-webhook" not in log_entry
            and ":san_status_webhook:" not in log_entry
        ]
        
        # Write logs to local file
        with open(local_path, "w", encoding="utf-8") as f:
            f.write(f"# Call Logs for {call_id}\n")
            f.write(f"# Agent ID: {agent_id}\n")
            f.write(f"# Date: {date_str}\n")
            f.write(f"# Total entries: {len(filtered_logs)} (filtered from {len(logs)} total)\n")
            f.write("=" * 80 + "\n\n")
            for log_entry in filtered_logs:
                f.write(log_entry + "\n")
        
        logger.info(f"📝 Saved {len(filtered_logs)} log entries to {local_path} (filtered from {len(logs)} total, excluded webhook logs)")
        
        # Upload to S3 - use hardcoded bucket or override from parameter
        bucket = s3_bucket
        
        s3_url = await _upload_logs_to_s3(
            local_path=local_path,
            call_id=call_id,
            agent_id=agent_id,
            date_str=date_str,
            bucket=bucket
        )
        
        if s3_url:
            # Clean up local file after successful upload
            try:
                os.remove(local_path)
                logger.debug(f"🧹 Deleted local log file after S3 upload: {local_path}")
            except Exception:
                pass
            return s3_url
        else:
            logger.warning(f"📝 S3 upload failed, keeping local file: {local_path}")
            return local_path
            
    except Exception as e:
        logger.error(f"📝 Error saving call logs for {call_id}: {e}")
        return None
    finally:
        # Clear logs from memory after saving
        clear_call_logs(call_id)


async def _upload_logs_to_s3(
    local_path: str,
    call_id: str,
    agent_id: str,
    date_str: str,
    bucket: str
) -> Optional[str]:
    """
    Upload log file to S3.
    
    S3 path: telephonicagent-recordings/call_logs/{DD-MM-YY}/{agent_id}/{call_id}_{YYYYmmddTHHMMSSZ}.log
    
    Args:
        local_path: Path to local log file
        call_id: Call identifier
        agent_id: Agent identifier
        date_str: Date string (DD-MM-YY format)
        bucket: S3 bucket name
        
    Returns:
        S3 URL if successful, None otherwise
    """
    from loguru import logger
    
    try:
        import boto3
        
        # Get S3 credentials from environment
        aws_access_key_id = os.getenv("S3_ACCESS_KEY")
        aws_secret_access_key = os.getenv("S3_SECRET")
        region_name = os.getenv("AWS_REGION", "ap-south-1")
        
        if not all([aws_access_key_id, aws_secret_access_key]):
            logger.warning("📝 S3 credentials not found, cannot upload call logs")
            return None
        
        s3 = boto3.client(
            "s3",
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name,
        )
        
        # S3 key: call_logs/{DD-MM-YY}/{agent_id}/{call_id}_{YYYYmmddTHHMMSSZ}.log
        # Example: call_logs/27-05-26/2363/call_a89b7677442d_20260527T092234Z.log
        # The UTC timestamp suffix prevents concurrent/duplicate uploads from
        # different containers from overwriting each other. The filter above
        # already skips webhook-only buffers, so in the normal case only one
        # file is produced per call.
        upload_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        s3_key = f"call_logs/{date_str}/{agent_id}/{call_id}_{upload_ts}.log"
        
        # Upload file
        with open(local_path, "rb") as f:
            s3.upload_fileobj(
                f, 
                bucket, 
                s3_key,
                ExtraArgs={"ContentType": "text/plain; charset=utf-8"}
            )
        
        # Construct URL
        cloudfront_url = os.getenv("REC_CLOUDFRONT")
        if cloudfront_url:
            s3_url = f"{cloudfront_url.rstrip('/')}/{s3_key}"
        else:
            s3_url = f"https://{bucket}.s3.{region_name}.amazonaws.com/{s3_key}"
        
        logger.info(f"📝 ✅ Call logs uploaded to S3: {s3_url}")
        return s3_url
        
    except ImportError:
        logger.warning("📝 boto3 not installed, cannot upload call logs to S3")
        return None
    except Exception as e:
        logger.error(f"📝 S3 upload failed for call logs: {e}")
        return None
