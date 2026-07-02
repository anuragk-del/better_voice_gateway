"""Production-ready call matching system for Ozonetel/Asterisk integration.

This module provides a thread-safe, scalable call matching system that handles
concurrent calls correctly with two matching methods.

Architecture:
1. Ozonetel triggers call → generates unique call_session_id
2. Config stored indexed by call_session_id
3. Asterisk connects → provides call_session_id → direct lookup → gets config
4. All operations are thread-safe and handle concurrent calls correctly

Matching Methods (in order):
1. Primary: Direct lookup by call_session_id (most reliable)
2. Fallback: Phone number-based matching (for cases where session_id lookup fails)
"""

import asyncio
import uuid
import time
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from loguru import logger


def format_timestamp_with_milliseconds(dt: datetime) -> str:
    """Format datetime to ISO string with millisecond precision (3 decimal places).
    
    Args:
        dt: datetime object to format
        
    Returns:
        ISO format string with milliseconds (e.g., '2024-01-01T12:00:00.123Z')
    """
    # Convert microseconds to milliseconds (divide by 1000, keep 3 digits)
    milliseconds = dt.microsecond // 1000
    # Format base datetime without microseconds
    base_str = dt.replace(microsecond=0).isoformat()
    # Add milliseconds with 3-digit padding
    if dt.tzinfo is None or dt.tzinfo == timezone.utc:
        # UTC timezone - use Z format
        if base_str.endswith('+00:00'):
            base_str = base_str.replace('+00:00', '')
        return f"{base_str}.{milliseconds:03d}Z"
    else:
        # Other timezone - preserve timezone info
        if '.' in base_str:
            # Already has fractional seconds (shouldn't happen after replace, but safe)
            base_str = base_str.split('.')[0]
        return f"{base_str}.{milliseconds:03d}"


@dataclass
class PendingCall:
    """Represents a pending call waiting for Asterisk connection."""
    
    call_session_id: str
    phone_number: str
    agent_config: Optional[Dict[str, Any]] = None
    full_agent_config: Optional[Dict[str, Any]] = None
    unique_call_key: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    matched: bool = False
    matched_at: Optional[datetime] = None


class CallMatcher:
    """Thread-safe call matching system for Ozonetel/Asterisk integration.
    
    This class manages the matching between Ozonetel-triggered calls and
    Asterisk connections, handling concurrent calls correctly.
    """
    
    def __init__(self):
        """Initialize the call matcher."""
        self._lock = asyncio.Lock()
        # Index by call_session_id for direct lookup (only method)
        # Using dict for O(1) lookup performance - scales to millions of calls
        self._calls_by_session: Dict[str, PendingCall] = {}
        # Track matched calls for cleanup (optional, for monitoring)
        self._matched_calls: Dict[str, PendingCall] = {}
        # Maximum age for pending calls (24 hours)
        self._max_age_seconds = 24 * 60 * 60
        # Cleanup tracking to avoid running cleanup on every match
        self._last_cleanup_time = 0.0
        self._cleanup_interval_seconds = 300  # Run cleanup every 5 minutes
        # Background cleanup task
        self._cleanup_task: Optional[asyncio.Task] = None
        
        logger.info("✅ CallMatcher initialized (primary: call_session_id, fallback: phone_number)")
    
    async def register_pending_call(
        self,
        phone_number: str,
        agent_config: Optional[Dict[str, Any]] = None,
        full_agent_config: Optional[Dict[str, Any]] = None,
        unique_call_key: Optional[str] = None,
        call_session_id: Optional[str] = None,
    ) -> Tuple[str, PendingCall]:
        """Register a pending call (called when Ozonetel triggers a call).
        
        Args:
            phone_number: Phone number being called
            agent_config: Agent configuration dictionary
            full_agent_config: Full agent configuration with callData
            unique_call_key: Unique call key for agent config lookup
            call_session_id: Optional pre-generated session ID (if not provided, generates one)
            
        Returns:
            Tuple of (call_session_id, PendingCall instance)
        """
        async with self._lock:
            # Generate unique call_session_id if not provided
            if not call_session_id:
                call_session_id = f"ozonetel_{uuid.uuid4().hex}"
            
            # Check if this session_id already exists (should not happen, but safety check)
            if call_session_id in self._calls_by_session:
                existing_call = self._calls_by_session[call_session_id]
                if existing_call.matched:
                    logger.warning(
                        f"⚠️ call_session_id {call_session_id} already exists and is matched. "
                        f"Generating new session_id to prevent conflict."
                    )
                    call_session_id = f"ozonetel_{uuid.uuid4().hex}"
                else:
                    logger.warning(
                        f"⚠️ call_session_id {call_session_id} already exists but not matched. "
                        f"Overwriting with new call registration."
                    )
            
            # Store call_session_id in full_agent_config for validation
            if full_agent_config:
                if "callData" not in full_agent_config:
                    full_agent_config["callData"] = {}
                full_agent_config["callData"]["call_session_id"] = call_session_id
                # Also store timestamp for validation (millisecond precision)
                full_agent_config["callData"]["_registered_at"] = format_timestamp_with_milliseconds(datetime.now(timezone.utc))
            
            # Create pending call record
            pending_call = PendingCall(
                call_session_id=call_session_id,
                phone_number=phone_number,
                agent_config=agent_config,
                full_agent_config=full_agent_config,
                unique_call_key=unique_call_key,
            )
            
            # Store in index (only storage method)
            self._calls_by_session[call_session_id] = pending_call
            
            logger.info(
                f"✅ Registered pending call: {call_session_id} "
                f"(phone: {phone_number}, timestamp: {format_timestamp_with_milliseconds(pending_call.created_at)})"
            )
            
            return call_session_id, pending_call
    
    async def match_call(
        self,
        call_session_id: Optional[str] = None,
        phone_number: Optional[str] = None,
        max_age_seconds: float = 300.0,  # 5 minutes - only match recent calls
    ) -> Optional[PendingCall]:
        """Match an incoming Asterisk connection to a pending call.
        
        This method supports two modes:
        1. Direct lookup by call_session_id (preferred, most reliable)
        2. Phone number-based matching (fallback when session_id not available)
        
        Args:
            call_session_id: Optional session ID to match directly (preferred method)
            phone_number: Optional phone number to match by (fallback method)
            max_age_seconds: Maximum age in seconds for matching (default: 5 minutes)
            
        Returns:
            PendingCall instance if matched, None otherwise
        """
        async with self._lock:
            current_time = datetime.now(timezone.utc)
            
            # Method 1: Direct lookup by call_session_id (preferred, most reliable)
            if call_session_id:
                if call_session_id in self._calls_by_session:
                    pending_call = self._calls_by_session[call_session_id]
                    
                    # Validate call is recent (not stale)
                    age_seconds = (current_time - pending_call.created_at).total_seconds()
                    if age_seconds > max_age_seconds:
                        logger.warning(
                            f"⚠️ Call {call_session_id} found but is {age_seconds:.0f}s old (> {max_age_seconds}s). "
                            f"Rejecting to prevent stale config match."
                        )
                        return None
                    
                    # Mark as matched (prevent reuse)
                    if not pending_call.matched:
                        pending_call.matched = True
                        pending_call.matched_at = current_time
                        self._matched_calls[call_session_id] = pending_call
                        
                        logger.info(
                            f"✅ Matched call by session_id: {call_session_id} "
                            f"(phone: {pending_call.phone_number}, age: {age_seconds:.0f}s)"
                        )
                        return pending_call
                    else:
                        # Call already matched - this is a duplicate connection attempt
                        logger.error(
                            f"❌ Call {call_session_id} already matched at {pending_call.matched_at}. "
                            f"This is a duplicate connection attempt. Returning None to prevent config reuse."
                        )
                        return None  # Return None to prevent reusing old config
                
                # Call not found
                logger.warning(
                    f"⚠️ No pending call found for session_id: {call_session_id}. "
                    f"Available calls: {list(self._calls_by_session.keys())[:5]}..."
                )
                return None
            
            # Method 2: Phone number-based matching (fallback when call_session_id not available)
            # Match by phone number from unmatched calls that are within max_age_seconds
            if not phone_number:
                logger.warning(
                    f"⚠️ No call_session_id or phone_number provided for matching. "
                    f"Cannot match call without either identifier."
                )
                return None
            
            # Find all unmatched calls matching the phone number
            unmatched_calls = [
                (session_id, call)
                for session_id, call in self._calls_by_session.items()
                if not call.matched
            ]
            
            if not unmatched_calls:
                logger.warning(
                    f"⚠️ No unmatched calls available for phone number matching. "
                    f"Total registered: {len(self._calls_by_session)}, "
                    f"Matched: {len(self._matched_calls)}"
                )
                return None
            
            # Filter by phone number and age
            matching_calls = []
            for session_id, call in unmatched_calls:
                age_seconds = (current_time - call.created_at).total_seconds()
                
                # Match phone number (normalize by removing spaces, dashes, etc.)
                normalized_call_phone = call.phone_number.replace(" ", "").replace("-", "").replace("+", "")
                normalized_search_phone = phone_number.replace(" ", "").replace("-", "").replace("+", "")
                
                # Check if phone numbers match (exact match or one ends with the other for country code differences)
                phone_match = (
                    normalized_call_phone == normalized_search_phone or
                    normalized_call_phone.endswith(normalized_search_phone[-10:]) or  # Last 10 digits
                    normalized_search_phone.endswith(normalized_call_phone[-10:])
                )
                
                if phone_match and age_seconds <= max_age_seconds:
                    matching_calls.append((session_id, call, age_seconds))
            
            if not matching_calls:
                logger.warning(
                    f"⚠️ No unmatched calls found matching phone number: {phone_number} "
                    f"(within {max_age_seconds}s). Unmatched calls: {len(unmatched_calls)}"
                )
                return None
            
            # Sort by creation time (most recent first) and take the first one
            matching_calls.sort(key=lambda x: x[1].created_at, reverse=True)
            matched_session_id, matched_call, age_seconds = matching_calls[0]
            
            # Log warning if multiple calls match the same phone number
            if len(matching_calls) > 1:
                logger.warning(
                    f"⚠️ Multiple unmatched calls found for phone number {phone_number} ({len(matching_calls)}). "
                    f"Matching most recent: {matched_session_id} (age: {age_seconds:.0f}s). "
                    f"Other matching calls: {[c[0] for c in matching_calls[1:3]]}. "
                    f"This may indicate multiple concurrent calls to the same number."
                )
            
            # Mark as matched
            matched_call.matched = True
            matched_call.matched_at = current_time
            self._matched_calls[matched_session_id] = matched_call
            
            logger.info(
                f"✅ Matched call by phone number: {matched_session_id} "
                f"(phone: {matched_call.phone_number}, search_phone: {phone_number}, "
                f"age: {age_seconds:.0f}s, matched {len(matching_calls)} calls)"
            )
            
            return matched_call
    
    async def get_call_by_session_id(self, call_session_id: str) -> Optional[PendingCall]:
        """Get a call by its session ID (for direct lookup).
        
        Args:
            call_session_id: Session ID to look up
            
        Returns:
            PendingCall instance if found, None otherwise
        """
        async with self._lock:
            return self._calls_by_session.get(call_session_id)
    
    async def _cleanup_old_calls(self):
        """Clean up old unmatched calls to prevent memory leaks.
        
        This runs periodically in the background to avoid blocking matching operations.
        """
        current_time = datetime.now(timezone.utc)
        calls_to_remove = []
        matched_to_remove = []
        
        # Clean up old unmatched calls
        for session_id, pending_call in self._calls_by_session.items():
            if not pending_call.matched:
                age_seconds = (current_time - pending_call.created_at).total_seconds()
                if age_seconds > self._max_age_seconds:
                    calls_to_remove.append(session_id)
        
        # Clean up old matched calls (keep last 1000 for monitoring)
        if len(self._matched_calls) > 1000:
            # Remove oldest matched calls
            sorted_matched = sorted(
                self._matched_calls.items(),
                key=lambda x: x[1].matched_at or datetime.min.replace(tzinfo=timezone.utc)
            )
            matched_to_remove = [sid for sid, _ in sorted_matched[:-1000]]
        
        # Remove calls outside lock to minimize lock time
        async with self._lock:
            for session_id in calls_to_remove:
                self._calls_by_session.pop(session_id, None)
            for session_id in matched_to_remove:
                self._matched_calls.pop(session_id, None)
        
        if calls_to_remove:
            logger.debug(f"🧹 Cleaned up {len(calls_to_remove)} old unmatched calls")
        if matched_to_remove:
            logger.debug(f"🧹 Cleaned up {len(matched_to_remove)} old matched calls")
    
    async def _periodic_cleanup(self):
        """Background task to periodically clean up old calls."""
        while True:
            try:
                await asyncio.sleep(self._cleanup_interval_seconds)
                await self._cleanup_old_calls()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"❌ Error in periodic cleanup: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def start_background_cleanup(self):
        """Start background cleanup task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._periodic_cleanup())
            logger.info("✅ Started background cleanup task for CallMatcher")
    
    async def stop_background_cleanup(self):
        """Stop background cleanup task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.info("✅ Stopped background cleanup task for CallMatcher")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the call matcher state.
        
        Returns:
            Dictionary with statistics
        """
        async with self._lock:
            unmatched = [
                sid for sid, call in self._calls_by_session.items() 
                if not call.matched
            ]
            return {
                "total_registered": len(self._calls_by_session),
                "matched_calls": len(self._matched_calls),
                "unmatched_calls": len(unmatched),
                "unmatched_session_ids": unmatched[:10],  # First 10 for debugging
            }


# Global singleton instance
_call_matcher_instance: Optional[CallMatcher] = None
_call_matcher_lock = asyncio.Lock()


async def get_call_matcher() -> CallMatcher:
    """Get the global CallMatcher singleton instance.
    
    Returns:
        CallMatcher instance
    """
    global _call_matcher_instance
    
    if _call_matcher_instance is None:
        async with _call_matcher_lock:
            if _call_matcher_instance is None:
                _call_matcher_instance = CallMatcher()
                # Start background cleanup task
                await _call_matcher_instance.start_background_cleanup()
                logger.info("✅ Created global CallMatcher instance with background cleanup")
    
    return _call_matcher_instance
