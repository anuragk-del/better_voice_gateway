from fastapi import FastAPI, HTTPException, status, Query
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from loguru import logger
import httpx
import asyncio

from .call_details import call_details_service, get_failed_call_logs, update_call_log_status_code, update_time_record
from .transcript_regeneration import regenerate_transcript_if_missing
from agents.utils.http_client_pool import HTTPClientPool

app = FastAPI(title="Call Log API", version="1.0.0")


class CallLogResponse(BaseModel):
    """Response model for call log data - matches webhook payload format exactly."""
    call_id: str
    session_id: str
    agent_id: str
    platform_agent_id: str
    call_status: str
    duration: int
    transcript: list
    recording: bool
    recording_url: Optional[str]
    recording_urls: Dict[str, Optional[str]]
    cost_breakdown: list
    chars_used: int
    chat: list
    function_calls: list
    metadata: Dict[str, Any]
    agent_config: Dict[str, Any]
    voip: Dict[str, Any]
    webhook_source: str
    latency_metrics: Dict[str, Any]
    call_logs_status_code: Optional[int] = None  # Additional field to show if webhook was sent
    
    class Config:
        extra = "allow"  # Allow extra fields for flexibility


def _reconstruct_webhook_payload(call_details: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reconstruct webhook payload format from MongoDB call details document.
    
    Args:
        call_details: Complete call details document from MongoDB
        
    Returns:
        Dictionary in the same format as webhook payload sent after call end
    """
    # Extract basic information
    call_id = call_details.get("call_id", "")
    session_id = call_details.get("session_id", "")
    agent_id = call_details.get("agent_id", "unknown")
    platform_agent_id = call_details.get("platform_agent_id", "unknown")
    call_status = call_details.get("call_status", "unknown")
    duration = call_details.get("duration", 0)
    
    # Extract transcript, chat, function_calls (already in webhook format)
    # Ensure transcript is always a list, even if empty or missing
    transcript = call_details.get("transcript", [])
    if transcript is None:
        transcript = []
    elif not isinstance(transcript, list):
        logger.warning(f"⚠️ Transcript is not a list for call {call_id}, converting to list")
        transcript = []
    
    chat = call_details.get("chat", [])
    if chat is None:
        chat = []
    elif not isinstance(chat, list):
        logger.warning(f"⚠️ Chat is not a list for call {call_id}, converting to list")
        chat = []
    
    function_calls = call_details.get("function_calls", [])
    if function_calls is None:
        function_calls = []
    elif not isinstance(function_calls, list):
        logger.warning(f"⚠️ Function calls is not a list for call {call_id}, converting to list")
        function_calls = []
    
    # Extract recording information
    recording = call_details.get("recording", False)
    recording_url = call_details.get("recording_url", "")
    recording_urls = call_details.get("recording_urls", {
        "mixed": None,
        "human": None,
        "assistant": None
    })
    
    # Extract cost breakdown and chars_used
    cost_breakdown = call_details.get("cost_breakdown", [
        {"type": "total_cost", "amount": 0.15},
        {"type": "voice_cost", "amount": 0.10},
        {"type": "ai_cost", "amount": 0.05}
    ])
    chars_used = call_details.get("chars_used", 0)
    cost_data = call_details.get("cost_data", {})
    
    # Extract latency metrics
    latency_metrics = call_details.get("latency_metrics", {
        "average_ttfb": {
            "stt": 0.0,
            "tts": 0.0,
            "llm": 0.0
        },
        "ttfb_count": {
            "stt": 0,
            "tts": 0,
            "llm": 0
        }
    })
    
    # Extract VoIP info
    voip = call_details.get("voip", {
        "provider": "san",
        "call_sid": session_id
    })
    
    # Reconstruct metadata from webhook_metadata or metadata
    webhook_metadata = call_details.get("webhook_metadata", {})
    metadata = {
        "track_id": webhook_metadata.get("track_id") or call_details.get("metadata", {}).get("track_id", ""),
        "phone_number": call_details.get("from_phone", ""),
        "agent_details": webhook_metadata.get("agent_details", {
            "name": "Assistant",
            "company": "Unleash X"
        })
    }
    
    # Extract agent_config from webhook_agent_config
    webhook_agent_config = call_details.get("webhook_agent_config", {
        "voice": "alloy",
        "temperature": 0.7
    })
    
    # Extract call_logs_status_code
    call_logs_status_code = call_details.get("call_logs_status_code")
    
    # Reconstruct webhook payload in exact format
    webhook_payload = {
        "call_id": call_id,
        "session_id": session_id,
        "agent_id": str(agent_id),
        "platform_agent_id": str(platform_agent_id),
        "call_status": call_status,
        "duration": duration,
        "transcript": transcript,
        "recording": recording,
        "recording_url": recording_url,
        "recording_urls": recording_urls,
        "cost_breakdown": cost_breakdown,
        "cost_data": cost_data if isinstance(cost_data, dict) else {},
        "chars_used": chars_used,
        "chat": chat,
        "function_calls": function_calls,
        "metadata": metadata,
        "agent_config": webhook_agent_config,
        "voip": voip,
        "webhook_source": "unleashx_analysis",
        "latency_metrics": latency_metrics,
        "call_logs_status_code": call_logs_status_code
    }
    
    return webhook_payload


def _get_status_callback_url(call_details: Dict[str, Any], call_id: str = None) -> Optional[str]:
    """
    Extract status_callback URL from call details.
    Checks multiple possible locations where status_callback might be stored.
    
    Args:
        call_details: Call details document from MongoDB
        call_id: Optional call_id for logging/debugging
        
    Returns:
        status_callback URL or None if not found
    """
    # Try to get from call_data first (direct path)
    call_data = call_details.get("call_data", {})
    if isinstance(call_data, dict):
        status_callback = call_data.get("status_callback")
        if status_callback:
            logger.debug(f"📋 Found status_callback in call_data for call {call_id}")
            return status_callback
    
    # Try from full_agent_config.callData.status_callback
    full_agent_config = call_details.get("full_agent_config", {})
    if isinstance(full_agent_config, dict):
        # Try callData (camelCase)
        call_data = full_agent_config.get("callData", {})
        if isinstance(call_data, dict):
            status_callback = call_data.get("status_callback")
            if status_callback:
                logger.debug(f"📋 Found status_callback in full_agent_config.callData for call {call_id}")
                return status_callback
        
        # Try call_data (snake_case) - in case of different structure
        call_data_snake = full_agent_config.get("call_data", {})
        if isinstance(call_data_snake, dict):
            status_callback = call_data_snake.get("status_callback")
            if status_callback:
                logger.debug(f"📋 Found status_callback in full_agent_config.call_data for call {call_id}")
                return status_callback
    
    # Try from telephony_webhooks - check if status_callback was mentioned in webhooks
    telephony_webhooks = call_details.get("telephony_webhooks", [])
    if isinstance(telephony_webhooks, list) and telephony_webhooks:
        # Check last webhook for status_callback URL (most recent)
        for webhook in reversed(telephony_webhooks):
            if isinstance(webhook, dict):
                status_callback = webhook.get("status_callback") or webhook.get("callback_url") or webhook.get("status_callback_url")
                if status_callback:
                    logger.debug(f"📋 Found status_callback in telephony_webhooks for call {call_id}")
                    return status_callback
    
    # Try from agent_config structure (backward compatibility)
    agent_config = call_details.get("agent_config", {})
    if isinstance(agent_config, dict):
        # Sometimes status_callback might be at the root level
        status_callback = agent_config.get("status_callback")
        if status_callback:
            logger.debug(f"📋 Found status_callback in agent_config for call {call_id}")
            return status_callback
        
        # Check nested structures in agent_config
        # Try agent_config.callData.status_callback
        call_data_in_config = agent_config.get("callData", {})
        if isinstance(call_data_in_config, dict):
            status_callback = call_data_in_config.get("status_callback")
            if status_callback:
                logger.debug(f"📋 Found status_callback in agent_config.callData for call {call_id}")
                return status_callback
        
        # Try agent_config.call_data.status_callback (snake_case)
        call_data_snake_in_config = agent_config.get("call_data", {})
        if isinstance(call_data_snake_in_config, dict):
            status_callback = call_data_snake_in_config.get("status_callback")
            if status_callback:
                logger.debug(f"📋 Found status_callback in agent_config.call_data for call {call_id}")
                return status_callback
    
    # Try from metadata (sometimes stored there)
    metadata = call_details.get("metadata", {})
    if isinstance(metadata, dict):
        status_callback = metadata.get("status_callback")
        if status_callback:
            logger.debug(f"📋 Found status_callback in metadata for call {call_id}")
            return status_callback
    
    # Try from webhook_metadata (sometimes stored there)
    webhook_metadata = call_details.get("webhook_metadata", {})
    if isinstance(webhook_metadata, dict):
        status_callback = webhook_metadata.get("status_callback")
        if status_callback:
            logger.debug(f"📋 Found status_callback in webhook_metadata for call {call_id}")
            return status_callback
    
    # Log detailed structure for debugging if not found (only log once per call)
    if call_id:
        logger.warning(f"⚠️ status_callback not found for call {call_id}")
        logger.debug(f"   - Available top-level keys: {list(call_details.keys())}")
        
        if full_agent_config:
            logger.debug(f"   - Has full_agent_config: Yes, keys: {list(full_agent_config.keys()) if isinstance(full_agent_config, dict) else 'not a dict'}")
        else:
            logger.debug(f"   - Has full_agent_config: No (old record - created before status_callback tracking)")
        
        if call_data:
            logger.debug(f"   - Has call_data: Yes, keys: {list(call_data.keys()) if isinstance(call_data, dict) else 'not a dict'}")
        else:
            logger.debug(f"   - Has call_data: No")
        
        if agent_config:
            logger.debug(f"   - Has agent_config: Yes, keys: {list(agent_config.keys()) if isinstance(agent_config, dict) else 'not a dict'}")
        else:
            logger.debug(f"   - Has agent_config: No")
        
        if telephony_webhooks:
            logger.debug(f"   - Has telephony_webhooks: Yes ({len(telephony_webhooks)} webhooks)")
            if telephony_webhooks and isinstance(telephony_webhooks[0], dict):
                logger.debug(f"   - First webhook keys: {list(telephony_webhooks[0].keys())}")
    
    return None


async def _send_webhook_to_callback(
    webhook_payload: Dict[str, Any],
    callback_url: str,
    call_id: str
) -> tuple:
    """
    Send webhook payload to status_callback URL.
    
    Args:
        webhook_payload: The webhook payload to send
        callback_url: The status_callback URL to send to
        call_id: Call ID for logging
        
    Returns:
        Tuple of (success: bool, status_code: int, response_body: str)
    """
    max_retries = 3
    retry_delay = 1.0  # Start with 1 second
    
    for attempt in range(max_retries):
        try:
            # Use shared HTTP client pool to avoid connection leaks
            http_pool = await HTTPClientPool.get_instance()
            client = http_pool.get_httpx_client()
            
            response = await client.post(
                callback_url,
                json=webhook_payload,
                headers={"Content-Type": "application/json"},
                timeout=300.0
            )
            
            status_code = response.status_code
            success = status_code == 200
            response_body = response.text
            
            if success:
                logger.info(f"✅ Successfully sent webhook to {callback_url} for call {call_id} (status: {status_code}, attempt {attempt + 1})")
                logger.debug(f"📊 Webhook Response for call {call_id}: {response_body}")
                return success, status_code, response_body
            else:
                # For non-200 status codes, retry if it's a server error (5xx) and not the last attempt
                if status_code >= 500 and attempt < max_retries - 1:
                    logger.warning(f"⚠️ Server error {status_code} sending webhook to {callback_url} for call {call_id} (attempt {attempt + 1}/{max_retries}), retrying...")
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                    continue
                else:
                    logger.error(f"❌ Failed to send webhook to {callback_url} for call {call_id} (status: {status_code}, attempt {attempt + 1}): {response_body[:200]}")
                    return success, status_code, response_body
                
        except asyncio.TimeoutError:
            if attempt < max_retries - 1:
                logger.warning(f"⚠️ Timeout sending webhook to {callback_url} for call {call_id} (attempt {attempt + 1}/{max_retries}), retrying...")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            else:
                logger.error(f"❌ Timeout error sending webhook to {callback_url} for call {call_id} after {max_retries} attempts")
                return False, 0, "Timeout error"
        except httpx.ConnectError as e:
            if attempt < max_retries - 1:
                logger.warning(f"⚠️ Connection error sending webhook to {callback_url} for call {call_id} (attempt {attempt + 1}/{max_retries}): {e}, retrying...")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            else:
                logger.error(f"❌ Connection error sending webhook to {callback_url} for call {call_id} after {max_retries} attempts: {e}")
                return False, 0, str(e)
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"⚠️ Error sending webhook to {callback_url} for call {call_id} (attempt {attempt + 1}/{max_retries}): {e}, retrying...")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            else:
                logger.error(f"❌ Error sending webhook to {callback_url} for call {call_id} after {max_retries} attempts: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False, 0, str(e)
    
    # Should not reach here, but just in case
    logger.error(f"❌ Failed to send webhook to {callback_url} for call {call_id} after {max_retries} attempts")
    return False, 0, "Max retries exceeded"


async def _send_webhook_and_update(
    webhook_payload: Dict[str, Any],
    callback_url: str,
    call_id: str
) -> tuple:
    """
    Send webhook to callback URL and update status code in MongoDB.
    
    Args:
        webhook_payload: Webhook payload to send
        callback_url: Status callback URL
        call_id: Call ID
        
    Returns:
        Tuple of (success: bool, status_code: int, response_body: str)
    """
    success, status_code, response_body = await _send_webhook_to_callback(webhook_payload, callback_url, call_id)
    
    # Update status code in MongoDB
    await update_call_log_status_code(call_id, status_code if status_code > 0 else None)
    if success:
        try:
            await update_time_record(event_key="call_log_retry_send", call_id=call_id)
        except Exception as time_record_err:
            logger.debug(f"⚠️ Failed to set time_record.call_log_retry_send for {call_id}: {time_record_err}")
    
    return success, status_code, response_body


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check endpoint."""
    try:
        is_connected = call_details_service.is_connected()
        return {
            "status": "healthy" if is_connected else "degraded",
            "mongodb_connected": is_connected,
            "service": "call-log-api"
        }
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}")
        return {
            "status": "unhealthy",
            "mongodb_connected": False,
            "service": "call-log-api",
            "error": str(e)
        }


@app.get("/{call_id}", response_model=CallLogResponse, status_code=status.HTTP_200_OK)
async def get_call_log(call_id: str):
    """
    Retrieve call log data for a specific call_id.
    
    Returns the call log in the same format/structure as sent via webhook after call ends.
    Useful for retrieving call logs that were missed or not sent.
    
    Args:
        call_id: The call ID to retrieve call log for
        
    Returns:
        Call log data in webhook payload format
        
    Raises:
        HTTPException: 404 if call not found, 500 for server errors
    """
    try:
        logger.info(f"📊 Fetching call log for call_id: {call_id}")
        
        # Fetch call details from MongoDB
        call_details = await call_details_service.get_call_by_id(call_id)
        
        if not call_details:
            logger.warning(f"⚠️ Call log not found for call_id: {call_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "detail": f"Call log not found for call_id: {call_id}",
                    "status": "Not Found"
                }
            )
        
        # Reconstruct webhook payload format
        webhook_payload = _reconstruct_webhook_payload(call_details)
        
        logger.info(f"✅ Successfully retrieved call log for call_id: {call_id}")
        logger.info(f"📊 Call status: {webhook_payload.get('call_status')}")
        logger.info(f"📊 Duration: {webhook_payload.get('duration')}s")
        logger.info(f"📊 Transcript entries: {len(webhook_payload.get('transcript', []))}")
        logger.info(f"📊 Call logs status code: {webhook_payload.get('call_logs_status_code')}")
        
        return webhook_payload
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"❌ Error retrieving call log for call_id {call_id}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error while retrieving call log: {str(e)}"
        )


@app.get("/", status_code=status.HTTP_200_OK)
async def get_call_log_by_query(
    call_id: Optional[str] = Query(None, description="Call ID to search for"),
    session_id: Optional[str] = Query(None, description="Session ID to search for"),
    agent_id: Optional[str] = Query(None, description="Agent ID to filter by"),
    limit: int = Query(10, ge=1, le=100, description="Maximum number of results to return")
):
    """
    Search for call logs by various criteria.
    
    Returns call logs matching the search criteria.
    At least one search parameter must be provided.
    
    Args:
        call_id: Optional call ID to search for
        session_id: Optional session ID to search for
        agent_id: Optional agent ID to filter by
        limit: Maximum number of results (1-100, default: 10)
        
    Returns:
        List of call logs in webhook payload format
        
    Raises:
        HTTPException: 400 if no search criteria provided, 500 for server errors
    """
    try:
        # Validate at least one search parameter is provided
        if not any([call_id, session_id, agent_id]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one search parameter (call_id, session_id, or agent_id) must be provided"
            )
        
        results = []
        
        # Search by call_id if provided
        if call_id:
            logger.info(f"📊 Searching call log by call_id: {call_id}")
            call_details = await call_details_service.get_call_by_id(call_id)
            if call_details:
                webhook_payload = _reconstruct_webhook_payload(call_details)
                results.append(webhook_payload)
        
        # Search by agent_id if provided (and call_id not provided to avoid duplicates)
        elif agent_id:
            logger.info(f"📊 Searching call logs by agent_id: {agent_id}")
            calls = await call_details_service.get_calls_by_agent(agent_id, limit=limit)
            for call_details in calls:
                webhook_payload = _reconstruct_webhook_payload(call_details)
                results.append(webhook_payload)
        
        # Search by session_id (would need to add this method to call_details_service)
        elif session_id:
            logger.warning(f"⚠️ Session ID search not yet implemented")
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Session ID search is not yet implemented"
            )
        
        if not results:
            logger.warning(f"⚠️ No call logs found for the provided criteria")
            return {"results": [], "count": 0}
        
        logger.info(f"✅ Found {len(results)} call log(s) matching criteria")
        return {"results": results, "count": len(results)}
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"❌ Error searching call logs: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error while searching call logs: {str(e)}"
        )


@app.post("/retry", status_code=status.HTTP_200_OK)
async def retry_failed_call_logs(
    batch_size: int = Query(20, ge=1, le=100, description="Number of calls to process in each batch"),
    limit: int = Query(10000, ge=1, le=50000, description="Maximum number of failed calls to fetch and retry"),
    exclude_recent_minutes: int = Query(5, ge=0, le=60, description="Exclude calls from the last N minutes"),
    start_date: Optional[str] = Query(None, description="Start date filter (ISO format: 2024-01-01T00:00:00Z)"),
    end_date: Optional[str] = Query(None, description="End date filter (ISO format: 2024-01-31T23:59:59Z)"),
    phone_number: Optional[str] = Query(None, description="Phone number to filter by (searches in from_phone and to_phone)")
):
    """
    Retry sending call logs that failed to send (call_logs_status_code != 200).
    
    Fetches all failed call logs and sends them to their respective status_callback URLs
    in batches. Processes calls in sets of 20 (or custom batch_size).
    Supports filtering by date range and phone number.
    
    Args:
        batch_size: Number of calls to process in each batch (default: 20, max: 100)
        limit: Maximum number of failed calls to fetch and retry (default: 10000, max: 50000)
        exclude_recent_minutes: Exclude calls from the last N minutes (default: 5, max: 60)
        start_date: Optional start date filter (ISO format: 2024-01-01T00:00:00Z)
        end_date: Optional end date filter (ISO format: 2024-01-31T23:59:59Z)
        phone_number: Optional phone number to filter by
        
    Returns:
        Summary of retry operations
    """
    try:
        logger.info(f"🔄 Starting retry for failed call logs (batch_size: {batch_size}, limit: {limit}, exclude_recent: {exclude_recent_minutes} min)")
        if start_date:
            logger.info(f"📅 Start date filter: {start_date}")
        if end_date:
            logger.info(f"📅 End date filter: {end_date}")
        if phone_number:
            logger.info(f"📞 Phone number filter: {phone_number}")
        logger.info(f"📅 Processing calls in ascending order (oldest first) and excluding recent {exclude_recent_minutes} minutes")
        
        # Fetch all failed call logs (oldest first, excluding last N minutes)
        failed_calls = await get_failed_call_logs(
            limit=limit, 
            exclude_recent_minutes=exclude_recent_minutes,
            start_date=start_date,
            end_date=end_date,
            phone_number=phone_number
        )
        
        if not failed_calls:
            logger.info("✅ No failed call logs found to retry")
            return {
                "message": "No failed call logs found",
                "total_failed": 0,
                "processed": 0,
                "successful": 0,
                "failed": 0
            }
        
        logger.info(f"📊 Found {len(failed_calls)} failed call logs to retry (sorted oldest first, excluding last {exclude_recent_minutes} minutes)")
        
        if failed_calls:
            oldest_timestamp = failed_calls[0].get("timestamp", "unknown")
            newest_timestamp = failed_calls[-1].get("timestamp", "unknown")
            logger.info(f"📅 Processing range: {oldest_timestamp} (oldest) to {newest_timestamp} (newest)")
        
        # Process in batches (oldest first)
        total_processed = 0
        total_successful = 0
        total_failed = 0
        batch_results = []
        missing_callback_count = 0
        sample_logged = False
        
        for i in range(0, len(failed_calls), batch_size):
            batch = failed_calls[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            logger.info(f"📦 Processing batch {batch_num} ({len(batch)} calls)...")
            
            # Process batch concurrently
            batch_tasks = []
            for call_details in batch:
                call_id = call_details.get("call_id", "")
                if call_id:
                    try:
                        transcript_now = call_details.get("transcript", [])
                        if not transcript_now:
                            regenerated = await regenerate_transcript_if_missing(call_id, call_details=call_details)
                            if regenerated:
                                refreshed = await call_details_service.get_call_by_id(call_id)
                                if refreshed:
                                    call_details = refreshed
                    except Exception as regen_err:
                        logger.warning(f"⚠️ Transcript regeneration check failed for call {call_id}: {regen_err}")
                
                # CRITICAL: Check if telephony webhook exists and update call_details with billsec and recording
                # This ensures we use the most accurate data from telephony provider
                telephony_webhooks = call_details.get("telephony_webhooks", [])
                if telephony_webhooks and isinstance(telephony_webhooks, list):
                    # Get the most recent webhook (last in array)
                    latest_webhook = telephony_webhooks[-1] if telephony_webhooks else None
                    
                    if latest_webhook and isinstance(latest_webhook, dict):
                        # Extract and set billsec if available and duration is 0 or missing
                        current_duration = call_details.get("duration", 0)
                        if current_duration == 0:
                            billsec_value = (
                                latest_webhook.get("billsec")
                                or latest_webhook.get("bill_sec")
                                or latest_webhook.get("bill_seconds")
                            )
                            if billsec_value is not None:
                                try:
                                    billsec_int = int(float(billsec_value))
                                    if billsec_int >= 0:
                                        call_details["duration"] = billsec_int
                                        logger.info(f"⏱️ Updated duration from telephony webhook for call {call_id}: {billsec_int}s")
                                except (TypeError, ValueError):
                                    logger.warning(f"⚠️ Could not parse billsec value '{billsec_value}' for call {call_id}")
                        
                        # Extract and set recording URL if missing
                        recording_url = call_details.get("recording_url")
                        recording_urls = call_details.get("recording_urls", {})
                        
                        # Check if we need to set recording URL from telephony webhook
                        if not recording_url and not recording_urls.get("mixed"):
                            recfile = latest_webhook.get("recfile")
                            if recfile:
                                try:
                                    # Get provider from call_data
                                    call_data = call_details.get("call_data", {})
                                    provider = call_data.get("provider", 3) if isinstance(call_data, dict) else 3
                                    
                                    # Get provider config and recording prefix
                                    from agents.connection import get_provider_config, SAN_REC_PRE
                                    provider_config = get_provider_config(provider)
                                    rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                    san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                    
                                    # Update call_details with recording URL
                                    call_details["recording_url"] = san_recording_url
                                    if not call_details.get("recording_urls"):
                                        call_details["recording_urls"] = {}
                                    call_details["recording_urls"]["mixed"] = san_recording_url
                                    logger.info(f"📹 Updated recording URL from telephony webhook for call {call_id}: {san_recording_url}")
                                except Exception as rec_err:
                                    logger.warning(f"⚠️ Failed to extract recording URL from webhook for call {call_id}: {rec_err}")
                
                status_callback = _get_status_callback_url(call_details, call_id=call_id)
                
                if not status_callback:
                    missing_callback_count += 1
                    # Log sample structure for first missing callback to help debug
                    if not sample_logged and call_id:
                        logger.warning(f"⚠️ No status_callback URL found for call {call_id}")
                        logger.info(f"📋 Sample record structure (first missing callback):")
                        logger.info(f"   - Top-level keys: {list(call_details.keys())}")
                        if call_details.get("full_agent_config"):
                            logger.info(f"   - Has full_agent_config: Yes")
                        else:
                            logger.info(f"   - Has full_agent_config: No")
                        if call_details.get("call_data"):
                            logger.info(f"   - Has call_data: Yes, keys: {list(call_details.get('call_data', {}).keys()) if isinstance(call_details.get('call_data'), dict) else 'not a dict'}")
                        else:
                            logger.info(f"   - Has call_data: No")
                        sample_logged = True
                    else:
                        logger.warning(f"⚠️ No status_callback URL found for call {call_id}, skipping")
                    total_failed += 1
                    continue
                
                # Reconstruct webhook payload (now with updated billsec and recording from telephony webhook)
                webhook_payload = _reconstruct_webhook_payload(call_details)
                
                # Create task to send webhook
                task = _send_webhook_and_update(
                    webhook_payload=webhook_payload,
                    callback_url=status_callback,
                    call_id=call_id
                )
                batch_tasks.append(task)
            
            # Wait for batch to complete
            batch_success = 0
            batch_failed = 0
            if batch_tasks:
                results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        logger.error(f"❌ Error in batch processing: {result}")
                        batch_failed += 1
                    elif isinstance(result, tuple) and len(result) >= 1:
                        # result is (success, status_code, response_body)
                        success = result[0]
                        status_code = result[1] if len(result) > 1 else 0
                        response_body = result[2] if len(result) > 2 else ""
                        if success:
                            batch_success += 1
                            logger.debug(f"✅ Batch webhook response (status {status_code}): {response_body}")
                        else:
                            batch_failed += 1
                    elif result:  # Legacy: if result is just a bool
                        batch_success += 1
                    else:
                        batch_failed += 1
            
            total_processed += len(batch)
            total_successful += batch_success
            total_failed += batch_failed
            
            batch_results.append({
                "batch": batch_num,
                "size": len(batch),
                "successful": batch_success,
                "failed": batch_failed
            })
            
            logger.info(f"✅ Batch {batch_num} completed: {batch_success} successful, {batch_failed} failed")
        
        logger.info(f"✅ Retry completed: {total_successful} successful, {total_failed} failed out of {total_processed} total")
        if missing_callback_count > 0:
            logger.warning(f"⚠️ {missing_callback_count} calls were skipped due to missing status_callback URL")
        
        return {
            "message": "Retry completed",
            "total_failed": len(failed_calls),
            "processed": total_processed,
            "successful": total_successful,
            "failed": total_failed,
            "missing_status_callback": missing_callback_count,
            "batch_results": batch_results
        }
        
    except Exception as e:
        logger.error(f"❌ Error during retry: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error during retry: {str(e)}"
        )


@app.post("/retry/{call_id}", status_code=status.HTTP_200_OK)
async def retry_specific_call_log(call_id: str):
    """
    Retry sending a specific call log to its status_callback URL.
    
    Args:
        call_id: The call ID to retry
        
    Returns:
        Result of the retry operation
    """
    try:
        logger.info(f"🔄 Retrying call log for call_id: {call_id}")
        
        # Fetch call details from MongoDB
        call_details = await call_details_service.get_call_by_id(call_id)
        
        if not call_details:
            logger.warning(f"⚠️ Call log not found for call_id: {call_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "detail": f"Call log not found for call_id: {call_id}",
                    "status": "Not Found"
                }
            )
        
        # Get status_callback URL
        status_callback = _get_status_callback_url(call_details, call_id=call_id)
        
        if not status_callback:
            logger.error(f"❌ No status_callback URL found for call {call_id}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"No status_callback URL found for call_id: {call_id}"
            )
        
        # Reconstruct webhook payload
        try:
            transcript_now = call_details.get("transcript", [])
            if not transcript_now:
                regenerated = await regenerate_transcript_if_missing(call_id, call_details=call_details)
                if regenerated:
                    refreshed = await call_details_service.get_call_by_id(call_id)
                    if refreshed:
                        call_details = refreshed
        except Exception as regen_err:
            logger.warning(f"⚠️ Transcript regeneration check failed for call {call_id}: {regen_err}")

        # Reconstruct webhook payload
        webhook_payload = _reconstruct_webhook_payload(call_details)
        
        # Send webhook
        success, status_code, response_body = await _send_webhook_to_callback(webhook_payload, status_callback, call_id)
        
        # Log webhook response
        logger.info(f"📊 Webhook Response for call {call_id}: {response_body}")
        
        # Update status code in MongoDB
        await update_call_log_status_code(call_id, status_code if status_code > 0 else None)
        if success:
            try:
                await update_time_record(event_key="call_log_retry_send", call_id=call_id)
            except Exception as time_record_err:
                logger.debug(f"⚠️ Failed to set time_record.call_log_retry_send for {call_id}: {time_record_err}")
        
        if success:
            logger.info(f"✅ Successfully retried call log for call_id: {call_id}")
            return {
                "message": "Call log sent successfully",
                "call_id": call_id,
                "status_code": status_code,
                "response": response_body,
                "success": True
            }
        else:
            logger.error(f"❌ Failed to retry call log for call_id: {call_id}")
            return {
                "message": "Failed to send call log",
                "call_id": call_id,
                "status_code": status_code,
                "response": response_body,
                "success": False
            }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error retrying call log for call_id {call_id}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error while retrying call log: {str(e)}"
        )


# Note: This app is mounted into agent_config.py on port 5656
# Access routes at: /call-log/{path}
# Example: http://localhost:5656/call-log/call-log/123456
# or: http://localhost:5656/call-log/health

if __name__ == "__main__":
    import uvicorn
    # Can run standalone for testing on port 5657
    uvicorn.run(app, host="0.0.0.0", port=5657)

