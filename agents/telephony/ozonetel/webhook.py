import json
import os
import asyncio
from urllib.parse import unquote, parse_qs
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from loguru import logger

app = FastAPI()


class WebhookData(BaseModel):
    """Model for webhook data - accepts any JSON structure"""

    pass


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


def _log_form_data(body: bytes) -> None:
    """Parse and log form-urlencoded payloads (including nested JSON)"""
    try:
        form_data = parse_qs(body.decode("utf-8"), keep_blank_values=True)

        logger.info("📋 FORM DATA:")
        for key, values in form_data.items():
            logger.info(f"  {key}:")
            for value in values:
                try:
                    decoded_value = unquote(value)
                    try:
                        json_data = json.loads(decoded_value)
                        logger.info(f"    (JSON) {json.dumps(json_data, indent=6, ensure_ascii=False)}")
                    except json.JSONDecodeError:
                        suffix = "..." if len(decoded_value) > 500 else ""
                        logger.info(f"    (Text) {decoded_value[:500]}{suffix}")
                except Exception:
                    suffix = "..." if len(value) > 500 else ""
                    logger.info(f"    (Raw) {value[:500]}{suffix}")

        logger.info("")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"⚠️  Error parsing form data: {exc}")
        logger.info(f"Raw Body: {body.decode('utf-8', errors='ignore')[:1000]}")


def _log_json_data(body: bytes) -> None:
    """Parse and log JSON payloads"""
    try:
        body_str = body.decode("utf-8")
        data = json.loads(body_str)
        logger.info("📋 JSON DATA:")
        logger.info(json.dumps(data, indent=2, ensure_ascii=False))
        logger.info("")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"⚠️  Error parsing JSON: {exc}")
        logger.info(f"Raw Body: {body.decode('utf-8', errors='ignore')[:1000]}")


def _log_raw_data(body: bytes) -> None:
    """Log raw/unstructured payloads"""
    logger.info(f"📋 RAW DATA ({len(body)} bytes):")
    try:
        body_str = body.decode("utf-8")
        suffix = "..." if len(body_str) > 2000 else ""
        logger.info(f"{body_str[:2000]}{suffix}")
    except Exception:
        logger.info(f"Binary data: {body[:500]}...")


def _log_request(content_type: str, headers: dict, body: bytes, path: str = "") -> None:
    """Log a webhook request.

    Full dump (banners + headers + form body + parsed JSON) is multi-KB per
    webhook. Ozonetel fires status webhooks for every call-event transition,
    so during a batch this floods the host log pipe and back-pressures other
    containers' stdout — surfaces as audio-sender 20 ms cadence slips.

    Emit a one-line summary at INFO by default; gate the verbose dump behind
    LOG_FULL_AGENT_PAYLOAD (same flag used elsewhere) so debugging stays
    possible without paying the cost on every call.
    """
    if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
        logger.info("=" * 80)
        path_suffix = f" (Path: /webhook/{path})" if path else ""
        logger.info(f"📥 WEBHOOK RECEIVED{path_suffix}")
        logger.info("=" * 80)
        if path:
            logger.info(f"Path: /webhook/{path}")
        logger.info(f"Content-Type: {content_type}")
        logger.info(f"Headers: {headers}")
        logger.info("")

        if "application/x-www-form-urlencoded" in content_type:
            _log_form_data(body)
        elif "application/json" in content_type:
            _log_json_data(body)
        else:
            _log_raw_data(body)

        logger.info("=" * 80)
    else:
        path_suffix = f" path=/webhook/{path}" if path else ""
        logger.info(
            f"📥 WEBHOOK RECEIVED{path_suffix} content_type={content_type} "
            f"bytes={len(body)} (set LOG_FULL_AGENT_PAYLOAD=true for full body)"
        )


def _parse_ozonetel_webhook(body: bytes, content_type: str) -> dict:
    """Parse Ozonetel webhook data from form-urlencoded or JSON format."""
    webhook_data = {}
    
    try:
        body_text = body.decode("utf-8")
        
        if "application/x-www-form-urlencoded" in content_type:
            # Parse form-urlencoded data
            form_data = parse_qs(body_text, keep_blank_values=True)
            
            # Ozonetel sends nested JSON in form fields, extract it
            for key, values in form_data.items():
                if values:
                    value = unquote(values[0])
                    try:
                        # Try to parse as JSON (Ozonetel sends JSON in form fields)
                        json_data = json.loads(value)
                        if isinstance(json_data, dict):
                            webhook_data.update(json_data)
                        else:
                            # Keep scalar/list JSON under original key (e.g., sid=123, duration=8, ivr_flow_details=[...])
                            webhook_data[key] = json_data
                    except json.JSONDecodeError:
                        # Not JSON, store as string
                        webhook_data[key] = value
        elif "application/json" in content_type:
            # Parse JSON directly
            webhook_data = json.loads(body_text)
        else:
            # Try to auto-detect
            try:
                webhook_data = json.loads(body_text)
            except:
                # Try form-encoded
                form_data = parse_qs(body_text, keep_blank_values=True)
                for key, values in form_data.items():
                    if values:
                        value = unquote(values[0])
                        try:
                            json_data = json.loads(value)
                            webhook_data.update(json_data)
                        except:
                            webhook_data[key] = value
    except Exception as e:
        logger.warning(f"⚠️ Error parsing Ozonetel webhook: {e}")
        webhook_data = {"_raw_body": body_text[:1000] if 'body_text' in locals() else str(body[:1000])}
    
    return webhook_data


def _extract_audio_url_from_ivr_flow_details(ivr_flow_details) -> str:
    """Extract AUDIO_URL from ivr_flow_details if present."""
    try:
        details = ivr_flow_details
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except Exception:
                details = []
        if not isinstance(details, list):
            return ""
        for item in details:
            if not isinstance(item, dict):
                continue
            name_val = str(item.get("Name") or item.get("name") or "").strip()
            if name_val.upper().startswith("AUDIO_URL:"):
                return name_val.split(":", 1)[1].strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"⚠️ Failed extracting AUDIO_URL from ivr_flow_details: {exc}")
    return ""


def _parse_ozonetel_duration(duration_str: str) -> int:
    """Parse Ozonetel duration string (format: "00:00:22") to seconds."""
    try:
        if not duration_str:
            return 0

        duration_text = str(duration_str).strip()
        if not duration_text:
            return 0

        # Format: "HH:MM:SS" or "MM:SS"
        parts = duration_text.split(":")
        if len(parts) == 3:
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        elif len(parts) == 2:
            minutes, seconds = map(int, parts)
            return minutes * 60 + seconds
        else:
            # Try to parse as integer (seconds)
            return int(float(duration_text))
    except Exception as e:
        logger.debug(f"⚠️ Error parsing duration '{duration_str}': {e}")
        return 0


def _parse_ozonetel_timestamp(timestamp_str: str) -> datetime:
    """Parse Ozonetel timestamp string (format: "2026-01-03 11:56:09") to datetime."""
    try:
        if not timestamp_str:
            return None
        
        # Format: "YYYY-MM-DD HH:MM:SS" (assume UTC)
        dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
        return dt.replace(tzinfo=timezone.utc)
    except Exception as e:
        logger.debug(f"⚠️ Error parsing timestamp '{timestamp_str}': {e}")
        return None


async def _handle_webhook(request: Request, path: str = "") -> JSONResponse:
    """Shared webhook handler that processes Ozonetel webhook data similar to SAN.
    
    **THREAD-SAFE & CONCURRENT CALLS**: 
    - Webhook storage in MongoDB is atomic and thread-safe
    - Multiple concurrent webhooks are handled correctly
    - Late webhooks are stored in MongoDB and retrieved later by send_final_log
    - Each webhook is processed independently (no shared state)
    
    **EDGE CASES HANDLED**:
    - Webhook arrives before call_logger is created → Stored in MongoDB, retrieved later
    - Webhook arrives after call_logger is cleaned up → Stored in MongoDB, retrieved later
    - Multiple webhooks for same call → All stored, most recent used
    - Webhook arrives late (10+ seconds) → Retrieved from MongoDB during send_final_log wait
    """
    try:
        body = await request.body()
        content_type = request.headers.get("content-type", "")
        _log_request(content_type, dict(request.headers), body, path=path)

        # Parse webhook data
        webhook_data = _parse_ozonetel_webhook(body, content_type)
        
        logger.info(f"📞 ===== Ozonetel Webhook received =====")
        # Full parsed payload dump is a duplicate of _log_request above and a
        # second multi-KB write to stdout per webhook. Gate behind the same
        # env flag; emit a short summary at INFO otherwise.
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            logger.info(f"📞 Parsed webhook data: {json.dumps(webhook_data, indent=2, default=str)}")
        else:
            _keys = list(webhook_data.keys()) if isinstance(webhook_data, dict) else []
            logger.info(
                f"📞 Parsed webhook data: keys={_keys} "
                f"status={webhook_data.get('Status') or webhook_data.get('CustomerStatus')} "
                f"uui={webhook_data.get('UUI') or webhook_data.get('uui')}"
            )
        
        # Extract key fields from Ozonetel webhook
        # CPaaS webhooks often use sid/duration/ivr_flow_details instead of UUI/AudioFile/Duration
        uui = (
            webhook_data.get("UUI")
            or webhook_data.get("uui")
            or webhook_data.get("sid")
            or webhook_data.get("Sid")
            or webhook_data.get("SID")
        )  # call_session_id
        # CPaaS form-encoded payloads send `sid` as a JSON number, so uui can arrive
        # as int. MongoDB stores session_id as string, so lookups (store_telephony_webhook,
        # get_call_by_session_id) miss. Normalize to str for all downstream use.
        if uui is not None:
            uui = str(uui).strip() or None
        audio_file = (
            webhook_data.get("AudioFile")
            or webhook_data.get("audioFile")
            or _extract_audio_url_from_ivr_flow_details(webhook_data.get("ivr_flow_details"))
        )
        duration_str = webhook_data.get("Duration") or webhook_data.get("duration")
        status = webhook_data.get("Status") or webhook_data.get("status")
        customer_status = webhook_data.get("CustomerStatus") or webhook_data.get("customerStatus")
        dial_status = webhook_data.get("DialStatus") or webhook_data.get("dialStatus")
        start_time_str = webhook_data.get("StartTime") or webhook_data.get("startTime")
        end_time_str = webhook_data.get("EndTime") or webhook_data.get("endTime")
        hangup_by = webhook_data.get("HangupBy") or webhook_data.get("hangupBy")

        # Normalize canonical keys so downstream storage/processing is consistent.
        if uui:
            webhook_data["UUI"] = str(uui)
        if audio_file:
            webhook_data["AudioFile"] = str(audio_file)
        if duration_str is not None and duration_str != "":
            webhook_data["Duration"] = str(duration_str)
        if status:
            webhook_data["Status"] = str(status)
        if start_time_str:
            webhook_data["StartTime"] = str(start_time_str)
        if end_time_str:
            webhook_data["EndTime"] = str(end_time_str)
        if customer_status:
            webhook_data["CustomerStatus"] = str(customer_status)
        if dial_status:
            webhook_data["DialStatus"] = str(dial_status)
        if hangup_by:
            webhook_data["HangupBy"] = str(hangup_by)
        
        logger.info(f"📞 UUI (call_session_id): {uui}")
        logger.info(f"📞 AudioFile (recording): {audio_file}")
        logger.info(f"📞 Duration: {duration_str}")
        logger.info(f"📞 Status: {status}")
        logger.info(f"📞 CustomerStatus: {customer_status}")
        logger.info(f"📞 DialStatus: {dial_status}")
        
        # Store webhook in MongoDB using UUI (call_session_id) as session_id
        # CRITICAL: Always store webhook in MongoDB FIRST, even if call_logger is not found
        # This ensures late webhooks are available when send_final_log fetches from MongoDB
        call_record_from_db = None
        if uui:
            try:
                logger.info(f"📡 Attempting to store Ozonetel webhook in MongoDB for UUI: {uui}")
                from agents.services.call_details import store_telephony_webhook
                
                # Store webhook in MongoDB (non-blocking, thread-safe)
                # This is safe for concurrent calls - MongoDB operations are atomic
                call_record_from_db = await store_telephony_webhook(uui, webhook_data)
                if call_record_from_db:
                    webhook_count = len(call_record_from_db.get("telephony_webhooks", []))
                    logger.info(f"✅ Stored Ozonetel webhook in MongoDB for UUI: {uui} (total webhooks: {webhook_count})")
                    
                    # Also update recording info in MongoDB if AudioFile is present
                    # This ensures recording URL is available even if call_logger is not found
                    if audio_file:
                        try:
                            from agents.services.call_details import update_recording_info
                            mongo_call_id = call_record_from_db.get("call_id")
                            if mongo_call_id:
                                # Update recording info directly in MongoDB (non-blocking)
                                asyncio.create_task(
                                    update_recording_info(
                                        mongo_call_id,
                                        recording=True,
                                        recording_url=audio_file,
                                        recording_urls={"mixed": audio_file}
                                    )
                                )
                                logger.info(f"📹 Updated recording info in MongoDB for call {mongo_call_id}: {audio_file}")
                        except Exception as rec_err:
                            logger.debug(f"⚠️ Failed to update recording info in MongoDB: {rec_err}")
                    
                    # CRITICAL: Extract and update duration in MongoDB if available
                    # This ensures duration is updated even if call_logger is not found
                    if duration_str:
                        try:
                            duration_seconds = _parse_ozonetel_duration(duration_str)
                            if duration_seconds > 0:
                                mongo_call_id = call_record_from_db.get("call_id")
                                if mongo_call_id:
                                    from agents.services.call_details import update_duration
                                    asyncio.create_task(update_duration(mongo_call_id, duration_seconds))
                                    logger.info(f"⏱️ Updated MongoDB duration to {duration_seconds}s for call {mongo_call_id} (from webhook storage)")
                        except Exception as dur_err:
                            logger.debug(f"⚠️ Failed to update duration in MongoDB from webhook storage: {dur_err}")
                else:
                    logger.warning(f"⚠️ Could not store webhook in MongoDB for UUI: {uui} (call record may not exist yet)")
                    # This can happen if webhook arrives before initial call record is created
                    # The webhook will be stored when the call record is created, or retrieved later
            except Exception as mongo_err:
                logger.error(f"❌ Error storing Ozonetel webhook in MongoDB: {mongo_err}")
                import traceback
                logger.error(traceback.format_exc())
                # Continue processing even if MongoDB storage fails - webhook response should still succeed
        else:
            logger.warning(f"⚠️ No UUI found in Ozonetel webhook payload, cannot store in MongoDB")
        
        # Extract and map status/disposition BEFORE processing.
        # Ozonetel CPaaS reports many SIP-cause-style values for unanswered calls
        # (NormalUnspecified, InterworkingUnspecified, SwitchingEquipmentCongest, etc.).
        # Rule: only "ANSWERED" maps to ANSWER; every other value maps to NOANSWER.
        # CustomerStatus is checked first, then DialStatus, then Status.
        disposition = None
        for source_name, source_value in (
            ("CustomerStatus", customer_status),
            ("DialStatus", dial_status),
            ("Status", status),
        ):
            if not source_value:
                continue
            disposition = "ANSWER" if source_value.upper() == "ANSWERED" else "NOANSWER"
            logger.info(f"📞 Using {source_name} for disposition: {disposition} (raw: {source_value})")
            break
        
        # Find call_logger by UUI (call_session_id)
        call_logger = None
        if uui:
            try:
                from agents.services.call_logger import get_call_logger_by_id
                call_logger = get_call_logger_by_id(uui)
                if call_logger:
                    logger.info(f"📊 Found call_logger for UUI: {uui}")
                else:
                    logger.debug(f"⚠️ No call_logger found for UUI: {uui} (call may have ended or not started)")
                    
                    # CRITICAL: For answered calls without active call_logger, create one from MongoDB
                    # This handles cases where websocket disconnected before webhook arrived
                    # or where call_logger was cleaned up but webhook arrives later
                    # BUT: Check if log was already sent to prevent duplicates
                    if disposition == "ANSWER" or customer_status == "answered":
                        logger.info(f"📊 Creating call_logger from MongoDB for answered call without active logger (UUI: {uui})")
                        try:
                            from agents.services.call_logger import CallLogger
                            from agents.services.call_details import get_call_by_session_id
                            
                            # Fetch call record from MongoDB
                            call_record = await get_call_by_session_id(uui)
                            if call_record:
                                # CRITICAL: Check if log was already sent to prevent duplicates
                                call_logs_status_code = call_record.get("call_logs_status_code")
                                
                                # IMPORTANT:
                                # `final_call_log` can be written before webhook delivery succeeds.
                                # Treat only status_code == 200 as "already delivered".
                                if call_logs_status_code == 200:
                                    logger.info(
                                        f"📊 Skipping call_logger creation - log already sent for UUI: {uui} "
                                        f"(call_logs_status_code={call_logs_status_code})"
                                    )
                                    # Don't create call_logger or trigger send_final_log
                                    call_logger = None
                                else:
                                    full_agent_config = call_record.get("full_agent_config")
                                    if full_agent_config:
                                        # CRITICAL: Use call_id from call_record first, then fallback to metadata
                                        # This ensures we use the actual call_id stored in MongoDB, not the one from metadata
                                        # which might be different or incorrect
                                        call_record_call_id = call_record.get("call_id")
                                        
                                        # Extract call_id from metadata as fallback
                                        call_data = full_agent_config.get("callData", {})
                                        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
                                        metadata_call_id = metadata.get("call_id") if isinstance(metadata, dict) else None
                                        
                                        # Use call_id from call_record (most reliable), then metadata, then UUI
                                        webhook_call_id = call_record_call_id or metadata_call_id or uui
                                        
                                        if webhook_call_id:
                                            webhook_call_id = str(webhook_call_id)
                                        
                                        # Create CallLogger from MongoDB data
                                        call_logger = CallLogger.from_agent_config(
                                            agent_config=full_agent_config,
                                            call_id=webhook_call_id,
                                            webhook_url=call_data.get("status_callback") if isinstance(call_data, dict) else None
                                        )
                                        
                                        # Mark this as a MongoDB-rehydrated logger (recovery path).
                                        # send_final_log can still recover transcript from MongoDB and
                                        # now acts as a fallback if the original container never finalizes.
                                        call_logger._created_from_mongodb = True

                                        # Seed transcript from the Mongo record we already have in hand,
                                        # so this rehydrated logger doesn't ship a webhook with `transcript: []`
                                        # if the downstream recovery fetch races MongoDB replication lag.
                                        # The live container's incremental flush populates this field.
                                        try:
                                            existing_transcript = call_record.get("transcript")
                                            if isinstance(existing_transcript, list) and existing_transcript:
                                                call_logger.transcript = list(existing_transcript)
                                                logger.info(
                                                    f"📝 Seeded rehydrated call_logger with {len(existing_transcript)} transcript entries from MongoDB for UUI: {uui}"
                                                )
                                            existing_unused = call_record.get("unused_transcript")
                                            if isinstance(existing_unused, list) and existing_unused:
                                                call_logger.unused_transcript = list(existing_unused)
                                        except Exception as seed_err:
                                            logger.debug(f"⚠️ Failed to seed transcript on rehydration for UUI {uui}: {seed_err}")

                                        # Ensure session tracking uses Ozonetel UUI (real session_id), not call_id.
                                        if uui:
                                            call_logger.internal_call_id = str(uui)
                                            call_logger.stream_id = str(uui)
                                            try:
                                                call_logger.reregister_in_global_registry()
                                            except Exception:
                                                pass
                                        
                                        # CRITICAL: Set call_id context for log capture during webhook processing
                                        # Extract agent_id for S3 path
                                        webhook_agent_id = None
                                        if isinstance(call_data, dict):
                                            webhook_agent_id = call_data.get("agent_id")
                                        
                                        # Set context with metadata_call_id
                                        if webhook_call_id:
                                            from agents.utils.call_context import set_call_id
                                            set_call_id(webhook_call_id, str(webhook_agent_id) if webhook_agent_id else None)
                                            logger.info(f"📝 Set call_id context for answered call webhook processing: {webhook_call_id} (agent: {webhook_agent_id})")
                                        
                                        logger.info(
                                            f"✅ Created call_logger from MongoDB for UUI: {uui}, call_id: {webhook_call_id}, "
                                            f"internal_call_id: {call_logger.internal_call_id} (marked as created_from_mongodb)"
                                        )
                                    else:
                                        logger.warning(f"⚠️ MongoDB call record found but no full_agent_config for UUI: {uui}")
                            else:
                                logger.debug(f"⚠️ No MongoDB call record found for UUI: {uui}")
                        except Exception as create_err:
                            logger.warning(f"⚠️ Failed to create call_logger from MongoDB for UUI {uui}: {create_err}")
                            import traceback
                            logger.debug(f"⚠️ Traceback: {traceback.format_exc()}")
            except Exception as e:
                logger.warning(f"⚠️ Error finding call_logger for UUI {uui}: {e}")
        
        # Handle failed calls (NotAnswered, Busy, etc.) - create call_logger if it doesn't exist
        # Similar to how SAN handles NOANSWER/BUSY calls that never connected
        if not call_logger and uui and disposition and disposition != "ANSWER":
            logger.info(f"📊 Creating call_logger for failed Ozonetel call with disposition '{disposition}' (UUI: {uui})")
            try:
                from agents.services.call_logger import CallLogger
                from agents.services.call_details import get_call_by_session_id
                
                # Try to get the correct call_id from MongoDB (from initial call record)
                # The call_id should be from agent config metadata.call_id, not the UUI
                webhook_call_id = uui  # Fallback to UUI if not found
                agent_config_for_logger = None
                
                # Fetch call record from MongoDB to get the correct call_id
                try:
                    call_record = await get_call_by_session_id(uui)
                    if call_record:
                        logger.info(f"📊 Fetched call record from MongoDB for UUI: {uui}")
                        logger.info(f"📊 Call record keys: {list(call_record.keys())}")
                        
                        # Get full_agent_config from MongoDB to create proper CallLogger
                        full_agent_config = call_record.get("full_agent_config")
                        if full_agent_config:
                            agent_config_for_logger = full_agent_config
                            logger.info(f"📊 Found full_agent_config in MongoDB for failed call")
                            logger.info(f"📊 full_agent_config keys: {list(full_agent_config.keys())}")
                            
                            # Extract call_id from agent config metadata (this is the correct call_id)
                            call_data = full_agent_config.get("callData", {})
                            logger.info(f"📊 callData type: {type(call_data)}, is dict: {isinstance(call_data, dict)}")
                            if isinstance(call_data, dict):
                                logger.info(f"📊 callData keys: {list(call_data.keys())}")
                                metadata = call_data.get("metadata", {})
                                logger.info(f"📊 metadata type: {type(metadata)}, is dict: {isinstance(metadata, dict)}")
                                if isinstance(metadata, dict):
                                    logger.info(f"📊 metadata keys: {list(metadata.keys())}")
                                    metadata_call_id = metadata.get("call_id")
                                    logger.info(f"📊 metadata.call_id value: {metadata_call_id}, type: {type(metadata_call_id)}")
                                    if metadata_call_id:
                                        webhook_call_id = str(metadata_call_id)
                                        logger.info(f"✅ Using call_id from agent config metadata: {webhook_call_id} (UUI: {uui})")
                                    else:
                                        logger.error(f"❌ No call_id found in agent config metadata for UUI {uui}")
                                        logger.error(f"❌ Full metadata: {json.dumps(metadata, indent=2, default=str)}")
                                else:
                                    logger.error(f"❌ Invalid metadata structure in agent config for UUI {uui}: {type(metadata)}")
                                    logger.error(f"❌ metadata value: {metadata}")
                            else:
                                logger.error(f"❌ Invalid callData structure in agent config for UUI {uui}: {type(call_data)}")
                                logger.error(f"❌ callData value: {call_data}")
                            
                            # Fallback: try MongoDB call_id if metadata call_id not found
                            if webhook_call_id == uui:
                                mongo_call_id = call_record.get("call_id")
                                logger.info(f"📊 MongoDB call_id: {mongo_call_id}")
                                if mongo_call_id and mongo_call_id != uui:
                                    webhook_call_id = mongo_call_id
                                    logger.info(f"📊 Using call_id from MongoDB record: {webhook_call_id} (UUI: {uui})")
                        else:
                            logger.warning(f"⚠️ No full_agent_config in MongoDB record for UUI {uui}")
                            # No full_agent_config, try MongoDB call_id as fallback
                            mongo_call_id = call_record.get("call_id")
                            if mongo_call_id and mongo_call_id != uui:
                                webhook_call_id = mongo_call_id
                                logger.info(f"📊 Using call_id from MongoDB (no agent config): {webhook_call_id} (UUI: {uui})")
                    else:
                        logger.warning(f"⚠️ No call record found in MongoDB for UUI: {uui}")
                except Exception as mongo_err:
                    logger.error(f"❌ Could not fetch call record from MongoDB for UUI {uui}: {mongo_err}")
                    import traceback
                    logger.error(f"❌ Traceback: {traceback.format_exc()}")
                    # Continue with UUI as fallback
                
                # Extract phone numbers from webhook or agent config.
                # CPaaS often sends lowercase snake_case fields (caller_id/dial_did/phone_no).
                from_phone = (
                    webhook_data.get("Did")
                    or webhook_data.get("did")
                    or webhook_data.get("dial_did")
                    or webhook_data.get("DialDid")
                    or webhook_data.get("phone_no")
                    or webhook_data.get("phoneNo")
                    or ""
                )
                to_phone = (
                    webhook_data.get("CallerID")
                    or webhook_data.get("callerID")
                    or webhook_data.get("CallerId")
                    or webhook_data.get("caller_id")
                    or webhook_data.get("Caller_id")
                    or webhook_data.get("phone_no")
                    or webhook_data.get("phoneNo")
                    or ""
                )
                
                # Try to get phone numbers from agent config if available
                if agent_config_for_logger:
                    call_data = agent_config_for_logger.get("callData", {})
                    if isinstance(call_data, dict):
                        if not from_phone:
                            from_phone = call_data.get("from_phone", "")
                        if not to_phone:
                            to_phone = call_data.get("to_phone", "")
                
                # Create call_logger using agent config if available (similar to SAN)
                if agent_config_for_logger:
                    try:
                        # CRITICAL: Extract call_id from agent config metadata FIRST
                        # This MUST be done before creating CallLogger to ensure it's set correctly~
                        call_data = agent_config_for_logger.get("callData", {})
                        metadata_call_id_from_config = None
                        if isinstance(call_data, dict):
                            metadata = call_data.get("metadata", {})
                            if isinstance(metadata, dict):
                                metadata_call_id_from_config = metadata.get("call_id")
                                if metadata_call_id_from_config:
                                    metadata_call_id_from_config = str(metadata_call_id_from_config)
                                    # Use metadata call_id as the primary call_id
                                    webhook_call_id = metadata_call_id_from_config
                                    logger.info(f"📊 Extracted call_id from agent config metadata: {webhook_call_id}")
                                else:
                                    logger.warning(f"⚠️ metadata.call_id is None or empty in agent config for UUI {uui}")
                            else:
                                logger.warning(f"⚠️ metadata is not a dict in agent config for UUI {uui}: {type(metadata)}")
                        else:
                            logger.warning(f"⚠️ callData is not a dict in agent config for UUI {uui}: {type(call_data)}")
                        
                        # Log agent config structure for debugging
                        if not metadata_call_id_from_config:
                            logger.warning(f"⚠️ Could not extract metadata_call_id. Agent config keys: {list(agent_config_for_logger.keys())}")
                            if call_data:
                                logger.warning(f"⚠️ callData keys: {list(call_data.keys()) if isinstance(call_data, dict) else 'not a dict'}")
                        
                        # Use CallLogger.from_agent_config to get proper call_id and agent details
                        # Pass webhook_call_id (which should be metadata.call_id) as call_id
                        call_logger = CallLogger.from_agent_config(
                            agent_config=agent_config_for_logger,
                            call_id=webhook_call_id  # This should be metadata.call_id now
                        )
                        
                        # CRITICAL: ALWAYS set metadata_call_id if we extracted it from config
                        # The webhook payload uses metadata_call_id first, so this MUST be set
                        if metadata_call_id_from_config:
                            # Force set metadata_call_id - this ensures webhook payload uses correct call_id
                            call_logger.metadata_call_id = metadata_call_id_from_config
                            call_logger.call_id = metadata_call_id_from_config
                            logger.info(f"📊 FORCED metadata_call_id to: {call_logger.metadata_call_id} (from agent config)")
                        elif call_logger.metadata_call_id:
                            # Already extracted by CallLogger, ensure call_id matches
                            call_logger.call_id = call_logger.metadata_call_id
                            logger.info(f"📊 Verified call_id matches metadata_call_id: {call_logger.metadata_call_id}")
                        else:
                            logger.error(f"❌ CRITICAL: metadata_call_id is None! Webhook will use internal_call_id ({uui})")
                            logger.error(f"❌ Agent config structure: callData exists: {bool(call_data)}, metadata exists: {bool(call_data.get('metadata') if isinstance(call_data, dict) else None)}")
                            # Last resort: try to extract directly one more time
                            if isinstance(call_data, dict):
                                metadata = call_data.get("metadata", {})
                                if isinstance(metadata, dict):
                                    last_resort_call_id = metadata.get("call_id")
                                    if last_resort_call_id:
                                        call_logger.metadata_call_id = str(last_resort_call_id)
                                        call_logger.call_id = call_logger.metadata_call_id
                                        logger.info(f"📊 Last resort: Set metadata_call_id: {call_logger.metadata_call_id}")
                        
                        # CRITICAL: Set internal_call_id to UUI (session_id) for tracking
                        # This is set AFTER metadata_call_id to ensure webhook uses metadata_call_id
                        call_logger.internal_call_id = uui
                        call_logger.stream_id = uui  # Use UUI as stream_id (session_id)

                        # Seed transcript from MongoDB if available — same rationale as the
                        # answered-call rehydration branch above. Defensive: only seed when
                        # the in-memory transcript is empty so we never clobber live data.
                        try:
                            if call_record and not call_logger.transcript:
                                existing_transcript = call_record.get("transcript")
                                if isinstance(existing_transcript, list) and existing_transcript:
                                    call_logger.transcript = list(existing_transcript)
                                    logger.info(
                                        f"📝 Seeded rehydrated call_logger with {len(existing_transcript)} transcript entries from MongoDB for UUI: {uui}"
                                    )
                                existing_unused = call_record.get("unused_transcript")
                                if isinstance(existing_unused, list) and existing_unused:
                                    call_logger.unused_transcript = list(existing_unused)
                        except Exception as seed_err:
                            logger.debug(f"⚠️ Failed to seed transcript on rehydration for UUI {uui}: {seed_err}")

                        logger.info(f"📊 Final call_logger state - call_id: {call_logger.call_id}, metadata_call_id: {call_logger.metadata_call_id}, internal_call_id: {call_logger.internal_call_id}")
                    except Exception as config_err:
                        logger.warning(f"⚠️ Failed to create call_logger from agent config: {config_err}, using basic logger")
                        import traceback
                        logger.error(f"Traceback: {traceback.format_exc()}")
                        # Fallback to basic call_logger
                        # Extract metadata_call_id before creating CallLogger
                        fallback_metadata_call_id = None
                        if agent_config_for_logger:
                            call_data = agent_config_for_logger.get("callData", {})
                            if isinstance(call_data, dict):
                                metadata = call_data.get("metadata", {})
                                if isinstance(metadata, dict):
                                    fallback_metadata_call_id = metadata.get("call_id")
                                    if fallback_metadata_call_id:
                                        fallback_metadata_call_id = str(fallback_metadata_call_id)
                        
                        call_logger = CallLogger(
                            call_id=webhook_call_id,
                            from_number=from_phone,
                            to_number=to_phone,
                            stream_id=uui,  # Use UUI as stream_id (session_id)
                            assistant_id="unleashx-agent",
                            organization_id="unleashx",
                            agent_config=agent_config_for_logger  # Still pass agent_config so metadata_call_id is extracted
                        )
                        
                        # CRITICAL: Set metadata_call_id FIRST (before setting internal_call_id)
                        if fallback_metadata_call_id:
                            call_logger.metadata_call_id = fallback_metadata_call_id
                            call_logger.call_id = fallback_metadata_call_id
                            logger.info(f"📊 Set metadata_call_id in fallback: {call_logger.metadata_call_id}")
                        elif call_logger.metadata_call_id:
                            call_logger.call_id = call_logger.metadata_call_id
                            logger.info(f"📊 Set call_id to metadata_call_id in fallback: {call_logger.call_id}")
                        else:
                            logger.warning(f"⚠️ No metadata_call_id available in fallback - webhook will use internal_call_id")
                        
                        # Set internal_call_id to UUI AFTER setting metadata_call_id
                        call_logger.internal_call_id = uui
                else:
                    # Fallback: create basic call_logger without agent config
                    call_logger = CallLogger(
                        call_id=webhook_call_id,
                        from_number=from_phone,
                        to_number=to_phone,
                        stream_id=uui,  # Use UUI as stream_id (session_id)
                        assistant_id="unleashx-agent",
                        organization_id="unleashx"
                    )
                    call_logger.internal_call_id = uui
                
                # Set status from disposition
                call_logger.set_status_from_disposition(disposition)
                
                # Set timing from webhook
                if start_time_str:
                    start_time = _parse_ozonetel_timestamp(start_time_str)
                    if start_time:
                        call_logger.start_time = start_time
                
                if end_time_str:
                    end_time = _parse_ozonetel_timestamp(end_time_str)
                    if end_time:
                        call_logger.end_time = end_time
                    else:
                        call_logger.end_time = datetime.now(timezone.utc)
                elif start_time_str:
                    # If no end_time but start_time exists, estimate from duration
                    if duration_str:
                        try:
                            duration_seconds = _parse_ozonetel_duration(duration_str)
                            if duration_seconds > 0 and call_logger.start_time:
                                call_logger.end_time = call_logger.start_time + timedelta(seconds=duration_seconds)
                        except Exception:
                            pass
                    if not call_logger.end_time:
                        call_logger.end_time = datetime.now(timezone.utc)
                else:
                    call_logger.end_time = datetime.now(timezone.utc)
                
                logger.info(f"📊 Created call_logger for failed Ozonetel call {webhook_call_id} with disposition {disposition}")
                call_logger.add_telephony_webhook(webhook_data)
                
                # CRITICAL: Set call_id context for log capture during webhook processing
                # This ensures logs from webhook processing are captured and uploaded to S3
                # Extract agent_id from agent config for S3 path
                webhook_context_token = None
                webhook_agent_id = None
                if agent_config_for_logger:
                    call_data = agent_config_for_logger.get("callData", {})
                    if isinstance(call_data, dict):
                        webhook_agent_id = call_data.get("agent_id")
                
                # Set context with metadata_call_id (used for log capture and upload)
                log_call_id_for_context = call_logger.metadata_call_id or call_logger.call_id or webhook_call_id
                if log_call_id_for_context:
                    from agents.utils.call_context import set_call_id
                    webhook_context_token = set_call_id(log_call_id_for_context, str(webhook_agent_id) if webhook_agent_id else None)
                    logger.info(f"📝 Set call_id context for failed call webhook processing: {log_call_id_for_context} (agent: {webhook_agent_id})")
                
                # Extract and set Ozonetel recording URL from webhook if available
                if audio_file:
                    try:
                        call_logger.san_recording_url = audio_file
                        call_logger.recording_urls["mixed"] = audio_file
                        call_logger.recording_url = audio_file
                        logger.info(f"📹 Set Ozonetel recording URL for failed call {webhook_call_id}: {audio_file}")
                    except Exception as rec_err:
                        logger.warning(f"⚠️ Failed to set Ozonetel recording URL for failed call: {rec_err}")
                
                # Extract and set duration (billsec)
                if duration_str:
                    try:
                        duration_seconds = _parse_ozonetel_duration(duration_str)
                        if duration_seconds > 0:
                            call_logger.provider_billsec = duration_seconds
                            logger.info(f"⏱️ Set Ozonetel duration (billsec) for failed call: {duration_seconds}s")
                            
                            # CRITICAL: Update duration in MongoDB
                            mongo_call_id = call_logger.metadata_call_id or call_logger.call_id
                            if mongo_call_id:
                                try:
                                    from agents.services.call_details import update_duration
                                    asyncio.create_task(update_duration(mongo_call_id, duration_seconds))
                                    logger.info(f"⏱️ Updated MongoDB duration to {duration_seconds}s for failed call {mongo_call_id}")
                                except Exception as update_err:
                                    logger.debug(f"⚠️ Failed to update MongoDB duration for failed call: {update_err}")
                    except Exception as dur_err:
                        logger.warning(f"⚠️ Failed to parse Ozonetel duration for failed call: {dur_err}")
                
                # CRITICAL: For failed calls (NotAnswered, Busy, etc.), pass force=True to ensure logs are sent
                # These calls never connect, so they won't have bot task, but we still need to send logs
                # Send final log immediately (transcript will be empty)
                asyncio.create_task(call_logger.send_final_log(force=True))
                logger.info(f"📊 Triggered final log send for failed Ozonetel call {webhook_call_id} with force=True")
                
                # Clear the context after webhook processing completes
                if webhook_context_token:
                    from agents.utils.call_context import clear_call_id
                    clear_call_id(webhook_context_token)
                    logger.debug(f"📝 Cleared call_id context for failed call webhook")
                
            except Exception as e:
                logger.error(f"❌ Error creating call_logger for failed Ozonetel call: {e}")
                import traceback
                logger.error(f"❌ Traceback: {traceback.format_exc()}")
        
        # Process webhook data if call_logger found (or just created)
        if call_logger:
            # Add webhook to call_logger
            call_logger.add_telephony_webhook(webhook_data)
            
            # Extract and set recording URL (similar to SAN)
            if audio_file:
                try:
                    # Set Ozonetel recording URL (similar to set_san_recording_url)
                    call_logger.san_recording_url = audio_file  # Reuse san_recording_url field for Ozonetel
                    call_logger.recording_urls["mixed"] = audio_file
                    call_logger.recording_url = audio_file
                    call_logger._notify_recording_available()
                    logger.info(f"📹 Set Ozonetel recording URL: {audio_file}")
                    
                    # Update recording info in MongoDB
                    mongo_call_id = call_logger.metadata_call_id or call_logger.call_id
                    if mongo_call_id:
                        from agents.services.call_details import update_recording_info
                        async def _safe_update_recording():
                            try:
                                await update_recording_info(
                                    mongo_call_id,
                                    recording=True,
                                    recording_url=audio_file,
                                    recording_urls=call_logger.recording_urls.copy()
                                )
                            except Exception as e:
                                logger.debug(f"⚠️ Failed to update recording info in MongoDB: {e}")
                        asyncio.create_task(_safe_update_recording())
                except Exception as rec_err:
                    logger.warning(f"⚠️ Failed to set Ozonetel recording URL: {rec_err}")
            
            # Extract and set duration (billsec)
            if duration_str:
                try:
                    duration_seconds = _parse_ozonetel_duration(duration_str)
                    if duration_seconds > 0:
                        # Store as provider_billsec (similar to SAN)
                        call_logger.provider_billsec = duration_seconds
                        logger.info(f"⏱️ Set Ozonetel duration (billsec): {duration_seconds}s")
                        
                        # CRITICAL: Update duration in MongoDB
                        mongo_call_id = call_logger.metadata_call_id or call_logger.call_id
                        if mongo_call_id:
                            try:
                                from agents.services.call_details import update_duration
                                asyncio.create_task(update_duration(mongo_call_id, duration_seconds))
                                logger.info(f"⏱️ Updated MongoDB duration to {duration_seconds}s for call {mongo_call_id}")
                            except Exception as update_err:
                                logger.debug(f"⚠️ Failed to update MongoDB duration: {update_err}")
                except Exception as dur_err:
                    logger.warning(f"⚠️ Failed to parse Ozonetel duration: {dur_err}")
            
            # Extract and set status/disposition (if not already set above)
            if disposition:
                call_logger.set_status_from_disposition(disposition)
                logger.info(f"📞 Updated call status from Ozonetel webhook: {disposition}")
            
            # Extract and set timestamps
            if start_time_str:
                start_time = _parse_ozonetel_timestamp(start_time_str)
                if start_time:
                    call_logger.start_time = start_time
                    logger.info(f"🕒 Updated call start_time from Ozonetel webhook: {start_time}")
            
            if end_time_str:
                end_time = _parse_ozonetel_timestamp(end_time_str)
                if end_time:
                    call_logger.end_time = end_time
                    call_logger.mark_call_ended_via_san_stop()  # Mark as ended
                    logger.info(f"🕒 Updated call end_time from Ozonetel webhook: {end_time}")
            elif duration_str and call_logger.start_time:
                # Estimate end_time from duration
                try:
                    duration_seconds = _parse_ozonetel_duration(duration_str)
                    if duration_seconds > 0:
                        call_logger.end_time = call_logger.start_time + timedelta(seconds=duration_seconds)
                        call_logger.mark_call_ended_via_san_stop()
                        logger.info(f"🕒 Estimated end_time from duration: {call_logger.end_time}")
                except Exception as e:
                    logger.debug(f"⚠️ Failed to estimate end_time: {e}")
            
            # CRITICAL: For Ozonetel calls, trigger send_final_log immediately when end_time is set
            # Don't wait for websocket disconnection or other events - process logs immediately
            # NOTE: Check if already sent to prevent duplicates with on_client_disconnected
            if call_logger.end_time:
                # Update call_status in MongoDB immediately (don't wait for send_final_log)
                mongo_call_id = call_logger.metadata_call_id or call_logger.call_id
                if mongo_call_id and uui:
                    try:
                        from agents.services.call_details import call_details_service
                        # Resolve call_status: never persist "finalizing" (lifecycle
                        # stage, not a call status). Treat answered + finalizing
                        # leak as the disposition drove (ANSWER → answer, else
                        # noanswer) so MongoDB always carries a real terminal.
                        raw_status = getattr(call_logger, "status", None) or "completed"
                        resolved_status = raw_status
                        if str(raw_status).strip().lower() == "finalizing":
                            resolved_status = "answer" if disposition == "ANSWER" else "noanswer"
                        # Update call_status in MongoDB using session_id (UUI)
                        def _update_call_status_sync():
                            """Synchronous helper to update call_status in MongoDB."""
                            return call_details_service.calls_collection.update_one(
                                {"session_id": uui},
                                {
                                    "$set": {
                                        "call_status": resolved_status,
                                        "disposition": disposition if disposition else None
                                    }
                                }
                            )

                        import asyncio as asyncio_module
                        update_result = await asyncio_module.wait_for(
                            asyncio_module.to_thread(_update_call_status_sync),
                            timeout=1.0
                        )
                        if update_result.modified_count > 0:
                            logger.info(f"✅ Updated MongoDB call_status to '{resolved_status}' for Ozonetel call session_id: {uui}")
                    except Exception as update_err:
                        logger.warning(f"⚠️ Failed to update MongoDB call_status for Ozonetel call: {update_err}")
                
                # CRITICAL: Check if log was already sent before triggering send_final_log
                # Check both instance flag and MongoDB to prevent duplicates across instances.
                # For MongoDB-rehydrated loggers we still trigger recovery finalization.
                log_already_sent = False
                should_skip_send = False
                
                # Recovery path:
                # If CallLogger was rehydrated from MongoDB, we should STILL attempt send_final_log.
                # This covers cases where the original container died/lagged under high concurrency.
                if hasattr(call_logger, "_created_from_mongodb") and call_logger._created_from_mongodb:
                    logger.info(
                        f"📊 Ozonetel call {webhook_call_id} - CallLogger rehydrated from MongoDB, "
                        f"triggering recovery send_final_log."
                    )
                
                # Use call_logger.call_id for duplicate check (most reliable)
                # This ensures we check the correct call_id even if webhook_call_id was wrong
                check_call_id = call_logger.call_id if call_logger else webhook_call_id
                
                # Check instance flag (for same CallLogger instance)
                if hasattr(call_logger, "_log_sent") and call_logger._log_sent:
                    log_already_sent = True
                    logger.info(f"📊 Ozonetel call {check_call_id} already has log sent (instance flag), skipping duplicate trigger")
                else:
                    # Check MongoDB to see if log was already sent (for different CallLogger instances)
                    # This is critical when webhook handler creates a new CallLogger instance
                    try:
                        from agents.services.call_details import get_call_by_id
                        # Use call_logger.call_id first, then fallback to webhook_call_id
                        mongo_call_record = await get_call_by_id(check_call_id)
                        if mongo_call_record:
                            call_logs_status_code = mongo_call_record.get("call_logs_status_code")
                            
                            # IMPORTANT:
                            # Only status_code == 200 means callback delivery succeeded.
                            # `final_call_log` may exist from a previous failed attempt.
                            if call_logs_status_code == 200:
                                log_already_sent = True
                                logger.info(
                                    f"📊 Ozonetel call {check_call_id} already has log sent (MongoDB check), "
                                    f"skipping duplicate trigger (call_logs_status_code={call_logs_status_code})"
                                )
                    except Exception as mongo_check_err:
                        logger.debug(f"⚠️ Error checking MongoDB for duplicate log: {mongo_check_err}, proceeding anyway")
                
                if not log_already_sent and not should_skip_send:
                    logger.info(f"📊 Ozonetel call ended - triggering immediate final log send for {check_call_id}")
                    # Trigger send_final_log in background task - don't wait for response
                    # This ensures logs are sent immediately when webhook is received
                    asyncio.create_task(call_logger.send_final_log(force=False))
                    logger.info(f"📊 Triggered immediate final log send for Ozonetel call {check_call_id}")
        
        logger.info("📞 ===== Ozonetel Webhook processing complete =====")
        return JSONResponse(status_code=200, content={"message": "datareceived"})
    except Exception as exc:  # noqa: BLE001
        logger.error("❌ Error processing Ozonetel webhook: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "message": "datareceived"},
        )


@app.post("/webhook")
async def webhook_endpoint(request: Request):
    """
    Webhook endpoint that receives data, logs it, and returns 'datareceived'.
    """
    return await _handle_webhook(request)


@app.post("/webhook/{path:path}")
async def webhook_path_endpoint(path: str, request: Request):
    """
    Webhook endpoint with path parameter - receives data, logs it, and returns 'datareceived'.
    """
    return await _handle_webhook(request, path=path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8081)

