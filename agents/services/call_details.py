import os
import json
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional, List
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError, DocumentTooLarge
import asyncio
from loguru import logger
from agents.utils.mongo_executor import mongo_to_thread

IST_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


def get_ist_timestamp() -> str:
    """Return current timestamp in IST (ISO-8601 with +05:30 offset)."""
    return datetime.now(IST_TIMEZONE).isoformat()


class CallDetailsService:
    """Service to store and retrieve complete call details in MongoDB."""
    
    def __init__(self, mongo_url: str = None, database_name: str = "unleashx_calls"):
        """
        Initialize the CallDetailsService with MongoDB connection.
        
        Args:
            mongo_url: MongoDB connection URL (defaults to env variable)
            database_name: Name of the database to use
        """
        self.mongo_url = mongo_url or os.getenv("MONGO_DB_URL", "mongodb://43.204.206.231:27017/")
        self.database_name = database_name
        self.client: Optional[MongoClient] = None
        self.database: Optional[Database] = None
        self.calls_collection: Optional[Collection] = None
        
        # Initialize connection
        self._connect()
    
    def _connect(self):
        """Establish connection to MongoDB."""
        try:
            # Configure MongoDB client with connection pooling for concurrent operations
            # maxPoolSize: Maximum number of connections in the pool (default: 100)
            # minPoolSize: Minimum number of connections to maintain (default: 0)
            # maxIdleTimeMS: Close connections after being idle for this many milliseconds
            # connectTimeoutMS: Timeout for initial connection
            # socketTimeoutMS: Timeout for socket operations
            self.client = MongoClient(
                self.mongo_url,
                serverSelectionTimeoutMS=5000,
                maxPoolSize=100,  # Hard cap — protects against runaway bursts / bug-induced leaks
                minPoolSize=1,    # Lazy pool: start with a single connection, grow on demand
                maxIdleTimeMS=45000,  # Close idle connections after 45 seconds
                connectTimeoutMS=5000,
                socketTimeoutMS=5000
            )
            # Test connection
            self.client.admin.command('ping')
            self.database = self.client[self.database_name]
            self.calls_collection = self.database["call_details"]

            # Create indexes for better performance
            self._create_indexes()

            logger.info(f"✅ Connected to MongoDB: {self.mongo_url}")
            logger.info(f"📊 Using database: {self.database_name}")
            logger.info(f"📊 Connection pool: maxPoolSize=100, minPoolSize=1")
            
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            self.client = None
            self.database = None
            self.calls_collection = None
    
    def _create_indexes(self):
        """Create database indexes for better query performance."""
        try:
            if self.calls_collection is not None:
                # Index on call_id for fast lookups
                self.calls_collection.create_index("call_id", unique=True)
                # Index on session_id (Linkedid) for webhook lookups
                self.calls_collection.create_index("session_id")
                # Index on agent_id for filtering by agent
                self.calls_collection.create_index("agent_id")
                # Index on timestamp for time-based queries
                self.calls_collection.create_index("timestamp")
                # Index on end_time (IST hangup time) for cost-webhook resend filtering
                self.calls_collection.create_index("end_time")
                # Index on phone numbers for call history
                self.calls_collection.create_index("from_phone")
                self.calls_collection.create_index("to_phone")
                # Compound index for agent + time queries
                self.calls_collection.create_index([("agent_id", 1), ("timestamp", -1)])
                
                logger.info("📊 Database indexes created successfully")
        except Exception as e:
            logger.warning(f"⚠️ Could not create indexes: {e}")
    
    def is_connected(self) -> bool:
        """Check if MongoDB connection is active."""
        try:
            if self.client:
                self.client.admin.command('ping')
                return True
        except:
            pass
        return False
    
    def _reconnect(self):
        """Attempt to reconnect to MongoDB."""
        logger.info("🔄 Attempting to reconnect to MongoDB...")
        self._connect()
    
    def _create_initial_call_record_sync(
        self,
        call_id: str,
        agent_config: Dict[str, Any],
        call_info: Optional[Dict[str, Any]],
    ) -> bool:
        """
        Synchronous helper run in thread pool. Creates initial call record in MongoDB
        so the event loop is not blocked at call start (avoids voice breaks).
        """
        if not self.is_connected():
            self._reconnect()
            if not self.is_connected():
                logger.error("❌ Cannot create initial call record - MongoDB not connected")
                return False
        call_data = agent_config.get("callData", {}) if agent_config else {}
        agent_details = call_data.get("agent_details", {}) if isinstance(call_data, dict) else {}
        assistant_config = agent_details.get("assistant", {}) if isinstance(agent_details, dict) else {}
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
        metadata_call_id = None
        if isinstance(metadata, dict):
            metadata_call_id = metadata.get("call_id")
            if metadata_call_id:
                metadata_call_id = str(metadata_call_id)
        san_call_id = call_id
        # Twilio CallSids always start with "CA" and are 34 chars — they ARE the session id
        # for Twilio webhook lookups. Never let a stale call_session_id (e.g. the pre-store
        # call_key like "twilio-xxxx") override it.
        is_twilio_call_sid = bool(call_id) and isinstance(call_id, str) and call_id.startswith("CA") and len(call_id) == 34
        if is_twilio_call_sid:
            san_call_id = call_id
        elif isinstance(call_data, dict):
            ozonetel_session_id = call_data.get("call_session_id")
            if ozonetel_session_id:
                san_call_id = str(ozonetel_session_id)
            elif call_id and (call_id.startswith("ozonetel_") or "ozonetel" in call_id.lower()):
                san_call_id = call_id
        from_phone = call_info.get("from_phone", "") if call_info else ""
        to_phone = call_info.get("to_phone", "") if call_info else ""
        if not from_phone:
            from_phone = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
        if not to_phone:
            to_phone = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
        mongo_call_id = metadata_call_id if metadata_call_id else san_call_id
        provider = call_data.get("provider", call_info.get("provider", 0) if call_info else 0) if isinstance(call_data, dict) else (call_info.get("provider", 0) if call_info else 0)
        # Provider 8 = Ozonetel, 1 = Twilio (both use Asterisk/audiosocket; need websocket_connected for call tracking)
        is_ozonetel_call = provider == 8
        is_twilio_call = provider == 1
        is_asterisk_connected_call = is_ozonetel_call or is_twilio_call
        provided_time_record = call_info.get("time_record", {}) if isinstance(call_info, dict) else {}
        default_config_received = get_ist_timestamp()
        time_record = {
            "config_received": provided_time_record.get("config_received", default_config_received),
            "telephony_triggered": provided_time_record.get("telephony_triggered"),
            "telephony_connected": provided_time_record.get("telephony_connected"),
            "webhook_received": provided_time_record.get("webhook_received"),
        }
        initial_call_doc = {
            "call_id": mongo_call_id,
            "session_id": san_call_id,
            "agent_id": str(call_data.get("agent_id", "unknown")) if isinstance(call_data, dict) else "unknown",
            "platform_agent_id": "unknown",
            "from_phone": from_phone,
            "to_phone": to_phone,
            "call_status": "initiated",
            "duration": 0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "full_agent_config": agent_config.copy() if agent_config else {},
            "call_data": call_data.copy() if call_data else {},
            "agent_config": {
                "assistant": {
                    "name": assistant_config.get("name", "Assistant") if isinstance(assistant_config, dict) else "Assistant",
                    "initial_message": assistant_config.get("initial_message", "") if isinstance(assistant_config, dict) else "",
                    "prompt": assistant_config.get("prompt", "") if isinstance(assistant_config, dict) else "",
                    "interruption": assistant_config.get("interruption", {}) if isinstance(assistant_config, dict) else {},
                    "ideal_case": assistant_config.get("ideal_case", {}) if isinstance(assistant_config, dict) else {},
                    "call_settings": assistant_config.get("call_settings", {}) if isinstance(assistant_config, dict) else {},
                    "transfer_settings": assistant_config.get("transfer_settings", {}) if isinstance(assistant_config, dict) else {},
                    "voicemail": assistant_config.get("voicemail", {}) if isinstance(assistant_config, dict) else {},
                    "stt": assistant_config.get("stt", {}) if isinstance(assistant_config, dict) else {},
                    "tts": assistant_config.get("tts", {}) if isinstance(assistant_config, dict) else {},
                    "llm": assistant_config.get("llm", {}) if isinstance(assistant_config, dict) else {},
                }
            } if assistant_config else {},
            "metadata": {
                "track_id": metadata.get("track_id", "") if isinstance(metadata, dict) else "",
                "workflow_id": metadata.get("workflow_id", 0) if isinstance(metadata, dict) else 0,
                "provider": call_data.get("provider", call_info.get("provider", 0) if call_info else 0) if isinstance(call_data, dict) else (call_info.get("provider", 0) if call_info else 0),
                "context_id": call_data.get("context_id") if isinstance(call_data, dict) else None,
                "number_context": call_data.get("number_context", "") if isinstance(call_data, dict) else "",
                "rate_limit": metadata.get("rate_limit", 0) if isinstance(metadata, dict) else 0,
                "no_of_channels": metadata.get("no_of_channels", 0) if isinstance(metadata, dict) else 0,
                "encoding": metadata.get("encoding", "") if isinstance(metadata, dict) else "",
                "packet_size": metadata.get("packet_size", 0) if isinstance(metadata, dict) else 0,
                "disposition_options": metadata.get("disposition_options", []) if isinstance(metadata, dict) else [],
            },
            "transcript": [],
            "chat": [],
            "function_calls": [],
            "conversation": "",
            "recording": False,
            "recording_url": "",
            "recording_urls": {},
            "chars_used": 0,
            "voip": {},
            "latency_metrics": {},
            "webhook_metadata": {},
            "webhook_agent_config": {},
            "inbound_agent_config": call_info.get("inbound_agent_config", {}) if call_info else {},
            "telephony_webhooks": [],
            "websocket_connected": True if is_asterisk_connected_call else False,
            "websocket_connected_at": datetime.now(timezone.utc).isoformat() if is_asterisk_connected_call else None,
            "time_record": time_record,
            "call_logs_status_code": None,
            "final_call_log": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stored_at": None,
            "storage_version": "1.0"
        }
        if metadata and isinstance(metadata, dict):
            existing_fields = set(initial_call_doc["metadata"].keys())
            for key, value in metadata.items():
                if key not in existing_fields:
                    initial_call_doc["metadata"][key] = value
        existing_record = self.calls_collection.find_one({"call_id": mongo_call_id})
        if existing_record:
            # IMPORTANT: If record already exists (e.g. pre-created via /agent-config with metadata call_id),
            # ensure session_id is updated to the latest telephony session id (UUI/UCID/SID).
            existing_session_id = str(existing_record.get("session_id") or "").strip()
            new_session_id = str(san_call_id or "").strip()
            needs_session_update = bool(new_session_id) and existing_session_id != new_session_id

            if needs_session_update:
                try:
                    update_fields = {
                        "session_id": new_session_id,
                        "full_agent_config": agent_config.copy() if agent_config else existing_record.get("full_agent_config", {}),
                        "call_data": call_data.copy() if call_data else existing_record.get("call_data", {}),
                    }
                    if not (existing_record.get("time_record") or {}).get("config_received"):
                        update_fields["time_record.config_received"] = get_ist_timestamp()
                    self.calls_collection.update_one(
                        {"call_id": mongo_call_id},
                        {"$set": update_fields}
                    )
                    logger.info(
                        f"✅ Updated existing call record with new session_id: "
                        f"call_id={mongo_call_id}, old_session_id={existing_session_id or 'none'}, "
                        f"new_session_id={new_session_id}"
                    )
                except Exception as update_err:
                    logger.warning(
                        f"⚠️ Existing call record found but failed to update session_id "
                        f"for call_id={mongo_call_id}: {update_err}"
                    )
            else:
                logger.info(
                    f"📋 Initial call record already exists for call: {mongo_call_id}, "
                    f"session_id already set to {existing_session_id or 'none'}"
                )
            return True
        result = self.calls_collection.insert_one(initial_call_doc)
        if result.inserted_id:
            logger.info(f"✅ Initial call record created for call: {mongo_call_id}")
            logger.info(f"📊 Document ID: {result.inserted_id}")
            logger.info(f"📊 Call ID (metadata): {mongo_call_id}, Session ID (SAN): {san_call_id}")
            logger.info(f"📊 Agent ID: {initial_call_doc['agent_id']}")
            logger.info(f"📊 From: {from_phone} -> To: {to_phone}")
            return True
        logger.error("❌ Failed to create initial call record - no document inserted")
        return False
    
    async def create_initial_call_record(
        self,
        call_id: str,
        agent_config: Dict[str, Any],
        call_info: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Create initial call record when call starts.
        Uses asyncio.to_thread so MongoDB does not block the event loop (avoids voice breaks).
        """
        try:
            return await mongo_to_thread(self._create_initial_call_record_sync, call_id, agent_config, call_info, timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB timeout creating initial call record")
            return False
        except Exception as e:
            logger.error(f"❌ Error creating initial call record: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def _store_call_details_sync(
        self,
        agent_config: Dict[str, Any],
        call_log: Dict[str, Any],
        telephony_webhooks: Optional[List[Dict[str, Any]]],
        webhook_status_code: Optional[int],
    ) -> bool:
        """Synchronous helper run in thread pool. Stores call details in MongoDB without blocking event loop."""
        try:
            if not self.is_connected():
                self._reconnect()
            if not self.is_connected():
                logger.error("❌ Cannot store call details - MongoDB not connected")
                return False
            call_data = agent_config.get("callData", {})
            agent_details = call_data.get("agent_details", {})
            assistant_config = agent_details.get("assistant", {})
            metadata = call_data.get("metadata", {})
            
            call_id = call_log.get("call_id", "")
            if not call_id:
                logger.error("❌ Cannot store call details - call_id is missing from call_log")
                return False
            
            # Prepare complete call details document
            call_details_doc = {
                # Basic call information
                "call_id": call_id,
                "session_id": call_log.get("session_id", ""),
                "agent_id": str(call_data.get("agent_id", "unknown")),
                "platform_agent_id": str(call_log.get("platform_agent_id", "unknown")),
                
                # Phone numbers
                "from_phone": call_data.get("from_phone", ""),
                "to_phone": call_data.get("to_phone", ""),
                
                # Call status and timing
                "call_status": call_log.get("call_status", "unknown"),
                "duration": call_log.get("duration", 0),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                
                # Complete agent_config structure - stores ALL data from agent_config as-is
                # This ensures nothing is missed, including status_callback, all metadata fields, etc.
                "full_agent_config": agent_config.copy() if agent_config else {},
                
                # Complete callData structure (preserves all fields including status_callback and all metadata)
                "call_data": call_data.copy() if call_data else {},
                
                # Agent configuration (from API) - keeping for backward compatibility
                "agent_config": {
                    "assistant": {
                        "name": assistant_config.get("name", "Assistant"),
                        "initial_message": assistant_config.get("initial_message", ""),
                        "prompt": assistant_config.get("prompt", ""),
                        "interruption": assistant_config.get("interruption", {}),
                        "ideal_case": assistant_config.get("ideal_case", {}),
                        "call_settings": assistant_config.get("call_settings", {}),
                        "transfer_settings": assistant_config.get("transfer_settings", {}),
                        "stt": assistant_config.get("stt", {}),
                        "tts": assistant_config.get("tts", {}),
                        "llm": assistant_config.get("llm", {})
                    }
                },
                
                # Call metadata - keeping for backward compatibility and easy access to common fields
                # Start with standard fields, then merge all metadata fields
                "metadata": {
                    "track_id": metadata.get("track_id", ""),
                    "workflow_id": metadata.get("workflow_id", 0),
                    "provider": call_data.get("provider", 0),
                    "context_id": call_data.get("context_id"),
                    "number_context": call_data.get("number_context", ""),
                    "rate_limit": metadata.get("rate_limit", 0),
                    "no_of_channels": metadata.get("no_of_channels", 0),
                    "encoding": metadata.get("encoding", ""),
                    "packet_size": metadata.get("packet_size", 0),
                    "disposition_options": metadata.get("disposition_options", []),
                },
                
                # Call transcript and logs
                "transcript": call_log.get("transcript", []),
                "chat": call_log.get("chat", []),
                "function_calls": call_log.get("function_calls", []),
                
                # Recording information
                "recording": call_log.get("recording", False),
                "recording_url": call_log.get("recording_url", ""),
                "recording_urls": call_log.get("recording_urls", {}),  # Array of recording types
                
                # Usage (cost_breakdown removed)
                "chars_used": call_log.get("chars_used", 0),
                "cost_data": call_log.get("cost_data", {}),
                "cost_webhook_results": call_log.get("cost_webhook_results", {}),
                "cost_webhooks_sent": bool(call_log.get("cost_webhooks_sent", False)),
                "is_voicemail": bool(call_log.get("is_voicemail", False)),
                
                # VoIP information
                "voip": call_log.get("voip", {}),
                
                # Latency metrics (average TTFB for STT, TTS, LLM)
                "latency_metrics": call_log.get("latency_metrics", {}),
                
                # Additional metadata for webhook
                "webhook_metadata": call_log.get("metadata", {}),
                "webhook_agent_config": call_log.get("agent_config", {}),
                "telephony_webhooks": telephony_webhooks or [],
                
                # WebSocket connection status (will be set from existing_record before update)
                "websocket_connected": False,
                "websocket_connected_at": None,
                
                # Webhook status code - indicates if call logs were successfully sent
                "call_logs_status_code": webhook_status_code,
                
                # Final call log JSON (the complete webhook payload)
                "final_call_log": call_log,
                
                # Storage metadata
                "stored_at": datetime.now(timezone.utc).isoformat(),
                "storage_version": "1.0"
            }
            
            # Merge all metadata fields into the metadata section for easy access
            # This ensures all custom fields (buyer_name, option_1, option_2, product_name, etc.) are accessible
            if metadata:
                # Get fields already in metadata dict
                existing_fields = set(call_details_doc["metadata"].keys())
                # Add all other metadata fields that aren't already there
                for key, value in metadata.items():
                    if key not in existing_fields:
                        call_details_doc["metadata"][key] = value
            
            # Check if record already exists (created at call start)
            existing_record = self.calls_collection.find_one({"call_id": call_id})
            
            # Preserve websocket_connected status from existing record
            websocket_connected_value = False
            websocket_connected_at_value = None
            if existing_record:
                websocket_connected_value = existing_record.get("websocket_connected", False)
                websocket_connected_at_value = existing_record.get("websocket_connected_at")
            
            # Update websocket_connected fields in call_details_doc
            call_details_doc["websocket_connected"] = websocket_connected_value
            call_details_doc["websocket_connected_at"] = websocket_connected_at_value
            
            # Preserve existing final_call_log if it was already set (from immediate update)
            # Otherwise use the call_log from parameters
            if existing_record:
                existing_final_call_log = existing_record.get("final_call_log")
                if existing_final_call_log:
                    call_details_doc["final_call_log"] = existing_final_call_log
            
            if existing_record:
                # Update existing record
                # Preserve created_at if it exists
                if "created_at" in existing_record:
                    call_details_doc["created_at"] = existing_record["created_at"]
                else:
                    call_details_doc["created_at"] = call_details_doc.get("timestamp")
                
                # CRITICAL: Preserve existing transcript/chat/function_calls if they were stored separately
                # This prevents overwriting transcripts that were stored via store_complete_transcript
                # Only use call_log data if existing data is empty or missing
                existing_transcript = existing_record.get("transcript", [])
                existing_chat = existing_record.get("chat", [])
                existing_function_calls = existing_record.get("function_calls", [])
                existing_chars_used = existing_record.get("chars_used", 0)
                existing_conversation = existing_record.get("conversation", "")
                
                # CRITICAL FIX: Always preserve existing transcript if it exists and is non-empty
                # This prevents overwriting transcripts stored via store_complete_transcript
                # The webhook payload (call_log) may not include transcript, so we must preserve what's in MongoDB
                # 
                # Priority order:
                # 1. Existing transcript in MongoDB (highest priority - was stored separately)
                # 2. Transcript from webhook payload (fallback if MongoDB has none)
                # 3. Empty array (only if both are empty)
                if existing_transcript and len(existing_transcript) > 0:
                    call_details_doc["transcript"] = existing_transcript
                    logger.info(f"📊 Preserving existing transcript ({len(existing_transcript)} entries) for call: {call_id}")
                elif call_log.get("transcript") and len(call_log.get("transcript", [])) > 0:
                    # Only use call_log transcript if existing is empty and call_log has non-empty transcript
                    call_details_doc["transcript"] = call_log.get("transcript", [])
                    logger.info(f"📊 Using transcript from call_log ({len(call_log.get('transcript', []))} entries) for call: {call_id}")
                else:
                    # Keep existing empty array or set to empty if both are empty
                    # Don't overwrite existing transcript with empty array
                    if existing_transcript is not None:
                        call_details_doc["transcript"] = existing_transcript  # Preserve even if empty (might be in progress)
                    else:
                        call_details_doc["transcript"] = call_log.get("transcript", [])
                    logger.warning(f"⚠️ No non-empty transcript found in existing record or call_log for call: {call_id}")
                
                # Preserve existing chat if it exists and is non-empty
                if existing_chat and len(existing_chat) > 0:
                    call_details_doc["chat"] = existing_chat
                    logger.info(f"📊 Preserving existing chat ({len(existing_chat)} entries) for call: {call_id}")
                elif call_log.get("chat"):
                    call_details_doc["chat"] = call_log.get("chat", [])
                
                # Preserve existing function_calls if they exist and are non-empty
                if existing_function_calls and len(existing_function_calls) > 0:
                    call_details_doc["function_calls"] = existing_function_calls
                    logger.debug(f"📊 Preserving existing function_calls ({len(existing_function_calls)} entries) for call: {call_id}")
                elif call_log.get("function_calls"):
                    call_details_doc["function_calls"] = call_log.get("function_calls", [])
                
                # Preserve chars_used and conversation if they were set with transcript
                if existing_chars_used > 0:
                    call_details_doc["chars_used"] = existing_chars_used
                if existing_conversation:
                    call_details_doc["conversation"] = existing_conversation
                    call_details_doc["convo"] = existing_conversation
                
                # Preserve existing recording info if it was already set (from webhook or incremental updates)
                existing_recording = existing_record.get("recording")
                existing_recording_url = existing_record.get("recording_url")
                existing_recording_urls = existing_record.get("recording_urls", {})
                
                # Only update recording fields if they're not already set or if new data is more complete
                if existing_recording_url and not call_details_doc.get("recording_url"):
                    call_details_doc["recording_url"] = existing_recording_url
                if existing_recording is not None and call_details_doc.get("recording") is False:
                    # Preserve existing recording flag if it was True
                    call_details_doc["recording"] = existing_recording
                if existing_recording_urls and any(existing_recording_urls.values()):
                    # Merge recording_urls, preferring existing ones
                    merged_recording_urls = existing_recording_urls.copy()
                    new_recording_urls = call_details_doc.get("recording_urls", {})
                    for key, value in new_recording_urls.items():
                        if value:  # Only update if new value is not empty
                            merged_recording_urls[key] = value
                    call_details_doc["recording_urls"] = merged_recording_urls
                
                # Preserve existing latency_metrics if they were stored incrementally
                existing_latency_metrics = existing_record.get("latency_metrics", {})
                if existing_latency_metrics and call_details_doc.get("latency_metrics"):
                    # Merge latency metrics, preferring existing ones (they may be more up-to-date)
                    call_details_doc["latency_metrics"] = existing_latency_metrics
                
                # Preserve existing chars_used if it was stored incrementally
                existing_chars_used = existing_record.get("chars_used", 0)
                if existing_chars_used > 0:
                    call_details_doc["chars_used"] = existing_chars_used
                
                # Preserve existing cost data when final payload doesn't include it yet
                existing_cost_data = existing_record.get("cost_data", {})
                if existing_cost_data and not call_details_doc.get("cost_data"):
                    call_details_doc["cost_data"] = existing_cost_data
                existing_cost_webhook_results = existing_record.get("cost_webhook_results", {})
                if existing_cost_webhook_results and not call_details_doc.get("cost_webhook_results"):
                    call_details_doc["cost_webhook_results"] = existing_cost_webhook_results
                if existing_record.get("cost_webhooks_sent") is True:
                    call_details_doc["cost_webhooks_sent"] = True
                
                # Preserve voicemail=True once detected (never downgrade to False).
                if existing_record.get("is_voicemail") is True:
                    call_details_doc["is_voicemail"] = True
                
                # Preserve existing telephony_webhooks (they're stored separately by webhook handler)
                # Only merge if new ones are provided and not already present
                existing_telephony_webhooks = existing_record.get("telephony_webhooks", [])
                if existing_telephony_webhooks and len(existing_telephony_webhooks) > 0:
                    # Keep existing webhooks, only add new ones that aren't duplicates
                    if telephony_webhooks:
                        # Simple deduplication based on webhook_received_at or other unique fields
                        existing_webhook_timestamps = {w.get("webhook_received_at") for w in existing_telephony_webhooks if w.get("webhook_received_at")}
                        new_webhooks = [w for w in telephony_webhooks if w.get("webhook_received_at") not in existing_webhook_timestamps]
                        if new_webhooks:
                            call_details_doc["telephony_webhooks"] = existing_telephony_webhooks + new_webhooks
                        else:
                            call_details_doc["telephony_webhooks"] = existing_telephony_webhooks
                    else:
                        call_details_doc["telephony_webhooks"] = existing_telephony_webhooks
                
                try:
                    # CRITICAL: The call_details_doc already has the correct transcript/chat/function_calls
                    # set based on the preservation logic above (existing values are preserved)
                    # MongoDB $set will atomically update the document with these values
                    # Since store_complete_transcript is awaited before _store_call_details is called,
                    # the existing_transcript check above should always see the transcript if it was stored
                    #
                    # ADDITIONAL SAFEGUARD: Use conditional update to prevent overwriting non-empty transcripts
                    # This handles edge cases where MongoDB read might not see the transcript due to replication lag
                    update_operation = {"$set": call_details_doc}
                    
                    # If we have a non-empty transcript to preserve, add a condition to the update
                    # to ensure we don't accidentally overwrite it
                    if existing_transcript and len(existing_transcript) > 0:
                        # The call_details_doc already has existing_transcript set, so $set will preserve it
                        # But add extra logging to confirm
                        logger.debug(f"📊 Atomic update will preserve transcript ({len(existing_transcript)} entries) for call: {call_id}")
                    
                    result = self.calls_collection.update_one(
                        {"call_id": call_id},
                        update_operation
                    )
                    
                    if result.modified_count > 0:
                        logger.info(f"✅ Call details updated successfully for call: {call_id}")
                        logger.info(f"📊 Agent ID: {call_details_doc['agent_id']}")
                        logger.info(f"📊 Duration: {call_details_doc['duration']}s")
                        logger.info(f"📊 Transcript entries: {len(call_details_doc['transcript'])}")
                        if webhook_status_code is not None:
                            if webhook_status_code == -1:
                                logger.info(f"📊 Call logs webhook status code: {webhook_status_code} (webhook not sent - missing recordings)")
                            else:
                                logger.info(f"📊 Call logs webhook status code: {webhook_status_code}")
                        return True
                    else:
                        logger.warning(f"⚠️ Call details record exists but was not updated for call: {call_id}")
                        return True  # Still consider it success since record exists
                except DocumentTooLarge as e:
                    logger.error(f"❌ Document too large for call {call_id}: {e}")
                    # Try partial update with only essential fields
                    try:
                        partial_update = {
                            "call_status": call_details_doc.get("call_status"),
                            "duration": call_details_doc.get("duration"),
                            "call_logs_status_code": webhook_status_code,
                            "stored_at": call_details_doc.get("stored_at"),
                            "timestamp": call_details_doc.get("timestamp")
                        }
                        result = self.calls_collection.update_one(
                            {"call_id": call_id},
                            {"$set": partial_update}
                        )
                        logger.warning(f"⚠️ Stored partial update for call {call_id} due to document size limit (16MB). Full document too large.")
                        return True
                    except Exception as partial_err:
                        logger.error(f"❌ Failed partial update for call {call_id}: {partial_err}")
                        return False
            else:
                # Create new record if it doesn't exist (backward compatibility)
                call_details_doc["created_at"] = call_details_doc.get("timestamp")
                result = self.calls_collection.insert_one(call_details_doc)
                
                if result.inserted_id:
                    logger.info(f"✅ Call details stored successfully for call: {call_id} (new record)")
                    logger.info(f"📊 Document ID: {result.inserted_id}")
                    logger.info(f"📊 Agent ID: {call_details_doc['agent_id']}")
                    logger.info(f"📊 Duration: {call_details_doc['duration']}s")
                    logger.info(f"📊 Transcript entries: {len(call_details_doc['transcript'])}")
                    if webhook_status_code is not None:
                        if webhook_status_code == -1:
                            logger.info(f"📊 Call logs webhook status code: {webhook_status_code} (webhook not sent - missing recordings)")
                        else:
                            logger.info(f"📊 Call logs webhook status code: {webhook_status_code}")
                    return True
                else:
                    logger.error("❌ Failed to store call details - no document inserted")
                    return False
                
        except Exception as e:
            logger.error(f"❌ Error storing call details: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    async def store_call_details(
        self,
        agent_config: Dict[str, Any],
        call_log: Dict[str, Any],
        telephony_webhooks: Optional[List[Dict[str, Any]]] = None,
        webhook_status_code: Optional[int] = None,
    ) -> bool:
        """
        Store complete call details combining agent config and call logs.
        Uses asyncio.to_thread so MongoDB does not block the event loop (avoids voice breaks).
        """
        try:
            return await mongo_to_thread(
                self._store_call_details_sync,
                agent_config,
                call_log,
                telephony_webhooks,
                webhook_status_code,
                timeout=10.0
            )
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB timeout storing call details")
            return False
        except Exception as e:
            logger.error(f"❌ Error storing call details: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    async def get_call_by_id(self, call_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve call details by call ID.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This ensures call processing isn't delayed by MongoDB queries.
        
        Args:
            call_id: The call ID to search for
            
        Returns:
            Call details document or None if not found
        """
        try:
            # Check connection status (non-blocking check)
            if not self.is_connected():
                # Reconnect in thread to avoid blocking
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve call details - MongoDB not connected")
                    return None
            
            # Run blocking MongoDB operation in thread pool to avoid blocking event loop
            def _get_call_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.find_one({"call_id": call_id})
                if result:
                    # Convert ObjectId to string for JSON serialization
                    result["_id"] = str(result["_id"])
                return result
            
            # Run in thread pool with timeout to prevent blocking
            result = await mongo_to_thread(_get_call_sync, timeout=1.0)
            
            if result:
                logger.info(f"✅ Retrieved call details for: {call_id}")
                return result
            else:
                logger.info(f"📊 No call details found for: {call_id}")
                return None
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB query timeout for call_id {call_id}")
            return None
        except Exception as e:
            logger.error(f"❌ Error retrieving call details for {call_id}: {e}")
            return None
    
    async def get_calls_by_agent(self, agent_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieve calls by agent ID.
        
        Args:
            agent_id: The agent ID to search for
            limit: Maximum number of results to return
            
        Returns:
            List of call details documents
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve calls - MongoDB not connected")
                    return []
            
            cursor = self.calls_collection.find(
                {"agent_id": str(agent_id)}
            ).sort("timestamp", -1).limit(limit)
            
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            
            logger.info(f"✅ Retrieved {len(results)} calls for agent: {agent_id}")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error retrieving calls for agent {agent_id}: {e}")
            return []
    
    async def get_calls_by_phone(self, phone_number: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieve calls by phone number (from or to).
        
        Args:
            phone_number: The phone number to search for
            limit: Maximum number of results to return
            
        Returns:
            List of call details documents
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve calls - MongoDB not connected")
                    return []
            
            cursor = self.calls_collection.find({
                "$or": [
                    {"from_phone": phone_number},
                    {"to_phone": phone_number}
                ]
            }).sort("timestamp", -1).limit(limit)
            
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            
            logger.info(f"✅ Retrieved {len(results)} calls for phone: {phone_number}")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error retrieving calls for phone {phone_number}: {e}")
            return []
    
    async def get_recent_calls(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Retrieve recent calls.
        
        Args:
            limit: Maximum number of results to return
            
        Returns:
            List of recent call details documents
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve recent calls - MongoDB not connected")
                    return []
            
            cursor = self.calls_collection.find().sort("timestamp", -1).limit(limit)
            
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            
            logger.info(f"✅ Retrieved {len(results)} recent calls")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error retrieving recent calls: {e}")
            return []
    
    async def get_call_statistics(self) -> Dict[str, Any]:
        """
        Get call statistics from the database.
        
        Returns:
            Dictionary containing call statistics
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve statistics - MongoDB not connected")
                    return {}
            
            # Total calls
            total_calls = self.calls_collection.count_documents({})
            
            # Calls by status
            status_pipeline = [
                {"$group": {"_id": "$call_status", "count": {"$sum": 1}}}
            ]
            status_stats = list(self.calls_collection.aggregate(status_pipeline))
            
            # Calls by agent
            agent_pipeline = [
                {"$group": {"_id": "$agent_id", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
                {"$limit": 10}
            ]
            agent_stats = list(self.calls_collection.aggregate(agent_pipeline))
            
            # Average duration
            duration_pipeline = [
                {"$group": {"_id": None, "avg_duration": {"$avg": "$duration"}}}
            ]
            duration_result = list(self.calls_collection.aggregate(duration_pipeline))
            avg_duration = duration_result[0]["avg_duration"] if duration_result else 0
            
            # Recent activity (last 24 hours)
            from datetime import timedelta
            yesterday = datetime.now(timezone.utc) - timedelta(days=1)
            recent_calls = self.calls_collection.count_documents({
                "timestamp": {"$gte": yesterday.isoformat()}
            })
            
            stats = {
                "total_calls": total_calls,
                "status_breakdown": status_stats,
                "top_agents": agent_stats,
                "average_duration": round(avg_duration, 2),
                "recent_calls_24h": recent_calls,
                "generated_at": datetime.now(timezone.utc).isoformat()
            }
            
            logger.info(f"📊 Generated call statistics: {total_calls} total calls")
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error generating call statistics: {e}")
            return {}
    
    def close_connection(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("🔌 MongoDB connection closed")
    
    async def get_failed_call_logs(
        self, 
        limit: int = 100, 
        exclude_recent_minutes: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        phone_number: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve calls where webhook was not successfully sent (call_logs_status_code != 200).
        Returns calls in ascending order (oldest first) and excludes recent calls.
        Supports filtering by date range and phone number.
        
        Args:
            limit: Maximum number of results to return
            exclude_recent_minutes: Exclude calls from the last N minutes (default: 5)
            start_date: Optional ISO format date string for start date filter (e.g., "2024-01-01T00:00:00Z")
            end_date: Optional ISO format date string for end date filter (e.g., "2024-01-31T23:59:59Z")
            phone_number: Optional phone number to filter by (searches in from_phone and to_phone)
            
        Returns:
            List of call details documents with failed webhook status, sorted by timestamp ascending (oldest first)
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve failed calls - MongoDB not connected")
                    return []
            
            # Calculate cutoff time (exclude calls from last N minutes)
            from datetime import timedelta
            cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=exclude_recent_minutes)
            cutoff_time_str = cutoff_time.isoformat()
            
            logger.info(f"📅 Excluding calls from the last {exclude_recent_minutes} minutes (before {cutoff_time_str})")
            
            # Build query conditions
            query_conditions = [
                {
                    "$or": [
                        {"call_logs_status_code": {"$ne": 200}},
                        {"call_logs_status_code": None},
                        {"call_logs_status_code": {"$exists": False}}
                    ]
                },
                {
                    "timestamp": {"$lt": cutoff_time_str}
                }
            ]
            
            # Add date range filters if provided
            if start_date:
                query_conditions.append({"timestamp": {"$gte": start_date}})
                logger.info(f"📅 Filtering by start_date: {start_date}")
            
            if end_date:
                # If timestamp condition already exists, merge it
                timestamp_condition = query_conditions[-1] if query_conditions and "timestamp" in query_conditions[-1] else {}
                if "timestamp" in timestamp_condition:
                    timestamp_condition["timestamp"]["$lte"] = end_date
                else:
                    query_conditions.append({"timestamp": {"$lte": end_date}})
                logger.info(f"📅 Filtering by end_date: {end_date}")
            
            # Add phone number filter if provided
            if phone_number:
                # Normalize phone number (remove +, -, spaces for matching)
                normalized_phone = phone_number.replace("+", "").replace("-", "").replace(" ", "")
                query_conditions.append({
                    "$or": [
                        {"from_phone": {"$regex": normalized_phone, "$options": "i"}},
                        {"to_phone": {"$regex": normalized_phone, "$options": "i"}}
                    ]
                })
                logger.info(f"📞 Filtering by phone_number: {phone_number}")
            
            # Build final query
            query = {"$and": query_conditions}
            
            # Sort by timestamp in ASCENDING order (oldest first)
            cursor = self.calls_collection.find(query).sort("timestamp", 1).limit(limit)
            
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            
            filter_summary = f"status_code != 200, sorted oldest first, excluding last {exclude_recent_minutes} minutes"
            if start_date:
                filter_summary += f", start_date: {start_date}"
            if end_date:
                filter_summary += f", end_date: {end_date}"
            if phone_number:
                filter_summary += f", phone: {phone_number}"
            
            logger.info(f"✅ Retrieved {len(results)} failed call logs ({filter_summary})")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error retrieving failed call logs: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def _get_pending_logs_sync(self, query: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
        """
        Synchronous helper to run in thread pool. Performs MongoDB find + iteration
        so the event loop is not blocked (avoids voice breaks during log retry).
        """
        if not self.is_connected():
            self._reconnect()
            if not self.is_connected():
                logger.error("❌ Cannot retrieve pending calls - MongoDB not connected")
                return []
        cursor = self.calls_collection.find(query).sort("timestamp", 1).limit(limit)
        results = []
        for doc in cursor:
            webhooks = doc.get("telephony_webhooks", [])
            if webhooks and isinstance(webhooks, list):
                latest_webhook = webhooks[-1]
                has_end_time = (
                    latest_webhook.get("end_time") or
                    latest_webhook.get("EndTime") or
                    latest_webhook.get("endTime")
                )
                if has_end_time:
                    doc["_id"] = str(doc["_id"])
                    results.append(doc)
        return results
    
    async def get_calls_with_pending_logs(
        self,
        limit: int = 100,
        min_age_minutes: int = 5,
        max_age_hours: int = 24,
        initiated_min_age_minutes: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve calls that have webhook data but logs haven't been sent.
        
        CRITICAL: Uses asyncio.to_thread for MongoDB operations so the event loop
        is not blocked (prevents voice breaks in active calls during log retry).
        
        Criteria:
        - Has telephony_webhooks with end_time (call has ended)
        - call_logs_status_code != 200 (or missing) - logs not sent yet
        - Call is between min_age_minutes and max_age_hours old
        - call_status is NOT "initiated" (excludes ongoing calls), OR
        - call_status IS "initiated" but older than initiated_min_age_minutes (10 minutes default)
        - Not currently being processed by another container
        
        Note: Retries ANY call with call_logs_status_code != 200, including "agent ended",
        "ANSWER", "FAILED", etc. For "initiated" calls, only retries if older than 10 minutes.
        
        Args:
            limit: Maximum number of calls to return
            min_age_minutes: Minimum age in minutes (exclude very recent calls)
            max_age_hours: Maximum age in hours (don't process very old calls)
            initiated_min_age_minutes: Minimum age for "initiated" calls to be retried (default: 10 minutes)
            
        Returns:
            List of call details documents
        """
        try:
            from datetime import timedelta
            now = datetime.now(timezone.utc)
            min_cutoff = now - timedelta(minutes=min_age_minutes)
            max_cutoff = now - timedelta(hours=max_age_hours)
            initiated_cutoff = now - timedelta(minutes=initiated_min_age_minutes)
            initiated_cutoff_str = initiated_cutoff.isoformat()
            stale_lock_cutoff = now - timedelta(minutes=5)
            stale_lock_cutoff_str = stale_lock_cutoff.isoformat()
            
            query = {
                "$and": [
                    {"telephony_webhooks": {"$exists": True, "$ne": [], "$type": "array"}},
                    {
                        "$or": [
                            {"call_logs_status_code": {"$ne": 200}},
                            {"call_logs_status_code": None},
                            {"call_logs_status_code": {"$exists": False}}
                        ]
                    },
                    {
                        "$or": [
                            {
                                "$and": [
                                    {"call_status": {"$ne": "initiated"}},
                                    {"timestamp": {"$gte": max_cutoff.isoformat(), "$lt": min_cutoff.isoformat()}}
                                ]
                            },
                            {
                                "$and": [
                                    {"call_status": "initiated"},
                                    {"timestamp": {"$gte": max_cutoff.isoformat(), "$lt": initiated_cutoff_str}}
                                ]
                            }
                        ]
                    },
                    {
                        "$or": [
                            {"log_retry_processing": {"$exists": False}},
                            {"log_retry_processing.started_at": {"$lt": stale_lock_cutoff_str}},
                            {"log_retry_processing": None}
                        ]
                    }
                ]
            }
            
            results = await mongo_to_thread(self._get_pending_logs_sync, query, limit, timeout=5.0)
            
            logger.info(f"✅ Found {len(results)} calls with pending logs (age: {min_age_minutes}m-{max_age_hours}h, 'initiated' calls older than {initiated_min_age_minutes}m)")
            return results
            
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB query timeout in get_calls_with_pending_logs")
            return []
        except Exception as e:
            logger.error(f"❌ Error retrieving pending calls: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    async def claim_call_for_retry(self, call_id: str, container_id: str) -> bool:
        """
        Atomically claim a call for retry processing to prevent multiple containers from processing the same call.
        
        Uses MongoDB's findOneAndUpdate with atomic operation to ensure only one container can claim a call.
        If another container already claimed it, this returns False.
        
        Args:
            call_id: The call ID to claim
            container_id: Unique identifier for this container (e.g., hostname or container ID)
            
        Returns:
            True if successfully claimed, False if already claimed by another container
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot claim call - MongoDB not connected")
                    return False
            
            # Use findOneAndUpdate with atomic operation
            # Only update if log_retry_processing doesn't exist or is stale (older than 5 minutes)
            from datetime import timedelta
            stale_lock_cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
            stale_lock_cutoff_str = stale_lock_cutoff.isoformat()
            
            def _claim_call_sync():
                """Synchronous helper to claim call atomically."""
                result = self.calls_collection.find_one_and_update(
                    {
                        "$and": [
                            {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                            {
                                "$or": [
                                    {"log_retry_processing": {"$exists": False}},
                                    {"log_retry_processing.started_at": {"$lt": stale_lock_cutoff_str}},
                                    {"log_retry_processing": None}
                                ]
                            },
                        ]
                    },
                    {
                        "$set": {
                            "log_retry_processing": {
                                "container_id": container_id,
                                "started_at": datetime.now(timezone.utc).isoformat()
                            }
                        }
                    },
                    return_document=True  # Return the updated document
                )
                return result is not None
            
            success = await mongo_to_thread(_claim_call_sync, timeout=2.0)
            
            if success:
                logger.debug(f"✅ Claimed call {call_id} for retry processing (container: {container_id})")
            else:
                logger.debug(f"⚠️ Call {call_id} already claimed by another container")
            
            return success
            
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout while claiming call {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error claiming call {call_id} for retry: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    async def release_call_retry_lock(self, call_id: str, container_id: str) -> bool:
        """
        Release the retry processing lock for a call.
        Only releases if this container owns the lock.
        
        Args:
            call_id: The call ID to release
            container_id: Container ID that should own the lock
            
        Returns:
            True if released successfully, False otherwise
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    return False
            
            def _release_lock_sync():
                """Synchronous helper to release lock."""
                result = self.calls_collection.update_one(
                    {
                        "$or": [{"call_id": call_id}, {"session_id": call_id}],
                        "log_retry_processing.container_id": container_id
                    },
                    {
                        "$unset": {"log_retry_processing": ""}
                    }
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_release_lock_sync, timeout=1.0)
            
            if success:
                logger.debug(f"✅ Released retry lock for call {call_id}")
            
            return success
            
        except Exception as e:
            logger.debug(f"⚠️ Error releasing retry lock for call {call_id}: {e}")
            return False
    
    async def update_call_log_status_code(self, call_id: str, status_code: int) -> bool:
        """
        Update call_logs_status_code for a specific call.
        If status_code is 200 (success), also clears the retry processing lock.
        
        Args:
            call_id: The call ID to update
            status_code: The new status code to set
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot update status code - MongoDB not connected")
                    return False
            
            # If status is 200 (success), also clear the retry processing lock
            update_op = {"$set": {"call_logs_status_code": status_code}}
            if status_code == 200:
                update_op["$unset"] = {"log_retry_processing": ""}
            
            def _update_status_sync():
                """Synchronous helper to update status code."""
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    update_op
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_status_sync, timeout=2.0)
            
            if success:
                logger.info(f"✅ Updated call_logs_status_code to {status_code} for call: {call_id}")
                if status_code == 200:
                    logger.debug(f"✅ Cleared retry processing lock for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating call_logs_status_code for call_id {call_id}: {e}")
            return False
                
        except Exception as e:
            logger.error(f"❌ Error updating status code for call {call_id}: {e}")
            return False
    
    async def store_telephony_webhook(self, linkedid: str, webhook_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Store telephony webhook data in MongoDB by Linkedid (session_id).
        This allows any container to store webhook data, and the call handler container can retrieve it.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This ensures webhook storage doesn't delay call processing or affect call quality.
        
        Args:
            linkedid: The SAN Linkedid (session_id) to match the call record
            webhook_data: The webhook payload data to store
            
        Returns:
            The updated call record with call_id, or None if not found
        """
        try:
            # Check connection status (non-blocking check)
            if not self.is_connected():
                # Reconnect in thread to avoid blocking
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot store webhook - MongoDB not connected")
                    return None
            
            # Run blocking MongoDB operations in thread pool to avoid blocking event loop
            # This is critical for call quality - webhook storage must not delay call processing
            def _store_webhook_sync():
                """Synchronous helper function to run in thread pool."""
                # Find call record by session_id (Linkedid)
                call_record = self.calls_collection.find_one({"session_id": linkedid})
                
                if not call_record:
                    logger.warning(f"⚠️ Webhook storage: No call record found in MongoDB for session_id: {linkedid}")
                    logger.debug(f"📊 MongoDB connection: {self.mongo_url}, Database: {self.database_name}")
                    return None
                
                logger.debug(f"📡 Webhook storage: Found call record for session_id: {linkedid}, call_id: {call_record.get('call_id')}")
                
                # Add timestamp to webhook data
                webhook_data_with_timestamp = webhook_data.copy()
                webhook_data_with_timestamp["webhook_received_at"] = datetime.now(timezone.utc).isoformat()
                webhook_received_ist = get_ist_timestamp()
                
                # Append webhook to telephony_webhooks array
                result = self.calls_collection.update_one(
                    {"session_id": linkedid},
                    {
                        "$push": {"telephony_webhooks": webhook_data_with_timestamp},
                        "$set": {
                            "last_webhook_received_at": datetime.now(timezone.utc).isoformat(),
                            "time_record.webhook_received": webhook_received_ist
                        }
                    }
                )
                
                logger.debug(f"📊 Webhook storage: Update result - matched: {result.matched_count}, modified: {result.modified_count}")
                
                if result.modified_count > 0:
                    # Return the updated call record
                    updated_record = self.calls_collection.find_one({"session_id": linkedid})
                    if updated_record:
                        # Convert ObjectId to string for JSON serialization
                        updated_record["_id"] = str(updated_record["_id"])
                        webhook_count = len(updated_record.get("telephony_webhooks", []))
                        logger.debug(f"📊 Webhook storage: Successfully stored webhook. Total webhooks in record: {webhook_count}")
                        return updated_record
                else:
                    logger.warning(f"⚠️ Webhook storage: Update did not modify any documents for session_id: {linkedid} (matched: {result.matched_count}, modified: {result.modified_count})")
                
                return None
            
            # Run in thread pool with timeout to prevent blocking
            updated_record = await mongo_to_thread(_store_webhook_sync, timeout=2.0)
            
            if updated_record:
                webhook_count = len(updated_record.get("telephony_webhooks", []))
                logger.info(f"✅ Stored telephony webhook for Linkedid: {linkedid} (total webhooks: {webhook_count})")
                return updated_record
            else:
                logger.warning(f"⚠️ No call record found or webhook not stored for Linkedid (session_id): {linkedid}")
                collection_name = self.calls_collection.name if self.calls_collection is not None else 'None'
                logger.debug(f"📊 MongoDB connection: {self.mongo_url}, Database: {self.database_name}, Collection: {collection_name}")
                return None
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for Linkedid {linkedid} - webhook storage may have failed")
            return None
        except Exception as e:
            logger.error(f"❌ Error storing telephony webhook for Linkedid {linkedid}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    async def get_call_by_session_id(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve call details by session_id (Linkedid).
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This ensures call processing isn't delayed by MongoDB queries.
        
        Args:
            session_id: The session_id (SAN Linkedid) to search for
            
        Returns:
            Call details document or None if not found
        """
        try:
            # Check connection status (non-blocking check)
            if not self.is_connected():
                # Reconnect in thread to avoid blocking
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve call details - MongoDB not connected")
                    return None
            
            # Run blocking MongoDB operation in thread pool to avoid blocking event loop
            def _get_call_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.find_one({"session_id": session_id})
                if result:
                    # Convert ObjectId to string for JSON serialization
                    result["_id"] = str(result["_id"])
                return result
            
            # Run in thread pool with timeout to prevent blocking
            result = await mongo_to_thread(_get_call_sync, timeout=1.0)
            
            if result:
                logger.debug(f"✅ Retrieved call details for session_id: {session_id}")
                return result
            else:
                logger.debug(f"📊 No call details found for session_id: {session_id}")
                return None
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB query timeout for session_id {session_id}")
            return None
        except Exception as e:
            logger.error(f"❌ Error retrieving call details for session_id {session_id}: {e}")
            return None
    
    async def set_websocket_connected(self, session_id: str, connected: bool = True) -> bool:
        """
        Set websocket_connected flag in MongoDB call record.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This ensures websocket connection isn't delayed by MongoDB operations, maintaining call quality.
        
        Args:
            session_id: The session_id (SAN Linkedid) to match the call record
            connected: Whether websocket is connected (default: True)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            # Check connection status (non-blocking check)
            if not self.is_connected():
                # Reconnect in thread to avoid blocking
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update websocket_connected - MongoDB not connected")
                    return False
            
            # Run blocking MongoDB operation in thread pool to avoid blocking event loop
            # This is critical - websocket connection must not be delayed
            def _set_websocket_flag_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"session_id": session_id},
                    {
                        "$set": {
                            "websocket_connected": connected,
                            "websocket_connected_at": datetime.now(timezone.utc).isoformat() if connected else None,
                            "time_record.telephony_connected": get_ist_timestamp() if connected else None
                        }
                    }
                )
                return result.modified_count > 0
            
            # Run in thread pool with timeout to prevent blocking
            # Use very short timeout since this is critical path - fail fast if MongoDB is slow
            success = await mongo_to_thread(_set_websocket_flag_sync, timeout=1.0)
            
            if success:
                logger.info(f"✅ Set websocket_connected={connected} for session_id: {session_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for session_id: {session_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for session_id {session_id} - websocket_connected flag may not be set")
            return False
        except Exception as e:
            logger.error(f"❌ Error setting websocket_connected for session_id {session_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    async def update_time_record(
        self,
        *,
        event_key: str,
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
        timestamp_ist: Optional[str] = None
    ) -> bool:
        """Update `time_record.<event_key>` for a call record."""
        allowed_keys = {
            "config_received",
            "telephony_triggered",
            "telephony_connected",
            "webhook_received",
            "call_logs_send",
            "call_log_retry_send",
        }
        if event_key not in allowed_keys:
            logger.error(f"❌ Invalid time_record event_key: {event_key}")
            return False
        if not call_id and not session_id:
            logger.error("❌ update_time_record requires call_id or session_id")
            return False

        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update time_record - MongoDB not connected")
                    return False

            selector: Dict[str, Any] = {"call_id": call_id} if call_id else {"session_id": session_id}
            event_time = timestamp_ist or get_ist_timestamp()

            def _update_time_record_sync() -> bool:
                result = self.calls_collection.update_one(
                    selector,
                    {"$set": {f"time_record.{event_key}": event_time}}
                )
                return result.modified_count > 0

            success = await mongo_to_thread(_update_time_record_sync, timeout=1.5)
            if success:
                logger.info(
                    f"✅ Updated time_record.{event_key} for "
                    f"{'call_id' if call_id else 'session_id'}={call_id or session_id}"
                )
                return True
            logger.warning(
                f"⚠️ No call record updated for time_record.{event_key} "
                f"({'call_id' if call_id else 'session_id'}={call_id or session_id})"
            )
            return False
        except asyncio.TimeoutError:
            logger.warning(
                f"⚠️ MongoDB timeout updating time_record.{event_key} "
                f"({'call_id' if call_id else 'session_id'}={call_id or session_id})"
            )
            return False
        except Exception as e:
            logger.error(
                f"❌ Error updating time_record.{event_key} "
                f"({'call_id' if call_id else 'session_id'}={call_id or session_id}): {e}"
            )
            return False
    
    async def store_complete_transcript(self, call_id: str, transcript: List[Dict[str, Any]], chat: List[Dict[str, Any]] = None, chars_used: int = None) -> bool:
        """
        Store complete transcript and chat arrays in MongoDB call record.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This ensures call processing isn't delayed by MongoDB updates.
        
        Includes retry logic with exponential backoff to handle concurrent calls and MongoDB load.
        
        Args:
            call_id: The call ID to update
            transcript: Complete transcript array
            chat: Complete chat array (optional)
            chars_used: Total characters used (optional, will be calculated if not provided)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot store transcript - MongoDB not connected")
                    return False
            
            # CRITICAL: Validate transcript before processing
            # Filter out entries with empty text to ensure we're storing meaningful data
            valid_transcript = [entry for entry in transcript if entry.get("text", "").strip()] if transcript else []
            
            # Calculate chars_used if not provided (use valid transcript)
            if chars_used is None:
                chars_used = sum(len(entry.get("text", "")) for entry in valid_transcript)
            
            # Use valid_transcript for all operations
            transcript = valid_transcript
            
            def _store_transcript_sync():
                """Synchronous helper function to run in thread pool."""
                # Format conversation as readable text from transcript
                conversation_lines = []
                if transcript:
                    for entry in transcript:
                        speaker = entry.get("speaker", "Unknown")
                        text = entry.get("text", "").strip()
                        if text:  # Only add non-empty entries
                            # Format: "Speaker: text"
                            conversation_lines.append(f"{speaker}: {text}")
                
                conversation = "\n".join(conversation_lines) if conversation_lines else ""
                
                update_fields = {
                    "transcript": transcript,
                    "chars_used": chars_used,
                    "conversation": conversation,
                    "convo": conversation  # Store as "convo" as well
                }
                if chat is not None:
                    update_fields["chat"] = chat
                
                result = self.calls_collection.update_one(
                    {"call_id": call_id},
                    {"$set": update_fields}
                )
                return result.modified_count > 0, result.matched_count > 0
            
            def _check_document_exists():
                """Check if document exists in MongoDB."""
                return self.calls_collection.count_documents({"call_id": call_id}, limit=1) > 0
            
            def _get_existing_transcript():
                """Get existing transcript from MongoDB document."""
                doc = self.calls_collection.find_one(
                    {"call_id": call_id},
                    {"transcript": 1, "chat": 1, "chars_used": 1, "conversation": 1}
                )
                if doc:
                    return {
                        "transcript": doc.get("transcript", []),
                        "chat": doc.get("chat", []),
                        "chars_used": doc.get("chars_used", 0),
                        "conversation": doc.get("conversation", "")
                    }
                return None
            
            # CRITICAL: Check if transcript is empty after filtering
            # If transcript is empty but document exists with a non-empty transcript, preserve the existing one
            transcript_is_empty = not transcript or len(transcript) == 0
            
            # Retry logic with exponential backoff to handle:
            # 1. Race conditions where document hasn't been created yet
            # 2. MongoDB timeouts under high load
            # 3. Temporary MongoDB connection issues
            max_retries = 5
            base_delay = 0.2  # Start with 200ms
            max_timeout = 5.0  # Increased timeout for high load scenarios
            
            for attempt in range(max_retries):
                try:
                    # Check if document exists before attempting update
                    # This helps avoid silent failures when document doesn't exist yet
                    doc_exists = await mongo_to_thread(_check_document_exists, timeout=1.0)
                    
                    if not doc_exists:
                        if attempt < max_retries - 1:
                            # Document doesn't exist yet, wait and retry
                            delay = base_delay * (2 ** attempt)
                            logger.debug(f"📝 Document not found for call_id {call_id}, waiting {delay}s before retry {attempt + 1}/{max_retries}")
                            await asyncio.sleep(delay)
                            continue
                        else:
                            # Last attempt, document still doesn't exist
                            # If transcript is empty, don't create document with empty transcript
                            if transcript_is_empty:
                                logger.warning(f"⚠️ Skipping empty transcript storage for call_id {call_id} - document does not exist and transcript is empty")
                                return False
                            logger.error(f"❌ Cannot store transcript for call_id {call_id} - document does not exist in MongoDB after {max_retries} attempts")
                            return False
                    
                    # CRITICAL SAFEGUARD: If transcript is empty, check if existing document has a non-empty transcript
                    # If so, preserve the existing transcript instead of overwriting with empty
                    if transcript_is_empty:
                        existing_data = await mongo_to_thread(_get_existing_transcript, timeout=1.0)
                        if existing_data and existing_data.get("transcript") and len(existing_data.get("transcript", [])) > 0:
                            existing_transcript = existing_data.get("transcript", [])
                            logger.warning(
                                f"⚠️ CRITICAL: Attempted to store empty transcript for call_id {call_id}, but existing transcript has {len(existing_transcript)} entries. "
                                f"Preserving existing transcript to prevent data loss."
                            )
                            # Don't overwrite - return True to indicate "success" (we preserved the data)
                            return True
                        elif existing_data:
                            # Document exists but transcript is also empty - this is fine, just log it
                            logger.debug(f"📝 Transcript is empty for call_id {call_id}, document also has empty transcript - no update needed")
                            return True
                        else:
                            # Couldn't read existing data, but document exists - skip storing empty transcript
                            logger.warning(f"⚠️ Skipping empty transcript storage for call_id {call_id} - could not verify existing transcript")
                            return False
                    
                    # Document exists, attempt to update with increased timeout
                    timeout = min(max_timeout, 2.0 + (attempt * 0.5))  # Increase timeout with retries
                    success, matched = await mongo_to_thread(_store_transcript_sync, timeout=timeout)
                    
                    if success:
                        logger.info(f"✅ Stored complete transcript ({len(transcript)} entries) for call: {call_id} (attempt {attempt + 1})")
                        return True
                    elif matched:
                        # Document was matched but not modified (no change)
                        logger.debug(f"📝 Transcript for call_id {call_id} unchanged, document already up to date")
                        return True
                    else:
                        # Document was not matched (shouldn't happen if we checked existence)
                        if attempt < max_retries - 1:
                            delay = base_delay * (2 ** attempt)
                            logger.warning(f"⚠️ Document not matched for call_id {call_id}, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                            await asyncio.sleep(delay)
                            continue
                        else:
                            logger.error(f"❌ Failed to update transcript for call_id {call_id} - document not matched after {max_retries} attempts")
                            return False
                            
                except asyncio.TimeoutError:
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        logger.error(f"❌ MongoDB operation timeout for call_id {call_id} after {max_retries} attempts - transcript may not be stored")
                        return False
                except Exception as e:
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(f"⚠️ Error storing transcript for call_id {call_id}, retrying in {delay}s (attempt {attempt + 1}/{max_retries}): {e}")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        logger.error(f"❌ Error storing transcript for call_id {call_id} after {max_retries} attempts: {e}")
                        import traceback
                        logger.debug(traceback.format_exc())
                        return False
            
            # Should never reach here, but just in case
            logger.error(f"❌ Failed to store transcript for call_id {call_id} after {max_retries} attempts")
            return False
                
        except Exception as e:
            logger.error(f"❌ Unexpected error storing transcript for call_id {call_id}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False
    
    async def update_call_status(self, call_id: str, status: str, delay: float = 0.2) -> bool:
        """
        Update call status in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        
        Args:
            call_id: The call ID to update
            status: New call status
            delay: Optional delay before operation (to stagger concurrent updates)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update call status - MongoDB not connected")
                    return False
            
            # Add small delay to stagger operations and avoid overwhelming MongoDB at call start
            if delay > 0:
                await asyncio.sleep(delay)
            
            def _update_status_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": {"call_status": status}}
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_status_sync, timeout=2.0)
            
            if success:
                logger.debug(f"✅ Updated call status to {status} for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating call status for call_id {call_id}: {e}")
            return False

    async def update_call_times(
        self,
        call_id: str,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
    ) -> bool:
        """Persist top-level IST ``start_time`` / ``end_time`` on the call doc.

        ``start_time`` is the call's answer time and ``end_time`` is the hangup
        time. Both are stored as IST ISO-8601 strings (``+05:30``) so the cost
        webhook resend job can filter "completed >= N minutes ago" directly on
        ``end_time``. Accepts timezone-aware datetimes (converted to IST) or
        pre-formatted ISO strings (stored as-is). Only the provided field(s)
        are written, so this is safe to call incrementally (start at answer,
        end at hangup).
        """
        def _to_ist_iso(value: Any) -> Optional[str]:
            if value is None:
                return None
            if isinstance(value, str):
                return value
            try:
                dt = value
                if dt.tzinfo is None:
                    # In-memory datetimes (start/answer/end) are UTC.
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(IST_TIMEZONE).isoformat()
            except Exception:
                return None

        update_fields: Dict[str, Any] = {}
        start_iso = _to_ist_iso(start_time)
        end_iso = _to_ist_iso(end_time)
        if start_iso is not None:
            update_fields["start_time"] = start_iso
        if end_iso is not None:
            update_fields["end_time"] = end_iso
        if not update_fields:
            return False

        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.debug("⚠️ Cannot update call times — MongoDB not connected")
                    return False

            def _update_times_sync():
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": update_fields},
                )
                return result.modified_count > 0

            success = await mongo_to_thread(_update_times_sync, timeout=2.0)
            if success:
                logger.debug(f"✅ Updated call times {list(update_fields)} for call: {call_id}")
            return success
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB timeout updating call times for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating call times for call_id {call_id}: {e}")
            return False

    async def update_lifecycle_status(self, call_id: str, lifecycle_status: str, delay: float = 0.2) -> bool:
        """Update the ``lifecycle_status`` sidecar field in MongoDB.

        This is INDEPENDENT of ``call_status`` (which stores the terminal
        disposition: user-ended / agent-ended / noanswer / etc.). The
        ``lifecycle_status`` field stores the 4-stage lifecycle state
        (initiated / running / finalizing / terminal mirror) used by the
        metrics dashboard's stage breakdown.

        Args:
            call_id: The call ID to update.
            lifecycle_status: New lifecycle stage string.
            delay: Optional delay before operation (to stagger concurrent updates).

        Returns:
            True if updated successfully, False otherwise.
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.debug("⚠️ Cannot update lifecycle_status — MongoDB not connected")
                    return False

            if delay > 0:
                await asyncio.sleep(delay)

            def _update_lifecycle_sync():
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": {"lifecycle_status": lifecycle_status}}
                )
                return result.modified_count > 0

            success = await mongo_to_thread(_update_lifecycle_sync, timeout=2.0)
            if success:
                logger.debug(f"✅ Updated lifecycle_status to {lifecycle_status} for call: {call_id}")
                return True
            # Not logging a warning here — ``lifecycle_status`` updates fire on
            # every transition (initiated → running → finalizing → terminal)
            # and a "no document updated" result is common on the very first
            # transition if the record hasn't been created yet by a concurrent
            # writer. Silently tolerate and move on.
            return False

        except asyncio.TimeoutError:
            logger.debug(f"⚠️ MongoDB timeout on update_lifecycle_status for {call_id}")
            return False
        except Exception as e:
            logger.debug(f"⚠️ update_lifecycle_status error for {call_id}: {e}")
            return False

    async def update_duration(self, call_id: str, duration: int) -> bool:
        """
        Update call duration in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        
        Args:
            call_id: The call ID to update
            duration: Call duration in seconds
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update duration - MongoDB not connected")
                    return False
            
            def _update_duration_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": {"duration": duration}}
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_duration_sync, timeout=1.0)
            
            if success:
                logger.debug(f"✅ Updated duration to {duration}s for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating duration for call_id {call_id}: {e}")
            return False
    
    async def update_recording_info(self, call_id: str, recording: bool = None, recording_url: str = None, recording_urls: Dict[str, str] = None) -> bool:
        """
        Update recording information in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        
        Args:
            call_id: The call ID to update
            recording: Whether recording is enabled
            recording_url: Main recording URL
            recording_urls: Dict of recording URLs by type (mixed, human, assistant)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update recording info - MongoDB not connected")
                    return False
            
            def _update_recording_sync():
                """Synchronous helper function to run in thread pool."""
                update_fields = {}
                if recording is not None:
                    update_fields["recording"] = recording
                if recording_url is not None:
                    update_fields["recording_url"] = recording_url
                if recording_urls is not None and isinstance(recording_urls, dict):
                    for key, url in recording_urls.items():
                        if key and url is not None and str(url).strip():
                            update_fields[f"recording_urls.{key}"] = url
                elif recording_urls is not None:
                    update_fields["recording_urls"] = recording_urls
                
                if not update_fields:
                    return False
                
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": update_fields}
                )
                return result.modified_count > 0
            
            success = await asyncio.wait_for(
                mongo_to_thread(_update_recording_sync, timeout=1.0),
                timeout=1.0
            )
            
            if success:
                logger.debug(f"✅ Updated recording info for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating recording info for call_id {call_id}: {e}")
            return False
    
    async def update_latency_metrics(self, call_id: str, latency_metrics: Dict[str, Any], delay: float = 0.5) -> bool:
        """
        Update latency metrics in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        Debounced to avoid overwhelming MongoDB with frequent updates.
        
        Args:
            call_id: The call ID to update
            latency_metrics: Dict with latency metrics (average_ttfb, ttfb_count, etc.)
            delay: Optional delay before operation (to debounce rapid updates)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update latency metrics - MongoDB not connected")
                    return False
            
            # Add delay to debounce rapid latency metric updates
            # This prevents overwhelming MongoDB when TTFB is recorded frequently
            if delay > 0:
                await asyncio.sleep(delay)
            
            def _update_latency_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"call_id": call_id},
                    {"$set": {"latency_metrics": latency_metrics}}
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_latency_sync, timeout=2.0)
            
            if success:
                logger.debug(f"✅ Updated latency metrics for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating latency metrics for call_id {call_id}: {e}")
            return False
    
    async def update_chars_used(self, call_id: str, chars_used: int) -> bool:
        """
        Update characters used count in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        
        Args:
            call_id: The call ID to update
            chars_used: Total characters used in the call
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update chars_used - MongoDB not connected")
                    return False
            
            def _update_chars_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": {"chars_used": chars_used}}
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_chars_sync, timeout=1.0)
            
            if success:
                logger.debug(f"✅ Updated chars_used to {chars_used} for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating chars_used for call_id {call_id}: {e}")
            return False
    
    async def update_final_call_log(self, call_id: str, final_call_log: Dict[str, Any]) -> bool:
        """
        Update final call log JSON in MongoDB.
        
        CRITICAL: Uses asyncio.to_thread to make blocking MongoDB operations non-blocking.
        This stores the complete webhook payload immediately after it's prepared.
        
        Args:
            call_id: The call ID to update
            final_call_log: The complete webhook payload (final call log JSON)
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update final_call_log - MongoDB not connected")
                    return False
            
            def _update_final_call_log_sync():
                """Synchronous helper function to run in thread pool."""
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {"$set": {"final_call_log": final_call_log}}
                )
                return result.modified_count > 0
            
            success = await mongo_to_thread(_update_final_call_log_sync, timeout=2.0)
            
            if success:
                logger.info(f"✅ Updated final_call_log for call: {call_id}")
                return True
            else:
                logger.warning(f"⚠️ No document updated for call_id: {call_id}")
                return False
                
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating final_call_log for call_id {call_id}: {e}")
            return False

    async def update_cost_data(self, call_id: str, cost_data: Dict[str, Any]) -> bool:
        """
        Incrementally update cost_data in MongoDB call record.
        """
        try:
            if not call_id or not isinstance(cost_data, dict):
                return False

            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update cost_data - MongoDB not connected")
                    return False

            def _merge_cost_data_max(incoming: Dict[str, Any], existing: Dict[str, Any]) -> Dict[str, Any]:
                """Return incoming cost_data with every usage metric raised to the
                max of incoming vs. stored, so a writer with stale/partial totals
                can never downgrade an authoritative value. Provider/model from
                incoming are kept; filled from existing only where missing."""
                if not isinstance(existing, dict) or not existing:
                    return incoming
                merged = {k: dict(v) if isinstance(v, dict) else v for k, v in incoming.items()}
                in_stt, ex_stt = merged.get("stt") or {}, existing.get("stt") or {}
                in_llm, ex_llm = merged.get("llm") or {}, existing.get("llm") or {}
                in_tts, ex_tts = merged.get("tts") or {}, existing.get("tts") or {}

                def _max_num(a, b):
                    return max(float(a or 0), float(b or 0))

                def _max_int(a, b):
                    return int(max(int(a or 0), int(b or 0)))

                if isinstance(merged.get("stt"), dict):
                    merged["stt"]["duration_seconds"] = _max_num(in_stt.get("duration_seconds"), ex_stt.get("duration_seconds"))
                    merged["stt"]["duration_minutes"] = merged["stt"]["duration_seconds"] / 60.0 if merged["stt"]["duration_seconds"] > 0 else 0.0
                    merged["stt"].setdefault("provider", ex_stt.get("provider"))
                    merged["stt"].setdefault("model", ex_stt.get("model"))
                if isinstance(merged.get("llm"), dict):
                    merged["llm"]["input_tokens"] = _max_int(in_llm.get("input_tokens"), ex_llm.get("input_tokens"))
                    merged["llm"]["cache_input_tokens"] = _max_int(in_llm.get("cache_input_tokens"), ex_llm.get("cache_input_tokens"))
                    merged["llm"]["output_tokens"] = _max_int(in_llm.get("output_tokens"), ex_llm.get("output_tokens"))
                    merged["llm"].setdefault("provider", ex_llm.get("provider"))
                    merged["llm"].setdefault("model", ex_llm.get("model"))
                if isinstance(merged.get("tts"), dict):
                    merged["tts"]["characters"] = _max_int(in_tts.get("characters"), ex_tts.get("characters"))
                    merged["tts"].setdefault("provider", ex_tts.get("provider"))
                    merged["tts"].setdefault("model", ex_tts.get("model"))
                return merged

            def _update_cost_sync():
                selector = {"$or": [{"call_id": call_id}, {"session_id": call_id}]}
                # Never downgrade stored usage: raise each metric to the max of
                # the incoming value and what's already persisted. Protects the
                # authoritative incremental value from racing/recovery writers
                # whose in-memory totals are stale or partial.
                existing = self.calls_collection.find_one(selector, {"cost_data": 1})
                final_cost_data = _merge_cost_data_max(
                    cost_data, (existing or {}).get("cost_data") or {}
                )
                result = self.calls_collection.update_one(
                    selector,
                    {
                        "$set": {
                            "cost_data": final_cost_data,
                            "cost_data_updated_at": datetime.now(timezone.utc).isoformat(),
                        }
                    },
                )
                return result.modified_count > 0

            success = await mongo_to_thread(_update_cost_sync, timeout=2.0)
            if success:
                logger.debug(f"✅ Updated incremental cost_data for call: {call_id}")
            else:
                logger.debug(f"⚠️ No document updated for incremental cost_data call_id: {call_id}")
            return success
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for cost_data call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating cost_data for call_id {call_id}: {e}")
            return False

    async def update_cost_webhook_results(
        self,
        *,
        call_id: str,
        webhook_results: Dict[str, Any],
        all_sent: bool,
    ) -> bool:
        """Persist cost webhook delivery results into calls collection."""
        try:
            if not call_id or not isinstance(webhook_results, dict):
                return False
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update cost webhook results - MongoDB not connected")
                    return False

            def _update_cost_webhook_results_sync():
                result = self.calls_collection.update_one(
                    {"$or": [{"call_id": call_id}, {"session_id": call_id}]},
                    {
                        "$set": {
                            "cost_webhook_results": webhook_results,
                            "cost_webhooks_sent": bool(all_sent),
                            "cost_webhook_updated_at": datetime.now(timezone.utc).isoformat(),
                        }
                    },
                )
                return result.modified_count > 0

            return await mongo_to_thread(_update_cost_webhook_results_sync, timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning(f"⚠️ MongoDB operation timeout for cost webhook results call_id {call_id}")
            return False
        except Exception as e:
            logger.error(f"❌ Error updating cost webhook results for call_id {call_id}: {e}")
            return False

    async def update_voicemail_flag(
        self,
        *,
        is_voicemail: bool,
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """Persist voicemail detection status for a call."""
        try:
            if not call_id and not session_id:
                return False
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    logger.error("❌ Cannot update voicemail flag - MongoDB not connected")
                    return False

            selector: Dict[str, Any] = (
                {"$or": [{"call_id": call_id}, {"session_id": session_id}]}
                if call_id and session_id
                else ({"call_id": call_id} if call_id else {"session_id": session_id})
            )

            def _update_voicemail_sync() -> bool:
                # Never downgrade True -> False to avoid losing detection across runners.
                update_filter: Dict[str, Any] = selector.copy()
                if is_voicemail is False:
                    update_filter["is_voicemail"] = {"$ne": True}
                result = self.calls_collection.update_one(
                    update_filter,
                    {
                        "$set": {
                            "is_voicemail": bool(is_voicemail),
                            "is_voicemail_updated_at": datetime.now(timezone.utc).isoformat(),
                        }
                    },
                )
                return result.modified_count > 0

            return await mongo_to_thread(_update_voicemail_sync, timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning(
                f"⚠️ MongoDB operation timeout for voicemail flag "
                f"(call_id={call_id}, session_id={session_id})"
            )
            return False
        except Exception as e:
            logger.error(
                f"❌ Error updating voicemail flag "
                f"(call_id={call_id}, session_id={session_id}): {e}"
            )
            return False

    async def claim_final_log_processing(
        self,
        *,
        owner_id: str,
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
        stale_after_seconds: int = 180,
    ) -> bool:
        """
        Atomically claim final-log processing for a call across containers.
        """
        try:
            if not owner_id:
                return False
            if not call_id and not session_id:
                return False
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    return False

            from datetime import timedelta
            stale_cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)
            stale_cutoff_str = stale_cutoff.isoformat()
            selector: Dict[str, Any] = (
                {"$or": [{"call_id": call_id}, {"session_id": session_id}]}
                if call_id and session_id
                else ({"call_id": call_id} if call_id else {"session_id": session_id})
            )

            def _claim_sync() -> bool:
                status_not_sent_filter: Dict[str, Any] = {
                    "$or": [
                        {"call_logs_status_code": {"$exists": False}},
                        {"call_logs_status_code": None},
                        {"call_logs_status_code": {"$ne": 200}},
                    ]
                }
                lock_available_filter: Dict[str, Any] = {
                    "$or": [
                        {"final_log_processing": {"$exists": False}},
                        {"final_log_processing": None},
                        {"final_log_processing.started_at": {"$lt": stale_cutoff_str}},
                    ]
                }
                result = self.calls_collection.find_one_and_update(
                    {
                        "$and": [
                            selector,
                            status_not_sent_filter,
                            lock_available_filter,
                        ]
                    },
                    {
                        "$set": {
                            "final_log_processing": {
                                "owner_id": owner_id,
                                "started_at": datetime.now(timezone.utc).isoformat(),
                            }
                        }
                    },
                    return_document=True,
                )
                return result is not None

            return await mongo_to_thread(_claim_sync, timeout=1.5)
        except Exception:
            return False

    async def release_final_log_processing(
        self,
        *,
        owner_id: str,
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """Release final-log processing claim if owned by caller."""
        try:
            if not owner_id:
                return False
            if not call_id and not session_id:
                return False
            if not self.is_connected():
                await mongo_to_thread(self._reconnect, timeout=2.0)
                if not self.is_connected():
                    return False
            selector: Dict[str, Any] = (
                {"$or": [{"call_id": call_id}, {"session_id": session_id}]}
                if call_id and session_id
                else ({"call_id": call_id} if call_id else {"session_id": session_id})
            )

            def _release_sync() -> bool:
                result = self.calls_collection.update_one(
                    {
                        **selector,
                        "final_log_processing.owner_id": owner_id,
                    },
                    {"$unset": {"final_log_processing": ""}},
                )
                return result.modified_count > 0

            return await mongo_to_thread(_release_sync, timeout=1.5)
        except Exception:
            return False
    
    def __del__(self):
        """Cleanup on object destruction."""
        self.close_connection()


# Global instance for easy access
call_details_service = CallDetailsService()


# Convenience functions for easy usage
async def store_call_details(agent_config: Dict[str, Any], call_log: Dict[str, Any], telephony_webhooks: Optional[List[Dict[str, Any]]] = None, webhook_status_code: Optional[int] = None) -> bool:
    """Store call details using the global service instance."""
    return await call_details_service.store_call_details(agent_config, call_log, telephony_webhooks=telephony_webhooks, webhook_status_code=webhook_status_code)


async def get_call_by_id(call_id: str) -> Optional[Dict[str, Any]]:
    """Get call details by ID using the global service instance."""
    return await call_details_service.get_call_by_id(call_id)


async def get_calls_by_agent(agent_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get calls by agent ID using the global service instance."""
    return await call_details_service.get_calls_by_agent(agent_id, limit)


async def get_calls_by_phone(phone_number: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get calls by phone number using the global service instance."""
    return await call_details_service.get_calls_by_phone(phone_number, limit)


async def get_recent_calls(limit: int = 100) -> List[Dict[str, Any]]:
    """Get recent calls using the global service instance."""
    return await call_details_service.get_recent_calls(limit)


async def get_call_statistics() -> Dict[str, Any]:
    """Get call statistics using the global service instance."""
    return await call_details_service.get_call_statistics()


async def get_failed_call_logs(
    limit: int = 100, 
    exclude_recent_minutes: int = 5,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    phone_number: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Get failed call logs (status_code != 200) using the global service instance.
    
    Args:
        limit: Maximum number of results to return
        exclude_recent_minutes: Exclude calls from the last N minutes (default: 5)
        start_date: Optional ISO format date string for start date filter
        end_date: Optional ISO format date string for end date filter
        phone_number: Optional phone number to filter by
        
    Returns:
        List of failed call logs sorted by timestamp ascending (oldest first)
    """
    return await call_details_service.get_failed_call_logs(
        limit, 
        exclude_recent_minutes=exclude_recent_minutes,
        start_date=start_date,
        end_date=end_date,
        phone_number=phone_number
    )


async def update_call_log_status_code(call_id: str, status_code: int) -> bool:
    """Update call_logs_status_code using the global service instance."""
    return await call_details_service.update_call_log_status_code(call_id, status_code)


async def store_telephony_webhook(linkedid: str, webhook_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store telephony webhook data in MongoDB by Linkedid using the global service instance."""
    return await call_details_service.store_telephony_webhook(linkedid, webhook_data)


async def get_call_by_session_id(session_id: str) -> Optional[Dict[str, Any]]:
    """Get call details by session_id (Linkedid) using the global service instance."""
    return await call_details_service.get_call_by_session_id(session_id)


async def set_websocket_connected(session_id: str, connected: bool = True) -> bool:
    """Set websocket_connected flag in MongoDB using the global service instance."""
    return await call_details_service.set_websocket_connected(session_id, connected)


async def update_time_record(
    event_key: str,
    call_id: Optional[str] = None,
    session_id: Optional[str] = None,
    timestamp_ist: Optional[str] = None
) -> bool:
    """Update a time_record event using the global service instance."""
    return await call_details_service.update_time_record(
        event_key=event_key,
        call_id=call_id,
        session_id=session_id,
        timestamp_ist=timestamp_ist
    )


async def create_initial_call_record(call_id: str, agent_config: Dict[str, Any], call_info: Optional[Dict[str, Any]] = None) -> bool:
    """Create initial call record when call starts using the global service instance.
    
    Args:
        call_id: Unique identifier for the call
        agent_config: Agent configuration data from API
        call_info: Optional call information (phone numbers, provider, etc.)
        
    Returns:
        True if created successfully, False otherwise
    """
    return await call_details_service.create_initial_call_record(call_id, agent_config, call_info=call_info)


async def store_complete_transcript(call_id: str, transcript: List[Dict[str, Any]], chat: List[Dict[str, Any]] = None, chars_used: int = None) -> bool:
    """Store complete transcript and chat arrays in MongoDB using the global service instance."""
    return await call_details_service.store_complete_transcript(call_id, transcript, chat=chat, chars_used=chars_used)


async def update_call_status(call_id: str, status: str, delay: float = 0.2) -> bool:
    """Update call status in MongoDB using the global service instance."""
    return await call_details_service.update_call_status(call_id, status, delay=delay)


async def update_call_times(call_id: str, start_time: Any = None, end_time: Any = None) -> bool:
    """Persist top-level IST start_time/end_time using the global service instance."""
    return await call_details_service.update_call_times(call_id, start_time=start_time, end_time=end_time)


async def update_lifecycle_status(call_id: str, lifecycle_status: str, delay: float = 0.2) -> bool:
    """Update ``lifecycle_status`` sidecar field in MongoDB (separate from ``call_status``).

    ``call_status`` keeps the terminal disposition (user-ended / agent-ended /
    noanswer / etc.); ``lifecycle_status`` is the 4-stage dashboard lifecycle
    (initiated / running / finalizing / terminal mirror). Decoupling them
    means the call_logs webhook's ``call_status`` field preserves its existing
    contract while the dashboard gets live stage data.
    """
    return await call_details_service.update_lifecycle_status(call_id, lifecycle_status, delay=delay)


async def update_duration(call_id: str, duration: int) -> bool:
    """Update call duration in MongoDB using the global service instance."""
    return await call_details_service.update_duration(call_id, duration)


async def update_recording_info(call_id: str, recording: bool = None, recording_url: str = None, recording_urls: Dict[str, str] = None) -> bool:
    """Update recording information in MongoDB using the global service instance."""
    return await call_details_service.update_recording_info(call_id, recording=recording, recording_url=recording_url, recording_urls=recording_urls)


async def update_latency_metrics(call_id: str, latency_metrics: Dict[str, Any], delay: float = 0.5) -> bool:
    """Update latency metrics in MongoDB using the global service instance."""
    return await call_details_service.update_latency_metrics(call_id, latency_metrics, delay=delay)


async def update_chars_used(call_id: str, chars_used: int) -> bool:
    """Update characters used count in MongoDB using the global service instance."""
    return await call_details_service.update_chars_used(call_id, chars_used)


async def update_final_call_log(call_id: str, final_call_log: Dict[str, Any]) -> bool:
    """Update final call log JSON in MongoDB using the global service instance."""
    return await call_details_service.update_final_call_log(call_id, final_call_log)


async def update_cost_data(call_id: str, cost_data: Dict[str, Any]) -> bool:
    """Update incremental cost_data in MongoDB using the global service instance."""
    return await call_details_service.update_cost_data(call_id, cost_data)


async def update_cost_webhook_results(
    *,
    call_id: str,
    webhook_results: Dict[str, Any],
    all_sent: bool,
) -> bool:
    """Update cost webhook delivery status in MongoDB using the global service instance."""
    return await call_details_service.update_cost_webhook_results(
        call_id=call_id,
        webhook_results=webhook_results,
        all_sent=all_sent,
    )


async def update_voicemail_flag(
    *,
    is_voicemail: bool,
    call_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    """Update voicemail detection status in MongoDB using the global service instance."""
    return await call_details_service.update_voicemail_flag(
        is_voicemail=is_voicemail,
        call_id=call_id,
        session_id=session_id,
    )


async def claim_final_log_processing(
    *,
    owner_id: str,
    call_id: Optional[str] = None,
    session_id: Optional[str] = None,
    stale_after_seconds: int = 180,
) -> bool:
    """Claim final-log processing lock using the global service instance."""
    return await call_details_service.claim_final_log_processing(
        owner_id=owner_id,
        call_id=call_id,
        session_id=session_id,
        stale_after_seconds=stale_after_seconds,
    )


async def release_final_log_processing(
    *,
    owner_id: str,
    call_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    """Release final-log processing lock using the global service instance."""
    return await call_details_service.release_final_log_processing(
        owner_id=owner_id,
        call_id=call_id,
        session_id=session_id,
    )
