import os
import sys
import httpx
import asyncio
from uuid import uuid4
from fastapi import FastAPI, WebSocket, WebSocketException
from fastapi.responses import FileResponse

# Force stdout to be unbuffered so logs appear immediately
sys.stdout.reconfigure(line_buffering=True)

from unleashx.transports.network.fastapi_websocket import (
    FastAPIWebsocketTransport,
    FastAPIWebsocketParams,
)

from unleashx.frames.frames import (
    LLMMessagesAppendFrame,
    LLMSetToolsFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    InputAudioRawFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
)

from unleashx.observers.loggers.debug_log_observer import DebugLogObserver
from fastapi.middleware.cors import CORSMiddleware
from unleashx.processors.frame_processor import FrameProcessor, FrameDirection
from unleashx.frames.frames import Frame
from datetime import datetime, timezone
import json

# Import service factories
from agents.agent import run_bot

# Single stereo recording for web calls (sibling module in this directory)
from stereo_recorder import WebCallStereoRecorder, s3_is_configured


class TranscriptEventProcessor(FrameProcessor):
    """Frame processor that sends transcript events via WebSocket for real-time display.
    
    Intercepts TranscriptionFrame (STT final transcripts), TTSSpeakFrame (direct TTS calls),
    and LLMTextFrame chunks (aggregated on LLMFullResponseEndFrame) to send WebSocket events to the frontend.
    """
    
    def __init__(self, transport, call_logger=None, handle_user_only=False, **kwargs):
        """Initialize the transcript event processor.
        
        Args:
            transport: The FastAPIWebsocketTransport instance to send events through.
            handle_user_only: If True, only process user transcripts (TranscriptionFrame).
                             If False, process both user and agent transcripts.
        """
        super().__init__(**kwargs)
        self._transport = transport
        self._call_logger = call_logger
        self._handle_user_only = handle_user_only
        self._llm_text_aggregator = ""  # Aggregate LLMTextFrame chunks
        self._is_collecting_llm_text = False  # Track if we're collecting LLM response text
        self._last_sent_agent_text = None  # Track last sent agent text to prevent duplicates
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and send transcript events when appropriate.
        
        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        await super().process_frame(frame, direction)
        
        # If this processor only handles user transcripts, skip agent-related frames
        if self._handle_user_only:
            # Only process TranscriptionFrame (user transcripts)
            if isinstance(frame, TranscriptionFrame):
                try:
                    transcript_text = frame.text if hasattr(frame, 'text') else str(frame)
                    timestamp = frame.timestamp if hasattr(frame, 'timestamp') else datetime.now().isoformat(timespec='microseconds')
                    
                    # Reset duplicate check when user speaks (new conversation turn)
                    self._last_sent_agent_text = None
                    
                    event_data = {
                        "event": "user_transcript",
                        "message_content": transcript_text,
                        "sender_type": "user",
                        "timestamp": timestamp
                    }
                    
                    
                    # Log before sending
                    print(f"📝 [TRANSCRIPT EVENT] Preparing to send user transcript event:")
                    print(f"   Event: user_transcript")
                    print(f"   Message: {transcript_text}")
                    print(f"   Sender: user")
                    print(f"   Timestamp: {timestamp}")
                    print(f"   Full event data: {json.dumps(event_data)}")
                    
                    # Send via transport's send_trigger method (uses send_text_message internally)
                    await self._transport.send_trigger(event_data)
                    if self._call_logger:
                        self._call_logger.add_transcript("user", transcript_text)
                    print(f"✅ [TRANSCRIPT EVENT] Successfully sent user transcript event via WebSocket")
                    print(f"   Transcript length: {len(transcript_text)} characters")
                    print(f"   Preview: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
                except Exception as e:
                    print(f"❌ [TRANSCRIPT EVENT] Error sending user transcript event: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
            # For user-only processor, pass through all other frames without processing
            await self.push_frame(frame, direction)
            return
        
        # Handle LLM response start - reset aggregator
        if isinstance(frame, LLMFullResponseStartFrame):
            self._llm_text_aggregator = ""
            self._is_collecting_llm_text = True
            self._last_sent_agent_text = None  # Reset duplicate check when new LLM response starts
            print(f"📝 [TRANSCRIPT EVENT] Started collecting LLM response text")
        
        # Handle LLM text chunks - accumulate text
        elif isinstance(frame, LLMTextFrame) and self._is_collecting_llm_text:
            text_chunk = frame.text if hasattr(frame, 'text') else str(frame)
            if text_chunk:
                self._llm_text_aggregator += text_chunk
                print(f"📝 [TRANSCRIPT EVENT] Accumulated LLM text chunk: {text_chunk[:50]}... (total: {len(self._llm_text_aggregator)} chars)")
        
        # Handle LLM response end - send aggregated text as agent transcript
        elif isinstance(frame, LLMFullResponseEndFrame) and self._is_collecting_llm_text:
            self._is_collecting_llm_text = False
            if self._llm_text_aggregator.strip():  # Only send if there's actual text
                transcript_text = self._llm_text_aggregator.strip()
                
                # Check for duplicate - skip if we just sent the same text
                if transcript_text == self._last_sent_agent_text:
                    print(f"⏭️ [TRANSCRIPT EVENT] Skipping duplicate agent transcript event (from LLM response):")
                    print(f"   Message already sent: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
                else:
                    try:
                        timestamp = datetime.now().isoformat(timespec='microseconds')
                        
                        event_data = {
                            "event": "agent_transcript",
                            "message_content": transcript_text,
                            "sender_type": "agent",
                            "timestamp": timestamp
                        }
                        
                        # Log before sending
                        print(f"📝 [TRANSCRIPT EVENT] Preparing to send agent transcript event (from LLM response):")
                        print(f"   Event: agent_transcript")
                        print(f"   Message: {transcript_text}")
                        print(f"   Sender: agent")
                        print(f"   Timestamp: {timestamp}")
                        print(f"   Full event data: {json.dumps(event_data)}")
                        
                        # Send via transport's send_trigger method (uses send_text_message internally)
                        await self._transport.send_trigger(event_data)
                        if self._call_logger:
                            self._call_logger.add_transcript("assistant", transcript_text)
                        print(f"✅ [TRANSCRIPT EVENT] Successfully sent agent transcript event via WebSocket (from LLM response)")
                        print(f"   Transcript length: {len(transcript_text)} characters")
                        print(f"   Preview: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
                        
                        # Store the sent text to prevent duplicates
                        self._last_sent_agent_text = transcript_text
                    except Exception as e:
                        print(f"❌ [TRANSCRIPT EVENT] Error sending agent transcript event (from LLM response): {type(e).__name__}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"📝 [TRANSCRIPT EVENT] LLM response ended but no text to send (might be function call only)")
            # Reset aggregator
            self._llm_text_aggregator = ""
        
        # Intercept TranscriptionFrame (STT final transcript) - user speech
        elif isinstance(frame, TranscriptionFrame):
            try:
                transcript_text = frame.text if hasattr(frame, 'text') else str(frame)
                timestamp = frame.timestamp if hasattr(frame, 'timestamp') else datetime.now().isoformat(timespec='microseconds')
                
                # Reset duplicate check when user speaks (new conversation turn)
                self._last_sent_agent_text = None
                
                event_data = {
                    "event": "user_transcript",
                    "message_content": transcript_text,
                    "sender_type": "user",
                    "timestamp": timestamp
                }
                
                
                # Log before sending
                print(f"📝 [TRANSCRIPT EVENT] Preparing to send user transcript event:")
                print(f"   Event: user_transcript")
                print(f"   Message: {transcript_text}")
                print(f"   Sender: user")
                print(f"   Timestamp: {timestamp}")
                print(f"   Full event data: {json.dumps(event_data)}")
                
                # Send via transport's send_trigger method (uses send_text_message internally)
                await self._transport.send_trigger(event_data)
                if self._call_logger:
                    self._call_logger.add_transcript("user", transcript_text)
                print(f"✅ [TRANSCRIPT EVENT] Successfully sent user transcript event via WebSocket")
                print(f"   Transcript length: {len(transcript_text)} characters")
                print(f"   Preview: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
            except Exception as e:
                print(f"❌ [TRANSCRIPT EVENT] Error sending user transcript event: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
        
        # Intercept TTSSpeakFrame (direct TTS calls like initial messages) - agent speech
        # Skip if we're collecting LLM text, as the LLM response path will handle it
        elif isinstance(frame, TTSSpeakFrame):
            # Skip if we're currently collecting LLM text (it will be sent when LLM response ends)
            if self._is_collecting_llm_text:
                transcript_text = frame.text if hasattr(frame, 'text') else str(frame)
                print(f"⏭️ [TRANSCRIPT EVENT] Skipping TTSSpeakFrame (LLM response in progress, will send when complete):")
                print(f"   Message: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
            else:
                try:
                    transcript_text = frame.text if hasattr(frame, 'text') else str(frame)
                    transcript_text = transcript_text.strip() if transcript_text else ""
                    
                    # Check for duplicate - skip if we just sent the same text
                    if transcript_text and transcript_text == self._last_sent_agent_text:
                        print(f"⏭️ [TRANSCRIPT EVENT] Skipping duplicate agent transcript event (from TTSSpeakFrame):")
                        print(f"   Message already sent: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
                    elif transcript_text:  # Only send if there's actual text
                        timestamp = datetime.now().isoformat(timespec='microseconds')
                        
                        event_data = {
                            "event": "agent_transcript",
                            "message_content": transcript_text,
                            "sender_type": "agent",
                            "timestamp": timestamp
                        }
                        
                        # Log before sending
                        print(f"📝 [TRANSCRIPT EVENT] Preparing to send agent transcript event (from TTSSpeakFrame):")
                        print(f"   Event: agent_transcript")
                        print(f"   Message: {transcript_text}")
                        print(f"   Sender: agent")
                        print(f"   Timestamp: {timestamp}")
                        print(f"   Full event data: {json.dumps(event_data)}")
                        
                        # Send via transport's send_trigger method (uses send_text_message internally)
                        await self._transport.send_trigger(event_data)
                        if self._call_logger:
                            self._call_logger.add_transcript("assistant", transcript_text)
                        print(f"✅ [TRANSCRIPT EVENT] Successfully sent agent transcript event via WebSocket (from TTSSpeakFrame)")
                        print(f"   Transcript length: {len(transcript_text)} characters")
                        print(f"   Preview: {transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}")
                        
                        # Store the sent text to prevent duplicates
                        self._last_sent_agent_text = transcript_text
                except Exception as e:
                    print(f"❌ [TRANSCRIPT EVENT] Error sending agent transcript event: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
        
        # Always pass the frame through to the next processor
        await self.push_frame(frame, direction)


app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
@app.get("/")
async def read_root():
    # Path: /app/websocket-front/server.py -> /app/frontend/index.html
    frontend_path = os.path.join("/app", "frontend", "index.html")
    return FileResponse(frontend_path)

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "websocket-front"}

# Simple test WebSocket endpoint to verify connection works
@app.websocket("/test")
async def test_websocket(websocket: WebSocket):
    try:
        print("🧪 Test WebSocket connection attempt")
        await websocket.accept()
        print("✅ Test WebSocket accepted")
        await websocket.send_text("Test connection successful!")
        
        # Keep connection alive and echo messages
        while True:
            try:
                data = await websocket.receive_text()
                print(f"📨 Received: {data}")
                await websocket.send_text(f"Echo: {data}")
            except Exception as e:
                print(f"❌ Test WebSocket receive error: {type(e).__name__}: {e}")
                break
    except Exception as e:
        print(f"❌ Test WebSocket failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        try:
            await websocket.close(code=1011, reason=f"Error: {str(e)}")
        except:
            pass

def get_backend_base_url(host: str = None) -> str:
    """Get backend base URL based on host parameter.
    
    Args:
        host: The host value from query parameters
        
    Returns:
        The backend base URL string
    """
    # Map host values to backend URLs
    host_mapping = {
        "dev-tryunleashx": "https://dev.tryunleashx.com",
        "prod-tryunleashx": "https://tryunleashx.com",
        "bajaj": "https://www.unleashx.in"
    }
    
    # If host is provided and exists in mapping, use it
    if host and host in host_mapping:
        backend_base_url = host_mapping[host]
        print(f"🌐 Using backend URL from host mapping: {host} -> {backend_base_url}")
    else:
        # Fallback to environment variable or default
        backend_base_url = os.getenv("backend_base_url", "https://dev.tryunleashx.com")
        if host:
            print(f"⚠️ Unknown host '{host}', using environment variable or default: {backend_base_url}")
        else:
            print(f"🌐 No host provided, using environment variable or default: {backend_base_url}")
    
    # Ensure URL doesn't end with slash
    return backend_base_url.rstrip('/')

async def fetch_agent_config(token: str, host: str = None) -> dict:
    """Fetch agent configuration from the backend API.
    
    Args:
        token: Authentication token
        host: Host identifier to determine backend URL (optional)
    """
    import json
    
    backend_base_url = get_backend_base_url(host)
    api_url = f"{backend_base_url}/api/agent-scope/get-agent-init-data"
    
    # Log API URL and token (mask token for security)
    token_preview = f"{token[:20]}...{token[-10:]}" if len(token) > 30 else token
    print(f"📡 Fetching agent config from: {api_url}")
    print(f"🔑 Token (preview): {token_preview}")
    print(f"📤 Request headers: {{'token': '{token_preview}'}}")
    
    try:
        async with httpx.AsyncClient(timeout=70.0) as client:
            response = await client.post(
                api_url,
                headers={"token": token},
            )
            
            # Log response status
            print(f"📥 Response status: {response.status_code}")
            
            response.raise_for_status()
            data = response.json()
            
            # Log full API response
            print(f"📦 Full API response: {json.dumps(data, indent=2, default=str)}")
            
            if data.get("error") or data.get("code") != 200:
                error_msg = data.get("message", "Unknown error")
                print(f"❌ API returned error: code={data.get('code')}, error={data.get('error')}, message={error_msg}")
                raise ValueError(f"API returned error: {error_msg}")
            
            agent_config = data.get("data", {})
            if not agent_config:
                print(f"❌ No 'data' key in API response. Available keys: {list(data.keys())}")
                raise ValueError("No agent config data in API response")
            
            # Log agent config structure
            print(f"📊 Agent config keys: {list(agent_config.keys())}")
            print(f"📊 Agent config structure: {json.dumps(agent_config, indent=2, default=str)}")
            
            print("✅ Agent config fetched successfully")
            return agent_config
            
    except httpx.HTTPStatusError as e:
        print(f"❌ HTTP error fetching agent config: {e.response.status_code}")
        print(f"❌ Response text: {e.response.text}")
        raise
    except httpx.RequestError as e:
        print(f"❌ Request error fetching agent config: {e}")
        raise
    except Exception as e:
        print(f"❌ Error fetching agent config: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise

async def handle_websocket_connection(websocket: WebSocket):
    """Shared websocket handler that fetches agent config and sets up the pipeline."""
    websocket_accepted = False
    transport = None
    call_id = None
    call_logger = None
    final_log_sent = False
    recorder = None
    try:
        print("🔌 WebSocket connection attempt received")
        
        # Extract token and host from query parameters
        token = websocket.query_params.get("token")
        host = websocket.query_params.get("host")
        
        if not token:
            error_msg = "Missing token parameter in websocket URL"
            print(f"❌ {error_msg}")
            await websocket.close(code=1008, reason=error_msg)
            return
        
        print(f"🔑 Token extracted from query params")
        if host:
            print(f"🌐 Host extracted from query params: {host}")
        else:
            print(f"⚠️ No host parameter provided, will use default backend URL")
        
        # Fetch agent config BEFORE accepting websocket connection
        try:
            agent_config = await fetch_agent_config(token, host=host)
        except Exception as e:
            error_msg = f"Failed to fetch agent config: {str(e)}"
            print(f"❌ {error_msg}")
            await websocket.close(code=1008, reason=error_msg)
            return
        
        # Extract call_data and assistant config
        import json
        print(f"🔍 Parsing agent config structure...")
        print(f"🔍 Top-level keys in agent_config: {list(agent_config.keys())}")
        
        # API returns camelCase "callData", not snake_case "call_data"
        call_data = agent_config.get("callData", agent_config.get("call_data", {}))
        metadata = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        print(f"🔍 call_data keys: {list(call_data.keys()) if isinstance(call_data, dict) else 'Not a dict'}")
        print(f"🔍 call_data content: {json.dumps(call_data, indent=2, default=str) if isinstance(call_data, dict) else call_data}")
        
        agent_details = call_data.get("agent_details", call_data.get("agentDetails", {}))
        print(f"🔍 agent_details keys: {list(agent_details.keys()) if isinstance(agent_details, dict) else 'Not a dict'}")
        print(f"🔍 agent_details content: {json.dumps(agent_details, indent=2, default=str) if isinstance(agent_details, dict) else agent_details}")
        
        assistant_config = agent_details.get("assistant", {})
        print(f"🔍 assistant_config keys: {list(assistant_config.keys()) if isinstance(assistant_config, dict) else 'Not a dict'}")
        if not assistant_config:
            error_msg = "No assistant configuration found in agent config"
            print(f"❌ {error_msg}")
            print(f"❌ Full agent_config structure: {json.dumps(agent_config, indent=2, default=str)}")
            await websocket.close(code=1008, reason=error_msg)
            return
        
        print("✅ Agent config parsed successfully")

        # Now accept the websocket connection
        await websocket.accept()
        websocket_accepted = True
        print("✅ WebSocket connection accepted")

        # ---------------- RAW LOGGING ----------------
        original_receive_bytes = websocket.receive_bytes
        async def logged_receive_bytes():
            data = await original_receive_bytes()
            print(f"⬅️ WS RECV {len(data)} bytes")
            return data
        websocket.receive_bytes = logged_receive_bytes

        # The transport reads input via websocket.receive() (not receive_bytes), so we
        # wrap receive() to capture caller (browser mic) audio for the stereo recording
        # (left channel). Binary frames carry raw PCM16 @ 8kHz (no serializer configured).
        original_receive = websocket.receive
        async def capturing_receive():
            message = await original_receive()
            if recorder is not None:
                try:
                    if isinstance(message, dict) and message.get("bytes") is not None:
                        recorder.write_caller_audio(message["bytes"])
                except Exception as rec_err:
                    print(f"⚠️ recorder.write_caller_audio failed: {rec_err}")
            return message
        websocket.receive = capturing_receive

        original_send_bytes = websocket.send_bytes
        async def logged_send_bytes(data):
            print(f"➡️ WS SEND {len(data)} bytes")
            # Capture AI (bot/TTS) audio for the stereo recording (right channel)
            if recorder is not None:
                try:
                    recorder.write_ai_audio(data)
                except Exception as rec_err:
                    print(f"⚠️ recorder.write_ai_audio failed: {rec_err}")
            return await original_send_bytes(data)
        websocket.send_bytes = logged_send_bytes
        # --------------------------------------------

        # Extract provider for STT sample rate configuration
        # Websocket-front calls are provider 0 by default
        provider = call_data.get("provider", 0)
        if isinstance(metadata, dict):
            provider = metadata.get("provider", provider)
        sample_rate = 8000

        print("🚚 Initializing transport...")
        # 🚚 Transport (AudioSocket compatible)
        # Silero VAD removed: only supports 8k/16k, but TTS uses 24k. Run without VAD.
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,

            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,

            vad_analyzer=None,  # Disabled - Silero requires 8k/16k, incompatible with 24k TTS

            audio_in_passthrough=True,
            audio_out_passthrough=True,

            # Longer timeout so STT services that briefly block (e.g. AssemblyAI) do not
            # trigger spurious "user stopped speaking"; matches Deepgram behavior.
            audio_in_timeout_secs=1.5,

            text_out_enabled=True,  # Enabled to send events like "end_call"
            text_in_enabled=False,
        )

        transport = FastAPIWebsocketTransport(websocket, params)
        print("✅ Transport initialized")

        # Store call details on the transport for function handlers
        # Try to get call_id from multiple locations (call_data, metadata)
        call_id = call_data.get("call_id") or call_data.get("callId", "")
        # Also check metadata for call_id (common location for websocket-front calls)
        if not call_id and isinstance(metadata, dict):
            call_id = metadata.get("call_id") or metadata.get("callId", "")

        # Ensure provider-0 calls always have a stable call_id for Mongo tracking
        if not call_id:
            call_id = f"websocket_front_{uuid4().hex}"
            if isinstance(call_data, dict):
                call_data["call_id"] = call_id
                call_data["callId"] = call_id
                metadata = call_data.get("metadata", {}) if isinstance(call_data.get("metadata", {}), dict) else {}
                metadata["call_id"] = call_id
                metadata["callId"] = call_id
                call_data["metadata"] = metadata
            print(f"🆔 Generated websocket-front call_id: {call_id}")

        # Single stereo recording for the web call (caller = left, agent = right),
        # mirroring the AudioSocket adapter's CallRecorder. Only when S3 is configured.
        if s3_is_configured():
            recorder = WebCallStereoRecorder(session_id=call_id, sample_rate=sample_rate)
            transport._call_recorder = recorder
            print(f"🎙️ Web-call stereo recorder created for call: {call_id}")
        else:
            print("🎙️ S3 not configured; web-call stereo recording disabled")

        # Create initial Mongo call record immediately so downstream fetches can resolve call_id
        # and mark websocket_connected similar to other provider websocket flows.
        try:
            from agents.services.call_details import create_initial_call_record, set_websocket_connected

            call_info_for_db = {
                "provider": 0,
                "status": "initiated",
                "from_phone": call_data.get("from_phone") if isinstance(call_data, dict) else "",
                "to_phone": call_data.get("to_phone") if isinstance(call_data, dict) else "",
                "websocket_url": "/ws",
            }

            if isinstance(agent_config, dict):
                agent_config["callData"] = call_data

            record_created = await create_initial_call_record(
                call_id=call_id,
                agent_config=agent_config,
                call_info=call_info_for_db,
            )
            if record_created:
                print(f"📋 Initial Mongo call record created for websocket-front call: {call_id}")
                try:
                    await set_websocket_connected(call_id, connected=True)
                    print(f"✅ Set websocket_connected=true in MongoDB for websocket-front call: {call_id}")
                except Exception as ws_flag_err:
                    print(f"⚠️ Failed to set websocket_connected flag for websocket-front call {call_id}: {type(ws_flag_err).__name__}: {ws_flag_err}")
            else:
                print(f"⚠️ Initial Mongo call record creation returned False for websocket-front call: {call_id}")
        except Exception as db_err:
            print(f"⚠️ Failed to create initial Mongo call record for websocket-front call {call_id}: {type(db_err).__name__}: {db_err}")

        transport._call_info = {
            "callId": call_id,
            "provider": provider,
            "callData": call_data,
            "metadata": metadata,
        }
        agent_identifier = (
            (call_data.get("agent_id") if isinstance(call_data, dict) else None)
            or (agent_details.get("agent_id") if isinstance(agent_details, dict) else None)
            or (metadata.get("agent_id") if isinstance(metadata, dict) else None)
        )
        if agent_identifier is not None:
            transport._call_info["agent_id"] = str(agent_identifier)
        
        # Store agent configuration references on the transport.
        # `run_bot` reads these fields in the shared telephony flow.
        transport._agent_config = agent_config
        transport._call_info["full_agent_config"] = agent_config
        transport._call_info["call_status"] = "ANSWER"

        async def _set_web_call_start_time():
            for _ in range(100):
                logger_instance = getattr(transport, "_call_logger", None)
                if logger_instance:
                    answer_time = logger_instance.answer_time or datetime.now(timezone.utc)
                    # set_answer_time records answer_time, aligns start_time, and
                    # persists the IST start_time on the call doc.
                    logger_instance.set_answer_time(answer_time)
                    print(
                        f"🕒 Set websocket-front answer/start time for call {logger_instance.call_id}: "
                        f"{logger_instance.start_time}"
                    )
                    # Put the deterministic single stereo recording URL in the webhook
                    # early (the upload itself happens at call end), exactly like the
                    # AudioSocket flow reconstructs and sets its SAN recording URL.
                    if recorder is not None:
                        try:
                            urls = logger_instance._build_audiosocket_recording_urls()
                            if urls and urls.get("mixed"):
                                # Keep the S3 upload key in sync with the URL's session_id.
                                recorder.session_id = (
                                    logger_instance.internal_call_id
                                    or logger_instance.call_id
                                    or recorder.session_id
                                )
                                logger_instance.set_san_recording_url(urls["mixed"])
                                print(f"📹 Set web-call stereo recording URL: {urls['mixed']}")
                        except Exception as rec_url_err:
                            print(f"⚠️ Failed to set web-call recording URL: {type(rec_url_err).__name__}: {rec_url_err}")
                    return
                await asyncio.sleep(0.05)
            print(f"⚠️ Timed out waiting for websocket-front call logger for call_id={call_id}")
        
        # Match Asterisk behavior: initialize MCP in background before run_bot,
        # and ensure response is stored under run_bot call_id when keys differ.
        async def _mcp_initialize_websocket_background():
            try:
                from core.mcp_calling import call_mcp_initialize, _mcp_responses, _mcp_base_urls
                log_call_id = call_id
                if isinstance(metadata, dict) and metadata.get("call_id"):
                    log_call_id = str(metadata["call_id"])
                mcp_call_id = log_call_id if log_call_id and log_call_id != call_id else call_id
                resp = await call_mcp_initialize(
                    agent_id=str(agent_identifier) if agent_identifier is not None else None,
                    agent_config=agent_config,
                    call_data=call_data,
                    call_id=mcp_call_id,
                )
                if resp is not None:
                    print("✅ MCP initialize completed (websocket-front)")
                    if mcp_call_id != call_id:
                        mcp_base_url = os.environ.get("MCP_INITIALIZE_URL", "").strip().rstrip("/")
                        if mcp_base_url:
                            _mcp_responses[call_id] = resp
                            _mcp_base_urls[call_id] = mcp_base_url
                            print(f"📦 Stored MCP response under run_bot call_id: {call_id}")
                else:
                    metadata_keys = list(metadata.keys()) if isinstance(metadata, dict) else []
                    print(
                        "ℹ️ MCP initialize returned no response (skipped/failed). "
                        f"call_id={mcp_call_id}, metadata_keys={metadata_keys}, "
                        f"has_voice_agent_token={bool(metadata.get('voice_agent_token')) if isinstance(metadata, dict) else False}, "
                        f"has_agent_id={bool(agent_identifier)}"
                    )
            except Exception as mcp_err:
                print(f"⚠️ MCP initialize (background) failed (non-fatal): {mcp_err}")
        
        asyncio.create_task(_mcp_initialize_websocket_background())

        asyncio.create_task(_set_web_call_start_time())

        # Reuse the dynamic telephony pipeline from agents/agent.py.
        print("🚀 Delegating websocket-front call to shared dynamic pipeline (agents/agent.py)")
        await run_bot(
            call_id=call_id,
            custom_transport=transport,
            agent_config=agent_details,
            call_info=transport._call_info,
            unique_call_key=call_id,
        )
        print("✅ Shared dynamic pipeline completed")
        
    except Exception as e:
        if transport and call_logger is None:
            call_logger = getattr(transport, "_call_logger", None)
        if call_logger and not final_log_sent:
            final_log_sent = True
            try:
                if not call_logger.end_time:
                    call_logger.end_time = datetime.now(timezone.utc)
                await call_logger.send_final_log(force=True)
                print(f"📤 Sent final log during error handling for call: {call_logger.call_id}")
            except Exception as final_log_err:
                print(f"⚠️ Failed sending final log during error handling: {type(final_log_err).__name__}: {final_log_err}")
        print(f"❌ ERROR in websocket handler: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        if websocket_accepted:
            try:
                await websocket.close(code=1011, reason=f"Server error: {str(e)}")
            except Exception as close_error:
                print(f"❌ Error closing WebSocket: {close_error}")
        else:
            try:
                await websocket.close(code=1011, reason=f"Server error: {str(e)}")
            except Exception:
                pass  # Connection wasn't accepted, so closing might fail
        # Don't re-raise - let the connection close gracefully
    finally:
        # Finalize the single stereo recording: build the WAV from captured audio
        # and upload it to S3. The deterministic URL is already in the webhook
        # (set early), so a slightly-later upload is fine — same as the Node
        # AudioSocket adapter, which uploads independently of the webhook.
        if recorder is not None and not recorder.closed:
            try:
                await recorder.close()
            except Exception as rec_close_err:
                print(f"⚠️ Failed to finalize web-call recording: {type(rec_close_err).__name__}: {rec_close_err}")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint at /ws"""
    await handle_websocket_connection(websocket)

@app.websocket("/testing-websocket")
async def testing_websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint at /testing-websocket"""
    await handle_websocket_connection(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
