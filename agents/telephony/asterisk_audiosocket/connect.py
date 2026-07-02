"""WebSocket connection handler for Asterisk AudioSocket integration."""

import os
import uuid
import json
import asyncio
import time
import numpy as np
from typing import Optional
from datetime import datetime, timezone
from urllib.parse import quote
from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from unleashx.transports.network.fastapi_websocket import (
    FastAPIWebsocketTransport,
    FastAPIWebsocketParams,
)
from unleashx.audio.vad.silero import SileroVADAnalyzer
from unleashx.audio.vad.vad_analyzer import VADParams
from agents.agent import run_bot
from agents.services.agent_config import agent_configs
from agents.services.agent_config import replace_template_variables, replace_flow_node_variables
from agents.utils.background_ambiance import get_ambiance_config, find_ambiance_file
from agents.utils.call_context import set_call_id, clear_call_id
from core.audio_pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    AsteriskChunkFormatter,
    setup_interruption_handling,
)


# ---------------------------------------------------------------------------
# Asterisk-only Silero VAD pool
# ---------------------------------------------------------------------------
# Constructing a fresh SileroVADAnalyzer per call loads the Silero ONNX model
# from disk (~50–150 ms on the event loop). Even with that work moved to a
# worker thread, every Ozonetel/Asterisk call still pays the ONNX-session
# init cost. Pooling the analyzers across calls — same approach used by the
# SAN path in agents/connection.py — eliminates that cost after warmup.
#
# The pool *instance* is dedicated to the Asterisk path so SAN and Asterisk
# never share analyzer state. The pool *class* is reused from connection.py
# (lazy-imported below) so we do not duplicate the well-tested implementation.
#
# Behavior preservation: each call still gets its own analyzer for the
# duration of the call. _reset_vad() in SileroVADPool clears model state,
# the internal VAD buffer, prev_volume tracking, and applies fresh VADParams
# on every acquire/release — so reused analyzers are equivalent to fresh
# ones from the perspective of any single call.
_asterisk_vad_pool = None
_asterisk_vad_pool_init_lock = asyncio.Lock()


def _build_asterisk_vad_params() -> VADParams:
    """Build VADParams from the same env vars used in the per-call hot path.

    Kept in sync with the inline VADParams(...) construction below so
    pre-warm and per-call acquisitions agree on the parameters.
    """
    def _env_float(name: str, default: str) -> float:
        try:
            return float(os.getenv(name, default))
        except ValueError:
            logger.warning(f"⚠️ Invalid value for {name}; using fallback {default}")
            return float(default)

    return VADParams(
        confidence=_env_float("SILERO_VAD_CONFIDENCE", "0.25"),
        start_secs=_env_float("SILERO_VAD_START_SECS", "0.01"),
        stop_secs=_env_float("SILERO_VAD_STOP_SECS", "0.5"),
        min_volume=_env_float("SILERO_VAD_MIN_VOLUME", "0.80"),
    )


async def _get_asterisk_vad_pool():
    """Lazy-initialise the Asterisk VAD pool.

    Lazy import + lazy instantiation avoids any module-level coupling with
    agents.connection (which itself imports this file lazily at startup).
    """
    global _asterisk_vad_pool
    if _asterisk_vad_pool is not None:
        return _asterisk_vad_pool
    async with _asterisk_vad_pool_init_lock:
        if _asterisk_vad_pool is not None:
            return _asterisk_vad_pool
        # Lazy import to keep this module importable independently of
        # agents.connection's full module load sequence.
        from agents.connection import SileroVADPool

        raw = os.getenv("ASTERISK_VAD_POOL_SIZE", "5").strip().lower()
        try:
            if raw in {"none", "unlimited"}:
                size: Optional[int] = None
            else:
                parsed = int(raw)
                size = 0 if parsed <= 0 else parsed
        except ValueError:
            logger.warning("🎙️ Invalid ASTERISK_VAD_POOL_SIZE; defaulting to 5")
            size = 5

        _asterisk_vad_pool = SileroVADPool(max_size=size)
        logger.info(f"🎙️ Initialised Asterisk Silero VAD pool (max_size={size})")
        return _asterisk_vad_pool


def sanitize_call_session_id(call_session_id: Optional[str]) -> Optional[str]:
    """Sanitize call_session_id by removing null bytes and other invalid characters.
    
    Args:
        call_session_id: The call session ID to sanitize
        
    Returns:
        Sanitized call_session_id, or None if empty after sanitization
    """
    if not call_session_id:
        return None
    
    # Remove null bytes (\x00) and other non-printable ASCII characters
    # Keep only printable ASCII (0x20-0x7E) and common whitespace
    sanitized = ''.join(char for char in call_session_id if ord(char) >= 32 or char in '\t\n\r')
    sanitized = sanitized.strip()
    
    # Return None if empty after sanitization
    return sanitized if sanitized else None


class AsteriskAmbianceHandler:
    """Handles background ambiance audio for Asterisk calls (8kHz raw PCM)."""
    
    def __init__(self, websocket: WebSocket, call_id: str, ambiance_file: Optional[str] = None):
        self.websocket = websocket
        self.call_id = call_id
        
        # Background ambiance settings - load from config
        self._ambiance_config = get_ambiance_config()
        self._ambiance_file = ambiance_file  # Can be overridden by parameter
        self._ambiance_audio_data = None  # Loaded ambiance audio data
        self._ambiance_position = 0  # Current position in ambiance audio
        self._ambiance_task = None  # Background task for ambiance
        self._stop_ambiance = False  # Flag to stop ambiance
        self._ambiance_queue = asyncio.Queue(maxsize=self._ambiance_config.queue_size)
        self._ambiance_sender_task_ref = None  # Separate task for sending ambiance
        self._main_audio_active = False  # Track when main audio is being sent
        self._last_main_audio_time = 0  # Timestamp of last main audio activity
        
        # Use file from parameter if provided, otherwise use config
        if self._ambiance_file is None and self._ambiance_config.enabled:
            self._ambiance_file = find_ambiance_file(self._ambiance_config.file_path)
        elif self._ambiance_file and not self._ambiance_config.enabled:
            # Config says disabled, so disable even if file provided
            self._ambiance_file = None
    
    def mark_main_audio_active(self):
        """Mark main audio as active (pause ambiance)."""
        self._main_audio_active = True
        self._last_main_audio_time = time.monotonic()
    
    def mark_main_audio_inactive(self):
        """Mark main audio as inactive (allow ambiance to resume after silence threshold)."""
        self._main_audio_active = False
        self._last_main_audio_time = time.monotonic()
    
    def _load_ambiance_audio(self, file_path: str) -> bool:
        """Load ambiance audio file into memory and resample to 8kHz.
        
        Args:
            file_path: Path to the audio file (WAV, MP3, etc.)
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            # Handle MP3 files using pydub (requires ffmpeg)
            if file_ext == '.mp3':
                try:
                    from pydub import AudioSegment
                    logger.info(f"🎵 Loading MP3 ambiance audio from {file_path}")
                    audio_segment = AudioSegment.from_mp3(file_path)
                    
                    # Convert to mono if stereo
                    if audio_segment.channels > 1:
                        audio_segment = audio_segment.set_channels(1)
                    
                    # Resample to 8kHz for Asterisk (instead of 16kHz for SAN)
                    if audio_segment.frame_rate != 8000:
                        logger.info(f"🎵 Resampling ambiance from {audio_segment.frame_rate}Hz to 8000Hz for Asterisk")
                        audio_segment = audio_segment.set_frame_rate(8000)
                    
                    # Convert to raw PCM16 bytes
                    raw_audio = audio_segment.raw_data
                    # AudioSegment.raw_data returns bytes in the format: sample_width=2 (16-bit), channels=1, frame_rate=8000
                    self._ambiance_audio_data = raw_audio
                    self._ambiance_position = 0
                    duration_sec = len(raw_audio) / (8000 * 2)  # 2 bytes per sample
                    logger.info(f"🎵 ✅ Loaded MP3 ambiance audio for Asterisk: {len(self._ambiance_audio_data)} bytes ({duration_sec:.2f} seconds)")
                    return True
                except ImportError:
                    logger.error(f"❌ pydub not available for MP3 support. Install with: pip install pydub")
                    return False
                except Exception as e:
                    logger.error(f"❌ Failed to load MP3 file with pydub: {e}")
                    import traceback
                    logger.error(f"❌ Traceback: {traceback.format_exc()}")
                    return False
            else:
                # Handle WAV and other formats with soundfile
                import soundfile as sf
                
                logger.info(f"🎵 Loading ambiance audio from {file_path}")
                audio_data, sample_rate = sf.read(file_path, dtype='int16')
                
                # Convert to mono if stereo
                if len(audio_data.shape) > 1:
                    audio_data = np.mean(audio_data, axis=1).astype(np.int16)
                
                # Resample to 8kHz for Asterisk (instead of 16kHz for SAN)
                if sample_rate != 8000:
                    logger.info(f"🎵 Resampling ambiance from {sample_rate}Hz to 8000Hz for Asterisk")
                    from scipy import signal
                    num_samples = int(len(audio_data) * 8000 / sample_rate)
                    audio_data = signal.resample(audio_data, num_samples).astype(np.int16)
                
                # Convert to bytes (PCM16) - ensure little-endian format for Asterisk
                # Explicitly convert to little-endian int16 before converting to bytes
                audio_data_le = audio_data.astype('<i2')  # '<i2' = little-endian int16
                self._ambiance_audio_data = audio_data_le.tobytes()
                self._ambiance_position = 0
                logger.info(f"🎵 ✅ Loaded ambiance audio for Asterisk: {len(self._ambiance_audio_data)} bytes ({len(audio_data) / 8000:.2f} seconds)")
                return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load ambiance audio from {file_path}: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            return False
    
    async def _ambiance_generator_task(self):
        """Background task that generates ambiance chunks and queues them.
        
        This runs independently and generates chunks at a slower rate to avoid
        interfering with the main audio pipeline.
        """
        try:
            # Load ambiance audio if not already loaded.
            # _load_ambiance_audio does sync disk I/O + FFT-based resampling
            # (scipy.signal.resample) + numpy stereo→mono — 20–100 ms on the
            # first call that uses ambiance. Run it in a worker thread so the
            # event loop is not stalled and audio on other calls keeps flowing.
            if self._ambiance_file and self._ambiance_audio_data is None:
                ambiance_loaded = await asyncio.to_thread(
                    self._load_ambiance_audio, self._ambiance_file
                )
                if not ambiance_loaded:
                    logger.warning(f"⚠️ Failed to load ambiance audio, ambiance disabled")
                    return

            # If no ambiance file, generate silence (or you could generate white noise)
            if self._ambiance_audio_data is None:
                # Generate silence as ambiance (320 bytes = 20ms @ 8kHz PCM16 for Asterisk)
                silence_chunk = b'\x00' * 320
                self._ambiance_audio_data = silence_chunk
                logger.info(f"🎵 Using silence as ambiance")
            
            # Asterisk audio configuration (8kHz instead of 16kHz)
            PHONE_RATE = 8000  # Asterisk uses 8kHz
            CHUNK_MS = 20
            BYTES_PER_SAMPLE = 2
            CHUNK_SIZE = int(PHONE_RATE * CHUNK_MS / 1000 * BYTES_PER_SAMPLE)  # 320 bytes for 8kHz
            GENERATE_INTERVAL_MS = 25  # Generate slightly slower than real-time to avoid conflicts
            generate_interval_sec = GENERATE_INTERVAL_MS / 1000.0
            
            ambiance_data = self._ambiance_audio_data
            ambiance_length = len(ambiance_data)
            
            logger.info(f"🎵 Starting ambiance generator task for Asterisk (loop: {ambiance_length / CHUNK_SIZE:.1f} chunks, volume: {self._ambiance_config.volume})")
            
            while not self._stop_ambiance:
                try:
                    # Check WebSocket connection (safe check)
                    if hasattr(self.websocket, 'client_state'):
                        if self.websocket.client_state.name != 'CONNECTED':
                            logger.warning(f"⚠️ WebSocket disconnected, stopping ambiance")
                            break
                    
                    # Get next chunk from ambiance audio (loop if needed)
                    start_pos = self._ambiance_position
                    end_pos = start_pos + CHUNK_SIZE
                    
                    if end_pos > ambiance_length:
                        # Need to loop - get remaining from current position and wrap around
                        remaining = ambiance_length - start_pos
                        chunk = ambiance_data[start_pos:ambiance_length]
                        # Get the rest from the beginning
                        wrap_around = CHUNK_SIZE - remaining
                        if wrap_around > 0:
                            chunk = chunk + ambiance_data[:wrap_around]
                        self._ambiance_position = wrap_around
                    else:
                        chunk = ambiance_data[start_pos:end_pos]
                        self._ambiance_position = end_pos
                    
                    # Apply volume from config to avoid interfering with main audio
                    # CRITICAL: Ensure little-endian byte order for Asterisk PCM16 format
                    if chunk != b'\x00' * CHUNK_SIZE and self._ambiance_config.volume < 1.0:
                        # Read as little-endian int16 (standard PCM16 format)
                        audio_np = np.frombuffer(chunk, dtype='<i2')  # '<i2' = little-endian int16
                        audio_np = (audio_np * self._ambiance_config.volume).astype('<i2')
                        # Convert back to bytes with little-endian byte order
                        chunk = audio_np.tobytes('C')  # 'C' order preserves byte order
                    
                    # Queue the chunk (non-blocking, drop if queue is full to avoid blocking)
                    try:
                        self._ambiance_queue.put_nowait(chunk)
                    except asyncio.QueueFull:
                        # Drop chunk if queue is full - ambiance is low priority
                        pass
                    
                    # Wait before generating next chunk (slightly slower than real-time)
                    await asyncio.sleep(generate_interval_sec)
                    
                except Exception as e:
                    logger.error(f"❌ Error in ambiance generator task loop: {e}")
                    await asyncio.sleep(0.1)  # Brief pause before retrying
                    
        except Exception as e:
            logger.error(f"❌ Error in ambiance generator task: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
        finally:
            logger.info(f"🎵 Ambiance generator task stopped for call {self.call_id}")
    
    async def _ambiance_sender_task(self):
        """Background task that sends ambiance chunks from queue to Asterisk.
        
        This runs at a lower priority and ONLY sends during silence periods
        to avoid interfering with the main audio pipeline.
        """
        try:
            SEND_INTERVAL_MS = self._ambiance_config.send_interval_ms
            send_interval_sec = SEND_INTERVAL_MS / 1000.0
            
            logger.info(f"🎵 Starting ambiance sender task for Asterisk (silence-only, non-blocking)")
            
            last_send_time = None
            
            while not self._stop_ambiance:
                try:
                    # Check WebSocket connection (safe check)
                    if hasattr(self.websocket, 'client_state'):
                        if self.websocket.client_state.name != 'CONNECTED':
                            logger.warning(f"⚠️ WebSocket disconnected, stopping ambiance")
                            break
                    
                    # CRITICAL: Only send ambiance during silence periods
                    current_time = time.monotonic()
                    time_since_main_audio = current_time - self._last_main_audio_time
                    
                    # Check if main audio is active or recently active
                    if self._main_audio_active or time_since_main_audio < self._ambiance_config.silence_threshold:
                        # Main audio is active or too recent - skip ambiance
                        await asyncio.sleep(0.1)  # Check again in 100ms
                        continue
                    
                    # Get chunk from queue with timeout (non-blocking)
                    try:
                        chunk = await asyncio.wait_for(
                            self._ambiance_queue.get(),
                            timeout=0.05  # Very short timeout
                        )
                    except asyncio.TimeoutError:
                        # No chunk available, continue loop
                        await asyncio.sleep(0.05)
                        continue
                    
                    # Double-check silence before sending
                    current_time = time.monotonic()
                    time_since_main_audio = current_time - self._last_main_audio_time
                    if self._main_audio_active or time_since_main_audio < self._ambiance_config.silence_threshold:
                        # Main audio became active - drop this chunk
                        continue
                    
                    # Add delay between sends to avoid interfering with main audio
                    if last_send_time is not None:
                        elapsed = current_time - last_send_time
                        if elapsed < send_interval_sec:
                            await asyncio.sleep(send_interval_sec - elapsed)
                    
                    # Send ambiance chunk as raw PCM bytes (non-blocking, catch errors)
                    try:
                        # Use send_bytes with timeout to avoid blocking
                        await asyncio.wait_for(
                            self.websocket.send_bytes(chunk),
                            timeout=0.03  # Very short timeout to avoid blocking
                        )
                        last_send_time = time.monotonic()
                    except asyncio.TimeoutError:
                        # Send timed out, drop this chunk and continue
                        continue
                    except Exception as send_error:
                        # Non-critical error, just log and continue
                        if "close message has been sent" in str(send_error) or "connection closed" in str(send_error).lower():
                            logger.info(f"📞 Call ended - WebSocket closed gracefully")
                            break
                        continue
                    
                except Exception as e:
                    # Non-critical error, continue
                    await asyncio.sleep(0.1)
                    
        except Exception as e:
            logger.debug(f"🎵 Error in ambiance sender task (non-critical): {e}")
        finally:
            logger.info(f"🎵 Ambiance sender task stopped for call {self.call_id}")
    
    async def start_ambiance(self):
        """Start the background ambiance audio tasks (generator and sender).
        
        Uses two separate tasks to avoid interfering with main audio pipeline.
        Only starts if ambiance is enabled in config.
        """
        # Check if ambiance is enabled in config
        if not self._ambiance_config.enabled:
            logger.debug(f"🎵 Ambiance disabled in config for call {self.call_id}")
            return
        
        # Only start if ambiance file is available
        if self._ambiance_file is None:
            logger.debug(f"🎵 Ambiance not started - no file found for call {self.call_id}")
            return
        
        if self._ambiance_task is None or self._ambiance_task.done():
            self._stop_ambiance = False
            # Clear any old chunks from queue
            while not self._ambiance_queue.empty():
                try:
                    self._ambiance_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            
            # Start generator task (creates chunks)
            self._ambiance_task = asyncio.create_task(self._ambiance_generator_task())
            # Start sender task (sends chunks at low priority)
            self._ambiance_sender_task_ref = asyncio.create_task(self._ambiance_sender_task())
            logger.info(f"🎵 Started background ambiance tasks for Asterisk call {self.call_id} (file: {self._ambiance_file}, config: {self._ambiance_config})")
    
    async def stop_ambiance(self):
        """Stop the background ambiance audio tasks."""
        self._stop_ambiance = True
        
        # Stop generator task
        if self._ambiance_task and not self._ambiance_task.done():
            try:
                self._ambiance_task.cancel()
                try:
                    await self._ambiance_task
                except asyncio.CancelledError:
                    pass
            except Exception as e:
                logger.debug(f"🎵 Error stopping ambiance generator: {e}")
        
        # Stop sender task
        if self._ambiance_sender_task_ref and not self._ambiance_sender_task_ref.done():
            try:
                self._ambiance_sender_task_ref.cancel()
                try:
                    await self._ambiance_sender_task_ref
                except asyncio.CancelledError:
                    pass
            except Exception as e:
                logger.debug(f"🎵 Error stopping ambiance sender: {e}")
        
        # Clear queue
        while not self._ambiance_queue.empty():
            try:
                self._ambiance_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        
        logger.info(f"🎵 Stopped ambiance tasks for Asterisk call {self.call_id}")


async def handle_asterisk_websocket(
    websocket: WebSocket, 
    app,
    agent_config_key: Optional[str] = None,
    call_id: Optional[str] = None,
):
    """Handle WebSocket connection from AudioSocket adapter for Asterisk calls.
    
    Args:
        websocket: FastAPI WebSocket connection
        app: FastAPI app instance (for accessing active_calls if needed)
        agent_config_key: Optional key to look up agent config from agent_configs dict
        call_id: Optional call ID (generated if not provided)
    """
    await websocket.accept()

    # Disable Nagle on the underlying TCP socket. AudioSocket frames are only
    # ~323 bytes each, sent every 20 ms — exactly the workload Nagle batches
    # by default. With Nagle enabled, the kernel can hold a frame for up to
    # ~40-200 ms waiting for an ACK or more data, releasing frames in bursts.
    # On the receiving (adapter) side that shows up as gaps where the paced
    # playback queue runs dry, which the listener hears as audio breaks and
    # the adapter-side recording captures as 20 ms-multiple zero-fills.
    # Setting TCP_NODELAY makes each send_bytes hit the wire immediately.
    try:
        import socket as _socket
        _sock = None
        _transport = getattr(websocket, "_transport", None) or (
            getattr(websocket, "client", None) and getattr(websocket.client, "transport", None)
        )
        if _transport is not None and hasattr(_transport, "get_extra_info"):
            _sock = _transport.get_extra_info("socket")
        if _sock is None:
            _scope = getattr(websocket, "scope", None)
            if isinstance(_scope, dict):
                _extensions = _scope.get("extensions") or {}
                _http_info = _extensions.get("http.response.debug") if isinstance(_extensions, dict) else None
                _sock = (_http_info or {}).get("socket") if isinstance(_http_info, dict) else None
        if _sock is not None:
            _sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
            logger.debug("🛰️ TCP_NODELAY enabled on Asterisk AudioSocket WS")
    except Exception as _e:  # never let socket-tuning break call setup
        logger.debug(f"🛰️ TCP_NODELAY tuning skipped: {_e}")

    # Parse query parameters from WebSocket URL
    query_params = dict(websocket.query_params) if hasattr(websocket, 'query_params') else {}
    
    # Use query params if function args not provided
    if not agent_config_key and "agent_config_key" in query_params:
        agent_config_key = query_params["agent_config_key"]
    if not call_id and "call_id" in query_params:
        call_id = query_params["call_id"]
    
    # Extract call_session_id from query params (passed from Ozonetel via Asterisk)
    # NOTE: This might be a UUID from Asterisk, not the actual call_session_id
    # We need to look up MongoDB to get the x_uui (actual call_session_id)
    raw_call_session_id = query_params.get("call_session_id") or query_params.get("session_id")
    
    # Sanitize call_session_id to remove null bytes and invalid characters
    # This prevents URL errors when using call_session_id in API requests
    call_session_id = sanitize_call_session_id(raw_call_session_id)
    
    # CPaaS session IDs are numeric (sid/message from webhook/trigger response).
    # For these calls, we should not rely on UUID->Asterisk-data lookup path.
    is_cpass_session_id = bool(call_session_id and str(call_session_id).isdigit())
    
    if raw_call_session_id and raw_call_session_id != call_session_id:
        logger.warning(
            f"⚠️ Sanitized call_session_id (removed invalid chars): "
            f"original length={len(raw_call_session_id)}, sanitized={call_session_id}"
        )
    
    # Also get UUID from query params (might be the same as call_session_id or separate)
    asterisk_uuid = query_params.get("uuid") or query_params.get("call_uuid") or call_session_id
    
    logger.info(f"📞 Asterisk AudioSocket WebSocket connected (call_session_id: {call_session_id or 'none'}, UUID: {asterisk_uuid or 'none'})")
    
    # Set temporary call_id context early (will be updated with metadata call_id later if available)
    # This ensures all logs during config lookup have a call_id prefix
    context_token = None
    temp_call_id = call_id or call_session_id or asterisk_uuid
    if temp_call_id:
        context_token = set_call_id(temp_call_id)
        logger.info(f"🆔 Set temporary call_id context: {temp_call_id}")
    
    try:
        # Try to get agent config if key is provided
        agent_config = None
        full_agent_config = None
        call_info = None
        matched_call_id = call_id  # Use provided call_id or will be set from matched call
        # True when we extracted authoritative session id from Asterisk payload (x_uui/ucid).
        # In that case, outbound-style lookups should run before inbound fallback.
        has_authoritative_asterisk_session_id = False
        
        # Method 1: Try agent_config_key from query params (if provided)
        # NOTE: agent_configs is a module-level dict from agent_config.py
        # CRITICAL: Use proper locking to prevent race conditions with concurrent calls
        # Multiple calls accessing/modifying agent_configs simultaneously can cause interference
        if agent_config_key:
            # Import lock from agent_config module for thread-safe access
            from agents.services.agent_config import _config_matching_lock
            
            # Use lock to ensure atomic read (prevents reading while another call is deleting)
            async with _config_matching_lock:
                # Use get() with default to avoid KeyError if key is removed concurrently
                full_agent_config = agent_configs.get(agent_config_key)
                # Create a deep copy to prevent shared state between calls
                if full_agent_config:
                    import copy
                    full_agent_config = copy.deepcopy(full_agent_config)
                    agent_config = full_agent_config.get("callData", {}).get("agent_details")
                    logger.info(f"📊 Found agent config for key: {agent_config_key} (isolated copy for call {call_id})")
            
            # Build call_info structure similar to SAN (only if config was found)
            if full_agent_config:
                call_info = {
                    "full_agent_config": full_agent_config,
                    "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                    "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                    "callData": full_agent_config.get("callData", {}),
                }

        # Method 1.5 (CPaaS): If websocket carries numeric session_id, first verify
        # whether it maps to an actual stored outbound config. Only then treat it
        # as authoritative and bypass inbound flow.
        if not full_agent_config and is_cpass_session_id and call_session_id:
            try:
                api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                import httpx
                async with httpx.AsyncClient(timeout=5.0) as client:
                    encoded_call_session_id = quote(call_session_id, safe='')
                    response = await client.get(f"{api_url}/internal/get-config/{encoded_call_session_id}")
                    if response.status_code == 200:
                        result = response.json()
                        api_config = result.get("config")
                        if isinstance(api_config, dict) and isinstance(api_config.get("callData"), dict):
                            config_session_id = str(api_config["callData"].get("call_session_id") or "")
                            if config_session_id == str(call_session_id):
                                full_agent_config = api_config
                                agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                call_info = {
                                    "full_agent_config": full_agent_config,
                                    "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                                    "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                                    "callData": full_agent_config.get("callData", {}),
                                }
                                call_id = config_session_id
                                has_authoritative_asterisk_session_id = True
                                logger.info(
                                    f"✅ CPaaS websocket session_id verified via API config: {call_session_id}. "
                                    f"Will skip UUID-based lookup and inbound fallback."
                                )
                            else:
                                logger.info(
                                    f"📊 Numeric session_id {call_session_id} did not match API config session_id "
                                    f"({config_session_id or 'none'}). Will allow inbound flow."
                                )
                        else:
                            logger.info(
                                f"📊 No API config found for numeric session_id {call_session_id}. "
                                f"Will allow inbound flow."
                            )
                    else:
                        logger.info(
                            f"📊 API lookup status={response.status_code} for numeric session_id {call_session_id}. "
                            f"Will allow inbound flow."
                        )
            except Exception as cpass_probe_err:
                logger.warning(
                    f"⚠️ Error probing CPaaS session_id {call_session_id} via API: {cpass_probe_err}. "
                    f"Will allow inbound flow."
                )
        
        # Method 2: Look up Asterisk call data from MongoDB to get x_uui (call_session_id) and caller phone number
        # CRITICAL: Always try to look up MongoDB first to get the actual x_uui
        # The UUID from WebSocket URL is NOT the call_session_id - we need x_uui from MongoDB
        # The x_uui field contains the actual call_session_id that was sent to Ozonetel
        caller_phone_number = None  # Will be used for phone number-based matching fallback
        
        if not full_agent_config and not is_cpass_session_id:
            try:
                from agents.services.asterisk_calls import asterisk_calls_service
                
                # Try to look up Asterisk call data using UUID
                # The UUID might be in call_session_id param (from AudioSocket adapter) or separate uuid param
                if asterisk_uuid:
                    # Try direct lookup by UUID (with and without dashes)
                    asterisk_call_data = asterisk_calls_service.get_asterisk_call_by_uuid(asterisk_uuid)
                    
                    # If not found, try with dashes added (UUID format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
                    if not asterisk_call_data and len(asterisk_uuid) == 32:
                        # Try adding dashes: 871016343d974071bc10d2eeab172961 -> 87101634-3d97-4071-bc10-d2eeab172961
                        uuid_with_dashes = f"{asterisk_uuid[:8]}-{asterisk_uuid[8:12]}-{asterisk_uuid[12:16]}-{asterisk_uuid[16:20]}-{asterisk_uuid[20:]}"
                        asterisk_call_data = asterisk_calls_service.get_asterisk_call_by_uuid(uuid_with_dashes)
                    
                    if asterisk_call_data:
                        def _clean_session_candidate(value):
                            if value is None:
                                return None
                            value_str = str(value).strip()
                            if not value_str:
                                return None
                            # Treat placeholders as missing to allow next fallback candidate.
                            if value_str.upper() in {"NA", "N/A", "NONE", "NULL"}:
                                return None
                            return value_str

                        original_data = asterisk_call_data.get("original_data") or {}

                        # Priority:
                        # 1) x_uui (legacy Ozonetel)
                        # 2) ucid/UCID (CPaaS message id)
                        session_id_from_asterisk = _clean_session_candidate(
                            asterisk_call_data.get("x_uui")
                            or asterisk_call_data.get("X_UUI")
                            or asterisk_call_data.get("x-uui")
                        )
                        if not session_id_from_asterisk and isinstance(original_data, dict):
                            session_id_from_asterisk = _clean_session_candidate(
                                original_data.get("x_uui")
                                or original_data.get("X_UUI")
                                or original_data.get("x-uui")
                            )
                        if not session_id_from_asterisk:
                            session_id_from_asterisk = _clean_session_candidate(
                                asterisk_call_data.get("ucid")
                                or asterisk_call_data.get("UCID")
                            )
                        if not session_id_from_asterisk and isinstance(original_data, dict):
                            session_id_from_asterisk = _clean_session_candidate(
                                original_data.get("ucid")
                                or original_data.get("UCID")
                            )
                        
                        if session_id_from_asterisk:
                            # Use x_uui/ucid as call_session_id for matching
                            call_session_id = str(session_id_from_asterisk)
                            logger.info(
                                f"✅ Found session_id from MongoDB (by UUID): {call_session_id} "
                                f"(UUID: {asterisk_uuid})"
                            )
                            
                            # CRITICAL: Immediately look up agent config from MongoDB using x-uui (call_session_id)
                            # This MUST happen before any other matching methods to ensure correct config is used
                            # The x-uui is the authoritative identifier that links Asterisk call to Ozonetel call config
                            try:
                                from agents.services.call_details import get_call_by_session_id
                                logger.info(f"📊 CRITICAL: Looking up agent config from MongoDB using session_id: {call_session_id}")
                                
                                call_record = await get_call_by_session_id(call_session_id)
                                if call_record:
                                    mongo_full_config = call_record.get("full_agent_config")
                                    if mongo_full_config:
                                        # Validate that the call_session_id in the config matches Asterisk session id
                                        config_call_session_id = mongo_full_config.get("callData", {}).get("call_session_id")
                                        if config_call_session_id == call_session_id:
                                            full_agent_config = mongo_full_config
                                            agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                            has_authoritative_asterisk_session_id = True
                                            
                                            # Build call_info structure
                                            call_data = full_agent_config.get("callData", {})
                                            from_phone = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
                                            to_phone = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
                                            
                                            call_info = {
                                                "full_agent_config": full_agent_config,
                                                "agent_id": call_data.get("agent_id") if isinstance(call_data, dict) else None,
                                                "metadata": call_data.get("metadata", {}) if isinstance(call_data, dict) else {},
                                                "callData": call_data,
                                                "from_phone": from_phone,
                                                "to_phone": to_phone,
                                            }
                                            
                                            call_id = call_session_id
                                            
                                            logger.info(
                                                f"✅ CRITICAL: Found agent config from MongoDB using session_id: {call_session_id} "
                                                f"(UUID: {asterisk_uuid}, agent_id: {call_data.get('agent_id') if isinstance(call_data, dict) else 'unknown'})"
                                            )
                                        else:
                                            logger.error(
                                                f"❌ CRITICAL: Config call_session_id mismatch! "
                                                f"session_id from Asterisk: {call_session_id}, "
                                                f"call_session_id in config: {config_call_session_id}. "
                                                f"Rejecting config to prevent wrong call match."
                                            )
                                    else:
                                        logger.warning(f"⚠️ Call record found for session_id {call_session_id} but full_agent_config is missing")
                                else:
                                    logger.warning(f"⚠️ No call record found in MongoDB for session_id: {call_session_id}")
                            except Exception as mongo_config_err:
                                logger.warning(f"⚠️ Error looking up agent config from MongoDB using session_id: {mongo_config_err}")
                                import traceback
                                logger.debug(traceback.format_exc())

                            # If MongoDB doesn't have config yet, verify via Agent API before
                            # deciding whether to suppress inbound fallback.
                            if not full_agent_config and call_session_id:
                                try:
                                    api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                    import httpx
                                    async with httpx.AsyncClient(timeout=5.0) as client:
                                        encoded_sid = quote(call_session_id, safe='')
                                        api_resp = await client.get(f"{api_url}/internal/get-config/{encoded_sid}")
                                        if api_resp.status_code == 200:
                                            api_result = api_resp.json()
                                            api_config = api_result.get("config")
                                            if isinstance(api_config, dict) and isinstance(api_config.get("callData"), dict):
                                                api_cfg_sid = str(api_config["callData"].get("call_session_id") or "")
                                                if api_cfg_sid == call_session_id:
                                                    full_agent_config = api_config
                                                    agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                                    call_info = {
                                                        "full_agent_config": full_agent_config,
                                                        "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                                                        "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                                                        "callData": full_agent_config.get("callData", {}),
                                                    }
                                                    call_id = call_session_id
                                                    has_authoritative_asterisk_session_id = True
                                                    logger.info(
                                                        f"✅ Verified session_id via Agent API: {call_session_id}. "
                                                        f"Will defer inbound fallback."
                                                    )
                                                else:
                                                    logger.info(
                                                        f"📊 Agent API config sid mismatch for {call_session_id} "
                                                        f"(config sid: {api_cfg_sid or 'none'}). Inbound fallback allowed."
                                                    )
                                            else:
                                                logger.info(
                                                    f"📊 Agent API has no config for session_id {call_session_id}. "
                                                    f"Inbound fallback allowed."
                                                )
                                        else:
                                            logger.info(
                                                f"📊 Agent API lookup returned {api_resp.status_code} for session_id "
                                                f"{call_session_id}. Inbound fallback allowed."
                                            )
                                except Exception as api_probe_err:
                                    logger.warning(
                                        f"⚠️ Error probing session_id {call_session_id} in Agent API: {api_probe_err}. "
                                        f"Inbound fallback allowed."
                                    )
                        else:
                            logger.warning(
                                f"⚠️ Asterisk call data found but no x_uui/ucid field "
                                f"(UUID: {asterisk_uuid}). Cannot match with Ozonetel call."
                            )
                        
                        # Extract caller phone number for fallback matching
                        # For inbound calls: use "caller" field
                        # For outbound calls: use "caller" field (which represents the "to" number)
                        caller_phone_number = asterisk_call_data.get("caller")
                        if not caller_phone_number and asterisk_call_data.get("original_data"):
                            caller_phone_number = asterisk_call_data["original_data"].get("caller")
                        
                        if caller_phone_number:
                            logger.info(f"✅ Extracted caller phone number from Asterisk data: {caller_phone_number}")
                    else:
                        logger.debug(f"⚠️ No Asterisk call data found in MongoDB for UUID: {asterisk_uuid}")
                else:
                    # CRITICAL: DO NOT fall back to "most recent call" - this can match the WRONG call in concurrent scenarios
                    # We MUST have UUID to ensure correct call matching
                    # If UUID is not available, we cannot safely match the call and should not proceed
                    logger.error(
                        f"❌ CRITICAL: UUID not available in WebSocket URL. "
                        f"Cannot safely match call without UUID. "
                        f"Rejecting to prevent wrong call match. "
                        f"This is a critical safety check to ensure correct call-to-config mapping."
                    )
                        
            except Exception as db_lookup_err:
                logger.warning(f"⚠️ Error looking up Asterisk call data from MongoDB: {db_lookup_err}")
                import traceback
                logger.debug(traceback.format_exc())
        elif not full_agent_config and is_cpass_session_id:
            logger.debug(
                f"📊 UUID-based Asterisk lookup bypassed for numeric session_id: {call_session_id}"
            )
        
        # Method 2.5: Handle INBOUND calls by fetching agent config from API
        # For inbound calls, we don't have pre-stored config, so we need to fetch it.
        # IMPORTANT: If Asterisk already provided authoritative session id (x_uui/ucid),
        # defer inbound handling and let outbound/session-id lookups run first.
        if not full_agent_config and not has_authoritative_asterisk_session_id:
            try:
                from agents.services.asterisk_calls import asterisk_calls_service
                
                # Check if we have Asterisk call data with direction="inbound"
                if asterisk_uuid:
                    asterisk_call_data = asterisk_calls_service.get_asterisk_call_by_uuid(asterisk_uuid)
                    
                    # If not found with UUID as-is, try with dashes
                    if not asterisk_call_data and len(asterisk_uuid) == 32:
                        uuid_with_dashes = f"{asterisk_uuid[:8]}-{asterisk_uuid[8:12]}-{asterisk_uuid[12:16]}-{asterisk_uuid[16:20]}-{asterisk_uuid[20:]}"
                        asterisk_call_data = asterisk_calls_service.get_asterisk_call_by_uuid(uuid_with_dashes)
                    
                    if asterisk_call_data:
                        call_direction = asterisk_call_data.get("direction", "").lower()
                        
                        if call_direction == "inbound":
                            logger.info(f"🔵 Detected INBOUND call - will fetch agent config from API")
                            
                            # Identify provider from Asterisk data (stored via /twilio/call/start etc.) - agent config provider is not used for inbound
                            asterisk_provider = (asterisk_call_data.get("provider") or (asterisk_call_data.get("original_data") or {}).get("provider") or "")
                            asterisk_provider_str = (asterisk_provider if isinstance(asterisk_provider, str) else str(asterisk_provider)).lower()
                            is_twilio_inbound = asterisk_provider_str == "twilio"
                            # For Twilio: callsid is the unique call id and will be the session_id
                            twilio_callsid = asterisk_call_data.get("callsid") or (asterisk_call_data.get("original_data") or {}).get("callsid") if is_twilio_inbound else None
                            if is_twilio_inbound and twilio_callsid:
                                logger.info(f"🔵 Twilio inbound call (provider=twilio from Asterisk data) - using CallSid as session_id: {twilio_callsid}")
                            
                            # Extract DID and caller number for inbound call
                            did_number = asterisk_call_data.get("did", "")
                            caller_number = asterisk_call_data.get("caller", "")
                            
                            # Clean phone numbers (remove + prefix if present)
                            if did_number.startswith("+"):
                                did_number = did_number[1:]
                            if caller_number.startswith("+"):
                                caller_number = caller_number[1:]
                            
                            logger.info(f"🔵 Inbound call details - DID: {did_number}, Caller: {caller_number}")
                            
                            # OzonTel inbound: create unique session_id as soon as call is detected (before API)
                            ozonetel_inbound_session_id = None
                            if not is_twilio_inbound:
                                ozonetel_inbound_session_id = f"ozonetel_inbound_{uuid.uuid4().hex}"
                                logger.info(f"🔵 OzonTel inbound: created unique session_id: {ozonetel_inbound_session_id}")
                            
                            if did_number and caller_number:
                                try:
                                    import httpx
                                    
                                    # Fetch agent config from guest API
                                    backend_base_url = os.environ.get("BACKEND_BASE_URL", "https://tryunleashx.com")
                                    guest_api_url = f"{backend_base_url}/api/guest/agent-deatils-mobile"
                                    params = {
                                        "agent_id": did_number,
                                        "incoming_number": caller_number
                                    }
                                    
                                    logger.info(f"🔵 Fetching inbound call config from: {guest_api_url}?agent_id={did_number}&incoming_number={caller_number}")
                                    
                                    async with httpx.AsyncClient(timeout=10.0) as client:
                                        response = await client.get(guest_api_url, params=params)
                                        
                                        if response.status_code == 200:
                                            api_response = response.json()
                                            logger.debug(f"🔵 Inbound API response: {api_response}")
                                            
                                            # Check if API returned success (check for error: false or code: 200)
                                            is_success = (
                                                api_response.get("error") == False or 
                                                api_response.get("code") == 200
                                            )
                                            
                                            if is_success and api_response.get("data"):
                                                data = api_response["data"]
                                                
                                                # Extract agent_details from data (same structure as outbound)
                                                agent_details = data.get("agent_details", {})
                                                
                                                # Inbound provider comes from Asterisk data only (not from agent config API)
                                                # Twilio: use CallSid as session_id and provider 1
                                                # OzonTel inbound: generate unique session_id as soon as call comes in (one per call)
                                                api_call_id = data.get("call_id", "")
                                                api_metadata = data.get("metadata", {})
                                                if is_twilio_inbound and twilio_callsid:
                                                    session_id = twilio_callsid
                                                    inbound_provider = 1  # Twilio (from Asterisk provider="twilio")
                                                else:
                                                    # OzonTel inbound: use unique session_id created when call was detected
                                                    session_id = ozonetel_inbound_session_id or f"ozonetel_inbound_{uuid.uuid4().hex}"
                                                    inbound_provider = 8  # OzonTel
                                                
                                                # company_id/workspace_id live inside the API response's callData
                                                # object. Read them from there (falling back to data top-level) so
                                                # the cost webhook gets real IDs instead of 0.
                                                api_call_data = data.get("callData", {}) if isinstance(data.get("callData"), dict) else {}
                                                resolved_company_id = api_call_data.get("company_id") or data.get("company_id")
                                                resolved_workspace_id = api_call_data.get("workspace_id") or data.get("workspace_id")

                                                # Build full_agent_config structure matching outbound call format
                                                # This ensures inbound calls work exactly like outbound calls
                                                full_agent_config = {
                                                    "callData": {
                                                        "agent_id": str(data.get("agent_id", did_number)),
                                                        "agent_details": agent_details,
                                                        "from_phone": data.get("from_phone", caller_number),
                                                        "to_phone": data.get("to_phone", caller_number),
                                                        "call_session_id": session_id,  # Twilio: CallSid; OzonTel: unique ozonetel_inbound_<uuid>
                                                        "direction": "inbound",
                                                        "provider": inbound_provider,
                                                        "status_callback": data.get("status_callback", ""),
                                                        "company_id": resolved_company_id,
                                                        "workspace_id": resolved_workspace_id,
                                                        "track_id": data.get("track_id", api_metadata.get("track_id", "")),
                                                        "context_id": data.get("context_id", ""),
                                                        "number_context": data.get("number_context", ""),
                                                        "metadata": {
                                                            # Include all metadata from API response (merge data.metadata with top-level)
                                                            "call_id": api_call_id if api_call_id else session_id,  # Use API call_id if available, else fallback to session_id
                                                            "api_call_id": api_call_id,  # Backend reference; session_id is our unique id
                                                            "agent_id": data.get("agent_id"),
                                                            "company_id": resolved_company_id,
                                                            "workspace_id": resolved_workspace_id,
                                                            "phone_number": data.get("to_phone", caller_number),
                                                            "voice_infra": api_metadata.get("voice_infra", "unleashx"),
                                                            "track_id": data.get("track_id", api_metadata.get("track_id", "")),
                                                            "provider": inbound_provider,
                                                            "execution_id": api_metadata.get("execution_id", ""),
                                                            "workflow_id": api_metadata.get("workflow_id", 0),
                                                            "node_id": api_metadata.get("node_id", 0),
                                                            "rate_limit": api_metadata.get("rate_limit", 0),
                                                            "no_of_channels": api_metadata.get("no_of_channels", 0),
                                                            "encoding": api_metadata.get("encoding", ""),
                                                            "packet_size": api_metadata.get("packet_size", 0),
                                                            "disposition_options": api_metadata.get("disposition_options", []),
                                                            # Include voice_agent_token from API response (can be in data or api_metadata)
                                                            "voice_agent_token": data.get("voice_agent_token") or api_metadata.get("voice_agent_token"),
                                                            # Asterisk-specific metadata
                                                            "uuid": asterisk_uuid,
                                                            "did": did_number,
                                                            "caller": caller_number,
                                                            "inbound_call": True,
                                                            **({"callsid": twilio_callsid} if is_twilio_inbound and twilio_callsid else {}),
                                                        }
                                                    }
                                                }
                                                
                                                agent_config = agent_details
                                                call_id = session_id
                                                call_session_id = session_id
                                                matched_call_id = session_id
                                                
                                                # Build call_info structure (matching outbound format)
                                                call_info = {
                                                    "full_agent_config": full_agent_config,
                                                    "agent_id": str(data.get("agent_id", did_number)),
                                                    "metadata": full_agent_config["callData"]["metadata"],
                                                    "callData": full_agent_config["callData"],
                                                    "from_phone": data.get("from_phone", caller_number),
                                                    "to_phone": data.get("to_phone", caller_number),
                                                }

                                                # Apply the SAME template replacement behavior as outbound (/agent-config).
                                                # Inbound calls don't pass through agents/services/agent_config.py:create_agent_config,
                                                # so we must render {{...}} placeholders here before agent.py constructs the system prompt.
                                                try:
                                                    metadata_dict = (
                                                        full_agent_config.get("callData", {}).get("metadata", {})
                                                        if isinstance(full_agent_config, dict)
                                                        else {}
                                                    )
                                                    agent_details_block = full_agent_config.get("callData", {}).get("agent_details", {})
                                                    assistant_block = (
                                                        agent_details_block.get("assistant", {})
                                                        if isinstance(agent_details_block, dict)
                                                        else {}
                                                    )

                                                    if isinstance(metadata_dict, dict) and isinstance(assistant_block, dict):
                                                        original_prompt = assistant_block.get("prompt")
                                                        if isinstance(original_prompt, str) and original_prompt:
                                                            assistant_block["prompt"] = replace_template_variables(
                                                                original_prompt, metadata_dict, call_id
                                                            )

                                                        original_initial_message = assistant_block.get("initial_message")
                                                        if isinstance(original_initial_message, str) and original_initial_message:
                                                            assistant_block["initial_message"] = replace_template_variables(
                                                                original_initial_message, metadata_dict, call_id
                                                            )

                                                        flow_data = assistant_block.get("flow")
                                                        if isinstance(flow_data, dict) and flow_data:
                                                            assistant_block["flow"] = replace_flow_node_variables(
                                                                flow_data, metadata_dict, call_id
                                                            )
                                                except Exception as tmpl_err:
                                                    logger.warning(
                                                        f"⚠️ Inbound template replacement failed for call {call_id}: {tmpl_err}"
                                                    )
                                                
                                                # Save initial call record in MongoDB (same as outbound) when inbound API returns config
                                                try:
                                                    from agents.services.call_details import create_initial_call_record
                                                    call_info_for_db = {
                                                        "from_phone": call_info.get("from_phone", caller_number),
                                                        "to_phone": call_info.get("to_phone", caller_number),
                                                        "provider": inbound_provider,
                                                        "inbound_agent_config": api_response,  # Save exact payload from inbound API
                                                    }
                                                    asyncio.create_task(
                                                        create_initial_call_record(
                                                            call_id=call_id,
                                                            agent_config=full_agent_config,
                                                            call_info=call_info_for_db,
                                                        )
                                                    )
                                                    logger.info(f"📋 Saved initial call record for inbound call in MongoDB: {call_id}" + (" (Twilio CallSid)" if is_twilio_inbound else " (OzonTel unique session_id)"))
                                                except Exception as db_err:
                                                    logger.warning(f"⚠️ Failed to save initial call record for inbound call {call_id}: {db_err}")
                                                
                                                logger.info(f"✅ Successfully fetched agent config for INBOUND call (DID: {did_number}, Caller: {caller_number}, call_id: {call_id})")
                                                logger.info(f"✅ Using session_id: {call_id}" + (" (Twilio CallSid)" if is_twilio_inbound else " (OzonTel unique id)"))
                                                # Note: MCP initialize will be called later in the general code path (line ~1403) for all calls
                                            else:
                                                error_msg = api_response.get("message", "Unknown error")
                                                error_code = api_response.get("code", "unknown")
                                                logger.error(f"❌ Inbound API returned error: {error_msg} (code: {error_code})")
                                        else:
                                            logger.error(f"❌ Inbound API returned status {response.status_code}: {response.text[:200]}")
                                            
                                except Exception as inbound_api_err:
                                    logger.error(f"❌ Error fetching inbound call config from API: {inbound_api_err}")
                                    import traceback
                                    logger.error(traceback.format_exc())
                            else:
                                logger.warning(f"⚠️ Inbound call detected but missing DID ({did_number}) or Caller ({caller_number})")
                        else:
                            logger.debug(f"📊 Call direction is '{call_direction}' - not inbound, will use normal matching")
                            
            except Exception as inbound_check_err:
                logger.warning(f"⚠️ Error checking for inbound call: {inbound_check_err}")
                import traceback
                logger.debug(traceback.format_exc())
        elif not full_agent_config and has_authoritative_asterisk_session_id:
            logger.info(
                f"📊 Deferring inbound fallback because authoritative session_id is available: {call_session_id}"
            )
        
        # CRITICAL: ONLY x-uui matching is allowed - no fallback methods
        # x-uui matching happens in Method 2 (lines 511-567) and immediately fetches agent config
        # All other matching methods (call_matcher, active_calls, API phone number matching) are disabled
        # to ensure correct call-to-config mapping and prevent wrong matches
        if False and not full_agent_config:  # DISABLED: Only x-uui matching is allowed
            try:
                from agents.telephony.call_matcher import get_call_matcher
                call_matcher = await get_call_matcher()
                
                # Match call - uses call_session_id if provided (now may be from MongoDB lookup), otherwise phone number matching
                # Phone number matching matches by caller number from Asterisk data (inbound: caller, outbound: to number)
                # NOTE: match_call() is thread-safe and atomic - only one call can match a pending call
                matched_call = await call_matcher.match_call(
                    call_session_id=call_session_id,
                    phone_number=caller_phone_number,
                    max_age_seconds=300.0,  # 5 minutes - only match recent calls
                )
                
                if matched_call:
                    # CRITICAL: Set these IMMEDIATELY to preserve them for concurrent calls
                    # This ensures that even if later code fails, the matched config is preserved
                    # The CallMatcher lock ensures only one call can match each pending call
                    full_agent_config = matched_call.full_agent_config
                    agent_config = matched_call.agent_config
                    unique_call_key = matched_call.unique_call_key
                    matched_call_id = matched_call.call_session_id
                    
                    # Use the matched call_session_id as call_id
                    call_id = matched_call.call_session_id
                    agent_config_key = unique_call_key
                    
                    match_method = "session_id" if call_session_id else "phone_number"
                    try:
                        # Calculate age for logging (wrap in try-except to handle any datetime issues)
                        age_seconds = 0
                        if matched_call.created_at:
                            age_seconds = (datetime.now(timezone.utc) - matched_call.created_at).total_seconds()
                        logger.info(
                            f"✅ Matched Ozonetel call via call matcher ({match_method}): {matched_call.call_session_id} "
                            f"(phone: {matched_call.phone_number}, age: {age_seconds:.0f}s)"
                        )
                    except Exception as age_err:
                        logger.warning(f"⚠️ Error calculating call age: {age_err}, continuing anyway")
                    
                    # Build call_info structure with phone numbers
                    # CRITICAL: Extract phone numbers from full_agent_config to ensure they're available
                    if full_agent_config:
                        call_data = full_agent_config.get("callData", {})
                        from_phone = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
                        to_phone = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
                        
                        call_info = {
                            "full_agent_config": full_agent_config,
                            "agent_id": call_data.get("agent_id") if isinstance(call_data, dict) else None,
                            "metadata": call_data.get("metadata", {}) if isinstance(call_data, dict) else {},
                            "callData": call_data,
                            # CRITICAL: Include phone numbers at top level for easy access
                            "from_phone": from_phone,
                            "to_phone": to_phone,
                        }
                        
                        logger.info(
                            f"✅ Extracted phone numbers from matched call config: from={from_phone}, to={to_phone}"
                        )
                    
                    # CRITICAL: For phone number-based matching, validate phone number to prevent wrong matches
                    # This is essential for concurrent calls without call_session_id
                    # NOTE: This is now mostly redundant as phone matching is done in CallMatcher
                    if match_method == "phone_number":
                        # Try to get phone number from Asterisk (if available in query params or headers)
                        # This is a safety check to prevent matching wrong calls
                        asterisk_phone = query_params.get("phone_number") or query_params.get("to_phone")
                        
                        if asterisk_phone and to_phone:
                            # Normalize both for comparison
                            def normalize_phone(p):
                                # Remove non-digits
                                digits = ''.join(filter(str.isdigit, str(p)))
                                # Remove leading country code if present (keep last 10 digits)
                                if len(digits) > 10:
                                    digits = digits[-10:]
                                return digits
                            
                            asterisk_normalized = normalize_phone(asterisk_phone)
                            matched_normalized = normalize_phone(to_phone)
                            
                            if asterisk_normalized and matched_normalized and asterisk_normalized != matched_normalized:
                                error_msg = (
                                    f"❌ CRITICAL: Phone number mismatch in phone-based matching! "
                                    f"Asterisk phone: {asterisk_phone} (normalized: {asterisk_normalized}), "
                                    f"Matched call phone: {to_phone} (normalized: {matched_normalized}). "
                                    f"This indicates wrong call match. Rejecting to prevent data mismatch."
                                )
                                logger.error(error_msg)
                                # Clear the matched config to prevent wrong call
                                full_agent_config = None
                                agent_config = None
                                call_info = None
                                matched_call = None
                                # Continue to next lookup method (API/MongoDB)
                                logger.warning(
                                    f"⚠️ Rejected phone-based match due to phone mismatch. "
                                    f"Will try API/MongoDB lookup with call_session_id if available."
                                )
                            elif asterisk_normalized == matched_normalized:
                                logger.info(
                                    f"✅ Phone number validation passed: {asterisk_phone} matches {to_phone}"
                                )
                        else:
                            logger.warning(
                                f"⚠️ Cannot validate phone number for phone-based match: "
                                f"asterisk_phone={asterisk_phone}, matched_to_phone={to_phone}. "
                                f"Proceeding with match but this is risky for concurrent calls."
                            )
                    
                    # Validate the matched config is fresh (not from a previous call)
                    # Check if config was registered recently (within last hour)
                    # NOTE: Even if validation fails, we keep the config (it was matched, so it's likely correct)
                    try:
                        if matched_call.created_at:
                            age_seconds = (datetime.now(timezone.utc) - matched_call.created_at).total_seconds()
                            if age_seconds > 3600:  # Older than 1 hour - likely stale
                                logger.warning(
                                    f"⚠️ Matched call config is {age_seconds:.0f}s old (> 1 hour). "
                                    f"May be stale, but using it anyway. call_session_id: {matched_call.call_session_id}"
                                )
                                # Don't clear full_agent_config - keep it since it was matched
                            else:
                                logger.info(
                                    f"✅ Validated matched config is fresh (age: {age_seconds:.0f}s)"
                                )
                    except Exception as validation_err:
                        logger.warning(f"⚠️ Error validating call age: {validation_err}, using matched config anyway")
                        # Don't clear full_agent_config - keep it since it was matched
                    
                    # Also try to get from agent_configs using unique_call_key (if config is valid)
                    # CRITICAL: Use proper locking to prevent race conditions with concurrent calls
                    if full_agent_config and unique_call_key:
                        try:
                            from agents.services.agent_config import _config_matching_lock
                            import copy
                            
                            # Use lock to ensure atomic read (prevents reading while another call is deleting)
                            async with _config_matching_lock:
                                stored_config = agent_configs.get(unique_call_key)
                                if stored_config:
                                    # Create deep copy to prevent shared state between calls
                                    stored_config = copy.deepcopy(stored_config)
                                    # Double-check the unique_call_key matches the matched call
                                    stored_session_id = stored_config.get("callData", {}).get("call_session_id")
                                    if stored_session_id == matched_call.call_session_id:
                                        logger.info(f"📊 Also found config in agent_configs for key: {unique_call_key} (isolated copy for call {call_id})")
                                        full_agent_config = stored_config
                                        agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                    else:
                                        logger.warning(
                                            f"⚠️ unique_call_key {unique_call_key} exists but session_id mismatch. "
                                            f"Expected: {matched_call.call_session_id}, Found: {stored_session_id}. "
                                            f"Using matched call config instead."
                                        )
                        except Exception as config_err:
                            logger.warning(f"⚠️ Error checking agent_configs: {config_err}, using matched config")
                else:
                    # CallMatcher didn't find a match - this is expected in multi-container setups
                    # We'll fall back to API lookup below
                    if call_session_id:
                        logger.debug(
                            f"⚠️ No matching call found in call matcher for session_id: {call_session_id}. "
                            f"Will try API lookup (multi-container scenario)."
                        )
                    else:
                        logger.debug(
                            f"⚠️ No matching call found via call matcher (phone number-based matching). "
                            f"Will try API lookup (multi-container scenario)."
                        )
            except Exception as e:
                # CRITICAL: Log error but preserve any config that was already set
                # This ensures that if config was set before the error, it's not lost
                logger.warning(f"⚠️ Error matching call via call matcher (will try API): {e}")
                import traceback
                logger.debug(f"⚠️ CallMatcher error traceback: {traceback.format_exc()}")
                # NOTE: full_agent_config may have been set before the error, so we don't clear it here
                # The API/MongoDB lookup below will only run if full_agent_config is still None
        
        # CRITICAL: ONLY x-uui matching is allowed - no fallback methods
        if False and not full_agent_config and call_session_id:  # DISABLED: Only x-uui matching is allowed
            try:
                # Access active_calls from app.state (set by setup_asterisk_routes)
                active_calls = None
                if hasattr(app, 'state') and hasattr(app.state, 'active_calls'):
                    active_calls = app.state.active_calls
                
                if active_calls and call_session_id in active_calls:
                    matched_call_data = active_calls[call_session_id]
                    if matched_call_data.get("provider") == 8:
                        # Validate this is a recent call (not stale)
                        call_timestamp = matched_call_data.get("timestamp")
                        if call_timestamp:
                            from datetime import datetime, timezone
                            try:
                                call_time = datetime.fromisoformat(call_timestamp.replace('Z', '+00:00'))
                                age_seconds = (datetime.now(timezone.utc) - call_time).total_seconds()
                                if age_seconds > 3600:  # Older than 1 hour - likely stale
                                    logger.warning(
                                        f"⚠️ Found config in active_calls but it's {age_seconds:.0f}s old - likely stale. "
                                        f"Rejecting to prevent wrong config."
                                    )
                                else:
                                    full_agent_config = matched_call_data.get("full_agent_config")
                                    agent_config = matched_call_data.get("agent_config")
                                    unique_call_key = matched_call_data.get("unique_call_key")
                                    matched_call_id = call_session_id
                                    
                                    logger.info(
                                        f"📊 Found provider 8 call config from active_calls by session_id: {matched_call_id} "
                                        f"(age: {age_seconds:.0f}s)"
                                    )
                                    
                                    # Update the matched call's status
                                    matched_call_data["status"] = "connecting"
                                    
                                    # Build call_info structure
                                    if full_agent_config:
                                        call_info = {
                                            "full_agent_config": full_agent_config,
                                            "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                                            "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                                            "callData": full_agent_config.get("callData", {}),
                                        }
                                        call_id = matched_call_id
                                        agent_config_key = unique_call_key
                            except Exception as time_err:
                                logger.warning(f"⚠️ Error validating call timestamp: {time_err}")
            except Exception as e:
                logger.warning(f"⚠️ Error looking up config from active_calls: {e}")
        
        # Method 3: API lookup (for multi-container scenarios)
        # This is critical when CallMatcher is in a different container/process
        # Supports both direct lookup (by call_session_id) and phone number-based matching (fallback)
        if not full_agent_config:
            try:
                api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                import httpx
                # Use longer timeout for API lookup (10 seconds) to handle slow API responses
                async with httpx.AsyncClient(timeout=10.0) as client:
                    # Method 3a: Direct lookup by call_session_id (preferred, most reliable)
                    if call_session_id:
                        logger.info(f"📊 Attempting API lookup for call_session_id: {call_session_id}")
                        try:
                            # URL-encode call_session_id to handle special characters and null bytes
                            # This prevents InvalidURL errors when call_session_id contains invalid characters
                            encoded_call_session_id = quote(call_session_id, safe='')
                            response = await client.get(f"{api_url}/internal/get-config/{encoded_call_session_id}")
                            logger.debug(f"📊 API lookup response status: {response.status_code}")
                            
                            if response.status_code == 200:
                                result = response.json()
                                api_config = result.get("config")
                                api_status = result.get("status")
                                
                                logger.debug(f"📊 API lookup result - status: {api_status}, has_config: {api_config is not None}")
                                
                                if api_config:
                                    # Validate config has expected structure
                                    if "callData" in api_config:
                                        full_agent_config = api_config
                                        agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                        
                                        # Mark as matched in API to prevent reuse (non-blocking)
                                        try:
                                            await asyncio.wait_for(
                                                client.post(
                                                    f"{api_url}/internal/mark-config-matched",
                                                    json={"call_id": call_session_id}
                                                ),
                                                timeout=2.0
                                            )
                                        except Exception:
                                            pass  # Non-critical - marking as matched is optional
                                        
                                        logger.info(
                                            f"✅ Found agent config from API (by call_session_id): {call_session_id} "
                                            f"(status={api_status})"
                                        )
                                        
                                        # CRITICAL: Also store the config with Asterisk UUID as key for future lookups
                                        # This ensures that if Asterisk generates its own UUID, we can still match it
                                        # Store it as a secondary key (non-blocking)
                                        try:
                                            # Extract UUID hex from call_session_id if it's a raw UUID
                                            asterisk_uuid_hex = None
                                            if len(call_session_id) == 32 and all(c in '0123456789abcdefABCDEF' for c in call_session_id.lower()):
                                                asterisk_uuid_hex = call_session_id.lower()
                                            
                                            if asterisk_uuid_hex:
                                                # Store config with Asterisk UUID as additional key
                                                await asyncio.wait_for(
                                                    client.post(
                                                        f"{api_url}/internal/store-call-config",
                                                        json={"call_id": asterisk_uuid_hex, "config": full_agent_config}
                                                    ),
                                                    timeout=2.0
                                                )
                                                logger.debug(f"📊 Also stored config with Asterisk UUID key: {asterisk_uuid_hex}")
                                        except Exception as store_err:
                                            logger.debug(f"⚠️ Failed to store config with Asterisk UUID key (non-critical): {store_err}")
                                        
                                        call_info = {
                                            "full_agent_config": full_agent_config,
                                            "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                                            "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                                            "callData": full_agent_config.get("callData", {}),
                                        }
                                        
                                        # Use the original call_session_id from config, not the Asterisk UUID
                                        stored_call_session_id = full_agent_config.get("callData", {}).get("call_session_id")
                                        call_id = stored_call_session_id or call_session_id
                                    else:
                                        logger.warning(
                                            f"⚠️ API config missing callData structure - rejecting to prevent wrong config"
                                        )
                                else:
                                    logger.warning(
                                        f"⚠️ API get-config returned no config for call_session_id: {call_session_id} "
                                        f"(status={api_status}). This may indicate config was not stored or already matched."
                                    )
                            elif response.status_code == 404:
                                logger.debug(
                                    f"📊 API config not found for call_session_id: {call_session_id} (404). "
                                    f"Will try MongoDB lookup."
                                )
                            else:
                                logger.warning(
                                    f"⚠️ API get-config HTTP {response.status_code} for call_session_id: {call_session_id}. "
                                    f"Response: {response.text[:200]}"
                                )
                        except httpx.TimeoutException:
                            logger.warning(
                                f"⚠️ API lookup timeout for call_session_id: {call_session_id}. "
                                f"API may be slow or unreachable. Will try MongoDB lookup."
                            )
                        except httpx.ConnectError:
                            logger.warning(
                                f"⚠️ Cannot connect to API at {api_url} for call_session_id: {call_session_id}. "
                                f"Will try MongoDB lookup."
                            )
                        except Exception as api_lookup_err:
                            logger.warning(
                                f"⚠️ API lookup error for call_session_id {call_session_id}: {api_lookup_err}. "
                                f"Will try MongoDB lookup."
                            )
                            import traceback
                            logger.debug(f"⚠️ API lookup traceback: {traceback.format_exc()}")
                    
                    # CRITICAL: ONLY x-uui matching is allowed - phone number-based API lookup is disabled
                    # to ensure correct call-to-config mapping and prevent wrong matches
                    if False and not full_agent_config:  # DISABLED: Only x-uui matching is allowed
                        try:
                            # Try to get phone number from query params for validation
                            api_phone = query_params.get("phone_number") or query_params.get("to_phone")
                            
                            api_params = {"max_age_seconds": 300.0}  # 5 minutes
                            if api_phone:
                                api_params["phone_number"] = api_phone
                                logger.info(f"📊 Using phone number validation in API lookup: {api_phone}")
                            
                            response = await client.get(
                                f"{api_url}/internal/get-recent-config",
                                params=api_params
                            )
                            if response.status_code == 200:
                                result = response.json()
                                api_config = result.get("config")
                                api_status = result.get("status")
                                matched_call_id = result.get("call_id")
                                
                                if api_config:
                                    # Validate config has expected structure
                                    if "callData" in api_config:
                                        full_agent_config = api_config
                                        agent_config = full_agent_config.get("callData", {}).get("agent_details")
                                        
                                        logger.info(
                                            f"📊 Found agent config from API (phone number-based): {matched_call_id} "
                                            f"(status={api_status}, age: {result.get('age_seconds', 0):.0f}s)"
                                        )
                                        
                                        call_info = {
                                            "full_agent_config": full_agent_config,
                                            "agent_id": full_agent_config.get("callData", {}).get("agent_id"),
                                            "metadata": full_agent_config.get("callData", {}).get("metadata", {}),
                                            "callData": full_agent_config.get("callData", {}),
                                        }
                                        
                                        call_id = matched_call_id or call_id
                                    else:
                                        logger.warning(
                                            f"⚠️ API phone number-based config missing callData structure - rejecting"
                                        )
                                else:
                                    logger.debug(
                                        f"⚠️ API get-recent-config returned no config "
                                        f"(status={api_status})"
                                    )
                        except Exception as recent_err:
                            logger.debug(f"⚠️ Failed to fetch recent config from API: {recent_err}")
                            
            except Exception as api_err:
                logger.debug(f"⚠️ Failed to fetch config from API: {api_err}")
        
        # Method 4: MongoDB lookup (final fallback for multi-container scenarios)
        # This is the most reliable source as it persists across containers and restarts
        if not full_agent_config and call_session_id:
            try:
                from agents.services.call_details import get_call_by_session_id
                logger.info(f"📊 Attempting MongoDB lookup for call_session_id: {call_session_id}")
                
                call_record = await get_call_by_session_id(call_session_id)
                if call_record:
                    mongo_full_config = call_record.get("full_agent_config")
                    if mongo_full_config:
                        # CRITICAL: Validate that the call_session_id in the config matches the x-uui we're looking up
                        config_call_session_id = mongo_full_config.get("callData", {}).get("call_session_id")
                        if config_call_session_id == call_session_id:
                            full_agent_config = mongo_full_config
                            agent_config = full_agent_config.get("callData", {}).get("agent_details")
                            
                            logger.info(
                                f"✅ Found agent config from MongoDB for call_session_id: {call_session_id} "
                                f"(validated call_session_id match)"
                            )
                        else:
                            logger.error(
                                f"❌ CRITICAL: Config call_session_id mismatch in MongoDB lookup! "
                                f"Requested x-uui: {call_session_id}, "
                                f"call_session_id in config: {config_call_session_id}. "
                                f"Rejecting config to prevent wrong call match."
                            )
                            # Don't set full_agent_config - let it continue to error handling
                        
                        # Build call_info structure from MongoDB data
                        # CRITICAL: Extract phone numbers from full_agent_config to ensure they're available
                        call_data = full_agent_config.get("callData", {})
                        from_phone = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
                        to_phone = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
                        
                        call_info = {
                            "full_agent_config": full_agent_config,
                            "agent_id": call_data.get("agent_id") if isinstance(call_data, dict) else None,
                            "metadata": call_data.get("metadata", {}) if isinstance(call_data, dict) else {},
                            "callData": call_data,
                            # CRITICAL: Include phone numbers at top level for easy access
                            "from_phone": from_phone,
                            "to_phone": to_phone,
                        }
                        
                        logger.info(
                            f"✅ Extracted phone numbers from MongoDB config: from={from_phone}, to={to_phone}"
                        )
                        
                        # Use call_session_id as call_id if not set
                        if not call_id:
                            call_id = call_session_id
                        
                        # Extract unique_call_key from config if available
                        if not agent_config_key:
                            call_data = full_agent_config.get("callData", {})
                            if isinstance(call_data, dict):
                                # Try to reconstruct unique_call_key from stored config
                                agent_id = call_data.get("agent_id", "")
                                to_phone = call_data.get("to_phone", "")
                                if agent_id and to_phone:
                                    # Note: We can't get exact timestamp, but this helps
                                    agent_config_key = f"{agent_id}:{to_phone}"
                    else:
                        logger.warning(
                            f"⚠️ MongoDB call record found for call_session_id {call_session_id} "
                            f"but full_agent_config is missing"
                        )
                else:
                    logger.debug(f"📊 No call record found in MongoDB for call_session_id: {call_session_id}")
            except Exception as mongo_err:
                logger.warning(f"⚠️ Failed to fetch config from MongoDB: {mongo_err}")
                import traceback
                logger.debug(f"⚠️ MongoDB lookup traceback: {traceback.format_exc()}")
        
        # CRITICAL: Final check - if no config found, we MUST fail early
        # Do not proceed with empty/partial config as it will cause errors later
        if not full_agent_config:
            # CRITICAL: If call_session_id is missing, this is dangerous for concurrent calls
            # Check if there are multiple unmatched calls - if so, fail to prevent data mismatch
            if not call_session_id:
                try:
                    from agents.telephony.call_matcher import get_call_matcher
                    call_matcher = await get_call_matcher()
                    stats = await call_matcher.get_stats()
                    unmatched_count = stats.get("unmatched_calls", 0)
                    
                    if unmatched_count > 1:
                        error_details = {
                            "call_session_id": call_session_id,
                            "call_id": call_id,
                            "unmatched_calls": unmatched_count,
                            "has_call_info": call_info is not None,
                        }
                        error_msg = (
                            f"❌ CRITICAL: Cannot safely match call - call_session_id is missing "
                            f"and there are {unmatched_count} unmatched calls. "
                            f"This will cause data mismatch in concurrent calls. "
                            f"Details: {error_details}. "
                            f"call_session_id MUST be passed from Ozonetel through Asterisk to prevent wrong matches."
                        )
                        logger.error(error_msg)
                        raise ValueError(
                            f"Cannot safely match call without call_session_id when {unmatched_count} unmatched calls exist. "
                            f"This prevents data mismatch. Ensure call_session_id is passed from Ozonetel through Asterisk."
                        )
                except ValueError:
                    raise  # Re-raise ValueError
                except Exception as check_err:
                    logger.warning(f"⚠️ Error checking unmatched calls: {check_err}, continuing anyway")
            
            error_details = {
                "call_session_id": call_session_id,
                "call_id": call_id,
                "agent_config_key": agent_config_key,
                "has_call_info": call_info is not None,
                "call_info_has_full_config": call_info.get("full_agent_config") is not None if call_info else False,
            }
            error_msg = (
                f"❌ CRITICAL: Cannot proceed - full_agent_config not found for Asterisk call. "
                f"Details: {error_details}. "
                f"All lookup methods failed: 1) agent_configs dict, 2) CallMatcher, 3) active_calls, "
                f"4) API lookup, 5) MongoDB lookup. "
                f"This call cannot proceed without proper configuration."
            )
            logger.error(error_msg)
            raise ValueError(
                f"Cannot proceed without full_agent_config. "
                f"call_session_id={call_session_id}, call_id={call_id}. "
                f"Check if call was properly triggered and config was stored in MongoDB."
            )
        
        # Send session_id to AudioSocket adapter for recording filename (provider-specific: OzonTel, Twilio CallSid, etc.)
        try:
            await websocket.send_text(json.dumps({"type": "session_id", "session_id": call_id}))
            logger.info(f"📎 Sent session_id to adapter for recording: {call_id}")
        except Exception as send_err:
            logger.warning(f"⚠️ Could not send session_id to adapter (non-fatal): {send_err}")
        
        # Extract metadata call_id and agent_id from full_agent_config for log correlation
        # Update the temporary context with the proper metadata call_id if available
        log_call_id = call_id  # Default to session_id
        log_agent_id = None
        
        if full_agent_config and isinstance(full_agent_config, dict):
            call_data = full_agent_config.get("callData", {})
            if isinstance(call_data, dict):
                # Extract agent_id from callData
                log_agent_id = call_data.get("agent_id")
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict):
                    if metadata.get("call_id"):
                        log_call_id = str(metadata["call_id"])
                        logger.info(f"🆔 Found metadata call_id: {log_call_id}")
                    # Also try to get agent_id from metadata
                    if not log_agent_id and metadata.get("agent_id"):
                        log_agent_id = str(metadata["agent_id"])
        
        # Update the call_id context with the proper metadata call_id and agent_id
        # This replaces the temporary context set earlier with the correct one for S3 upload
        if log_call_id and log_call_id != temp_call_id:
            # Clear old context and set new one with metadata call_id
            if context_token:
                clear_call_id(context_token)
            context_token = set_call_id(log_call_id, str(log_agent_id) if log_agent_id else None)
            logger.info(f"🆔 Updated call_id context to metadata call_id: {log_call_id} (agent: {log_agent_id})")
        elif log_agent_id:
            # Just update with agent_id if call_id is the same
            if context_token:
                clear_call_id(context_token)
            context_token = set_call_id(log_call_id or temp_call_id, str(log_agent_id))
            logger.info(f"🆔 Updated context with agent_id: {log_agent_id}")
        
        # Notify MCP server about the call and agent (non-blocking; runs in background so call can start immediately)
        if full_agent_config:
            async def _mcp_initialize_asterisk_background():
                try:
                    from core.mcp_calling import call_mcp_initialize, _mcp_responses, _mcp_base_urls
                    # Use metadata call_id if available, otherwise use session call_id
                    # Store with metadata call_id so it can be found when run_bot uses session_id
                    mcp_call_id = log_call_id if log_call_id and log_call_id != temp_call_id else call_id
                    resp = await call_mcp_initialize(agent_config=full_agent_config, call_id=mcp_call_id)
                    if resp is not None:
                        logger.info("MCP initiated successfully")
                        # Always store under run_bot's call_id (common key) so agent can find the response by call_id
                        if mcp_call_id != call_id:
                            mcp_base_url = os.environ.get("MCP_INITIALIZE_URL", "").strip().rstrip("/")
                            if mcp_base_url:
                                _mcp_responses[call_id] = resp
                                _mcp_base_urls[call_id] = mcp_base_url
                                logger.info(f"📦 Stored MCP response under run_bot call_id: {call_id}")
                        # When mcp_call_id == call_id, mcp_calling already stored under call_id
                except Exception as mcp_err:
                    logger.warning("MCP initialize failed: %s", mcp_err)

            asyncio.create_task(_mcp_initialize_asterisk_background())
        
        # Create VAD analyzer for 8kHz AudioSocket audio
        # Using environment variables with telephony-optimized defaults
        def _env_float(name: str, default: str) -> float:
            try:
                return float(os.getenv(name, default))
            except ValueError:
                logger.warning(f"⚠️ Invalid value for {name}; using fallback {default}")
                return float(default)
        
        # SileroVADAnalyzer() loads the Silero ONNX model from disk —
        # ~50–150 ms of CPU/disk work per construction. Acquire from a
        # process-wide Asterisk VAD pool so warm calls reuse an existing
        # analyzer (no ONNX load) and cold calls construct in a worker
        # thread (no event-loop stall on already-running calls).
        # The pool is pre-warmed at app startup; release happens in the
        # outer finally so the analyzer returns for the next call.
        _vad_params = VADParams(
            confidence=_env_float("SILERO_VAD_CONFIDENCE", "0.25"),  # Lower threshold for telephony
            start_secs=_env_float("SILERO_VAD_START_SECS", "0.01"),  # Quick start detection
            stop_secs=_env_float("SILERO_VAD_STOP_SECS", "0.5"),    # Quick stop detection for lower latency
            min_volume=_env_float("SILERO_VAD_MIN_VOLUME", "0.80"),
        )
        _asterisk_vad_pool_local = await _get_asterisk_vad_pool()
        vad_analyzer = await _asterisk_vad_pool_local.acquire(_vad_params)
        
        # Create FastAPI WebSocket transport with AudioSocket-compatible settings
        # AudioSocket uses 8kHz PCM16 (Asterisk standard)
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,  # Raw PCM16 for AudioSocket
            
            # AudioSocket uses 8kHz (Asterisk standard)
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            
            # Passthrough mode for direct PCM audio
            audio_in_passthrough=True,
            audio_out_passthrough=True,
            
            # AudioSocket is audio-only, no text messages
            text_out_enabled=False,
            text_in_enabled=False,
            
            # VAD for RTVI (interruption handling)
            vad_analyzer=vad_analyzer,
        )
        
        logger.info(f"🎵 Creating AudioSocket transport for call {call_id} (8kHz PCM16)")
        
        # Create the transport
        transport = FastAPIWebsocketTransport(websocket, params)
        
        # Create common audio pipeline for Asterisk (8kHz, raw PCM)
        # Use matching chunk_duration_ms and send_interval_ms for smooth playback
        pipeline_config = AudioPipelineConfig(
            chunk_duration_ms=20,
            send_interval_ms=20,
            queue_maxsize=10000,  # 10000 * 20ms = 200s max buffered audio (reduced from 50000)
            sample_rate=8000,  # Asterisk uses 8kHz
            bytes_per_sample=2
        )
        
        # Create Asterisk formatter (raw PCM bytes)
        asterisk_formatter = AsteriskChunkFormatter()
        
        # Create connection checker
        def connection_checker():
            if hasattr(websocket, 'client_state'):
                return websocket.client_state.name == 'CONNECTED'
            return True
        
        # Create send callback for raw bytes
        async def send_callback(chunk_data: bytes):
            await websocket.send_bytes(chunk_data)
            logger.debug(f"✅ Audio chunk sent successfully from websocket to audio socket: {len(chunk_data)} bytes")
        
        # Initialize common audio pipeline
        # CRITICAL: Each call gets its own isolated AudioPipeline instance
        # This ensures no shared state between concurrent calls
        audio_pipeline = AudioPipeline(
            call_id=call_id,
            formatter=asterisk_formatter,
            send_callback=send_callback,
            config=pipeline_config,
            connection_checker=connection_checker
        )
        logger.info(f"🎵 Created isolated AudioPipeline instance for call {call_id} (no shared state with other calls)")
        
        # Override transport output to use common pipeline
        original_write_audio = transport.output().write_audio_frame
        original_process_frame = transport.output().process_frame
        
        # Setup common interruption handling using audio pipeline
        # CRITICAL: Each call gets its own isolated interruption handler instances
        # This ensures no shared state between concurrent calls
        asterisk_interruption_observer, transcription_block_filter, bot_speaking_check_task = setup_interruption_handling(
            audio_pipeline=audio_pipeline,
            transport=transport,
            provider_name="Asterisk"
        )
        logger.info(f"🎯 Created isolated interruption handler instances for call {call_id} (no shared state with other calls)")
        
        # Store observer and filter on transport for later access
        transport._asterisk_interruption_observer = asterisk_interruption_observer
        transport._transcription_block_filter = transcription_block_filter
        transport._bot_speaking_check_task = bot_speaking_check_task
        
        async def asterisk_write_audio(frame):
            """Custom audio frame handler for Asterisk using common pipeline."""
            try:
                # Mark main audio as active (pause ambiance)
                asterisk_ambiance_handler.mark_main_audio_active()
                
                # Send audio through common pipeline
                await audio_pipeline.send_audio(frame.audio, frame.sample_rate)
            except Exception as e:
                logger.error(f"❌ Error in Asterisk audio pipeline: {e}")
                import traceback
                logger.error(f"❌ Traceback: {traceback.format_exc()}")
        
        async def asterisk_process_frame(frame, direction):
            """Intercept frames to suppress TTS-based bot speaking frames.
            
            IMPORTANT: We only suppress frames that come from TTS (via output transport).
            Queue-based frames (from audio pipeline monitor) are pushed directly to transport
            and bypass this method, so they are not suppressed.
            """
            from unleashx.frames.frames import (
                BotStartedSpeakingFrame,
                BotStoppedSpeakingFrame,
            )
            
            # Suppress TTS-based bot speaking frames (we use queue-based detection)
            # Queue-based frames are pushed directly via transport.push_frame() and bypass this method
            # Only frames that come through output transport's process_frame are suppressed
            if isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
                # Check if this frame is from the queue-based monitor (has no transport_destination)
                # TTS-based frames typically have transport_destination set
                if hasattr(frame, 'transport_destination') and frame.transport_destination is not None:
                    # This is a TTS-based frame - suppress it
                    logger.debug(f"🔇 Suppressed TTS-based {frame.__class__.__name__} (using Asterisk queue-based detection)")
                    return  # Don't process these frames
                # Otherwise, this might be a queue-based frame - let it through
                # (though queue-based frames should bypass this method entirely)
            
            # Process all other frames normally
            await original_process_frame(frame, direction)
        
        # Replace the methods
        transport.output().write_audio_frame = asterisk_write_audio
        transport.output().process_frame = asterisk_process_frame
        
        # Store pipeline reference for cleanup
        transport._audio_pipeline = audio_pipeline

        # Expose the raw websocket so handlers (e.g. transfer_call) can send
        # JSON control messages to the AudioSocket bridge (audiosocket_adapter.js),
        # such as the "transfer" signal that suppresses the bridge's hangup frame.
        transport._raw_websocket = websocket

        # Determine enable_interruptions from agent_config or default to True
        enable_interruptions = True
        if agent_config and "assistant" in agent_config:
            enable_interruptions = agent_config["assistant"].get("interruption", {}).get("enabled", True)
        
        # Get ambiance configuration from .env
        ambiance_config = get_ambiance_config()
        ambiance_file = None
        
        if ambiance_config.enabled:
            # Get file path from config or agent config
            file_path = ambiance_config.file_path
            
            # Allow agent config to override file path
            if agent_config and "assistant" in agent_config:
                assistant_cfg = agent_config["assistant"]
                ambiance_agent_config = assistant_cfg.get("ambiance") or assistant_cfg.get("background_ambiance")
                if isinstance(ambiance_agent_config, dict) and ambiance_agent_config.get("file"):
                    file_path = ambiance_agent_config.get("file")
                elif isinstance(ambiance_agent_config, str):
                    file_path = ambiance_agent_config
            
            # Find the ambiance file
            ambiance_file = find_ambiance_file(file_path)
            if ambiance_file:
                logger.info(f"🎵 Background ambiance enabled for Asterisk: {ambiance_file} (volume: {ambiance_config.volume})")
            else:
                logger.warning(f"⚠️ Background ambiance enabled but file not found: {file_path}")
        else:
            logger.info(f"🎵 Background ambiance disabled (BACKGROUND_AMBIANCE_ENABLED=false)")
        
        # Create Asterisk ambiance handler with ambiance support (before audio write function)
        asterisk_ambiance_handler = AsteriskAmbianceHandler(websocket, call_id, ambiance_file=ambiance_file)
        
        # Start the pipeline
        await audio_pipeline.start()
        
        # Ensure initial call record exists in MongoDB for Ozonetel calls
        # This is critical for webhook storage and call tracking
        # NOTE: Record should already exist from trigger-call, but we ensure it exists here as well
        if full_agent_config and call_id:
            try:
                from agents.services.call_details import create_initial_call_record
                # Prepare call_info for MongoDB - extract phone numbers from full_agent_config
                call_data = full_agent_config.get("callData", {})
                to_phone = call_data.get("to_phone", "") if isinstance(call_data, dict) else ""
                from_phone = call_data.get("from_phone", "") if isinstance(call_data, dict) else ""
                
                # If not in call_data, try call_info
                if not to_phone and call_info:
                    to_phone = call_info.get("to_phone", "") or call_info.get("callData", {}).get("to_phone", "")
                if not from_phone and call_info:
                    from_phone = call_info.get("from_phone", "") or call_info.get("callData", {}).get("from_phone", "")
                
                provider = call_data.get("provider", 8)
                call_info_for_db = {
                    "to_phone": to_phone,
                    "from_phone": from_phone,
                    "provider": provider,
                    "status": "connected",
                }
                # Create/update initial call record (non-blocking, won't delay call start)
                # Record should already exist from trigger-call (outbound) or from inbound API (inbound); this ensures it exists
                asyncio.create_task(
                    create_initial_call_record(
                        call_id=call_id,
                        agent_config=full_agent_config,
                        call_info=call_info_for_db
                    )
                )
                logger.info(f"📋 Ensuring initial call record exists for call: {call_id} (from={from_phone}, to={to_phone}, provider={provider})")
                
                # CRITICAL: Set websocket_connected flag in MongoDB for Ozonetel/Asterisk calls
                # This allows webhook handler to know that call handler is running and will send logs
                # Use call_session_id (UUI) as session_id for MongoDB lookup, fallback to call_id (non-blocking)
                session_id_for_db = call_session_id or call_id
                if session_id_for_db:
                    async def _set_websocket_flag_background():
                        """Background task to set websocket_connected flag without blocking call start."""
                        try:
                            from agents.services.call_details import set_websocket_connected
                            await set_websocket_connected(session_id_for_db, connected=True)
                            logger.info(f"✅ Set websocket_connected=true in MongoDB for Ozonetel/Asterisk call session_id: {session_id_for_db}")
                        except Exception as ws_flag_err:
                            logger.warning(f"⚠️ Failed to set websocket_connected flag for session_id {session_id_for_db}: {ws_flag_err}")
                    
                    asyncio.create_task(_set_websocket_flag_background())
            except Exception as db_err:
                logger.warning(f"⚠️ Failed to ensure initial call record for Ozonetel call {call_id}: {db_err}")
        
        try:
            # Ensure provider=8 in call_info so TTS uses 8kHz (avoids 16k→8k resampling glitches)
            if call_info and isinstance(call_info.get("callData"), dict):
                call_info["callData"].setdefault("provider", 8)

            # Start background ambiance when call starts
            await asterisk_ambiance_handler.start_ambiance()
            
            # Run the bot with this transport
            await run_bot(
                call_id=call_id,
                custom_transport=transport,
                enable_interruptions=enable_interruptions,
                agent_config=agent_config,
                call_info=call_info,
                unique_call_key=agent_config_key,
            )
        finally:
            # Stop ambiance when call ends
            await asterisk_ambiance_handler.stop_ambiance()
            
            # Clean up bot speaking state monitor task
            if bot_speaking_check_task and not bot_speaking_check_task.done():
                try:
                    bot_speaking_check_task.cancel()
                    try:
                        await bot_speaking_check_task
                    except asyncio.CancelledError:
                        pass
                    logger.info(f"🎙️ Bot speaking state monitor task cleaned up for Asterisk call {call_id}")
                except Exception as e:
                    logger.warning(f"⚠️ Error cleaning up bot speaking state monitor: {e}")
            
            # Clean up audio pipeline
            try:
                await audio_pipeline.stop()
                logger.info(f"🎵 Audio pipeline cleaned up for Asterisk call {call_id}")
            except Exception as e:
                logger.warning(f"⚠️ Error cleaning up Asterisk audio pipeline: {e}")

            # Return VAD analyzer to the Asterisk pool so the next call
            # can reuse this ONNX session instead of constructing a new
            # one. Guarded by locals() in case acquisition failed earlier
            # in the call setup (vad_analyzer never assigned).
            try:
                _local_vars = locals()
                _va = _local_vars.get('vad_analyzer')
                _vp = _local_vars.get('_asterisk_vad_pool_local')
                if _va is not None and _vp is not None:
                    await _vp.release(_va)
            except Exception as e:
                logger.warning(f"⚠️ Error releasing VAD analyzer to Asterisk pool: {e}")

    except WebSocketDisconnect:
        logger.info(f"📞 Asterisk AudioSocket WebSocket disconnected: {call_id}")
    except Exception as e:
        logger.error(f"❌ Error in Asterisk AudioSocket handler for call {call_id}: {e}")
        import traceback
        tb = traceback.format_exc()
        logger.error(tb)
        # Alert: a fatal error tearing down the call before/while the pipeline
        # runs (e.g. missing STT key during setup) never reaches the in-pipeline
        # ErrorAlertObserver, so report it here directly.
        try:
            from agents.services.alerting import fire_alert

            _lv = locals()
            fire_alert(
                component="Call Setup",
                provider="asterisk/ozonetel",
                severity="FATAL",
                error=str(e),
                call_id=str(_lv.get("log_call_id") or call_id or _lv.get("call_session_id") or ""),
                from_number=str(_lv.get("from_phone", "") or ""),
                to_number=str(_lv.get("to_phone", "") or ""),
                extra={"traceback": tb.splitlines()[-1] if tb else ""},
            )
        except Exception:
            pass
    finally:
        # Clear the call_id context when the call ends
        try:
            if 'context_token' in locals():
                clear_call_id(context_token)
                logger.info(f"🆔 Cleared call_id context for call: {log_call_id}")
        except Exception as clear_err:
            logger.warning(f"⚠️ Error clearing call_id context: {clear_err}")

        # CRITICAL: Remove ended call from shared active_calls map used by /calls endpoint.
        # Provider-8/9 Asterisk flow can finish cleanly (logs sent) but still leave the
        # pending trigger entry behind unless we explicitly clean it here.
        try:
            active_calls = getattr(getattr(app, "state", None), "active_calls", None)
            if isinstance(active_calls, dict):
                removed_key = None

                candidate_ids = []
                if call_id:
                    candidate_ids.append(str(call_id))
                if call_session_id:
                    candidate_ids.append(str(call_session_id))
                if 'log_call_id' in locals() and log_call_id:
                    candidate_ids.append(str(log_call_id))

                # 1) Direct-key cleanup first.
                for cid in candidate_ids:
                    if cid in active_calls:
                        active_calls.pop(cid, None)
                        removed_key = cid
                        break

                # 2) Fallback by san_call_id or phone-containing IDs for pending records.
                if removed_key is None and candidate_ids:
                    for stored_call_id, call_data in list(active_calls.items()):
                        if not isinstance(call_data, dict):
                            continue

                        san_id = str(call_data.get("san_call_id", ""))
                        status = str(call_data.get("status", ""))
                        to_phone = str(call_data.get("to_phone", "")).replace("+", "").replace("-", "")
                        pending = status in {"initiated", "triggered"}

                        for cid in candidate_ids:
                            cid_str = str(cid)
                            if (
                                san_id == cid_str
                                or (pending and to_phone and to_phone in cid_str)
                                or (to_phone and to_phone in str(stored_call_id))
                            ):
                                active_calls.pop(stored_call_id, None)
                                removed_key = stored_call_id
                                break
                        if removed_key is not None:
                            break

                if removed_key is not None:
                    logger.info(
                        f"🧹 Removed ended Asterisk call from active_calls: key={removed_key}, "
                        f"remaining={len(active_calls)}"
                    )
                else:
                    logger.debug(
                        "ℹ️ Asterisk call cleanup: no matching active_calls entry found "
                        f"for call_id={call_id}, call_session_id={call_session_id}"
                    )
        except Exception as cleanup_err:
            logger.warning(f"⚠️ Error cleaning active_calls for Asterisk call {call_id}: {cleanup_err}")
        
        logger.info(f"🔚 Asterisk AudioSocket connection closed: {call_id}")


def setup_asterisk_routes(app, active_calls=None):
    """Setup FastAPI routes for Asterisk AudioSocket integration.
    
    Args:
        app: FastAPI app instance
        active_calls: Optional dict of active calls for config lookup (from TelephonyConnection)
    
    Usage:
        In connection.py's setup_routes() method, add:
        
        from agents.telephony.asterisk_audiosocket import setup_asterisk_routes
        setup_asterisk_routes(self.app, active_calls=self.active_calls)
    """
    
    # Store active_calls reference in app state for handler access
    # FastAPI apps have state built-in (from Starlette)
    if active_calls is not None:
        app.state.active_calls = active_calls
    
    @app.websocket("/asterisk/ws")
    async def asterisk_websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for Asterisk AudioSocket adapter connections.
        
        Query Parameters (in WebSocket URL):
            agent_config_key: Optional key to look up pre-configured agent settings
            call_id: Optional call ID (auto-generated if not provided)
        
        Example WebSocket URL:
            ws://localhost:8000/asterisk/ws?agent_config_key=agent_123&call_id=call_456
        
        Note: Query parameters are parsed from the WebSocket URL automatically.
        """
        await handle_asterisk_websocket(websocket, app, None, None)
    
    logger.info("✅ Asterisk AudioSocket routes registered at /asterisk/ws")

