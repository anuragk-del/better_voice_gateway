import os
import sys
import asyncio

# Install uvloop as the default event loop policy as early as possible.
# Must run before any event loop is created. Falls back silently to the
# stdlib asyncio loop if uvloop is not available, so behavior is unchanged
# in environments without uvloop installed.
try:
    import uvloop  # type: ignore
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    _UVLOOP_ENABLED = True
except Exception:
    _UVLOOP_ENABLED = False

import json
import base64
import time
import resource
import numpy as np
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any
from datetime import datetime, timezone, timedelta
from loguru import logger
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse
import uvicorn
from dotenv import load_dotenv

from agents.utils.embedding_factory import EmbeddingSettings, warmup_embedding_backend
from agents.utils.background_ambiance import get_ambiance_config, find_ambiance_file, BackgroundAmbianceConfig
from agents.utils.http_client_pool import HTTPClientPool, initialize_http_pools, cleanup_http_pools
from agents.utils.call_context import set_call_id, get_call_id, clear_call_id, call_id_filter, save_and_upload_call_logs
from agents.utils.active_call_tracker import bind_active_calls_dict
from core.audio_pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    AudioChunkFormatter,
    SANChunkFormatter,
    setup_interruption_handling,
)
from unleashx.audio.hecttor_enhancer import ensure_hecttor_sdk_ready, hecttor_startup_bootstrap_enabled

# Load environment variables from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# ---------------------------------------------------------------------------
# Webhook URLs (override via env)
# ---------------------------------------------------------------------------
DEFAULT_SAN_STATUS_CALLBACK_URL = "https://devvoicex.tryunleashx.com/san-status-webhook"
SAN_STATUS_CALLBACK_URL = os.getenv("SAN_STATUS_CALLBACK_URL", DEFAULT_SAN_STATUS_CALLBACK_URL)

# ---------------------------------------------------------------------------
# Configure loguru to include call_id in log format
# ---------------------------------------------------------------------------

# Remove default handler and add custom one with call_id support
logger.remove()

# Use a custom filter to escape curly braces in messages before formatting
# This prevents loguru from treating dictionary/JSON braces as format placeholders
def escape_braces_filter(record):
    """Filter that escapes curly braces in messages to prevent format string errors."""
    # Escape curly braces in the message
    if "message" in record:
        record["message"] = str(record["message"]).replace("{", "{{").replace("}", "}}")
    return True

# Use loguru's format string syntax with call_id from extra
# The call_id_filter patcher adds call_id to record["extra"]["call_id"]
# and formatted_call_id to record["extra"]["formatted_call_id"] (with separator)
LOG_FORMAT = (
    "{extra[formatted_call_id]}"  # Show call_id with separator only if call_id exists
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

# Add handler with call_id patcher and brace escaping filter
logger.configure(patcher=call_id_filter)
logger.add(
    sys.stderr,
    format=LOG_FORMAT,
    filter=escape_braces_filter,  # Escape braces before formatting
    level=os.getenv("LOG_LEVEL", "DEBUG"),
    colorize=True,
    enqueue=True,  # Thread-safe async logging
)

# Add the unleashx directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent import run_bot
from unleashx.transports.network.fastapi_websocket import FastAPIWebsocketTransport, FastAPIWebsocketParams
from agents.services.call_details import create_initial_call_record, get_ist_timestamp
from agents.services.log_retry_service import LogRetryService
from agents.services.asterisk_calls import asterisk_calls_service
from unleashx.processors.frame_processor import FrameDirection
from agents.telephony.ozonetel import webhook as ozonetel_webhook
from agents.telephony.twilio import webhook as twilio_webhook
from agents.telephony.plivo import webhook as plivo_webhook
from agents.telephony.plivo.outbound import register_plivo_routes
from agents.telephony.vobiz.outbound import register_vobiz_routes

# Import VAD components
from unleashx.audio.vad.vad_analyzer import VADParams
from unleashx.audio.vad.silero import SileroVADAnalyzer


def _env_flag(name: str, default: str = "false") -> bool:
    """Utility to parse boolean-like environment variables."""

    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on", "y"}


async def _dispatch_telephony_failure_log(
    *,
    agent_config: Optional[Dict[str, Any]],
    error_reason: str,
    from_phone: str = "",
    to_phone: str = "",
    provider: Optional[int] = None,
    call_id: Optional[str] = None,
    time_record: Optional[Dict[str, Any]] = None,
) -> None:
    """Best-effort wrapper that POSTs a 'failed' call_logs webhook so callers
    of /trigger-call never have to know whether the underlying telephony API
    failed mid-trigger. Used for the SAN/BAJAJ path and the outer exception
    handler — provider-specific paths (Twilio/Plivo/Ozonetel) dispatch from
    their own modules with their richer per-provider error reason."""
    try:
        from agents.services.call_logger import send_telephony_failure_log

        await send_telephony_failure_log(
            agent_config=agent_config,
            error_reason=error_reason,
            from_phone=from_phone,
            to_phone=to_phone,
            provider=provider,
            call_id=call_id,
            time_record=time_record,
        )
    except Exception as log_err:  # noqa: BLE001
        logger.warning(f"⚠️ Telephony failure log dispatch failed: {log_err}")


def _log_retry_check_interval_seconds() -> int:
    """Parse LOG_RETRY_CHECK_INTERVAL_SECONDS (default 300). Clamped to 10s–86400s."""

    raw = os.getenv("LOG_RETRY_CHECK_INTERVAL_SECONDS", "300").strip()
    try:
        n = int(raw)
    except ValueError:
        logger.warning(
            f"Invalid LOG_RETRY_CHECK_INTERVAL_SECONDS={raw!r}; using 300",
        )
        return 300
    if n < 10:
        return 10
    if n > 86400:
        return 86400
    return n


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

# ---------------------------------------------------------------------------
# Shared resource pools
# ---------------------------------------------------------------------------


class SileroVADPool:
    """Manage reusable Silero VAD analyzers to reduce costly ONNX reloads."""

    def __init__(self, max_size: Optional[int] = 6):
        if max_size is not None and max_size < 0:
            raise ValueError("SileroVADPool max_size must be >= 0, None, or unlimited sentinel")
        self._enabled = max_size != 0
        self._max_size = None if not self._enabled else max_size
        self._pool: list[SileroVADAnalyzer] = []
        self._lock = asyncio.Lock()

    async def acquire(self, params: VADParams) -> SileroVADAnalyzer:
        vad: Optional[SileroVADAnalyzer] = None
        if self._enabled:
            async with self._lock:
                if self._pool:
                    vad = self._pool.pop()
                    logger.debug("🎙️ Reusing pooled Silero VAD analyzer")

        if vad is None:
            logger.info("🎙️ Creating new Silero VAD analyzer instance")
            # Constructor loads the Silero ONNX model from disk (~50–150 ms).
            # Run it in a worker thread so a *new* call connecting does not
            # stall the event loop and break audio on already-running calls.
            vad = await asyncio.to_thread(SileroVADAnalyzer, params=params)

        # Ensure params are applied even for freshly created analyzers
        self._reset_vad(vad, params)
        return vad

    async def release(self, vad: Optional[SileroVADAnalyzer]):
        if not vad:
            return

        if not self._enabled:
            # Pooling disabled; allow GC to reclaim when references drop.
            return

        self._reset_vad(vad, vad.params)

        async with self._lock:
            if self._max_size is None or len(self._pool) < self._max_size:
                self._pool.append(vad)
                logger.debug("🎙️ Returned Silero VAD analyzer to pool")
            else:
                logger.debug("🎙️ VAD pool full; discarding analyzer instance")

    async def ensure_minimum(self, count: int, params: VADParams) -> int:
        """Ensure at least `count` idle analyzers are available in the pool.

        Returns the number of analyzers that were created during the warm-up.
        """
        if not self._enabled:
            # Pool disabled; no-op.
            return 0

        if self._max_size is None:
            # Unlimited pools warm on demand; nothing to do.
            return 0

        if count <= 0:
            return 0

        # First, determine how many analyzers we need to create without blocking the pool.
        async with self._lock:
            available = len(self._pool)
            deficit = max(0, min(count, self._max_size) - available)

        if deficit == 0:
            return 0

        created: list[SileroVADAnalyzer] = []

        def _build_vad_batch(n: int) -> list[SileroVADAnalyzer]:
            """Construct N Silero VAD analyzers in a worker thread so the
            event loop is not blocked during pool warm-up."""
            built: list[SileroVADAnalyzer] = []
            for _ in range(n):
                v = SileroVADAnalyzer(params=params)
                self._reset_vad(v, params)
                built.append(v)
            return built

        created = await asyncio.to_thread(_build_vad_batch, deficit)

        # Store the newly created analyzers back into the pool.
        appended = 0
        async with self._lock:
            for vad in created:
                if self._max_size is None or len(self._pool) < self._max_size:
                    self._pool.append(vad)
                    appended += 1
                else:
                    break

        logger.info(
            f"🎙️ Warmed Silero VAD pool with {appended} analyzer(s); "
            f"available={len(self._pool)}/{self._max_size}"
        )
        return appended

    def available(self) -> int:
        """Return the number of idle analyzers in the pool."""
        if not self._enabled:
            return 0
        return len(self._pool)

    @staticmethod
    def _reset_vad(vad: SileroVADAnalyzer, params: VADParams):
        try:
            # Reset internal buffers/state so the next caller starts clean
            if hasattr(vad, "_model"):
                vad._model.reset_states()  # type: ignore[attr-defined]
            vad._vad_buffer = b""  # type: ignore[attr-defined]
            vad._prev_volume = 0  # type: ignore[attr-defined]
            vad.set_params(params)
        except Exception as exc:
            logger.warning(f"⚠️ Failed to reset VAD analyzer cleanly: {exc}")


def _build_default_vad_params() -> VADParams:
    """Create default VAD parameters from environment overrides."""

    def _env_float(name: str, default: str) -> float:
        try:
            return float(os.getenv(name, default))
        except ValueError:
            logger.warning(f"⚠️ Invalid value for {name}; using fallback {default}")
            return float(default)

    return VADParams(
        confidence=_env_float("SILERO_VAD_CONFIDENCE", "0.7"),
        start_secs=_env_float("SILERO_VAD_START_SECS", "0.2"),
        stop_secs=_env_float("SILERO_VAD_STOP_SECS", "0.2"),
        min_volume=_env_float("SILERO_VAD_MIN_VOLUME", "0.6"),
    )


DEFAULT_VAD_PARAMS = _build_default_vad_params()

_raw_vad_pool_size = os.getenv("SILERO_VAD_POOL_SIZE", "5").strip().lower()
if _raw_vad_pool_size in {"none", "unlimited"}:
    VAD_POOL_MAX_SIZE: Optional[int] = None
else:
    try:
        parsed_vad_size = int(_raw_vad_pool_size)
        if parsed_vad_size <= 0:
            VAD_POOL_MAX_SIZE = 0  # Disable pooling
        else:
            VAD_POOL_MAX_SIZE = parsed_vad_size
    except ValueError:
        logger.warning("🎙️ Invalid SILERO_VAD_POOL_SIZE; defaulting to 5")
        VAD_POOL_MAX_SIZE = 5

silero_vad_pool = SileroVADPool(max_size=VAD_POOL_MAX_SIZE)

DeepFilterNetFilter = None
deepfilternet_filter_pool = None
deepfilternet_worker_pool = None
ENABLE_DEEPFILTERNET_FILTER = _env_flag("ENABLE_DEEPFILTERNET_FILTER", "false")
DEEPFILTERNET_DEFAULT_MODEL = os.getenv("DEEPFILTERNET_MODEL", "DeepFilterNet2")
# Use worker pool architecture by default (better for production)
USE_DEEPFILTERNET_WORKERS = _env_flag("USE_DEEPFILTERNET_WORKERS", "true")
DEEPFILTERNET_NUM_WORKERS = int(os.getenv("DEEPFILTERNET_NUM_WORKERS", "3"))
DEEPFILTERNET_CALLS_PER_WORKER = int(os.getenv("DEEPFILTERNET_CALLS_PER_WORKER", "20"))

if ENABLE_DEEPFILTERNET_FILTER:
    try:
        if USE_DEEPFILTERNET_WORKERS:
            # Use worker pool architecture
            from agents.utils.deepfilternet_worker import (
                DeepFilterNetWorkerPool,
                DeepFilterNetWorkerFilter,
            )
            DeepFilterNetFilter = DeepFilterNetWorkerFilter
            model_name = DEEPFILTERNET_DEFAULT_MODEL
            try:
                deepfilternet_worker_pool = DeepFilterNetWorkerPool(
                    num_workers=DEEPFILTERNET_NUM_WORKERS,
                    calls_per_worker=DEEPFILTERNET_CALLS_PER_WORKER,
                    model_name=model_name,
                )
                logger.info(
                    f"🎧 DeepFilterNet worker pool initialised: {DEEPFILTERNET_NUM_WORKERS} workers, "
                    f"{DEEPFILTERNET_CALLS_PER_WORKER} calls per worker, model={model_name}"
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.error(f"🎧 Failed to initialise DeepFilterNet worker pool: {exc}")
                ENABLE_DEEPFILTERNET_FILTER = False
        else:
            # Use legacy pool architecture
            from unleashx.audio.filters.deepfilternet_filter import (
                DeepFilterNetFilter as _DeepFilterNetFilter,
                DeepFilterNetPool,
            )
            DeepFilterNetFilter = _DeepFilterNetFilter
            _raw_dfn_pool_size = os.getenv("DEEPFILTERNET_POOL_SIZE", "3").strip().lower()
            if _raw_dfn_pool_size in {"none", "unlimited"}:
                DEEPFILTERNET_POOL_SIZE: Optional[int] = None
            else:
                try:
                    parsed_dfn_size = int(_raw_dfn_pool_size)
                    if parsed_dfn_size <= 0:
                        DEEPFILTERNET_POOL_SIZE = 0  # Disable pooling
                    else:
                        DEEPFILTERNET_POOL_SIZE = parsed_dfn_size
                except ValueError:
                    logger.warning("🎧 Invalid DEEPFILTERNET_POOL_SIZE; defaulting to 3")
                    DEEPFILTERNET_POOL_SIZE = 3
            model_name = DEEPFILTERNET_DEFAULT_MODEL
            try:
                deepfilternet_filter_pool = DeepFilterNetPool(
                    max_size=DEEPFILTERNET_POOL_SIZE,
                    model_name=model_name,
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.error(f"🎧 Failed to initialise DeepFilterNet pool: {exc}")
                ENABLE_DEEPFILTERNET_FILTER = False
            else:
                logger.info(
                    f"🎧 DeepFilterNet pool initialised (size={DEEPFILTERNET_POOL_SIZE}, model={model_name})"
                )
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        logger.warning(
            "🎧 DeepFilterNet noise reduction requested but dependencies are missing: %s",
            exc,
        )
        ENABLE_DEEPFILTERNET_FILTER = False


# Telephony configuration - Provider 3 (Default SAN)
SAN_BASE_URL = os.getenv("SAN_BASE_URL", "https://dsanv14.sansoftwares.com")
SAN_GENTOKEN_ENDPOINT = os.getenv("SAN_GENTOKEN_ENDPOINT", "/pbxadmin/sanpbxapi/gentoken")
SAN_DIALCALL_ENDPOINT = os.getenv("SAN_DIALCALL_ENDPOINT", "/pbxadmin/sanpbxapi/dialcall")
SAN_GENTOKEN_URL = f"{SAN_BASE_URL.rstrip('/')}{SAN_GENTOKEN_ENDPOINT}"
SAN_DIALCALL_URL = f"{SAN_BASE_URL.rstrip('/')}{SAN_DIALCALL_ENDPOINT}"
SAN_ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "a6538d2b564b068ef80cd14523aca9a3")
SAN_ACCESS_KEY = os.getenv("ACCESS_KEY", "test")
SAN_APP_ID = int(os.getenv("SAN_APP_ID", "9"))
SAN_REC_PRE = os.getenv("SAN_REC_PRE", f"{SAN_BASE_URL.rstrip('/')}/monitor")

# Telephony configuration - Provider 6 (BAJAJ)
BAJAJ_SAN_BASE_URL = os.getenv("BAJAJ_SAN_BASE_URL", "https://call.bajajcapital.com")
BAJAJ_SAN_GENTOKEN_ENDPOINT = os.getenv("BAJAJ_SAN_GENTOKEN_ENDPOINT", "/pbxadmin/sanpbxapi/gentoken")
BAJAJ_SAN_DIALCALL_ENDPOINT = os.getenv("BAJAJ_SAN_DIALCALL_ENDPOINT", "/pbxadmin/sanpbxapi/dialcall")
BAJAJ_SAN_GENTOKEN_URL = f"{BAJAJ_SAN_BASE_URL.rstrip('/')}{BAJAJ_SAN_GENTOKEN_ENDPOINT}"
BAJAJ_SAN_DIALCALL_URL = f"{BAJAJ_SAN_BASE_URL.rstrip('/')}{BAJAJ_SAN_DIALCALL_ENDPOINT}"
BAJAJ_SAN_ACCESS_TOKEN = os.getenv("BAJAJ_SAN_ACCESS_TOKEN", "7fa1f3086fc4ea0312ba8eaf59e4c7a2")
BAJAJ_SAN_ACCESS_KEY = os.getenv("BAJAJ_SAN_ACCESS_KEY", "bajaj")
BAJAJ_SAN_APP_ID = int(os.getenv("BAJAJ_SAN_DEFAULT_APP_ID", "1"))
BAJAJ_SAN_REC_PRE = os.getenv("BAJAJ_SAN_REC_PRE", f"{BAJAJ_SAN_BASE_URL.rstrip('/')}/monitor")


def get_provider_config(provider: int = 3):
    """
    Get provider-specific configuration based on provider ID.
    
    Args:
        provider: Provider ID (3 for default SAN, 6 for BAJAJ)
        
    Returns:
        Dict with provider-specific configuration
    """
    if provider == 6:
        return {
            "base_url": BAJAJ_SAN_BASE_URL,
            "gentoken_url": BAJAJ_SAN_GENTOKEN_URL,
            "dialcall_url": BAJAJ_SAN_DIALCALL_URL,
            "access_token": BAJAJ_SAN_ACCESS_TOKEN,
            "access_key": BAJAJ_SAN_ACCESS_KEY,
            "app_id": BAJAJ_SAN_APP_ID,
            "rec_pre": BAJAJ_SAN_REC_PRE
        }
    else:
        # Default to provider 3 (SAN)
        return {
            "base_url": SAN_BASE_URL,
            "gentoken_url": SAN_GENTOKEN_URL,
            "dialcall_url": SAN_DIALCALL_URL,
            "access_token": SAN_ACCESS_TOKEN,
            "access_key": SAN_ACCESS_KEY,
            "app_id": SAN_APP_ID,
            "rec_pre": SAN_REC_PRE
        }

# Server configuration - Load from .env file
SERVER_IP = os.getenv("SERVER_IP", "35.244.39.69")  # Your public server IP
SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))

# Webhook base URL - Load from .env file (full URL including protocol)
# If not set, falls back to constructing from SERVER_IP (defaults to port 80)
WEBHOOK_BASE_URL = os.getenv("WEBHOOK_BASE_URL", None)
if WEBHOOK_BASE_URL:
    # Ensure it doesn't end with a slash
    WEBHOOK_BASE_URL = WEBHOOK_BASE_URL.rstrip('/')
else:
    # Fallback to constructing from SERVER_IP (no port = defaults to 80)
    WEBHOOK_BASE_URL = f"http://{SERVER_IP}"

# Audio configuration for telephony
PHONE_RATE = 16000
CHUNK_MS = 20
BYTES_PER_SAMPLE = 2
CHUNK_SIZE = int(PHONE_RATE * CHUNK_MS / 1000 * BYTES_PER_SAMPLE)  # 640 bytes

class SANAudioHandler:
    """Handles audio conversion and transmission for SAN telephony."""
    
    def __init__(self, websocket: WebSocket, call_id: str, ambiance_file: Optional[str] = None):
        self.websocket = websocket
        self.call_id = call_id
        self.audio_buffer = bytearray()
        
        # Use common audio pipeline
        pipeline_config = AudioPipelineConfig(
            chunk_duration_ms=20,
            send_interval_ms=20,
            queue_maxsize=10000,
            sample_rate=16000,
            bytes_per_sample=2
        )
        
        # Create SAN formatter
        san_formatter = SANChunkFormatter()
        
        # Create connection checker
        def connection_checker():
            return TelephonyConnection._is_websocket_connected(self.websocket)
        
        # Create send callback
        async def send_callback(chunk_data: str):
            await self.websocket.send_text(chunk_data)
        
        # Initialize common audio pipeline
        self._audio_pipeline = AudioPipeline(
            call_id=call_id,
            formatter=san_formatter,
            send_callback=send_callback,
            config=pipeline_config,
            connection_checker=connection_checker
        )
        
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
        
    async def test_connection(self):
        """Test if the WebSocket connection is working properly."""
        try:
            # Send a test message to verify connection
            test_payload = {
                "event": "test",
                "callid": self.call_id,
                "message": "Connection test"
            }
            
            logger.info(f"🧪 Testing WebSocket connection for call {self.call_id}")
            await self.websocket.send_json(test_payload)
            logger.info(f"🧪 ✅ Test message sent successfully")
            
            return True
        except Exception as e:
            logger.error(f"🧪 ❌ WebSocket connection test failed: {e}")
            return False
        
    async def start_audio_sender(self):
        """Start the background audio sender task (delegates to pipeline)."""
        await self._audio_pipeline.start()
    
    async def send_audio_to_san(self, audio_data: bytes, sample_rate: int = 16000):
        """Send audio data to SAN using the common audio pipeline.
        
        Optimized for concurrent calls: Non-blocking chunk preparation and efficient queue management.
        """
        try:
            # Mark main audio as active (pause ambiance)
            self._main_audio_active = True
            self._last_main_audio_time = time.monotonic()
            
            # Use common audio pipeline to send audio
            await self._audio_pipeline.send_audio(audio_data, sample_rate)
                
        except Exception as e:
            logger.error(f"❌ Error preparing audio for SAN: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
    
    
    def stop_sending_audio(self):
        """Stop sending audio immediately (called on interruption)."""
        logger.info(f"🛑 Stopping audio for call {self.call_id}")
        
        # Mark main audio as inactive (allow ambiance to resume after silence threshold)
        self._main_audio_active = False
        self._last_main_audio_time = time.monotonic()
        
        # Delegate to pipeline
        self._audio_pipeline.stop_sending_audio()
    
    def reset_sending_flag(self):
        """Reset the sending flag for new audio."""
        self._audio_pipeline.reset_sending_flag()
    
    def get_remaining_queue_time(self) -> float:
        """Calculate remaining time for audio in queue to be sent.
        
        This method is safe to call concurrently as it only reads queue state.
        Each call has its own SANAudioHandler instance, so no cross-call interference.
        
        Returns:
            Estimated time in seconds for all queued audio to be sent.
            Returns 0.0 if queue is empty or cannot be calculated.
        """
        return self._audio_pipeline.get_remaining_queue_time()
    
    def is_audio_queue_empty(self) -> bool:
        """Check if all audio has been sent (queue and pending are empty).
        
        This method is safe to call concurrently as it only reads queue state.
        Each call has its own SANAudioHandler instance, so no cross-call interference.
        
        Returns:
            True if both queue and pending chunks are empty, False otherwise.
        """
        return self._audio_pipeline.is_audio_queue_empty()
    
    @property
    def chunk_counter(self) -> int:
        """Get chunk counter from pipeline."""
        return self._audio_pipeline.chunk_counter
    
    def _load_ambiance_audio(self, file_path: str) -> bool:
        """Load ambiance audio file into memory.
        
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
                    
                    # Resample to 16kHz if needed
                    if audio_segment.frame_rate != 16000:
                        logger.info(f"🎵 Resampling ambiance from {audio_segment.frame_rate}Hz to 16000Hz")
                        audio_segment = audio_segment.set_frame_rate(16000)
                    
                    # Convert to raw PCM16 bytes
                    raw_audio = audio_segment.raw_data
                    # AudioSegment.raw_data returns bytes in the format: sample_width=2 (16-bit), channels=1, frame_rate=16000
                    self._ambiance_audio_data = raw_audio
                    self._ambiance_position = 0
                    duration_sec = len(raw_audio) / (16000 * 2)  # 2 bytes per sample
                    logger.info(f"🎵 ✅ Loaded MP3 ambiance audio: {len(self._ambiance_audio_data)} bytes ({duration_sec:.2f} seconds)")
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
                
                # Resample to 16kHz if needed
                if sample_rate != 16000:
                    logger.info(f"🎵 Resampling ambiance from {sample_rate}Hz to 16000Hz")
                    from scipy import signal
                    num_samples = int(len(audio_data) * 16000 / sample_rate)
                    audio_data = signal.resample(audio_data, num_samples).astype(np.int16)
                
                # Convert to bytes (PCM16)
                self._ambiance_audio_data = audio_data.tobytes()
                self._ambiance_position = 0
                logger.info(f"🎵 ✅ Loaded ambiance audio: {len(self._ambiance_audio_data)} bytes ({len(audio_data) / 16000:.2f} seconds)")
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
            # (scipy.signal.resample) + numpy stereo→mono — 20–100 ms on
            # first call. Run it in a worker thread so it does not stall the
            # event loop on the call that triggered this task. State writes
            # happen on self inside _load_ambiance_audio; that is safe because
            # this task is the only one touching self._ambiance_audio_data.
            if self._ambiance_file and self._ambiance_audio_data is None:
                ambiance_loaded = await asyncio.to_thread(
                    self._load_ambiance_audio, self._ambiance_file
                )
                if not ambiance_loaded:
                    logger.warning(f"⚠️ Failed to load ambiance audio, ambiance disabled")
                    return
            
            # If no ambiance file, generate silence (or you could generate white noise)
            if self._ambiance_audio_data is None:
                # Generate silence as ambiance (640 bytes = 20ms @ 16kHz PCM16)
                silence_chunk = b'\x00' * 640
                self._ambiance_audio_data = silence_chunk
                logger.info(f"🎵 Using silence as ambiance")
            
            # Telephony audio configuration
            PHONE_RATE = 16000
            CHUNK_MS = 20
            BYTES_PER_SAMPLE = 2
            CHUNK_SIZE = int(PHONE_RATE * CHUNK_MS / 1000 * BYTES_PER_SAMPLE)  # 640 bytes
            GENERATE_INTERVAL_MS = 25  # Generate slightly slower than real-time to avoid conflicts
            generate_interval_sec = GENERATE_INTERVAL_MS / 1000.0
            
            ambiance_data = self._ambiance_audio_data
            ambiance_length = len(ambiance_data)
            
            logger.info(f"🎵 Starting ambiance generator task (loop: {ambiance_length / CHUNK_SIZE:.1f} chunks, volume: {self._ambiance_config.volume})")
            
            while not self._stop_ambiance:
                try:
                    # Check WebSocket connection (safe check)
                    if not TelephonyConnection._is_websocket_connected(self.websocket):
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
                    if chunk != b'\x00' * CHUNK_SIZE and self._ambiance_config.volume < 1.0:
                        audio_np = np.frombuffer(chunk, dtype=np.int16)
                        audio_np = (audio_np * self._ambiance_config.volume).astype(np.int16)
                        chunk = audio_np.tobytes()
                    
                    # Encode as base64
                    audio_b64 = base64.b64encode(chunk).decode('utf-8')
                    
                    # Create SAN reverse-media payload
                    payload = {
                        "event": "reverse-media",
                        "callid": self.call_id,
                        "payload": audio_b64
                    }
                    
                    # CRITICAL: Pre-serialize JSON to avoid blocking in sender task
                    json_string = json.dumps(payload)
                    
                    # Queue the chunk (non-blocking, drop if queue is full to avoid blocking)
                    try:
                        self._ambiance_queue.put_nowait(json_string)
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
        """Background task that sends ambiance chunks from queue to SAN.
        
        This runs at a lower priority and ONLY sends during silence periods
        to avoid interfering with the main audio pipeline.
        """
        try:
            SEND_INTERVAL_MS = self._ambiance_config.send_interval_ms
            send_interval_sec = SEND_INTERVAL_MS / 1000.0
            
            logger.info(f"🎵 Starting ambiance sender task (silence-only, non-blocking)")
            
            last_send_time = None
            
            while not self._stop_ambiance:
                try:
                    # Check WebSocket connection (safe check)
                    if not TelephonyConnection._is_websocket_connected(self.websocket):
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
                        payload = await asyncio.wait_for(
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
                    
                    # Send ambiance chunk (non-blocking, catch errors)
                    # payload is now a pre-serialized JSON string
                    try:
                        # Use send_text with pre-serialized JSON to avoid blocking
                        await asyncio.wait_for(
                            self.websocket.send_text(payload),
                            timeout=0.03  # Very short timeout to avoid blocking
                        )
                        last_send_time = time.monotonic()
                    except asyncio.TimeoutError:
                        # Send timed out, drop this chunk and continue
                        continue
                    except Exception as send_error:
                        # Non-critical error, just log and continue
                        if "close message has been sent" in str(send_error):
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
            logger.info(f"🎵 Started background ambiance tasks for call {self.call_id} (file: {self._ambiance_file}, config: {self._ambiance_config})")
    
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
        
        logger.info(f"🎵 Stopped ambiance tasks for call {self.call_id}")

async def get_san_api_token(provider: int = 3) -> Optional[str]:
    """Fetch a fresh API token from SAN gentoken endpoint.
    
    Args:
        provider: Provider ID (3 for default SAN, 6 for BAJAJ). Defaults to 3.
    """
    try:
        provider_config = get_provider_config(provider)
        provider_name = "BAJAJ" if provider == 6 else "SAN"
        logger.info(f"🔑 Fetching fresh API token from {provider_name}...")
        
        http_pool = await HTTPClientPool.get_instance()
        session = http_pool.get_aiohttp_session()

        headers = {
            "Content-Type": "application/json",
            "Accesstoken": provider_config["access_token"]
        }
        
        payload = {
            "access_key": provider_config["access_key"]
        }
        
        async with session.post(provider_config["gentoken_url"], json=payload, headers=headers) as response:
            if response.status == 200:
                result = await response.json()
                
                if result.get("status") == "success":
                    api_token = result.get("Apitoken")
                    expiry_time = result.get("expiry_time")
                    
                    logger.info(f"✅ API token fetched successfully from {provider_name}. Expires at: {expiry_time}")
                    return api_token
                else:
                    logger.error(f"❌ Failed to fetch API token from {provider_name}: {result}")
                    return None
            else:
                error_text = await response.text()
                logger.error(f"❌ Failed to fetch API token from {provider_name}: {response.status} - {error_text}")
                return None
                    
    except Exception as e:
        logger.error(f"❌ Error fetching API token: {e}")
        return None

async def run_bot_with_san_audio(websocket, call_id: str, enable_interruptions: bool = None, agent_config: dict = None, call_info: dict = None, bot_task_ref=None, unique_call_key: str = None):
    """Run the bot with SAN audio transport for telephony calls.
    
    Args:
        websocket: WebSocket connection
        call_id: Unique identifier for the call
        enable_interruptions: If None, reads from config or env. If True/False, overrides.
        agent_config: Agent configuration dictionary from API
    """
    # Extract metadata call_id and agent_id from full_agent_config for log correlation
    # The full config is passed in call_info["full_agent_config"] which contains callData.metadata.call_id
    log_call_id = call_id
    log_agent_id = None
    full_config = call_info.get("full_agent_config") if call_info else None
    if full_config and isinstance(full_config, dict):
        call_data = full_config.get("callData", {})
        if isinstance(call_data, dict):
            # Extract agent_id from callData
            log_agent_id = call_data.get("agent_id")
            metadata = call_data.get("metadata", {})
            if isinstance(metadata, dict):
                if metadata.get("call_id"):
                    log_call_id = str(metadata["call_id"])
                # Also try to get agent_id from metadata
                if not log_agent_id and metadata.get("agent_id"):
                    log_agent_id = str(metadata["agent_id"])
    
    # Set the call_id context for all logs during this call (with agent_id for S3 path)
    context_token = set_call_id(log_call_id, str(log_agent_id) if log_agent_id else None)
    
    try:
        # Get interruption flag from agent_config if not explicitly provided
        if enable_interruptions is None:
            if agent_config and "assistant" in agent_config:
                enable_interruptions = agent_config["assistant"].get("interruption", {}).get("enabled", True)
            else:
                enable_interruptions = os.getenv("ENABLE_INTERRUPTIONS", "true").lower() in ["true", "1", "yes"]
        
        logger.info(f"🎵 Starting bot with SAN audio for call {call_id}")
        logger.info(f"🎙️ Interruptions {'ENABLED' if enable_interruptions else 'DISABLED'}")
        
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
                logger.info(f"🎵 Background ambiance enabled: {ambiance_file} (volume: {ambiance_config.volume})")
            else:
                logger.warning(f"⚠️ Background ambiance enabled but file not found: {file_path}")
        else:
            logger.info(f"🎵 Background ambiance disabled (BACKGROUND_AMBIANCE_ENABLED=false)")
        
        # Create SAN audio handler with ambiance support
        san_audio_handler = SANAudioHandler(websocket, call_id, ambiance_file=ambiance_file)
        
        # Test WebSocket connection
        connection_ok = await san_audio_handler.test_connection()
        if not connection_ok:
            logger.error(f"❌ WebSocket connection test failed for call {call_id}")
            return
        
        # Always configure VAD for proper RTVI functionality
        # RTVI processor needs VAD to detect speech for interruption handling
        logger.info("🎙️ Configuring VAD for RTVI interruptions...")
        vad_analyzer: Optional[SileroVADAnalyzer] = None
        vad_params = VADParams(
            confidence=DEFAULT_VAD_PARAMS.confidence,
            start_secs=DEFAULT_VAD_PARAMS.start_secs,
            stop_secs=DEFAULT_VAD_PARAMS.stop_secs,
            min_volume=DEFAULT_VAD_PARAMS.min_volume,
        )
        vad_analyzer = await silero_vad_pool.acquire(vad_params)
        logger.info("🎙️ VAD configured for RTVI interruptions ✅")

        # Determine if DeepFilterNet should be enabled for this call
        audio_in_filter = None
        enable_dfn_for_call = ENABLE_DEEPFILTERNET_FILTER
        noise_config: Optional[Dict[str, Any]] = None
        if agent_config and "assistant" in agent_config:
            assistant_cfg = agent_config["assistant"]
            noise_config = (
                assistant_cfg.get("noise_reduction")
                or assistant_cfg.get("noiseReduction")
                or assistant_cfg.get("audio", {}).get("noise_reduction")
                if isinstance(assistant_cfg.get("audio"), dict)
                else None
            )

        if isinstance(noise_config, dict):
            service = str(noise_config.get("service", "")).lower()
            if service and service not in {"deepfilternet", "deepfilter"}:
                enable_dfn_for_call = False
            enabled_override = noise_config.get("enabled")
            if enabled_override is not None:
                enable_dfn_for_call = bool(enabled_override)

        if enable_dfn_for_call:
            mix_value: Any = None

            if isinstance(noise_config, dict):
                mix_value = noise_config.get("mix", noise_config.get("strength"))
                model_override = noise_config.get("model")
            else:
                model_override = None

            if mix_value is None:
                try:
                    mix_value = float(os.getenv("DEEPFILTERNET_MIX", "1.0"))
                except ValueError:
                    logger.warning("🎧 Invalid DEEPFILTERNET_MIX; defaulting to 1.0")
                    mix_value = 1.0

            try:
                mix_float = float(mix_value)
            except (TypeError, ValueError):
                logger.warning(f"🎧 Invalid DeepFilterNet mix value '{mix_value}', using 1.0")
                mix_float = 1.0

            mix_float = float(np.clip(mix_float, 0.0, 1.0))
            model_name = model_override or DEEPFILTERNET_DEFAULT_MODEL

            if USE_DEEPFILTERNET_WORKERS:
                # Use worker pool architecture
                if deepfilternet_worker_pool and DeepFilterNetFilter:
                    try:
                        audio_in_filter = DeepFilterNetFilter(
                            worker_pool=deepfilternet_worker_pool,
                            call_id=call_id,
                            mix=mix_float,
                        )
                    except Exception as exc:  # pragma: no cover - defensive logging
                        audio_in_filter = None
                        logger.error(f"🎧 Failed to initialise DeepFilterNet worker filter: {exc}")
                    else:
                        logger.info(
                            f"🎧 DeepFilterNet worker filter enabled for call {call_id} "
                            f"(mix={mix_float:.2f}, model={model_name})"
                        )
                else:
                    logger.warning(
                        "🎧 DeepFilterNet worker pool requested but unavailable; noise reduction disabled"
                    )
            else:
                # Use legacy pool architecture
                if deepfilternet_filter_pool and DeepFilterNetFilter:
                    try:
                        audio_in_filter = DeepFilterNetFilter(
                            pool=deepfilternet_filter_pool,
                            mix=mix_float,
                            model=model_name,
                        )
                    except Exception as exc:  # pragma: no cover - defensive logging
                        audio_in_filter = None
                        logger.error(f"🎧 Failed to initialise DeepFilterNet filter: {exc}")
                    else:
                        logger.info(
                            f"🎧 DeepFilterNet noise reduction enabled (mix={mix_float:.2f}, model={model_name})"
                        )
                else:
                    logger.warning(
                        "🎧 DeepFilterNet requested but pool is unavailable; noise reduction disabled"
                    )

        # Create FastAPI WebSocket transport with SAN-optimized settings
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,  # Raw PCM16 for SAN
            audio_out_sample_rate=16000,  # 16kHz for telephony
            audio_in_sample_rate=16000,   # 16kHz for telephony
            audio_in_passthrough=True,    # Forward binary PCM directly
            text_out_enabled=True,        # Enable text for SAN events
            text_in_enabled=True,         # Enable text for SAN events
            vad_analyzer=vad_analyzer,    # Always provide VAD for RTVI
            audio_in_filter=audio_in_filter,
        )
        
        logger.info(f"🎵 Creating transport with params: {params}")
        
        # Create the transport
        transport = FastAPIWebsocketTransport(websocket, params)
        
        # Override the output transport to send audio to SAN
        original_write_audio = transport.output().write_audio_frame
        original_process_frame = transport.output().process_frame
        
        # Setup common interruption handling using audio pipeline
        san_interruption_observer, transcription_block_filter, bot_speaking_check_task = setup_interruption_handling(
            audio_pipeline=san_audio_handler._audio_pipeline,
            transport=transport,
            provider_name="SAN"
        )
        
        # Store observer and filter on transport for later access
        transport._san_interruption_observer = san_interruption_observer
        transport._transcription_block_filter = transcription_block_filter
        transport._bot_speaking_check_task = bot_speaking_check_task
        
        # Add observer to task if it exists (task is stored on transport)
        task = getattr(transport, '_task', None)
        if task:
            try:
                task.add_observer(san_interruption_observer)
                logger.debug("🎯 [Observer] Added to task")
            except Exception as e:
                logger.error(f"❌ [Observer] Error adding observer to task: {e}")
                import traceback
                logger.error(f"❌ [Observer] Traceback: {traceback.format_exc()}")
        else:
            logger.debug("⚠️ [Observer] Task not found, will be added later in agent.py")
        
        async def san_write_audio(frame):
            """Custom audio frame handler for SAN."""
            try:
                # Send audio to SAN using our handler
                await san_audio_handler.send_audio_to_san(frame.audio, frame.sample_rate)
                
            except Exception as e:
                logger.error(f"❌ Error in SAN audio handler: {e}")
                import traceback
                logger.error(f"❌ Traceback: {traceback.format_exc()}")
        
        async def san_process_frame(frame, direction):
            """Intercept frames to suppress TTS-based bot speaking frames.
            
            Note: Interruption handling (TranscriptionFrame, UserStartedSpeakingFrame, etc.)
            is now handled by the common AudioPipelineInterruptionObserver which intercepts
            all frames in the pipeline. This is more reliable than intercepting process_frame.
            """
            from unleashx.frames.frames import (
                BotStartedSpeakingFrame,
                BotStoppedSpeakingFrame,
            )
            
            # Suppress TTS-based bot speaking frames (we use queue-based detection)
            if isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
                logger.debug(f"🔇 Suppressed TTS-based {frame.__class__.__name__} (using SAN queue-based detection)")
                return  # Don't process these frames
            
            # Process all other frames normally
            await original_process_frame(frame, direction)
        
        # Replace the methods
        transport.output().write_audio_frame = san_write_audio
        transport.output().process_frame = san_process_frame
        
        # Store reference to SAN audio handler for interruption handling
        transport._san_audio_handler = san_audio_handler
        
        # Handle incoming SAN messages
        async def handle_san_message(message: str):
            """Handle SAN WebSocket messages."""
            try:
                from services.call_logger import get_call_logger_by_id

                def _resolve_call_logger(target_call_id: Optional[str]):
                    if not target_call_id:
                        return getattr(transport, "_call_logger", None)
                    logger_instance = getattr(transport, "_call_logger", None)
                    if (
                        logger_instance
                        and getattr(logger_instance, "internal_call_id", None) == target_call_id
                    ):
                        return logger_instance
                    return get_call_logger_by_id(target_call_id)

                event_data = json.loads(message)
                event_type = event_data.get('event', 'unknown')
                event_call_id = event_data.get("callId") or call_id
                
                # Log detailed data only for "connected" and "start" events
                if event_type in ["connected", "start"]:
                    logger.info(f"📡 SAN event received in handle_san_message: {event_type} for call {event_call_id}")
                    # Pretty-printing the full agent_config payload (5–50 KB)
                    # with indent + default=str is heavy CPU work. Run it in a
                    # worker thread so it does not stall the audio event loop
                    # while another call is mid-conversation.
                    _event_data_pretty = await asyncio.to_thread(
                        lambda d: json.dumps(d, indent=2, default=str), event_data
                    )
                    logger.info(f"📡 SAN event data: {_event_data_pretty}")
                
                if event_type == "media":
                    # Handle incoming audio from SAN
                    payload = event_data.get('payload', '')
                    chunk = event_data.get('chunk', 0)
                    chunk_duration = event_data.get('chunk_durn_ms', 20)
                    
                    if payload:
                        try:
                            # Decode base64 audio data
                            audio_bytes = base64.b64decode(payload)
                            
                            
                            # Create InputAudioRawFrame from decoded audio data
                            from unleashx.frames.frames import InputAudioRawFrame
                            audio_frame = InputAudioRawFrame(
                                audio=audio_bytes,
                                sample_rate=16000,  # SAN uses 16kHz
                                num_channels=1      # Mono
                            )
                            
                            # Push audio frame to the pipeline
                            await transport.input().push_audio_frame(audio_frame)
                            
                        except Exception as e:
                            logger.error(f"❌ Error processing SAN audio: {e}")
                            
                elif event_type == "connected":
                    logger.info(f"📞 SAN connected for call {call_id}")
                elif event_type == "ANSWER" or event_type == "answer":
                    logger.info(f"📞 ANSWER event received in handle_san_message for call {call_id}")
                    logger.info(f"📞 ANSWER event data: {event_data}")
                    # Store ANSWER status in transport so it can be accessed later
                    if hasattr(transport, '_call_status'):
                        transport._call_status = "ANSWER"
                    else:
                        transport._call_status = "ANSWER"
                    logger.info(f"📞 Stored ANSWER status in transport for call {call_id}")
                    call_logger = _resolve_call_logger(event_call_id)
                    if call_logger:
                        call_logger.set_status("ANSWER")
                        # Capture answer_time from ANSWER event for accurate duration calculation
                        answer_timestamp = parse_san_timestamp(event_data.get("timestamp"))
                        if answer_timestamp:
                            call_logger.set_answer_time(answer_timestamp)
                            logger.info(f"🕒 Call answer_time updated from SAN ANSWER event for {call_id}")
                elif event_type == "start":
                    logger.info(f"🎉 Call started for {call_id}")
                    call_logger = _resolve_call_logger(event_call_id)
                    if call_logger:
                        start_timestamp = parse_san_timestamp(event_data.get("timestamp"))
                        if start_timestamp:
                            call_logger.start_time = start_timestamp
                            logger.info(f"🕒 Call start_time updated from SAN event for {call_id}")
                        stream_id = event_data.get("streamId")
                        if stream_id:
                            call_logger.stream_id = stream_id
                elif event_type == "stop":
                    logger.info(f"🛑 SAN stop trigger received for call {call_id}")
                    logger.info(f"🛑 Stop event data: {event_data}")
                    
                    # Immediately trigger call logging and cleanup
                    logger.info(f"🛑 IMMEDIATELY triggering call logging for stop event: {call_id}")
                    
                    # Immediately cancel bot task if it exists
                    if hasattr(transport, '_bot_task') and transport._bot_task and transport._bot_task.get("task") and not transport._bot_task["task"].done():
                        try:
                            logger.info(f"🛑 IMMEDIATELY cancelling bot task for stop event: {call_id}")
                            transport._bot_task["task"].cancel()
                            logger.info(f"✅ Bot task cancelled immediately for stop event: {call_id}")
                        except Exception as e:
                            logger.warning(f"⚠️ Error immediately cancelling bot task on stop: {e}")

                    call_logger = _resolve_call_logger(event_call_id)
                    if call_logger:
                        # Mark that call has ended via SAN stop event
                        call_logger.mark_call_ended_via_san_stop()
                        
                        stop_timestamp = parse_san_timestamp(event_data.get("timestamp"))
                        if stop_timestamp:
                            call_logger.end_time = stop_timestamp
                            logger.info(f"🕒 Call end_time updated from SAN stop event for {call_id}")
                        stream_id = event_data.get("streamId")
                        if stream_id:
                            call_logger.stream_id = stream_id
                        # Ensure final log is sent even if bot task already completed
                        try:
                            asyncio.create_task(call_logger.send_final_log())
                            logger.info(f"📊 Triggered final log send from SAN stop event for {call_id}")
                        except Exception as e:
                            logger.warning(f"⚠️ Error triggering final log from stop event: {e}")
                    
                    # Note: Call data cleanup will be handled by the main WebSocket loop
                    # This is just for immediate bot task cancellation
                elif event_type == "end":
                    logger.info(f"📞 Call ended for {call_id}")
                elif event_type == "error":
                    error_msg = event_data.get("message", "Unknown error")
                    logger.error(f"❌ SAN error for {call_id}: {error_msg}")
                else:
                    logger.info(f"📡 SAN event received for {call_id}: {event_type}")
                    logger.info(f"📡 Event data: {event_data}")
                    
            except json.JSONDecodeError:
                logger.warning(f"⚠️ Invalid JSON from SAN: {message}")
            except Exception as e:
                logger.error(f"❌ Error handling SAN message: {e}")
        
        # Store the message handler and bot task reference for immediate cancellation
        transport._handle_san_message = handle_san_message
        transport._bot_task = bot_task_ref  # Store bot task reference for immediate cancellation
        
        # Override the input transport's message handling
        original_receive_messages = transport.input()._receive_messages
        
        async def enhanced_receive_messages():
            """Enhanced message receiver for SAN events."""
            try:
                async for message in transport.input()._client.receive():
                    if isinstance(message, str):
                        # Handle SAN text events
                        if hasattr(transport, '_handle_san_message'):
                            await transport._handle_san_message(message)
                    elif isinstance(message, bytes):
                        # Handle binary audio data
                        from unleashx.frames.frames import InputAudioRawFrame
                        audio_frame = InputAudioRawFrame(
                            audio=message,
                            sample_rate=16000,
                            num_channels=1
                        )
                        await transport.input().push_audio_frame(audio_frame)
                        
            except Exception as e:
                logger.error(f"❌ Error in enhanced receive messages: {e}")
        
        # Replace the receive_messages method
        transport.input()._receive_messages = enhanced_receive_messages
        
        # Start the bot
        logger.info(f"🎵 Starting bot with SAN transport for call {call_id}")
        try:
            # Start background ambiance when call starts
            await san_audio_handler.start_ambiance()
            
            await run_bot(call_id, transport, enable_interruptions, agent_config, call_info, unique_call_key)
            logger.info(f"🎵 Bot completed for call {call_id}")
            
            # Bot finished - transcript should already be printed in agent.py finally block
            logger.info(f"✅ Call {call_id} completed successfully")
        finally:
            # Stop ambiance when call ends
            await san_audio_handler.stop_ambiance()
            
            # Clean up audio pipeline
            try:
                await san_audio_handler._audio_pipeline.stop()
                logger.info(f"🎵 Audio pipeline cleaned up for call {call_id}")
            except Exception as e:
                logger.warning(f"⚠️ Error cleaning up audio pipeline: {e}")
            
            # Clean up bot speaking state monitor task
            if hasattr(transport, '_bot_speaking_check_task') and transport._bot_speaking_check_task and not transport._bot_speaking_check_task.done():
                try:
                    transport._bot_speaking_check_task.cancel()
                    try:
                        await transport._bot_speaking_check_task
                    except asyncio.CancelledError:
                        pass
                    logger.info(f"🎙️ Bot speaking state monitor task cleaned up for call {call_id}")
                except Exception as e:
                    logger.warning(f"⚠️ Error cleaning up bot speaking state monitor: {e}")
            
            # Always return the VAD analyzer to the shared pool
            await silero_vad_pool.release(vad_analyzer)
        
    except Exception as e:
        logger.error(f"❌ Error running bot with SAN audio for call {call_id}: {e}")
        import traceback
        logger.error(f"❌ Traceback: {traceback.format_exc()}")
    finally:
        # Note: Log upload is handled by send_final_log() in agent.py finally block
        # No need to upload here as it would clear logs before send_final_log can use them
        
        # Clear the call_id context when call ends
        clear_call_id(context_token)

class TelephonyConnection:
    """Handles telephony API calls and WebSocket connections for outbound calls."""
    
    # Global counter for total call triggers
    _total_call_triggers = 0
    
    @staticmethod
    def _is_websocket_connected(websocket: WebSocket) -> bool:
        """Safely check if WebSocket is in CONNECTED state.
        
        Args:
            websocket: The WebSocket instance to check
            
        Returns:
            True if WebSocket is connected, False otherwise
        """
        try:
            if hasattr(websocket, 'client_state'):
                return websocket.client_state.name == 'CONNECTED'
            # If client_state not available, assume connected (backward compatibility)
            return True
        except Exception:
            # On any error, assume not connected to be safe
            return False
    
    def __init__(self):
        self.active_calls: Dict[str, Dict[str, Any]] = {}
        self._active_calls_prune_task: Optional[asyncio.Task] = None
        bind_active_calls_dict(self.active_calls)

        # Log retry: interval LOG_RETRY_CHECK_INTERVAL_SECONDS (default 300s).
        # Enable/disable via ENABLE_LOG_RETRY (default: True).
        retry_enabled = os.getenv("ENABLE_LOG_RETRY", "true").lower() in ("true", "1", "yes")
        self.log_retry_service = LogRetryService(
            check_interval=_log_retry_check_interval_seconds(),
            enabled=retry_enabled,
        )

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            """Lifespan: startup and shutdown (replaces deprecated on_event)."""
            # Startup
            await initialize_http_pools()
            logger.info("✅ Application startup: HTTP client pools initialized")

            # Pre-warm Silero VAD pool so per-call ONNX-model loads (~50–150 ms
            # each) do not happen on the audio event loop during a new call's
            # connection setup. Each new SileroVADAnalyzer() loads the ONNX
            # session from disk; if N concurrent calls connect at once, the
            # first N-pool_size each pay that cost inline, which audibly
            # breaks audio on already-running calls. Warming the pool at
            # startup amortises that cost once. Gated by env var for safety.
            if os.getenv("ENABLE_VAD_POOL_PREWARM", "true").lower() in ("true", "1", "yes"):
                try:
                    prewarm_count = VAD_POOL_MAX_SIZE
                    if prewarm_count is None:
                        # Pool is unlimited — warm a sane default.
                        prewarm_count = int(os.getenv("VAD_POOL_PREWARM_COUNT", "5"))
                    if prewarm_count and prewarm_count > 0:
                        warmed = await silero_vad_pool.ensure_minimum(
                            prewarm_count, DEFAULT_VAD_PARAMS
                        )
                        logger.info(
                            f"✅ Application startup: Silero VAD pool pre-warmed ({warmed} created, "
                            f"target={prewarm_count})"
                        )
                except Exception as vad_warm_err:
                    logger.warning(
                        f"⚠️ VAD pool pre-warm failed ({vad_warm_err}); "
                        f"falling back to per-call lazy construction"
                    )

            # Pre-warm the Asterisk/Ozonetel VAD pool the same way. This pool
            # is dedicated to the AudioSocket path; calls there used to pay
            # the ONNX-load cost on the event loop on every connect, which
            # broke audio on already-running calls. Pooling + pre-warming
            # eliminates that. Gated separately so it can be turned off if
            # only SAN calls are in use.
            if os.getenv("ENABLE_ASTERISK_VAD_POOL_PREWARM", "true").lower() in ("true", "1", "yes"):
                try:
                    from agents.telephony.asterisk_audiosocket.connect import (
                        _get_asterisk_vad_pool,
                        _build_asterisk_vad_params,
                    )
                    asterisk_pool = await _get_asterisk_vad_pool()
                    asterisk_target = (
                        asterisk_pool._max_size
                        if asterisk_pool._max_size is not None
                        else int(os.getenv("ASTERISK_VAD_POOL_PREWARM_COUNT", "5"))
                    )
                    if asterisk_target and asterisk_target > 0:
                        asterisk_warmed = await asterisk_pool.ensure_minimum(
                            asterisk_target, _build_asterisk_vad_params()
                        )
                        logger.info(
                            f"✅ Application startup: Asterisk VAD pool pre-warmed "
                            f"({asterisk_warmed} created, target={asterisk_target})"
                        )
                except Exception as asterisk_warm_err:
                    logger.warning(
                        f"⚠️ Asterisk VAD pool pre-warm failed ({asterisk_warm_err}); "
                        f"falling back to per-call lazy construction"
                    )

            await self.log_retry_service.start()
            logger.info("✅ Application startup: Log retry service started")
            if os.getenv("ENABLE_ACTIVE_CALLS_PRUNE", "true").lower() in ("true", "1", "yes"):
                self._active_calls_prune_task = asyncio.create_task(self._active_calls_prune_loop())
                logger.info("✅ Application startup: active_calls prune loop started")
            # Cross-container release via Redis pub/sub (strictly optional — if
            # Redis is unreachable this is a no-op and we fall back to the
            # existing local sweeper. No call-path code awaits anything from
            # this module, so a Redis outage never affects call handling).
            if os.getenv("ENABLE_REDIS_ACTIVE_CALLS_SYNC", "true").lower() in ("true", "1", "yes"):
                try:
                    from agents.utils.active_calls_sync import init_redis
                    await init_redis(self.active_calls)
                except Exception as redis_init_err:
                    logger.warning(
                        f"⚠️ Redis active_calls sync init failed ({redis_init_err}); "
                        f"continuing without cross-container release"
                    )
            yield
            # Shutdown
            if self._active_calls_prune_task:
                self._active_calls_prune_task.cancel()
                try:
                    await self._active_calls_prune_task
                except asyncio.CancelledError:
                    pass
                self._active_calls_prune_task = None
                logger.info("🔒 Application shutdown: active_calls prune loop stopped")
            try:
                from agents.utils.active_calls_sync import shutdown_redis
                await shutdown_redis()
            except Exception:
                pass
            await self.log_retry_service.stop()
            logger.info("🔒 Application shutdown: Log retry service stopped")
            await cleanup_http_pools()
            logger.info("🔒 Application shutdown: HTTP client pools closed")
            from agents.utils.mongo_executor import shutdown_mongo_executor
            shutdown_mongo_executor()
            logger.info("🔒 Application shutdown: MongoDB executor closed")
            if deepfilternet_worker_pool:
                try:
                    await deepfilternet_worker_pool.shutdown()
                    logger.info("🎧 Application shutdown: DeepFilterNet worker pool closed")
                except Exception as e:
                    logger.warning(f"⚠️ Error shutting down DeepFilterNet worker pool: {e}")

        self.app = FastAPI(
            title="Telephony Bot",
            description="AI Voice Bot for Telephony",
            lifespan=lifespan,
        )
        self.setup_routes()
    
    async def _verify_websocket_readiness(self, websocket_url: str, timeout: float = 2.0) -> bool:
        """Verify that the websocket endpoint is reachable and ready to accept connections.
        
        This helps prevent SAN from trying to connect to an unreachable endpoint.
        We check the HTTP endpoint first (health check) to ensure the server is up.
        Optionally tests WebSocket connection directly for better verification.
        
        Args:
            websocket_url: The websocket URL to verify (e.g., ws://ip/outbound)
            timeout: Maximum time to wait for verification (default: 2 seconds)
            
        Returns:
            True if websocket endpoint appears ready, False otherwise
        """
        try:
            # Convert ws:// to http:// for health check
            health_url = websocket_url.replace("ws://", "http://").replace("wss://", "https://")
            # Use /health endpoint instead of /outbound for verification
            if "/outbound" in health_url:
                health_url = health_url.replace("/outbound", "/health")
            else:
                # Fallback: just use the base URL
                health_url = health_url.rsplit("/", 1)[0] + "/health"
            
            http_pool = await HTTPClientPool.get_instance()
            session = http_pool.get_aiohttp_session()
            
            # Quick health check with short timeout
            try:
                import aiohttp
                async with asyncio.wait_for(
                    session.get(health_url, timeout=aiohttp.ClientTimeout(total=timeout)),
                    timeout=timeout
                ) as response:
                    if response.status == 200:
                        # Health check passed - endpoint is reachable
                        logger.debug(f"✅ WebSocket endpoint verified as ready (health check): {websocket_url}")
                        
                        # Optional: Also test WebSocket connection directly for better verification
                        # This is more reliable but requires websockets library
                        try:
                            import websockets
                            # Quick WebSocket connection test with very short timeout
                            test_timeout = min(timeout, 1.0)  # Max 1 second for WS test
                            async with asyncio.wait_for(
                                websockets.connect(websocket_url, ping_interval=None, ping_timeout=None),
                                timeout=test_timeout
                            ) as ws:
                                # Send a ping to verify connection works
                                await asyncio.wait_for(ws.ping(), timeout=0.5)
                                logger.debug(f"✅ WebSocket endpoint verified as ready (direct connection test): {websocket_url}")
                                return True
                        except ImportError:
                            # websockets library not available - skip direct test
                            logger.debug(f"⚠️ websockets library not available, skipping direct connection test")
                            return True
                        except Exception as ws_test_error:
                            # WebSocket test failed, but HTTP health check passed
                            # This might indicate WebSocket endpoint is not fully ready
                            logger.warning(f"⚠️ WebSocket direct connection test failed (health check passed): {ws_test_error}")
                            # Still return True since health check passed - endpoint is reachable
                            return True
                    else:
                        logger.warning(f"⚠️ WebSocket endpoint health check returned {response.status}: {websocket_url}")
                        return False
            except asyncio.TimeoutError:
                logger.warning(f"⚠️ WebSocket endpoint health check timed out: {websocket_url}")
                return False
            except Exception as e:
                logger.warning(f"⚠️ WebSocket endpoint health check failed: {e} for {websocket_url}")
                return False
                
        except Exception as e:
            logger.warning(f"⚠️ Error verifying websocket readiness: {e}")
            return False

    @staticmethod
    def _parse_active_call_timestamp(call_info: dict) -> Optional[datetime]:
        """Parse ISO timestamp from an active_calls entry."""
        ts = call_info.get("timestamp")
        if not ts:
            return None
        try:
            if isinstance(ts, datetime):
                return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
            s = str(ts).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            return None

    def _prune_stale_active_calls(self) -> int:
        """Remove stale rows from active_calls so /calls and metrics do not grow unbounded.

        Entries are often left on status webhook_received to avoid timeouts; they must be popped
        after a grace period. Abandoned triggered/initiated rows are also removed.

        CROSS-REGISTRY REAPING: ``send_final_log`` is wrapped in a guaranteed
        ``try/finally`` that always runs ``CallLogger.cleanup()`` (see
        ``call_logger.py``). So if an entry is in ``active_calls`` but has no
        matching live CallLogger in ``_active_call_loggers`` / ``_metadata_call_loggers``,
        the call has definitely finished — the explicit release path just failed
        to pop the key (key mismatch across providers, teardown exception, or
        background task cancellation). These are what fills the dashboard with
        1000+ ghost entries waiting for the 14-hour TTL. Reap them within a
        short grace window instead.
        """
        now = datetime.now(timezone.utc)
        removed = 0

        webhook_grace = float(os.getenv("ACTIVE_CALLS_WEBHOOK_RECEIVED_MAX_AGE_SECS", "180"))
        pending_max = float(os.getenv("ACTIVE_CALLS_PENDING_MAX_AGE_SECS", "7200"))
        # Hard cap across all entries (was 48h). An hour is already longer than
        # any legitimate call lifetime end-to-end; anything beyond that is a leak.
        abs_max = float(os.getenv("ACTIVE_CALLS_ABSOLUTE_MAX_AGE_SECS", str(3600)))
        # Tightened from 14h → 1h default. Legitimate "active" calls complete
        # within a few minutes. 14h masks leaks from failed explicit releases.
        active_max = float(os.getenv("ACTIVE_CALLS_ACTIVE_MAX_AGE_SECS", str(3600)))
        # Cross-registry grace: once an entry is this old with no live CallLogger,
        # reap it. 120s gives webhooks / pipeline-startup races enough time to
        # finish binding a CallLogger while still catching leaks within minutes.
        orphan_grace = float(os.getenv("ACTIVE_CALLS_ORPHAN_GRACE_SECS", "120"))

        terminal_disp = frozenset({
            "BUSY", "NOANSWER", "CANCEL", "CANCELLED", "FAILED", "CONGESTION", "CHANUNAVAIL",
        })

        # Snapshot of live CallLogger registry keys for O(1) membership checks.
        live_logger_keys: set = set()
        try:
            from agents.services.call_logger import (
                _active_call_loggers as _reg_active,
                _metadata_call_loggers as _reg_meta,
            )
            live_logger_keys = set(_reg_active.keys())
            for meta_id, inner in _reg_meta.items():
                live_logger_keys.add(str(meta_id))
                if isinstance(inner, dict):
                    live_logger_keys.update(str(k) for k in inner.keys())
        except Exception as reg_err:
            logger.debug(f"⚠️ active_calls prune: could not snapshot CallLogger registry: {reg_err}")

        for key, info in list(self.active_calls.items()):
            if not isinstance(info, dict):
                self.active_calls.pop(key, None)
                removed += 1
                continue

            status = (info.get("status") or "").lower()
            disp_u = (info.get("disposition") or info.get("call_status") or "").strip().upper()

            # Legacy rows: webhook_received without timestamp were never eligible for age checks
            if not info.get("timestamp") and status == "webhook_received":
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if not info.get("timestamp"):
                info["timestamp"] = now.isoformat()

            created = self._parse_active_call_timestamp(info)
            age_sec = (now - created).total_seconds() if created else 0.0

            # Cross-registry reap: entry has no live CallLogger (call finished or
            # never started its pipeline), and it's old enough that any race
            # window between "add to active_calls" and "create CallLogger" has
            # passed. This is the main defense against the leak — catches keys
            # that the explicit run_bot-finally release at agent.py:2659 failed
            # to pop.
            if (
                live_logger_keys
                and created
                and age_sec >= orphan_grace
                and str(key) not in live_logger_keys
            ):
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if created and age_sec >= abs_max:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if status == "webhook_received" and created and age_sec >= webhook_grace:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if status in {"triggered", "initiated"} and created and age_sec >= pending_max:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if disp_u in terminal_disp and created and age_sec >= 45:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if status in {"running", "active"} and created and age_sec >= active_max:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            if status == "answer" and created and age_sec >= abs_max:
                self.active_calls.pop(key, None)
                removed += 1
                continue

            # Finalizing entries that never reached a terminal: post-call work
            # may have crashed mid-way. Give them the same grace as running.
            if status == "finalizing" and created and age_sec >= active_max:
                self.active_calls.pop(key, None)
                removed += 1
                continue

        return removed

    @staticmethod
    def _slim_active_call_entry(entry: Dict[str, Any]) -> int:
        """Shrink a stale ``active_calls`` entry in-place by dropping the large
        ``agent_config`` / ``full_agent_config`` dicts while keeping the fields
        the dashboard and webhook-matching paths actually read.

        Why: at trigger time the entry stores the full agent config (system
        prompt, tool definitions, flow nodes — 5-50 KB). That's fine for the
        first ~120s when the pipeline might land on THIS container and read it
        in-process. After that, either the pipeline is running elsewhere, or
        the call died — either way the heavy config is dead weight. Later
        readers that still need the config have a proven MongoDB / agent-api
        fallback (see connection.py:4533-4576 and 3036), so stripping does not
        break the pipeline or webhook-matching path — it just forces a
        MongoDB/API lookup the next time. For idle ghosts that never get read
        again, it simply frees the RAM.

        We preserve:
        - ``agent_id``, ``company_id``, ``workspace_id`` at the top level for
          the ``/calls`` and ``/runtime-metrics`` per-agent grouping.
        - A skinny ``full_agent_config = {"callData": {"agent_id": ...}}`` so
          existing readers that walk ``full_agent_config.callData.agent_id``
          still find the id without crashing.

        Returns approximate bytes freed (useful for logging).
        """
        if not isinstance(entry, dict):
            return 0
        if entry.get("_config_stripped"):
            return 0

        def _approx_size(value: Any) -> int:
            try:
                import json as _json
                return len(_json.dumps(value, default=str))
            except Exception:
                return 0

        bytes_before = _approx_size(entry.get("agent_config")) + _approx_size(entry.get("full_agent_config"))

        full_cfg = entry.get("full_agent_config") if isinstance(entry.get("full_agent_config"), dict) else None
        agent_cfg = entry.get("agent_config") if isinstance(entry.get("agent_config"), dict) else None
        call_data = {}
        if isinstance(full_cfg, dict):
            call_data = full_cfg.get("callData") or {}
        if (not call_data) and isinstance(agent_cfg, dict):
            call_data = agent_cfg.get("callData") or {}
        if not isinstance(call_data, dict):
            call_data = {}

        agent_id = call_data.get("agent_id")
        company_id = call_data.get("company_id")
        workspace_id = call_data.get("workspace_id")
        status_callback = call_data.get("status_callback")
        metadata_block = call_data.get("metadata") if isinstance(call_data.get("metadata"), dict) else {}
        if agent_id is None and metadata_block:
            agent_id = metadata_block.get("agent_id")
        if company_id is None and metadata_block:
            company_id = metadata_block.get("company_id")
        if workspace_id is None and metadata_block:
            workspace_id = metadata_block.get("workspace_id")

        # Top-level fallbacks so downstream readers / dashboards stay working.
        if agent_id is not None:
            entry.setdefault("agent_id", agent_id)
        if company_id is not None:
            entry.setdefault("company_id", company_id)
        if workspace_id is not None:
            entry.setdefault("workspace_id", workspace_id)
        if status_callback and not entry.get("status_callback"):
            entry["status_callback"] = status_callback

        # Skinny placeholder that keeps the existing `full_agent_config.callData.agent_id`
        # access pattern working for any unaudited reader. ~100 bytes instead of 5-50 KB.
        skinny_call_data: Dict[str, Any] = {}
        if agent_id is not None:
            skinny_call_data["agent_id"] = agent_id
        if company_id is not None:
            skinny_call_data["company_id"] = company_id
        if workspace_id is not None:
            skinny_call_data["workspace_id"] = workspace_id
        if status_callback:
            skinny_call_data["status_callback"] = status_callback

        if skinny_call_data:
            entry["full_agent_config"] = {"callData": skinny_call_data}
        else:
            entry.pop("full_agent_config", None)
        entry.pop("agent_config", None)
        entry["_config_stripped"] = True

        return max(0, bytes_before - _approx_size(entry.get("full_agent_config")))

    def _slim_stale_configs(self) -> int:
        """Strip heavy config dicts from ``active_calls`` entries that are past
        their "pipeline might still read this in-memory" window. See
        :meth:`_slim_active_call_entry` for the safety argument.

        Returns the approximate bytes freed, for diagnostic logging.
        """
        slim_after = float(os.getenv("ACTIVE_CALLS_CONFIG_SLIM_AFTER_SECS", "120"))
        now = datetime.now(timezone.utc)
        bytes_freed = 0
        for entry in self.active_calls.values():
            if not isinstance(entry, dict):
                continue
            if entry.get("_config_stripped"):
                continue
            # Never strip entries whose pipeline is actively running on THIS
            # container — `running` (canonical, written by the pipeline-entry
            # code at connection.py:4649) and legacy aliases `active`/`answer`
            # all mean "audio is flowing here". Also skip `finalizing` because
            # post-call work on this container still reads agent_config.
            status = (entry.get("status") or "").lower()
            if status in {"running", "active", "answer", "finalizing"}:
                continue
            created = self._parse_active_call_timestamp(entry)
            if not created:
                continue
            if (now - created).total_seconds() < slim_after:
                continue
            bytes_freed += TelephonyConnection._slim_active_call_entry(entry)
        return bytes_freed

    async def _active_calls_prune_loop(self) -> None:
        interval = float(os.getenv("ACTIVE_CALLS_PRUNE_INTERVAL_SECS", "60"))
        while True:
            try:
                await asyncio.sleep(interval)
                # First slim configs on entries that are past the in-memory
                # pipeline-startup window, then prune entries that are fully
                # stale. The order matters: slim reduces RAM for entries we
                # still want to keep (they may still receive a late webhook
                # that's matched by the skinny fallback), while prune removes
                # entries we no longer want to keep at all.
                try:
                    bytes_freed = self._slim_stale_configs()
                    if bytes_freed:
                        logger.info(
                            f"🪶 active_calls slimmed ~{bytes_freed / 1024:.1f} KB of config "
                            f"from stale entries (current={len(self.active_calls)})"
                        )
                except Exception as slim_err:
                    logger.warning(f"⚠️ active_calls slim pass error: {slim_err}")
                removed = self._prune_stale_active_calls()
                if removed:
                    logger.info(
                        f"🧹 active_calls prune removed {removed} stale entries (remaining={len(self.active_calls)})"
                    )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"⚠️ active_calls prune loop error: {e}")
    
    async def _check_webhook_received(self, call_id: str, call_info: dict) -> bool:
        """Check if webhook was received for this call (local or via MongoDB).
        
        CRITICAL: Checks MongoDB to see if webhook or websocket was received on another container.
        This prevents marking calls as FAILED when webhook/websocket arrived on a different container.
        
        Returns True if webhook was found and processed, False otherwise.
        """
        status = call_info.get("status", "")
        
        # Check if webhook was received locally (status updated to "webhook_received")
        if status == "webhook_received":
            logger.info(f"⏰ Call {call_id}: webhook was received locally (status: {status})")
            return True
        
        # Check if a call_logger exists with updated status (webhook was received)
        from services.call_logger import get_call_logger_by_id, get_call_logger_by_linkedid
        call_logger = get_call_logger_by_id(call_id) or get_call_logger_by_linkedid(call_id)
        
        if call_logger and call_logger.status and call_logger.status.lower() not in ["completed", "initiated"]:
            logger.info(f"⏰ Call {call_id}: webhook was received (call_logger status: {call_logger.status})")
            return True
        
        # MULTI-CONTAINER FIX: Check MongoDB for webhook data or websocket connection
        # This handles cases where webhook/websocket went to a different container
        if status == "initiated":
            try:
                from agents.services.call_details import get_call_by_session_id, get_call_by_id
                
                # Try to get call record from MongoDB by session_id (Linkedid)
                # call_id in active_calls is the SAN Linkedid
                call_record = await get_call_by_session_id(call_id)
                
                # If not found by session_id, try by call_id (metadata call_id)
                if not call_record:
                    # Try to get metadata call_id from call_info
                    full_agent_config = call_info.get("full_agent_config")
                    metadata_call_id = None
                    if full_agent_config and isinstance(full_agent_config, dict):
                        call_data = full_agent_config.get("callData", {})
                        if isinstance(call_data, dict):
                            metadata = call_data.get("metadata", {})
                            if isinstance(metadata, dict):
                                metadata_call_id = metadata.get("call_id")
                    
                    if metadata_call_id:
                        call_record = await get_call_by_id(str(metadata_call_id))
                
                if call_record:
                    # Check 1: Check if webhook was stored in MongoDB (webhook processed on another container)
                    telephony_webhooks = call_record.get("telephony_webhooks", [])
                    if telephony_webhooks and isinstance(telephony_webhooks, list) and len(telephony_webhooks) > 0:
                        # Get the most recent webhook
                        latest_webhook = telephony_webhooks[-1]
                        disposition = latest_webhook.get("disposition")
                        if disposition:
                            logger.info(f"⏰ Call {call_id}: webhook was processed on another container (disposition: {disposition})")
                            
                            # Update local status to reflect webhook was received
                            call_info["status"] = "webhook_received"
                            call_info["disposition"] = disposition
                            call_info["call_status"] = disposition
                            
                            return True
                    
                    # Check 2: Check if websocket connected (websocket connected on another container)
                    websocket_connected = call_record.get("websocket_connected", False)
                    if websocket_connected:
                        logger.info(f"⏰ Call {call_id}: websocket_connected=true in MongoDB (connected on another container)")
                        # Update local status to reflect websocket connected
                        call_info["status"] = "active"
                        return True
                    
                    # Check 3: Check if logs were already sent (call completed on another container)
                    call_logs_status_code = call_record.get("call_logs_status_code")
                    if call_logs_status_code == 200:
                        logger.info(f"⏰ Call {call_id}: logs already sent (status_code=200) - call processed on another container")
                        # Update local status
                        call_info["status"] = "webhook_received"
                        return True
                
            except Exception as mongo_check_error:
                logger.warning(f"⚠️ Error checking MongoDB for call {call_id} status (multi-container check): {mongo_check_error}")
        
        return False
    
    async def _check_call_timeout(self, call_id: str):
        """Check if call received websocket or webhook, otherwise mark as FAILED.
        
        Uses a two-stage approach:
        1. After 20 seconds: Check if webhook was received (for BUSY/NOANSWER cases)
        2. After 300 seconds total: Final check, mark as FAILED if no websocket/webhook
        
        This method handles multi-container scenarios where:
        - Call trigger may go to Container A
        - Webhook/websocket may go to Container B
        - We need to check shared API state before marking as FAILED
        """
        try:
            # Stage 1: Wait 20 seconds and check for webhook (BUSY/NOANSWER cases)
            await asyncio.sleep(20)
            
            # Check if call still exists
            if call_id in self.active_calls:
                call_info = self.active_calls[call_id]
                status = call_info.get("status", "")
                
                # If websocket was received, status would be "active" - no need to check webhook
                if status == "active":
                    logger.info(f"⏰ Call {call_id}: websocket received, removing from timeout check")
                    # Keep in active_calls since call is active, but cancel timeout
                    return
                
                # Check if webhook was received (for BUSY/NOANSWER cases)
                webhook_received = await self._check_webhook_received(call_id, call_info)
                if webhook_received:
                    logger.info(f"⏰ Call {call_id}: webhook received after 20s, removing from active_calls")
                    # Remove from active_calls since webhook was processed
                    self.active_calls.pop(call_id, None)
                    return
            
            # Stage 2: Wait remaining time (280 seconds) for websocket connection
            # Total wait time: 20s + 280s = 300s
            await asyncio.sleep(280)
            
            # Final check: If still no websocket/webhook, mark as FAILED
            if call_id in self.active_calls:
                call_info = self.active_calls[call_id]
                status = call_info.get("status", "")
                
                # If websocket was received, status would be "active"
                if status == "active":
                    logger.info(f"⏰ Call {call_id}: websocket received before final timeout, skipping FAILED marking")
                    return
                
                # Final check if webhook was received
                webhook_received = await self._check_webhook_received(call_id, call_info)
                if webhook_received:
                    logger.info(f"⏰ Call {call_id}: webhook received before final timeout, skipping FAILED marking")
                    self.active_calls.pop(call_id, None)
                    return
                
                # If status is still "initiated" and no webhook/websocket was received, mark as FAILED
                if status == "initiated":
                    logger.warning(f"⏰ Call {call_id} timeout - no websocket/webhook received within 300 seconds, marking as FAILED")
                    
                    try:
                        # Import CallLogger
                        from services.call_logger import CallLogger
                        
                        # Get agent config
                        full_agent_config = call_info.get("full_agent_config")
                        agent_config = call_info.get("agent_config")
                        
                        # Create call_logger with available info
                        if full_agent_config:
                            call_logger = CallLogger.from_agent_config(
                                agent_config=full_agent_config,
                                call_id=call_id
                            )
                        elif agent_config:
                            # Create a minimal full config structure
                            minimal_config = {
                                "callData": {
                                    "agent_id": agent_config.get("assistant", {}).get("agent_id", "unknown"),
                                    "from_phone": call_info.get("from_phone", ""),
                                    "to_phone": call_info.get("to_phone", ""),
                                    "agent_details": {"assistant": agent_config},
                                    "status_callback": call_info.get("full_agent_config", {}).get("callData", {}).get("status_callback")
                                }
                            }
                            
                            call_logger = CallLogger.from_agent_config(
                                agent_config=minimal_config,
                                call_id=call_id
                            )
                        else:
                            # Fallback: create basic call_logger
                            call_logger = CallLogger(
                                call_id=call_id,
                                from_number=call_info.get("from_phone", ""),
                                to_number=call_info.get("to_phone", ""),
                                stream_id=call_id,
                                assistant_id="unleashx-agent",
                                organization_id="unleashx"
                            )
                        
                        # Set status to FAILED
                        call_logger.set_status("FAILED")
                        
                        # Set end time to now
                        call_logger.end_time = datetime.now(timezone.utc)
                        
                        # Set start time from call timestamp if available
                        try:
                            timestamp_str = call_info.get("timestamp", "")
                            if timestamp_str:
                                call_timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                                call_logger.start_time = call_timestamp
                        except Exception as e:
                            logger.debug(f"⚠️ Could not parse start_time: {e}")
                        
                        logger.info(f"📊 Created call_logger for timed-out call {call_id} with status FAILED")
                        
                        # Send final log immediately (transcript and recording will be empty)
                        await call_logger.send_final_log()
                        logger.info(f"📊 Sent final log for timed-out call {call_id}")
                        
                        # Remove from active_calls
                        self.active_calls.pop(call_id, None)
                        logger.info(f"🧹 Removed timed-out call {call_id} from active_calls")
                        
                    except Exception as e:
                        logger.error(f"❌ Error handling timed-out call {call_id}: {e}")
                        import traceback
                        logger.error(f"❌ Traceback: {traceback.format_exc()}")
                        # Remove from active_calls even if logging failed
                        self.active_calls.pop(call_id, None)
        except asyncio.CancelledError:
            # Task was cancelled (call was processed)
            logger.debug(f"⏰ Timeout task cancelled for call {call_id} - call was processed")
        except Exception as e:
            logger.error(f"❌ Error in call timeout check for {call_id}: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
    
    def setup_routes(self):
        """Setup FastAPI routes for telephony."""
        # Plivo websocket + voice + outbound trigger routes
        register_plivo_routes(self.app, active_calls=self.active_calls, server_ip=SERVER_IP)
        
        # Ozonetel webhook endpoints (end-of-call / status callbacks)
        @self.app.post("/ozonetel/webhook")
        async def ozonetel_webhook_handler(request: Request):
            return await ozonetel_webhook._handle_webhook(request)

        @self.app.post("/ozonetel/webhook/{path:path}")
        async def ozonetel_webhook_path_handler(path: str, request: Request):
            return await ozonetel_webhook._handle_webhook(request, path=path)

        # Twilio webhook endpoints (call completion callbacks)
        @self.app.post("/twilio/call-completion-webhook")
        async def twilio_webhook_handler(request: Request):
            return await twilio_webhook._handle_webhook(request)

        # Plivo webhook endpoints (call completion callbacks)
        @self.app.post("/plivo/call-completion-webhook")
        async def plivo_webhook_handler(request: Request):
            return await plivo_webhook._handle_webhook(request)

        # Asterisk call start endpoint
        @self.app.post("/call/start")
        async def asterisk_call_start(request: Request):
            """Store Asterisk call data in MongoDB.
            
            This endpoint is called from Asterisk dialplan using CURL:
            
            Example in Asterisk dialplan:
            same => n,Set(JSON={"uuid":"${CALL_UUID}","provider":"ozonetel","direction":"inbound","did":"${EXTEN}","caller":"${CALLERID(num)}"})
            same => n,Set(HTTP_RESULT=${CURL(http://127.0.0.1/call/start,${JSON})})
            
            Expected JSON payload:
            {
                "uuid": "call-uuid-123",
                "provider": "ozonetel",
                "direction": "inbound",
                "did": "1234567890",
                "caller": "9876543210"
            }
            """
            try:
                # Parse JSON body
                call_data = await request.json()
                
                # Validate required fields
                uuid = call_data.get("uuid")
                if not uuid:
                    logger.error("❌ Asterisk call start: missing required field 'uuid'")
                    return JSONResponse(
                        status_code=400,
                        content={"error": "Missing required field: uuid", "success": False}
                    )
                
                # Store in MongoDB
                success = await asterisk_calls_service.store_asterisk_call_async(call_data)
                
                if success:
                    logger.info(f"✅ Stored Asterisk call data for uuid: {uuid}")
                    return JSONResponse(
                        status_code=200,
                        content={
                            "message": "Asterisk call data stored successfully",
                            "uuid": uuid,
                            "success": True
                        }
                    )
                else:
                    logger.error(f"❌ Failed to store Asterisk call data for uuid: {uuid}")
                    return JSONResponse(
                        status_code=500,
                        content={
                            "error": "Failed to store Asterisk call data",
                            "uuid": uuid,
                            "success": False
                        }
                    )
                    
            except json.JSONDecodeError as e:
                logger.error(f"❌ Asterisk call start: Invalid JSON payload: {e}")
                return JSONResponse(
                    status_code=400,
                    content={"error": f"Invalid JSON payload: {str(e)}", "success": False}
                )
            except Exception as e:
                logger.error(f"❌ Asterisk call start: Unexpected error: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Internal server error: {str(e)}", "success": False}
                )

        @self.app.post("/trigger-call")
        async def trigger_outbound_call(request_data: dict):
            """Trigger an outbound call to SAN provider with agent configuration."""
            # Extract metadata call_id and agent_id for log correlation early
            # This ensures all logs from trigger_outbound_call onwards are captured
            context_token = None
            full_agent_config = request_data.get("full_agent_config")
            if full_agent_config and isinstance(full_agent_config, dict):
                call_data = full_agent_config.get("callData", {})
                if isinstance(call_data, dict):
                    # Extract agent_id from callData
                    agent_id = call_data.get("agent_id")
                    if not agent_id:
                        # Try to get from agent_details.assistant.agent_id
                        agent_details = call_data.get("agent_details", {})
                        if isinstance(agent_details, dict):
                            assistant = agent_details.get("assistant", {})
                            if isinstance(assistant, dict):
                                agent_id = assistant.get("agent_id")
                    
                    # Extract metadata call_id
                    metadata = call_data.get("metadata", {})
                    if isinstance(metadata, dict) and metadata.get("call_id"):
                        context_token = set_call_id(str(metadata["call_id"]), str(agent_id) if agent_id else None)
                        logger.info(f"📝 Set call_id context early for log capture: {metadata['call_id']} (agent_id: {agent_id})")
            
            try:
                config_received_ist = get_ist_timestamp()
                # Extract call parameters
                to_phone = request_data.get("to_phone")
                from_phone = request_data.get("from_phone", "")
                
                # Get FRESH agent configuration from request (per-call config)
                agent_config = request_data.get("agent_config")
                unique_call_key = request_data.get("unique_call_key")
                full_agent_config = request_data.get("full_agent_config")  # Complete config with status_callback
                
                # Get provider from full_agent_config or default to 3
                provider = 3
                if full_agent_config and "callData" in full_agent_config:
                    provider = full_agent_config["callData"].get("provider", 3)
                elif agent_config and "callData" in agent_config:
                    provider = agent_config["callData"].get("provider", 3)

                # Internal provider mapping:
                # If provider is 8 and campaign_name contains "CPASS",
                # route this call through Ozonetel CPaaS flow (provider 9).
                campaign_name = ""
                if full_agent_config and "callData" in full_agent_config:
                    campaign_name = full_agent_config["callData"].get("campaign_name", "")
                elif agent_config and "callData" in agent_config:
                    campaign_name = agent_config["callData"].get("campaign_name", "")

                if provider == 8 and "cpass" in str(campaign_name).lower():
                    logger.info(
                        "🔀 Internal provider mapping applied: provider 8 + campaign_name "
                        f"'{campaign_name}' -> provider 9 (Ozonetel CPaaS)"
                    )
                    provider = 9
                    if full_agent_config and "callData" in full_agent_config:
                        full_agent_config["callData"]["provider"] = 9
                    if agent_config and "callData" in agent_config:
                        agent_config["callData"]["provider"] = 9
                
                logger.info(f"📋 Received FRESH config for NEW call")
                
                # Handle provider 8 (Ozonetel) - triggers call via Ozonetel API, which connects to Asterisk
                if provider == 8:
                    try:
                        from agents.telephony.ozonetel.connect import handle_provider_8_call
                        from agents.telephony.call_matcher import get_call_matcher
                        
                        # Extract phone number for call tracking
                        phone_number = None
                        if full_agent_config and "callData" in full_agent_config:
                            phone_number = (
                                full_agent_config["callData"].get("to_phone") 
                                or full_agent_config["callData"].get("phone_number")
                            )
                        if not phone_number:
                            phone_number = request_data.get("to_phone") or request_data.get("phone_number")
                        
                        # Register pending call in call matcher (generates unique call_session_id)
                        call_matcher = await get_call_matcher()
                        call_session_id, pending_call = await call_matcher.register_pending_call(
                            phone_number=phone_number,
                            agent_config=agent_config,
                            full_agent_config=full_agent_config,
                            unique_call_key=unique_call_key,
                        )
                        telephony_triggered_ist = get_ist_timestamp()
                        
                        # Trigger Ozonetel call with call_session_id
                        # The call_session_id will be passed in the "Name" field to Ozonetel
                        # This allows Asterisk to extract it and match the call
                        result = await handle_provider_8_call(
                            request_data,
                            call_session_id=call_session_id,
                        )
                        
                        if result.get("success"):
                            # Store config in active_calls for backward compatibility
                            # Use call_session_id as the key
                            # Also store in full_agent_config for validation
                            if full_agent_config and "callData" not in full_agent_config:
                                full_agent_config["callData"] = {}
                            if full_agent_config:
                                full_agent_config["callData"]["call_session_id"] = call_session_id
                            
                            self.active_calls[call_session_id] = {
                                "to_phone": phone_number,
                                "provider": 8,
                                "status": "triggered",
                                "agent_config": agent_config,
                                "full_agent_config": full_agent_config,
                                "unique_call_key": unique_call_key,
                                "call_session_id": call_session_id,
                                "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            logger.info(
                                f"✅ Registered Ozonetel call: {call_session_id} "
                                f"(phone: {phone_number})"
                            )
                            
                            # Store config in API for multi-container access
                            if full_agent_config:
                                try:
                                    api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                    import httpx
                                    async with httpx.AsyncClient(timeout=5.0) as client:
                                        # Store the config with the call_session_id
                                        await client.post(
                                            f"{api_url}/internal/store-call-config",
                                            json={"call_id": call_session_id, "config": full_agent_config}
                                        )
                                        logger.info(f"✅ Config stored in API: {call_session_id}")
                                except Exception as api_err:
                                    logger.warning(f"⚠️ Failed to store config in API: {api_err}")
                            
                            # CRITICAL: Create initial call record in MongoDB IMMEDIATELY and SYNCHRONOUSLY
                            # This is MANDATORY - the record MUST exist before the call can proceed
                            # This ensures the record exists even for NotAnswered calls (where WebSocket never connects)
                            # The call_session_id (UUI) is used as session_id in MongoDB for webhook matching
                            if not full_agent_config:
                                error_msg = f"❌ CRITICAL: Cannot trigger Ozonetel call without full_agent_config. call_session_id: {call_session_id}"
                                logger.error(error_msg)
                                return JSONResponse(
                                    status_code=500,
                                    content={
                                        "success": False,
                                        "error": "Cannot trigger call: full_agent_config is required",
                                        "provider": "Ozonetel",
                                    }
                                )
                            
                            # MANDATORY: Create MongoDB record synchronously (await) to ensure it exists before proceeding
                            try:
                                call_info_for_db = {
                                    "to_phone": phone_number,
                                    "from_phone": full_agent_config.get("callData", {}).get("from_phone", ""),
                                    "provider": 8,  # Ozonetel
                                    "status": "initiated",
                                    "time_record": {
                                        "config_received": config_received_ist,
                                        "telephony_triggered": telephony_triggered_ist,
                                    }
                                }
                                # Use call_session_id (UUI) as the call_id parameter - this will be used as session_id in MongoDB
                                # AWAIT to ensure record is created before proceeding
                                record_created = await create_initial_call_record(
                                    call_id=call_session_id,  # This is the UUI that will be used as session_id
                                    agent_config=full_agent_config,
                                    call_info=call_info_for_db
                                )
                                
                                if not record_created:
                                    error_msg = f"❌ CRITICAL: Failed to create initial call record for Ozonetel call {call_session_id}. Cannot proceed without MongoDB record."
                                    logger.error(error_msg)
                                    return JSONResponse(
                                        status_code=500,
                                        content={
                                            "success": False,
                                            "error": "Failed to create call record in database",
                                            "provider": "Ozonetel",
                                        }
                                    )
                                
                                logger.info(f"✅ Initial call record created for Ozonetel call: {call_session_id} (will be used as session_id in MongoDB)")
                            except Exception as db_err:
                                error_msg = f"❌ CRITICAL: Exception creating initial call record for Ozonetel call {call_session_id}: {db_err}"
                                logger.error(error_msg)
                                import traceback
                                logger.error(f"❌ Traceback: {traceback.format_exc()}")
                                return JSONResponse(
                                    status_code=500,
                                    content={
                                        "success": False,
                                        "error": f"Failed to create call record: {str(db_err)}",
                                        "provider": "Ozonetel",
                                    }
                                )
                            
                            return JSONResponse(
                                status_code=200,
                                content={
                                    "success": True,
                                    "message": "Ozonetel call triggered successfully. Call will connect to Asterisk when user answers.",
                                    "provider": "Ozonetel",
                                    "call_session_id": call_session_id,
                                    "response": result.get("response"),
                                }
                            )
                        else:
                            error_msg = result.get("error", "Unknown error")
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": f"Failed to trigger Ozonetel call: {error_msg}",
                                    "provider": "Ozonetel",
                                }
                            )
                    except ImportError as e:
                        logger.error(f"❌ Failed to import Ozonetel handler: {e}")
                        return JSONResponse(
                            status_code=500,
                            content={"error": "Ozonetel integration not available"}
                        )
                    except Exception as e:
                        logger.error(f"❌ Error handling Ozonetel call: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        return JSONResponse(
                            status_code=500,
                            content={"error": f"Error triggering Ozonetel call: {str(e)}"}
                        )

                # Handle provider 9 (Ozonetel CPaaS) - triggers call via CPaaS API, then connects to Asterisk
                if provider == 9:
                    try:
                        from agents.telephony.ozonetel.connect_cpass import handle_provider_9_call
                        from agents.telephony.call_matcher import get_call_matcher

                        # Extract phone number for tracking
                        phone_number = None
                        if full_agent_config and "callData" in full_agent_config:
                            phone_number = (
                                full_agent_config["callData"].get("to_phone")
                                or full_agent_config["callData"].get("phone_number")
                            )
                        if not phone_number:
                            phone_number = request_data.get("to_phone") or request_data.get("phone_number")

                        # Trigger CPaaS call first to get message/session_id from Ozonetel response
                        telephony_triggered_ist = get_ist_timestamp()
                        result = await handle_provider_9_call(request_data)
                        if not result.get("success"):
                            error_msg = result.get("error", "Unknown error")
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": f"Failed to trigger Ozonetel CPaaS call: {error_msg}",
                                    "provider": "Ozonetel CPaaS",
                                }
                            )

                        call_session_id = result.get("call_session_id")
                        if not call_session_id:
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": "CPaaS response missing call_session_id",
                                    "provider": "Ozonetel CPaaS",
                                }
                            )

                        # Register pending call with returned CPaaS session id
                        call_matcher = await get_call_matcher()
                        await call_matcher.register_pending_call(
                            phone_number=phone_number,
                            agent_config=agent_config,
                            full_agent_config=full_agent_config,
                            unique_call_key=unique_call_key,
                            call_session_id=call_session_id,
                        )

                        # Store config in active_calls for backward compatibility
                        if full_agent_config and "callData" not in full_agent_config:
                            full_agent_config["callData"] = {}
                        if full_agent_config:
                            full_agent_config["callData"]["call_session_id"] = call_session_id

                        self.active_calls[call_session_id] = {
                            "to_phone": phone_number,
                            "provider": 9,
                            "status": "triggered",
                            "agent_config": agent_config,
                            "full_agent_config": full_agent_config,
                            "unique_call_key": unique_call_key,
                            "call_session_id": call_session_id,
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        logger.info(
                            f"✅ Registered Ozonetel CPaaS call: {call_session_id} "
                            f"(phone: {phone_number})"
                        )

                        # Store config in API for multi-container access
                        if full_agent_config:
                            try:
                                api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                import httpx
                                async with httpx.AsyncClient(timeout=5.0) as client:
                                    await client.post(
                                        f"{api_url}/internal/store-call-config",
                                        json={"call_id": call_session_id, "config": full_agent_config}
                                    )
                                    logger.info(f"✅ Config stored in API: {call_session_id}")
                            except Exception as api_err:
                                logger.warning(f"⚠️ Failed to store config in API: {api_err}")

                        # Create initial call record synchronously
                        if not full_agent_config:
                            error_msg = f"❌ CRITICAL: Cannot trigger Ozonetel CPaaS call without full_agent_config. call_session_id: {call_session_id}"
                            logger.error(error_msg)
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": "Cannot trigger call: full_agent_config is required",
                                    "provider": "Ozonetel CPaaS",
                                }
                            )

                        try:
                            call_info_for_db = {
                                "to_phone": phone_number,
                                "from_phone": full_agent_config.get("callData", {}).get("from_phone", ""),
                                "provider": 9,
                                "status": "initiated",
                                "time_record": {
                                    "config_received": config_received_ist,
                                    "telephony_triggered": telephony_triggered_ist,
                                }
                            }
                            record_created = await create_initial_call_record(
                                call_id=call_session_id,
                                agent_config=full_agent_config,
                                call_info=call_info_for_db
                            )

                            if not record_created:
                                error_msg = f"❌ CRITICAL: Failed to create initial call record for Ozonetel CPaaS call {call_session_id}."
                                logger.error(error_msg)
                                return JSONResponse(
                                    status_code=500,
                                    content={
                                        "success": False,
                                        "error": "Failed to create call record in database",
                                        "provider": "Ozonetel CPaaS",
                                    }
                                )

                            logger.info(f"✅ Initial call record created for Ozonetel CPaaS call: {call_session_id}")
                        except Exception as db_err:
                            error_msg = f"❌ CRITICAL: Exception creating initial call record for Ozonetel CPaaS call {call_session_id}: {db_err}"
                            logger.error(error_msg)
                            import traceback
                            logger.error(f"❌ Traceback: {traceback.format_exc()}")
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": f"Failed to create call record: {str(db_err)}",
                                    "provider": "Ozonetel CPaaS",
                                }
                            )

                        return JSONResponse(
                            status_code=200,
                            content={
                                "success": True,
                                "message": "Ozonetel CPaaS call triggered successfully. Call will connect to Asterisk when user answers.",
                                "provider": "Ozonetel CPaaS",
                                "call_session_id": call_session_id,
                                "response": result.get("response"),
                            }
                        )
                    except ImportError as e:
                        logger.error(f"❌ Failed to import Ozonetel CPaaS handler: {e}")
                        return JSONResponse(
                            status_code=500,
                            content={"error": "Ozonetel CPaaS integration not available"}
                        )
                    except Exception as e:
                        logger.error(f"❌ Error handling Ozonetel CPaaS call: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        return JSONResponse(
                            status_code=500,
                            content={"error": f"Error triggering Ozonetel CPaaS call: {str(e)}"}
                        )

                # Handle provider 13 (Plivo WebSocket streaming)
                if provider == 13:
                    try:
                        from agents.telephony.plivo.outbound import trigger_plivo_outbound_call

                        if not to_phone:
                            return JSONResponse(
                                status_code=400,
                                content={"success": False, "error": "to_phone is required", "provider": "plivo_websocket"},
                            )

                        http_scheme = "https" if os.getenv("PLIVO_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
                        result = await trigger_plivo_outbound_call(
                            to_phone=to_phone,
                            from_phone=from_phone,
                            answer_url=os.getenv("PLIVO_ANSWER_URL", f"{http_scheme}://{SERVER_IP}/plivo/answer"),
                            full_agent_config=full_agent_config,
                            agent_config=agent_config,
                            unique_call_key=unique_call_key,
                        )

                        if result.get("success"):
                            call_key = result.get("call_key")
                            self.active_calls[call_key] = {
                                "to_phone": to_phone,
                                "from_phone": from_phone,
                                "provider": 13,
                                "status": "triggered",
                                "request_uuid": result.get("request_uuid"),
                                "agent_config": agent_config,
                                "full_agent_config": full_agent_config,
                                "unique_call_key": unique_call_key,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            }
                            return JSONResponse(
                                status_code=200,
                                content={
                                    "success": True,
                                    "provider": "plivo_websocket",
                                    "provider_id": 13,
                                    "request_uuid": result.get("request_uuid"),
                                    "call_key": call_key,
                                    "message": result.get("message", "Plivo outbound call initiated"),
                                },
                            )

                        return JSONResponse(
                            status_code=500,
                            content={
                                "success": False,
                                "provider": "plivo_websocket",
                                "provider_id": 13,
                                "error": result.get("error", "Failed to trigger Plivo call"),
                            },
                        )
                    except Exception as e:
                        logger.error(f"❌ Error handling Plivo call trigger: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        return JSONResponse(
                            status_code=500,
                            content={"success": False, "provider": "plivo_websocket", "error": str(e)},
                        )

                # Handle provider 12 (Vobiz WebSocket streaming)
                if provider == 12:
                    try:
                        from agents.telephony.vobiz.outbound import trigger_vobiz_outbound_call

                        if not to_phone:
                            return JSONResponse(
                                status_code=400,
                                content={"success": False, "error": "to_phone is required", "provider": "vobiz_websocket"},
                            )

                        http_scheme = "https" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
                        result = await trigger_vobiz_outbound_call(
                            to_phone=to_phone,
                            from_phone=from_phone,
                            answer_url=os.getenv("VOBIZ_ANSWER_URL", f"{http_scheme}://{SERVER_IP}/vobiz/answer"),
                            full_agent_config=full_agent_config,
                            agent_config=agent_config,
                            unique_call_key=unique_call_key,
                        )

                        if result.get("success"):
                            call_key = result.get("call_key")
                            self.active_calls[call_key] = {
                                "to_phone": to_phone,
                                "from_phone": from_phone,
                                "provider": 12,
                                "status": "triggered",
                                "request_uuid": result.get("request_uuid"),
                                "agent_config": agent_config,
                                "full_agent_config": full_agent_config,
                                "unique_call_key": unique_call_key,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            }
                            return JSONResponse(
                                status_code=200,
                                content={
                                    "success": True,
                                    "provider": "vobiz_websocket",
                                    "provider_id": 12,
                                    "request_uuid": result.get("request_uuid"),
                                    "call_key": call_key,
                                    "message": result.get("message", "Vobiz outbound call initiated"),
                                },
                            )

                        return JSONResponse(
                            status_code=500,
                            content={
                                "success": False,
                                "provider": "vobiz_websocket",
                                "provider_id": 12,
                                "error": result.get("error", "Failed to trigger Vobiz call"),
                            },
                        )
                    except Exception as e:
                        logger.error(f"❌ Error handling Vobiz call trigger: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        return JSONResponse(
                            status_code=500,
                            content={"success": False, "provider": "vobiz_websocket", "error": str(e)},
                        )
                
                # Handle Twilio WebSocket outbound (provider 10)
                if provider == 10:
                    try:
                        from agents.telephony.twilio.outbound import trigger_twilio_outbound_call

                        ws_host = SERVER_IP
                        ws_scheme = "wss" if os.getenv("TWILIO_USE_TLS", "true").lower() in ("true", "1", "yes") else "ws"
                        ws_url = os.getenv(
                            "TWILIO_MEDIA_STREAM_URL",
                            f"{ws_scheme}://{ws_host}/twilio-media-stream",
                        )

                        result = await trigger_twilio_outbound_call(
                            to_phone=to_phone,
                            from_phone=from_phone,
                            websocket_url=ws_url,
                            agent_config=agent_config,
                            full_agent_config=full_agent_config,
                            unique_call_key=unique_call_key,
                        )

                        if result.get("success"):
                            call_sid = result.get("call_sid", "")
                            call_key = result.get("call_key", "")

                            self.active_calls[call_sid] = {
                                "to_phone": to_phone,
                                "from_phone": from_phone,
                                "provider": 10,
                                "status": "initiated",
                                "agent_config": agent_config,
                                "full_agent_config": full_agent_config,
                                "unique_call_key": unique_call_key,
                                "call_key": call_key,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            }

                            # Create initial call record in MongoDB
                            try:
                                await create_initial_call_record(
                                    call_id=call_sid,
                                    agent_config=full_agent_config,
                                    call_info={
                                        "to_phone": to_phone,
                                        "from_phone": from_phone,
                                        "provider": 10,
                                        "status": "initiated",
                                    },
                                )
                            except Exception as db_err:
                                logger.warning(f"⚠️ Failed to create initial call record for Twilio call: {db_err}")

                            return JSONResponse(
                                status_code=200,
                                content={
                                    "success": True,
                                    "message": result.get("message"),
                                    "call_sid": call_sid,
                                    "call_key": call_key,
                                    "provider": "twilio_websocket",
                                    "provider_id": 10,
                                },
                            )
                        else:
                            return JSONResponse(
                                status_code=500,
                                content={
                                    "success": False,
                                    "error": result.get("error", "Unknown error"),
                                    "provider": "twilio_websocket",
                                },
                            )
                    except ImportError as e:
                        logger.error(f"❌ Twilio outbound module not available: {e}")
                        return JSONResponse(
                            status_code=500,
                            content={"error": f"Twilio outbound not available: {e}"},
                        )
                    except Exception as e:
                        logger.error(f"❌ Error handling Twilio outbound call: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        return JSONResponse(
                            status_code=500,
                            content={"error": f"Error triggering Twilio call: {str(e)}"},
                        )

                # Handle SAN/BAJAJ providers (3, 6, etc.)
                # If context_id is present, SAN expects it in caller_id (from number).
                context_id = None
                if full_agent_config and isinstance(full_agent_config, dict):
                    call_data = full_agent_config.get("callData", {})
                    if isinstance(call_data, dict):
                        raw_context_id = call_data.get("context_id")
                        if raw_context_id is not None:
                            context_id = str(raw_context_id).strip() or None
                            if context_id:
                                from_phone = context_id
                                call_data["from_phone"] = from_phone
                                logger.info(
                                    f"🔁 Using context_id as caller_id for SAN outbound call: {from_phone}"
                                )

                # Get provider-specific config
                provider_config = get_provider_config(provider)
                app_id = provider_config["app_id"]  # Always use provider-specific app_id from env/config

                # Warn if request attempted to override app_id
                if "app_id" in request_data and request_data["app_id"] != app_id:
                    logger.warning(
                        f"⚠️ Ignoring overridden app_id {request_data['app_id']} for provider {provider}; using configured value {app_id}"
                    )
                
                # Get interruption setting from agent_config or request
                enable_interruptions = None
                if agent_config and "assistant" in agent_config:
                    enable_interruptions = agent_config["assistant"].get("interruption", {}).get("enabled", True)
                    logger.info(f"🎙️ Interruptions: {'ENABLED' if enable_interruptions else 'DISABLED'} (from config)")
                else:
                    enable_interruptions = request_data.get("enable_interruptions")
                    if enable_interruptions is None:
                        enable_interruptions = os.getenv("ENABLE_INTERRUPTIONS", "true").lower() in ["true", "1", "yes"]
                
                if not to_phone:
                    return JSONResponse(
                        status_code=400, 
                        content={"error": "to_phone is required"}
                    )
                
                # Step 1: Get fresh API token
                api_token = await get_san_api_token(provider)
                provider_name = "BAJAJ" if provider == 6 else "SAN"
                if not api_token:
                    logger.error(f"❌ Failed to get API token from {provider_name}")
                    return JSONResponse(
                        status_code=500,
                        content={"error": f"Failed to authenticate with {provider_name} API"}
                    )
                
                # Prepare SAN API payload (dialcallPBX format)
                # Webhook URL for SAN status callbacks
                status_callback_url = SAN_STATUS_CALLBACK_URL
                
                # WebSocket URL for SAN callback
                websocket_url = f"ws://{SERVER_IP}/outbound"
                
                san_payload = {
                    "appid": app_id,
                    "call_to": to_phone,
                    "caller_id": from_phone,
                    "status_callback": status_callback_url,
                    "audiostream": websocket_url  # Tell SAN where to connect for audio
                }
                logger.info(f"📦 SAN dialcall payload: {json.dumps(san_payload)}")
                
                # WebSocket URL for SAN callback
                websocket_url = f"ws://{SERVER_IP}/outbound"
                
                # CRITICAL: Verify websocket endpoint is reachable before sending to SAN
                # This prevents SAN from trying to connect to an unreachable endpoint
                websocket_ready = await self._verify_websocket_readiness(websocket_url)
                if not websocket_ready:
                    logger.warning(f"⚠️ WebSocket endpoint not ready, but proceeding with call trigger (SAN will retry)")
                    # Don't fail the call trigger - SAN might retry the connection
                
                logger.info(f"🚀 Triggering outbound call to {to_phone} via {provider_name} (provider: {provider})")
                logger.info(f"📞 WebSocket callback URL: {websocket_url}")
                logger.info(f"📞 Status callback URL: {status_callback_url}")
                
                # Step 2: Make API call to SAN dialcall
                http_pool = await HTTPClientPool.get_instance()
                session = http_pool.get_aiohttp_session()

                headers = {
                    "Content-Type": "application/json",
                    "Apitoken": api_token
                }
                
                telephony_triggered_ist = get_ist_timestamp()
                async with session.post(provider_config["dialcall_url"], json=san_payload, headers=headers) as response:
                    if response.status == 200:
                        result = await response.json()
                        logger.info(f"✅ Call triggered successfully: {result}")
                        
                        # Increment total call triggers counter
                        TelephonyConnection._total_call_triggers += 1
                        logger.info(f"📊 TOTAL CALL TRIGGERS: {TelephonyConnection._total_call_triggers}")
                        
                        # Store call info with FRESH agent configuration
                        san_call_id = None
                        try:
                            if isinstance(result, dict):
                                san_call_id = result.get("call_id") or result.get("callId")
                                if not san_call_id:
                                    data_block = result.get("data")
                                    if isinstance(data_block, dict):
                                        san_call_id = data_block.get("call_id") or data_block.get("callId")
                                        msg_block = data_block.get("msg")
                                        if isinstance(msg_block, dict):
                                            san_call_id = san_call_id or msg_block.get("call_id") or msg_block.get("callid")
                            if san_call_id:
                                logger.info(f"📞 Using SAN call_id: {san_call_id}")
                        except Exception as call_id_error:
                            logger.debug(f"⚠️ Unable to parse SAN call_id: {call_id_error}")

                        # Use san_call_id or session_id from callData - never generate call_id
                        if not san_call_id:
                            # Try to get session_id from callData (for Ozonetel or other providers)
                            if full_agent_config and isinstance(full_agent_config, dict):
                                call_data = full_agent_config.get("callData", {})
                                if isinstance(call_data, dict):
                                    session_id = call_data.get("call_session_id") or call_data.get("session_id")
                                    if session_id:
                                        san_call_id = str(session_id)
                                        logger.info(f"🆔 Using session_id from callData as call_id: {san_call_id}")
                        
                        if not san_call_id:
                            logger.error(f"❌ Cannot trigger call: SAN did not return call_id and no session_id found in callData")
                            raise ValueError("Cannot trigger call: missing both SAN call_id and session_id in callData - cannot generate call_id")
                        
                        call_id = san_call_id
                        self.active_calls[call_id] = {
                            "to_phone": to_phone,
                            "from_phone": from_phone,
                            "app_id": app_id,
                            "provider": provider,  # Store provider for later use
                            "provider_config": provider_config,  # Store provider config
                            "status": "initiated",
                            "websocket_url": websocket_url,
                            "enable_interruptions": enable_interruptions,
                            "agent_config": agent_config,  # Fresh config for THIS call only
                            "full_agent_config": full_agent_config,  # Complete config with status_callback
                            "unique_call_key": unique_call_key,
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        logger.info(f"✅ Stored FRESH config for call {call_id}")
                        
                        # Store config in API for multi-container access
                        # If full_agent_config is not available, construct it from agent_config
                        config_to_store = full_agent_config
                        if not config_to_store and agent_config:
                            # Construct full_agent_config structure from agent_config for API storage
                            config_to_store = {
                                "callData": {
                                    "agent_details": {
                                        "assistant": agent_config.get("assistant", {})
                                    },
                                    "from_phone": from_phone,
                                    "to_phone": to_phone
                                }
                            }
                            # Log if flow config is present
                            assistant_cfg = agent_config.get("assistant", {})
                            if assistant_cfg.get("flow"):
                                logger.info(f"✅ Flow config present in agent_config: {len(assistant_cfg.get('flow', {}).get('nodes', {}))} nodes")
                            else:
                                logger.warning(f"⚠️ No flow config in agent_config")
                        
                        if config_to_store:
                            try:
                                api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                import httpx
                                async with httpx.AsyncClient(timeout=5.0) as client:
                                    await client.post(
                                        f"{api_url}/internal/store-call-config",
                                        json={"call_id": call_id, "config": config_to_store}
                                    )
                                    logger.info(f"✅ Config stored in API for multi-container access: {call_id}")
                            except Exception as api_err:
                                logger.warning(f"⚠️ Failed to store config in API: {api_err}")
                        else:
                            logger.warning(f"⚠️ No config to store in API (both full_agent_config and agent_config are None)")
                        
                        # Create initial call record in MongoDB with call_id and agent config
                        if full_agent_config:
                            call_info_for_db = {
                                "to_phone": to_phone,
                                "from_phone": from_phone,
                                "provider": provider,
                                "app_id": app_id,
                                "status": "initiated",
                                "websocket_url": websocket_url,
                                "time_record": {
                                    "config_received": config_received_ist,
                                    "telephony_triggered": telephony_triggered_ist,
                                }
                            }
                            asyncio.create_task(
                                create_initial_call_record(
                                    call_id=call_id,
                                    agent_config=full_agent_config,
                                    call_info=call_info_for_db
                                )
                            )
                            logger.info(f"📋 Creating initial call record for call: {call_id}")
                        else:
                            logger.warning(f"⚠️ Full agent config not available, skipping initial call record creation for call: {call_id}")
                        
                        # Start timeout task to check if websocket/webhook received within 40 seconds
                        asyncio.create_task(self._check_call_timeout(call_id))
                        
                        return JSONResponse(content={
                            "success": True,
                            "call_id": call_id,
                            "message": f"Call initiated to {to_phone}",
                            "websocket_url": websocket_url,
                            "app_id": app_id,
                            "server_ip": SERVER_IP
                        })
                    else:
                        error_text = await response.text()
                        logger.error(f"❌ Failed to trigger call: {response.status} - {error_text}")
                        failure_reason = f"{provider_name} dialcall {response.status}: {error_text}"
                        await _dispatch_telephony_failure_log(
                            agent_config=full_agent_config,
                            error_reason=failure_reason,
                            from_phone=from_phone,
                            to_phone=to_phone,
                            provider=provider,
                            time_record={
                                "config_received": config_received_ist,
                                "telephony_triggered": telephony_triggered_ist,
                            },
                        )
                        return JSONResponse(
                            status_code=response.status,
                            content={"error": f"Failed to trigger call: {error_text}"}
                        )

            except Exception as e:
                logger.error(f"❌ Error triggering call: {e}")
                fallback_full_config = locals().get("full_agent_config") if "full_agent_config" in locals() else request_data.get("full_agent_config")
                fallback_provider = None
                if isinstance(fallback_full_config, dict):
                    fallback_provider = fallback_full_config.get("callData", {}).get("provider")
                await _dispatch_telephony_failure_log(
                    agent_config=fallback_full_config,
                    error_reason=str(e),
                    from_phone=request_data.get("from_phone", "") or "",
                    to_phone=request_data.get("to_phone", "") or "",
                    provider=fallback_provider,
                )
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Internal server error: {str(e)}"}
                )
            finally:
                # Don't clear call_id context here - it's task-local and will be cleared when the call ends
                # Logs are already stored in the global _call_logs dictionary, so they persist
                # The context will be cleared in run_bot_with_san_audio finally block or webhook handler finally block
                pass
        
        @self.app.post("/san-status-webhook")
        async def san_status_webhook(request: Request):
            """Webhook endpoint to receive status callbacks from SAN telephony provider."""
            webhook_context_token = None
            
            try:
                # Get raw body first (can only read once)
                body_bytes = await request.body()
                body_text = None
                
                # Try to extract Linkedid early from raw body to set call_id context
                if body_bytes:
                    try:
                        body_text = body_bytes.decode('utf-8')
                        # Quick extraction of Linkedid for context setting
                        import re
                        linkedid_match = re.search(r'"[Ll]inkedid"\s*:\s*"([^"]+)"', body_text)
                        if linkedid_match:
                            early_linkedid = linkedid_match.group(1)
                            if early_linkedid in self.active_calls:
                                stored_full_config = self.active_calls[early_linkedid].get("full_agent_config")
                                if stored_full_config and isinstance(stored_full_config, dict):
                                    call_data = stored_full_config.get("callData", {})
                                    if isinstance(call_data, dict):
                                        metadata = call_data.get("metadata", {})
                                        if isinstance(metadata, dict) and metadata.get("call_id"):
                                            webhook_context_token = set_call_id(str(metadata["call_id"]))
                    except Exception:
                        pass  # Don't fail if early extraction fails
                
                logger.info(f"📡 ===== SAN Status Webhook received =====")
                
                # Log request method and URL
                logger.info(f"📡 Request Method: {request.method}")
                logger.info(f"📡 Request URL: {request.url}")
                logger.info(f"📡 Headers: {dict(request.headers)}")
                
                if body_text:
                    logger.info(f"📡 Raw Request Body: {body_text}")
                elif body_bytes:
                    logger.info(f"📡 Raw Request Body (bytes, could not decode): {body_bytes}")
                
                # Handle different content types (JSON, form data, query params)
                content_type = request.headers.get("content-type", "")
                logger.info(f"📡 Content-Type: {content_type}")
                request_data = {}
                
                # Parse based on content type
                if "application/json" in content_type:
                    # JSON body
                    if body_text:
                        try:
                            request_data = json.loads(body_text)
                            logger.info(f"📡 Parsed as JSON successfully")
                        except Exception as json_error:
                            logger.warning(f"⚠️ Failed to parse JSON: {json_error}")
                    else:
                        logger.warning(f"⚠️ No body text to parse as JSON")
                elif "application/x-www-form-urlencoded" in content_type:
                    # Form URL encoded data
                    if body_text:
                        try:
                            from urllib.parse import parse_qs, unquote
                            # Parse form-encoded data manually
                            form_dict = {}
                            for pair in body_text.split('&'):
                                if '=' in pair:
                                    key, value = pair.split('=', 1)
                                    key = unquote(key)
                                    value = unquote(value)
                                    form_dict[key] = value
                            request_data = form_dict
                            logger.info(f"📡 Parsed as Form URL Encoded successfully")
                        except Exception as form_error:
                            logger.warning(f"⚠️ Failed to parse Form URL Encoded: {form_error}")
                    else:
                        logger.warning(f"⚠️ No body text to parse as Form Data")
                elif "multipart/form-data" in content_type:
                    # Multipart form - need to use request.form() for this
                    # But body is already consumed, so we'll try to recreate from body_bytes
                    logger.warning(f"⚠️ Multipart form data detected but body already consumed")
                    # For multipart, we'd need to parse manually which is complex
                    # Log that we received it but couldn't parse
                    if body_text:
                        logger.info(f"📡 Multipart body text (partial): {body_text[:200]}...")
                else:
                    # Try to auto-detect format
                    if body_text:
                        # Try JSON first
                        try:
                            request_data = json.loads(body_text)
                            logger.info(f"📡 Auto-detected and parsed as JSON")
                        except:
                            # Try form-encoded
                            try:
                                from urllib.parse import parse_qs, unquote
                                form_dict = {}
                                for pair in body_text.split('&'):
                                    if '=' in pair:
                                        key, value = pair.split('=', 1)
                                        key = unquote(key)
                                        value = unquote(value)
                                        form_dict[key] = value
                                request_data = form_dict
                                logger.info(f"📡 Auto-detected and parsed as Form URL Encoded")
                            except Exception as parse_error:
                                logger.warning(f"⚠️ Failed to auto-parse request body: {parse_error}")
                                # Store raw text as fallback
                                request_data = {"_raw_body": body_text}
                    else:
                        logger.warning(f"⚠️ No body text to parse")
                
                # Also check query parameters
                query_params = dict(request.query_params)
                if query_params:
                    logger.info(f"📡 Query Parameters: {query_params}")
                    request_data.update(query_params)
                
                # Webhook receive logs: previously emitted the same JSON twice
                # plus 5 surrounding banner/field INFO lines. Per-webhook this
                # is multi-KB and fires on every status callback — flooded the
                # host log pipeline during batches and back-pressured other
                # containers (audio sender 20ms slip). Gate the full dump
                # behind LOG_FULL_AGENT_PAYLOAD and emit one summary line by
                # default. The key fields (call_id, status, event) are
                # preserved in the summary so debugging stays possible.
                call_id = request_data.get("call_id") or request_data.get("callId")
                status = request_data.get("status")
                event = request_data.get("event")
                if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                    logger.info(f"📡 ===== PARSED WEBHOOK DATA =====")
                    logger.info(f"📡 Received data (JSON): {json.dumps(request_data, indent=2, default=str)}")
                    logger.info(f"📡 Call ID: {call_id}")
                    logger.info(f"📡 Status: {status}")
                    logger.info(f"📡 Event: {event}")
                    logger.info(f"📡 ===== END WEBHOOK DATA =====")
                else:
                    logger.info(
                        f"📡 Webhook parsed: call_id={call_id} status={status} event={event} "
                        f"keys={list(request_data.keys()) if isinstance(request_data, dict) else 'n/a'} "
                        f"(set LOG_FULL_AGENT_PAYLOAD=true to dump full body)"
                    )
                
                # Extract disposition from webhook payload and update call status
                linkedid = request_data.get("Linkedid") or request_data.get("linkedid")
                disposition = request_data.get("disposition")
                
                # CRITICAL: Store webhook data in MongoDB FIRST (before any processing)
                # This allows any container to store webhook, and call handler container can retrieve it
                # The call handler will send the properly formatted webhook to status_callback when ready
                # NOTE: MongoDB operations are now non-blocking (use asyncio.to_thread) to avoid delaying webhook response
                call_record_from_db = None
                if linkedid:
                    try:
                        logger.info(f"📡 Attempting to store webhook in MongoDB for Linkedid: {linkedid}")
                        logger.debug(f"📊 Webhook payload keys: {list(request_data.keys())}")
                        from agents.services.call_details import store_telephony_webhook
                        # Store webhook in MongoDB (non-blocking operation with timeout)
                        # This won't block the webhook response to SAN
                        call_record_from_db = await store_telephony_webhook(linkedid, request_data)
                        if call_record_from_db:
                            webhook_count = len(call_record_from_db.get("telephony_webhooks", []))
                            logger.info(f"✅ Stored webhook data in MongoDB for Linkedid: {linkedid} (total webhooks in record: {webhook_count})")
                            # Extract call_id from MongoDB record for context
                            mongo_call_id = call_record_from_db.get("call_id")
                            agent_id = call_record_from_db.get("agent_id")
                            if mongo_call_id and webhook_context_token is None:
                                webhook_context_token = set_call_id(str(mongo_call_id), str(agent_id) if agent_id else None)
                                logger.info(f"📡 Set call_id context from MongoDB: {mongo_call_id}")
                        else:
                            logger.warning(f"⚠️ Could not store webhook in MongoDB for Linkedid: {linkedid} (call record may not exist yet)")
                            logger.debug(f"📊 This webhook will not be available in final logs. Check if initial call record was created.")
                    except Exception as mongo_err:
                        # Don't fail webhook response if MongoDB fails - log and continue
                        logger.error(f"❌ Error storing webhook in MongoDB: {mongo_err}")
                        import traceback
                        logger.error(traceback.format_exc())
                        # Continue processing even if MongoDB storage fails
                else:
                    logger.warning(f"⚠️ No Linkedid found in webhook payload, cannot store in MongoDB")
                
                # Try to set call_id context for logs from stored call info (if not already set from MongoDB)
                if webhook_context_token is None and linkedid:
                    stored_full_config = None
                    
                    # First try local active_calls
                    if linkedid in self.active_calls:
                        stored_full_config = self.active_calls[linkedid].get("full_agent_config")
                    
                    # If not found locally, try fetching from MongoDB (multi-container support)
                    if not stored_full_config and call_record_from_db:
                        stored_full_config = call_record_from_db.get("full_agent_config")
                        if stored_full_config:
                            logger.info(f"📡 Fetched config from MongoDB for webhook: {linkedid}")
                    
                    # If still not found, try fetching from API (backward compatibility)
                    if not stored_full_config:
                        try:
                            api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                            import httpx
                            async with httpx.AsyncClient(timeout=5.0) as client:
                                response = await client.get(f"{api_url}/internal/get-config/{linkedid}")
                                if response.status_code == 200:
                                    result = response.json()
                                    if result.get("status") == "found" and result.get("config"):
                                        stored_full_config = result["config"]
                                        logger.info(f"📡 Fetched config from API for webhook: {linkedid}")
                                        # Store locally for later use
                                        self.active_calls[linkedid] = {
                                            "full_agent_config": stored_full_config,
                                            "status": "webhook_received",
                                            "timestamp": datetime.now(timezone.utc).isoformat(),
                                        }
                        except Exception as api_err:
                            logger.debug(f"⚠️ Failed to fetch config from API for webhook: {api_err}")
                    
                    # Extract call_id from config
                    if stored_full_config and isinstance(stored_full_config, dict):
                        call_data = stored_full_config.get("callData", {})
                        if isinstance(call_data, dict):
                            metadata = call_data.get("metadata", {})
                            agent_id = call_data.get("agent_id")
                            if isinstance(metadata, dict) and metadata.get("call_id"):
                                webhook_context_token = set_call_id(str(metadata["call_id"]), str(agent_id) if agent_id else None)
                                logger.info(f"📡 Set call_id context for webhook logs: {metadata['call_id']}")
                
                # Note: Webhook data is now stored in MongoDB (primary storage)
                # The call handler container will retrieve webhook data from MongoDB when needed
                # API storage is no longer needed since we use MongoDB for multi-container access
                
                if disposition and linkedid:
                    logger.info(f"📞 Processing disposition '{disposition}' for Linkedid '{linkedid}'")
                    
                    # Import the update function and CallLogger from call_logger
                    from services.call_logger import update_call_status_from_disposition, CallLogger, get_call_logger_by_linkedid, get_call_logger_by_stream_id
                    
                    # Try to find existing call_logger by Linkedid
                    call_logger = get_call_logger_by_linkedid(linkedid)
                    
                    # If not found, try matching by session_id from recfile
                    if not call_logger:
                        recfile = request_data.get("recfile")
                        if recfile:
                            # Extract session_id from recfile path
                            # Format: "audiosocket/20251203/Out-9902069099-api-12-09902069099-1764759012737-93d69f50fb614ee7983c4914fa58c834-20251203-162035.wav"
                            # Session ID is typically the UUID-like string (32 hex chars) in the filename
                            import re
                            # Look for 32-character hex string (session_id format)
                            # Also try UUID pattern with hyphens
                            hex_32_pattern = r'([0-9a-f]{32})'  # 32 hex chars without hyphens
                            uuid_pattern = r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})'  # UUID with hyphens
                            
                            # Try 32-char hex pattern first (most common)
                            matches = re.findall(hex_32_pattern, recfile, re.IGNORECASE)
                            if not matches:
                                # Fallback to UUID pattern
                                matches = re.findall(uuid_pattern, recfile, re.IGNORECASE)
                            
                            if matches:
                                # Try each match (most likely session_id is the longer UUID-like string)
                                for match in matches:
                                    session_id = match.replace('-', '').lower()  # Remove hyphens and normalize
                                    if len(session_id) == 32:  # Ensure it's 32 chars
                                        call_logger = get_call_logger_by_stream_id(session_id)
                                        if call_logger:
                                            logger.info(f"📊 Found call_logger by session_id from recfile: {session_id}")
                                            break
                    
                    if call_logger:
                        call_logger.add_telephony_webhook(request_data)
                    
                    # Find matching call_info from active_calls
                    matched_call_info = None
                    matched_call_id = None
                    full_agent_config = None
                    
                    if linkedid:
                        try:
                            # First, try direct match by Linkedid (call_id in active_calls is the Linkedid)
                            if linkedid in self.active_calls:
                                matched_call_info = self.active_calls[linkedid]
                                matched_call_id = linkedid
                                matched_call_info["call_status"] = disposition
                                matched_call_info["disposition"] = disposition
                                matched_call_info["status"] = "webhook_received"  # Update status to prevent timeout
                                matched_call_info["timestamp"] = datetime.now(timezone.utc).isoformat()
                                full_agent_config = matched_call_info.get("full_agent_config")
                                logger.info(f"📞 Direct match: Updated active_calls status to '{disposition}' for call {linkedid}")
                            else:
                                # Fallback: Extract phone number from Linkedid (format: api-9-07860722131-1762243410061)
                                parts = linkedid.split("-")
                                if len(parts) >= 3:
                                    phone_number = parts[2]
                                    
                                    # Find matching call in active_calls by phone number
                                    for stored_call_id, call_info in list(self.active_calls.items()):
                                        to_phone = call_info.get("to_phone", "").replace("+", "").replace("-", "")
                                        if phone_number in to_phone or phone_number in stored_call_id:
                                            matched_call_info = call_info
                                            matched_call_id = stored_call_id
                                            call_info["call_status"] = disposition
                                            call_info["disposition"] = disposition
                                            call_info["status"] = "webhook_received"  # Update status to prevent timeout
                                            call_info["timestamp"] = datetime.now(timezone.utc).isoformat()
                                            full_agent_config = call_info.get("full_agent_config")
                                            logger.info(f"📞 Phone match: Updated active_calls status to '{disposition}' for call {stored_call_id}")
                                            break
                                
                                # If still not found locally, try fetching from API (multi-container support)
                                if not matched_call_info:
                                    logger.info(f"📡 Call info not in local memory, fetching config from API...")
                                    try:
                                        api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                        import httpx
                                        async with httpx.AsyncClient(timeout=5.0) as client:
                                            response = await client.get(f"{api_url}/internal/get-config/{linkedid}")
                                            if response.status_code == 200:
                                                result = response.json()
                                                if result.get("status") == "found" and result.get("config"):
                                                    fetched_config = result["config"]
                                                    full_agent_config = fetched_config
                                                    # Build matched_call_info from fetched config
                                                    matched_call_info = {
                                                        "to_phone": fetched_config.get("callData", {}).get("to_phone", ""),
                                                        "from_phone": fetched_config.get("callData", {}).get("from_phone", ""),
                                                        "full_agent_config": fetched_config,
                                                        "agent_config": fetched_config.get("callData", {}).get("agent_details", {}).get("assistant"),
                                                        "call_status": disposition,
                                                        "disposition": disposition
                                                    }
                                                    matched_call_id = linkedid
                                                    logger.info(f"✅ Fetched call config from API for webhook processing: {linkedid}")
                                    except Exception as api_err:
                                        logger.warning(f"⚠️ Failed to fetch call config from API: {api_err}")
                        except Exception as e:
                            logger.debug(f"⚠️ Error finding matching call in active_calls: {e}")
                    
                    # Update timing information for existing call_logger if possible
                    start_time_value = request_data.get("answer_time") or request_data.get("start_time")
                    end_time_value = request_data.get("end_time")
                    billsec_value = request_data.get("billsec") or request_data.get("duration")
                    if call_logger:
                        parsed_start = parse_san_timestamp(start_time_value)
                        if parsed_start:
                            call_logger.start_time = parsed_start
                            logger.info(f"🕒 Updated call start_time from SAN webhook for {linkedid}")
                        parsed_end = parse_san_timestamp(end_time_value)
                        if parsed_end:
                            call_logger.end_time = parsed_end
                            logger.info(f"🕒 Updated call end_time from SAN webhook for {linkedid}")
                        elif parsed_start and billsec_value:
                            try:
                                bill_seconds = int(float(billsec_value))
                                call_logger.end_time = parsed_start + timedelta(seconds=bill_seconds)
                                logger.info(f"🕒 Estimated end_time using billsec for {linkedid}")
                            except (ValueError, TypeError):
                                logger.debug(f"⚠️ Could not parse billsec '{billsec_value}' for {linkedid}")

                    # Helper function to check if disposition is failed (any non-ANSWER)
                    def is_failed_disposition(disp: str) -> bool:
                        if not disp:
                            return True
                        return disp.upper() != "ANSWER"

                    # If no call_logger exists and this is a failed call (non-ANSWER), create one and send log
                    # Try to create even if matched_call_info doesn't exist (webhook may arrive before call tracking)
                    if not call_logger and is_failed_disposition(disposition):
                        # Check if we have matched_call_info (preferred) or need to create from webhook data
                        if matched_call_info:
                            logger.info(f"📊 Creating call_logger for failed call with disposition '{disposition}'")
                            
                            try:
                                # Get full agent config if available
                                full_agent_config = matched_call_info.get("full_agent_config")
                                agent_config = matched_call_info.get("agent_config")
                                
                                # Use Linkedid as call_id (or matched_call_id if available)
                                webhook_call_id = matched_call_id or linkedid
                                
                                # Create call_logger with available info
                                if full_agent_config:
                                    call_logger = CallLogger.from_agent_config(
                                        agent_config=full_agent_config,
                                        call_id=webhook_call_id
                                    )
                                elif agent_config:
                                    # Create a minimal full config structure
                                    minimal_config = {
                                        "callData": {
                                            "agent_id": agent_config.get("assistant", {}).get("agent_id", "unknown"),
                                            "from_phone": matched_call_info.get("from_phone", ""),
                                            "to_phone": matched_call_info.get("to_phone", ""),
                                            "agent_details": {"assistant": agent_config},
                                            "status_callback": matched_call_info.get("full_agent_config", {}).get("callData", {}).get("status_callback")
                                        }
                                    }
                                    call_logger = CallLogger.from_agent_config(
                                        agent_config=minimal_config,
                                        call_id=webhook_call_id
                                    )
                                else:
                                    # Fallback: create basic call_logger
                                    call_logger = CallLogger(
                                        call_id=webhook_call_id,
                                        from_number=matched_call_info.get("from_phone", ""),
                                        to_number=matched_call_info.get("to_phone", ""),
                                        stream_id=webhook_call_id,
                                        assistant_id="unleashx-agent",
                                        organization_id="unleashx"
                                    )
                                
                                # Set status from disposition
                                call_logger.set_status_from_disposition(disposition)
                                
                                # Set end time from webhook if available
                                end_time_parsed = parse_san_timestamp(end_time_value)
                                if end_time_parsed:
                                    call_logger.end_time = end_time_parsed
                                else:
                                    call_logger.end_time = datetime.now(timezone.utc)
                                
                                # Set start time from webhook if available
                                start_time_parsed = parse_san_timestamp(start_time_value)
                                if start_time_parsed:
                                    call_logger.start_time = start_time_parsed
                                
                                logger.info(f"📊 Created call_logger for failed call {webhook_call_id} with disposition {disposition}")
                                call_logger.add_telephony_webhook(request_data)
                                
                                # Extract and set SAN recording URL from webhook if available
                                recfile = request_data.get("recfile")
                                if recfile:
                                    # Get provider-specific recording URL prefix
                                    provider = matched_call_info.get("provider", 3)
                                    provider_config = matched_call_info.get("provider_config") or get_provider_config(provider)
                                    rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                    # Construct full recording URL
                                    san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                    call_logger.set_san_recording_url(san_recording_url)
                                    logger.info(f"📹 Set SAN recording URL for failed call {webhook_call_id}: {san_recording_url}")
                                
                                # CRITICAL: For failed calls (BUSY, NOANSWER, etc.), pass force=True to ensure logs are sent
                                # These calls never connect, so they won't have SAN stop event, but we still need to send logs
                                # Send final log immediately (transcript and recording will be empty)
                                # Use module-level asyncio (imported at top of file) to avoid scoping issues
                                import asyncio as asyncio_module
                                asyncio_module.create_task(call_logger.send_final_log(force=True))
                                logger.info(f"📊 Triggered final log send for failed call {webhook_call_id} with force=True")
                                
                            except Exception as e:
                                logger.error(f"❌ Error creating call_logger for failed call: {e}")
                                import traceback
                                logger.error(f"❌ Traceback: {traceback.format_exc()}")
                        else:
                            # No matched_call_info, but we still need to create call_logger for failed call
                            # Extract data from webhook payload
                            logger.info(f"📊 Creating call_logger for failed call with disposition '{disposition}' (no matched_call_info)")
                            
                            try:
                                from services.call_logger import CallLogger
                                
                                # Use Linkedid (session_id) as call_id fallback - never generate call_id
                                webhook_call_id = call_id or linkedid
                                if not webhook_call_id:
                                    logger.error(f"❌ Cannot create call_logger for failed call: missing both call_id and linkedid (session_id) in webhook")
                                    raise ValueError("Cannot create call_logger: webhook missing both call_id and linkedid (session_id) - cannot generate call_id")
                                logger.info(f"🆔 Using linkedid (session_id) as call_id: {webhook_call_id}")
                                
                                # Extract phone numbers from webhook
                                from_phone = request_data.get("did") or request_data.get("caller_id") or ""
                                to_phone = request_data.get("call_to") or ""
                                
                                # Validate: Do not create CallLogger if both phone numbers are missing
                                if not from_phone and not to_phone:
                                    logger.error(f"❌ Cannot create call_logger for failed call {webhook_call_id}: both from_phone and to_phone are missing in webhook")
                                    raise ValueError("Cannot create call_logger: webhook missing both from_phone and to_phone - cannot create logger without phone numbers")
                                
                                # Create basic call_logger with webhook data
                                call_logger = CallLogger(
                                    call_id=webhook_call_id,
                                    from_number=from_phone,
                                    to_number=to_phone,
                                    stream_id=webhook_call_id,
                                    assistant_id="unleashx-agent",
                                    organization_id="unleashx"
                                )
                                
                                # Set status from disposition
                                call_logger.set_status_from_disposition(disposition)
                                
                                # Set timing from webhook
                                start_time_parsed = parse_san_timestamp(start_time_value)
                                if start_time_parsed:
                                    call_logger.start_time = start_time_parsed
                                
                                end_time_parsed = parse_san_timestamp(end_time_value)
                                if end_time_parsed:
                                    call_logger.end_time = end_time_parsed
                                else:
                                    call_logger.end_time = datetime.now(timezone.utc)
                                
                                logger.info(f"📊 Created call_logger for failed call {webhook_call_id} with disposition {disposition}")
                                call_logger.add_telephony_webhook(request_data)
                                
                                # Extract and set SAN recording URL from webhook if available
                                recfile = request_data.get("recfile")
                                if recfile:
                                    # Try to get provider from appid or default to 3
                                    appid = request_data.get("appid")
                                    provider = 6 if appid and str(appid) == str(BAJAJ_SAN_APP_ID) else 3
                                    provider_config = get_provider_config(provider)
                                    rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                    san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                    call_logger.set_san_recording_url(san_recording_url)
                                    logger.info(f"📹 Set SAN recording URL for failed call {webhook_call_id}: {san_recording_url}")
                                
                                # CRITICAL: For failed calls (BUSY, NOANSWER, etc.), pass force=True to ensure logs are sent
                                # These calls never connect, so they won't have SAN stop event, but we still need to send logs
                                # Send final log immediately (transcript and recording will be empty)
                                # Use module-level asyncio (imported at top of file) to avoid scoping issues
                                import asyncio as asyncio_module
                                asyncio_module.create_task(call_logger.send_final_log(force=True))
                                logger.info(f"📊 Triggered final log send for failed call {webhook_call_id} with force=True")
                                
                            except Exception as e:
                                logger.error(f"❌ Error creating call_logger for failed call (no matched_call_info): {e}")
                                import traceback
                                logger.error(f"❌ Traceback: {traceback.format_exc()}")
                    
                    # Update existing call_logger status if found
                    if call_logger:
                        # Ensure webhook data (including billsec) is captured
                        call_logger.add_telephony_webhook(request_data)
                        
                        status_updated = update_call_status_from_disposition(
                            linkedid=linkedid,
                            disposition=disposition,
                            call_id=call_id
                        )
                        if status_updated:
                            logger.info(f"✅ Call status updated to '{disposition}' for Linkedid {linkedid}")
                        
                        # Extract and set SAN recording URL from webhook if available
                        recfile = request_data.get("recfile")
                        if recfile:
                            # Get provider-specific recording URL prefix
                            provider = 3
                            if matched_call_info:
                                provider = matched_call_info.get("provider", 3)
                            elif full_agent_config:
                                provider = full_agent_config.get("callData", {}).get("provider", 3)
                            
                            provider_config = (
                                matched_call_info.get("provider_config") if matched_call_info else None
                            ) or get_provider_config(provider)
                            rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                            # Construct full recording URL
                            san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                            logger.info(f"📹 Found recfile in webhook: {recfile}")
                            logger.info(f"📹 Constructed SAN recording URL: {san_recording_url}")
                            logger.info(f"📹 Call logger call_id: {call_logger.call_id}")
                            call_logger.set_san_recording_url(san_recording_url)
                            logger.info(f"📹 ✅ SAN recording URL set for call {call_logger.call_id}: {san_recording_url}")
                            logger.info(f"📹 Current recording_urls after setting SAN: {call_logger.recording_urls}")
                            
                            # If call has ended (has recfile and end_time), trigger final log send
                            # The lock in send_final_log will prevent duplicates if already sent
                            end_time_parsed = parse_san_timestamp(end_time_value)
                            if end_time_parsed:
                                call_logger.end_time = end_time_parsed
                                # Mark call as ended - webhook with recfile and end_time indicates call has completed
                                # This handles cases where SAN doesn't send WebSocket stop event but sends webhook
                                call_logger.mark_call_ended_via_san_stop()
                                # Trigger final log send (will be skipped if already sent)
                                # Use module-level asyncio to avoid scoping issues
                                import asyncio as asyncio_module
                                asyncio_module.create_task(call_logger.send_final_log())
                                logger.info(f"📊 Triggered final log send from status webhook for ended call {call_logger.call_id}")
                        else:
                            logger.warning(f"⚠️ No recfile found in webhook payload for Linkedid {linkedid}")
                    elif matched_call_info and disposition and disposition.upper() == "ANSWER":
                        # For ANSWER calls, do NOT create a new call_logger in webhook handler
                        # The call_logger is created by the container handling the actual call
                        # Webhook handler should only update existing call_logger or store webhook data
                        # This prevents duplicate logs in multi-container setups
                        logger.info(f"📊 ANSWER call webhook received for Linkedid '{linkedid}' - call_logger should be in call handler container")
                        
                        # If call_logger exists locally, update it
                        if call_logger:
                            logger.info(f"📊 Found existing call_logger, updating with webhook data")
                            call_logger.add_telephony_webhook(request_data)
                            
                            # Set timing from webhook
                            start_time_parsed = parse_san_timestamp(start_time_value)
                            if start_time_parsed:
                                call_logger.start_time = start_time_parsed
                            end_time_parsed = parse_san_timestamp(end_time_value)
                            if end_time_parsed:
                                call_logger.end_time = end_time_parsed
                            
                            # Set recording URL if available
                            recfile = request_data.get("recfile")
                            if recfile:
                                provider = matched_call_info.get("provider", 3)
                                provider_config = matched_call_info.get("provider_config") or get_provider_config(provider)
                                rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                call_logger.set_san_recording_url(san_recording_url)
                                logger.info(f"📹 Set SAN recording URL from webhook: {san_recording_url}")
                            
                            # If call has ended (has recfile and end_time), mark it as ended
                            # The actual call handler will send the final log
                            if recfile and end_time_parsed:
                                call_logger.mark_call_ended_via_san_stop()
                                logger.info(f"📊 Marked ANSWER call as ended - call handler will send final log")
                        else:
                            # No call_logger found locally - check if websocket connected in another container
                            # Use the call_record_from_db we already have from storing webhook (no need to fetch again)
                            websocket_connected = False
                            
                            # First check: Use call_record_from_db to see if websocket connected
                            # Check websocket_connected flag (set when websocket connects)
                            if call_record_from_db:
                                websocket_connected_flag = call_record_from_db.get("websocket_connected", False)
                                if websocket_connected_flag:
                                    websocket_connected = True
                                    logger.info(f"📊 websocket_connected=true in MongoDB - websocket connected in another container, skipping duplicate call_logger creation")
                                # Also check if logs were already sent (call_logs_status_code == 200)
                                elif call_record_from_db.get("call_logs_status_code") == 200:
                                    websocket_connected = True
                                    logger.info(f"📊 Logs already sent (status_code=200) - websocket connected in another container, skipping duplicate call_logger creation")
                            
                            # Second check: If call exists in active_calls with any status other than "initiated", websocket likely connected
                            if not websocket_connected and matched_call_id and matched_call_id in self.active_calls:
                                call_status = self.active_calls[matched_call_id].get("status", "")
                                # If status is "active" or "ANSWER", websocket definitely connected
                                # If status is anything other than "initiated", websocket likely connected
                                if call_status in ["active", "ANSWER"] or (call_status and call_status != "initiated"):
                                    websocket_connected = True
                                    logger.info(f"📊 Websocket connected for call {matched_call_id} (status={call_status}) - call_logger is in call handler container, skipping duplicate creation")
                            
                            # Third check: If matched_call_info exists but no local call_logger, check MongoDB with retry
                            # This handles cases where call was tracked but websocket connected in another container
                            if not websocket_connected and matched_call_info:
                                try:
                                    from agents.services.call_details import call_details_service
                                    
                                    # Get metadata call_id to check MongoDB
                                    metadata_call_id = None
                                    full_agent_config = matched_call_info.get("full_agent_config")
                                    if full_agent_config and isinstance(full_agent_config, dict):
                                        call_data = full_agent_config.get("callData", {})
                                        if isinstance(call_data, dict):
                                            metadata = call_data.get("metadata", {})
                                            if isinstance(metadata, dict):
                                                metadata_call_id = metadata.get("call_id")
                                    
                                    # Check MongoDB immediately (no wait needed since we already have call_record_from_db)
                                    # But also check by call_id in case call_record_from_db didn't have transcript yet
                                    call_ids_to_check = []
                                    if metadata_call_id:
                                        call_ids_to_check.append(str(metadata_call_id))
                                    if matched_call_id:
                                        call_ids_to_check.append(str(matched_call_id))
                                    
                                    # Check MongoDB for websocket_connected flag or status_code
                                    for check_call_id in call_ids_to_check:
                                        existing_call = await call_details_service.get_call_by_id(check_call_id)
                                        if existing_call:
                                            # Check websocket_connected flag (set when websocket connects)
                                            websocket_connected_flag = existing_call.get("websocket_connected", False)
                                            if websocket_connected_flag:
                                                websocket_connected = True
                                                logger.info(f"📊 websocket_connected=true in MongoDB for call {check_call_id} - websocket connected in another container, skipping duplicate")
                                                break
                                            # Check if logs were already sent
                                            webhook_status = existing_call.get("call_logs_status_code")
                                            if webhook_status == 200:
                                                websocket_connected = True
                                                logger.info(f"📊 Logs already sent for call {check_call_id} (status_code=200) - websocket connected in another container, skipping duplicate")
                                                break
                                
                                except Exception as check_err:
                                    logger.debug(f"⚠️ Could not check if websocket connected via MongoDB: {check_err}")
                            
                            # Fourth check: Check if call_logger exists in registry (might be in another container's memory)
                            # Note: This won't work across containers since registry is in-memory, but it's a safety check
                            # The MongoDB transcript check above is the primary mechanism
                            
                            # Only create call_logger if websocket NEVER connected
                            if websocket_connected:
                                logger.info(f"📊 ANSWER call webhook received but websocket connected in another container - skipping call_logger creation for Linkedid {linkedid}")
                                
                                # CRITICAL: Even if websocket connected in another container, we should:
                                # 1. Update MongoDB call_status if webhook indicates call ended
                                # 2. Check if logs were already sent
                                # 3. Update active_calls status to prevent timeout marking as FAILED
                                recfile = request_data.get("recfile")
                                end_time_value = request_data.get("end_time")
                                billsec_value = request_data.get("billsec") or request_data.get("duration")
                                
                                # Update active_calls status to prevent timeout
                                if matched_call_id and matched_call_id in self.active_calls:
                                    self.active_calls[matched_call_id]["status"] = "webhook_received"
                                    self.active_calls[matched_call_id]["disposition"] = disposition
                                    self.active_calls[matched_call_id]["call_status"] = disposition
                                    self.active_calls[matched_call_id]["timestamp"] = datetime.now(timezone.utc).isoformat()
                                    logger.info(f"📊 Updated active_calls status to 'webhook_received' for call {matched_call_id}")
                                
                                # Check if call has ended (has recfile and end_time) and logs not sent
                                if recfile and end_time_value:
                                    # Check if logs were already sent
                                    logs_already_sent = False
                                    if call_record_from_db:
                                        logs_already_sent = call_record_from_db.get("call_logs_status_code") == 200
                                    
                                    if not logs_already_sent:
                                        logger.warning(f"⚠️ ANSWER call webhook received with recfile and end_time but logs not sent yet (call_logs_status_code != 200) for Linkedid {linkedid}")
                                        logger.info(f"📊 Call handler container should send logs - webhook data stored in MongoDB for retrieval")
                                    else:
                                        logger.info(f"✅ Logs already sent for call (call_logs_status_code=200) - webhook data was processed")
                                        if matched_call_id and matched_call_id in self.active_calls:
                                            self.active_calls.pop(matched_call_id, None)
                                            logger.info(
                                                f"🧹 Removed {matched_call_id} from active_calls "
                                                f"(call complete, logs already sent on another worker)"
                                            )
                                
                                # Update MongoDB call_status if we have the record
                                if call_record_from_db:
                                    try:
                                        from agents.services.call_details import call_details_service
                                        from agents.utils.mongo_executor import mongo_to_thread
                                        # Update call_status in MongoDB to reflect webhook was received
                                        # Use session_id (Linkedid) to update (non-blocking)
                                        def _update_call_status_sync():
                                            """Synchronous helper to update call_status in MongoDB."""
                                            return call_details_service.calls_collection.update_one(
                                                {"session_id": linkedid},
                                                {
                                                    "$set": {
                                                        "call_status": disposition,
                                                        "disposition": disposition
                                                    }
                                                }
                                            )
                                        
                                        update_result = await mongo_to_thread(_update_call_status_sync, timeout=1.0)
                                        if update_result.modified_count > 0:
                                            logger.info(f"✅ Updated MongoDB call_status to '{disposition}' for session_id: {linkedid}")
                                    except Exception as update_err:
                                        logger.warning(f"⚠️ Failed to update MongoDB call_status: {update_err}")
                            else:
                                # No call_logger found locally and websocket never connected
                                # If webhook has billsec and recfile, it means call completed
                                # and websocket never connected, so we need to create call_logger and send logs
                                recfile = request_data.get("recfile")
                                billsec_value = request_data.get("billsec") or request_data.get("duration")
                                end_time_value = request_data.get("end_time")
                                # Ensure start_time_value is available in this scope (may have been defined earlier, but redefine to be safe)
                                start_time_value = request_data.get("answer_time") or request_data.get("start_time")
                                
                                # Check if webhook indicates call completed (has recfile and billsec/end_time)
                                # This handles cases where call_id exists in agent config but websocket never connected
                                if recfile and (billsec_value or end_time_value):
                                    # CRITICAL: Check if logs were already sent for this call to prevent duplicates
                                    # This handles multi-container scenarios where webhook arrives at different container
                                    webhook_call_id = matched_call_id or linkedid
                                    logs_already_sent = False
                                    
                                    # Try to get metadata call_id from agent config to check MongoDB
                                    metadata_call_id = None
                                    if matched_call_info:
                                        full_agent_config = matched_call_info.get("full_agent_config")
                                        if full_agent_config and isinstance(full_agent_config, dict):
                                            call_data = full_agent_config.get("callData", {})
                                            if isinstance(call_data, dict):
                                                metadata = call_data.get("metadata", {})
                                                if isinstance(metadata, dict):
                                                    metadata_call_id = metadata.get("call_id")
                                    
                                    # CRITICAL: Check if logs were already sent before creating new call_logger
                                    # This prevents duplicates when webhook arrives at different container
                                    call_ids_to_check = []
                                    if metadata_call_id:
                                        call_ids_to_check.append(str(metadata_call_id))
                                    if webhook_call_id:
                                        call_ids_to_check.append(str(webhook_call_id))
                                    if linkedid:
                                        call_ids_to_check.append(str(linkedid))
                                    
                                    # Remove duplicates while preserving order
                                    seen = set()
                                    call_ids_to_check = [x for x in call_ids_to_check if x and (x not in seen and not seen.add(x))]
                                    
                                    if call_ids_to_check:
                                        try:
                                            from agents.services.call_details import call_details_service
                                            from services.call_logger import get_call_logger_by_id, get_call_logger_by_linkedid
                                            import asyncio
                                            
                                            # First, check if call_logger still exists in registry (might not be cleaned up yet)
                                            for check_id in call_ids_to_check:
                                                existing_logger = get_call_logger_by_id(check_id) or get_call_logger_by_linkedid(check_id)
                                                if existing_logger:
                                                    # Check if it already sent logs
                                                    if hasattr(existing_logger, '_log_sent') and existing_logger._log_sent:
                                                        logs_already_sent = True
                                                        logger.info(f"📊 Call_logger exists and already sent logs for {check_id} - skipping duplicate")
                                                        break
                                            
                                            # If not found in registry, check MongoDB with retry
                                            if not logs_already_sent:
                                                for attempt in range(3):  # Try 3 times with delays
                                                    for check_call_id in call_ids_to_check:
                                                        existing_call = await call_details_service.get_call_by_id(check_call_id)
                                                        if existing_call:
                                                            webhook_status = existing_call.get("call_logs_status_code")
                                                            if webhook_status == 200:
                                                                logs_already_sent = True
                                                                logger.info(f"📊 Logs already sent for call {check_call_id} (status_code=200) - skipping duplicate log creation")
                                                                break
                                                    
                                                    if logs_already_sent:
                                                        break
                                                    
                                                    # If not found and not last attempt, wait a bit and retry
                                                    if attempt < 2:
                                                        await asyncio.sleep(0.5 * (attempt + 1))  # Increasing delays: 0.5s, 1s
                                            
                                        except Exception as check_err:
                                            logger.warning(f"⚠️ Could not check if logs were already sent: {check_err}")
                                            import traceback
                                            logger.debug(f"⚠️ Traceback: {traceback.format_exc()}")
                                    
                                    if logs_already_sent:
                                        logger.info(f"📊 ANSWER call webhook received but logs already sent - skipping duplicate for Linkedid {linkedid}")
                                    else:
                                        logger.info(f"📊 ANSWER call webhook received with recfile and billsec/end_time but no call_logger - creating call_logger and sending logs with bill_sec={billsec_value} and recfile_url={recfile}")
                                        
                                        try:
                                            # Use Linkedid as call_id
                                            webhook_call_id = matched_call_id or linkedid
                                            
                                            # Get full agent config if available
                                            full_agent_config = matched_call_info.get("full_agent_config")
                                            agent_config = matched_call_info.get("agent_config")
                                            
                                            # Create call_logger with available info
                                            if full_agent_config:
                                                call_logger = CallLogger.from_agent_config(
                                                    agent_config=full_agent_config,
                                                    call_id=webhook_call_id
                                                )
                                            elif agent_config:
                                                # Create a minimal full config structure
                                                minimal_config = {
                                                    "callData": {
                                                        "agent_id": agent_config.get("assistant", {}).get("agent_id", "unknown"),
                                                        "from_phone": matched_call_info.get("from_phone", ""),
                                                        "to_phone": matched_call_info.get("to_phone", ""),
                                                        "agent_details": {"assistant": agent_config},
                                                        "status_callback": matched_call_info.get("full_agent_config", {}).get("callData", {}).get("status_callback")
                                                    }
                                                }
                                                call_logger = CallLogger.from_agent_config(
                                                    agent_config=minimal_config,
                                                    call_id=webhook_call_id
                                                )
                                            else:
                                                # Fallback: create basic call_logger
                                                call_logger = CallLogger(
                                                    call_id=webhook_call_id,
                                                    from_number=matched_call_info.get("from_phone", ""),
                                                    to_number=matched_call_info.get("to_phone", ""),
                                                    stream_id=webhook_call_id,
                                                    assistant_id="unleashx-agent",
                                                    organization_id="unleashx"
                                                )
                                            
                                            # Set status from disposition
                                            call_logger.set_status_from_disposition(disposition)
                                            
                                            # Add webhook data (this will capture billsec)
                                            call_logger.add_telephony_webhook(request_data)
                                            
                                            # Set timing from webhook
                                            start_time_parsed = parse_san_timestamp(start_time_value)
                                            if start_time_parsed:
                                                call_logger.start_time = start_time_parsed
                                            
                                            end_time_parsed = parse_san_timestamp(end_time_value)
                                            if end_time_parsed:
                                                call_logger.end_time = end_time_parsed
                                            elif start_time_parsed and billsec_value:
                                                try:
                                                    bill_seconds = int(float(billsec_value))
                                                    call_logger.end_time = start_time_parsed + timedelta(seconds=bill_seconds)
                                                    logger.info(f"🕒 Estimated end_time using billsec for {linkedid}")
                                                except (ValueError, TypeError):
                                                    logger.debug(f"⚠️ Could not parse billsec '{billsec_value}' for {linkedid}")
                                                    call_logger.end_time = datetime.now(timezone.utc)
                                            else:
                                                call_logger.end_time = datetime.now(timezone.utc)
                                            
                                            # Extract and set SAN recording URL from webhook
                                            if recfile:
                                                # Get provider-specific recording URL prefix
                                                provider = matched_call_info.get("provider", 3)
                                                provider_config = matched_call_info.get("provider_config") or get_provider_config(provider)
                                                rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                                # Construct full recording URL
                                                san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                                call_logger.set_san_recording_url(san_recording_url)
                                                logger.info(f"📹 Set SAN recording URL for ANSWER call {webhook_call_id}: {san_recording_url}")
                                            
                                            # Mark call as ended
                                            call_logger.mark_call_ended_via_san_stop()
                                            
                                            # Check if transcript is empty (it will be since websocket never connected)
                                            transcript_empty = not call_logger.transcript or len(call_logger.transcript) == 0
                                            if transcript_empty:
                                                logger.info(f"📊 Transcript is empty for call {webhook_call_id} (websocket never connected) - creating logs with call_id, bill_sec={billsec_value}, and recfile_url={recfile}")
                                            
                                            # Send final log with billsec and recfile (transcript will be empty)
                                            asyncio.create_task(call_logger.send_final_log())
                                            logger.info(f"📊 Created call_logger and triggered final log send for ANSWER call {webhook_call_id} (websocket never connected, transcript empty) with bill_sec={billsec_value} and recfile_url={recfile}")
                                        
                                        except Exception as e:
                                            logger.error(f"❌ Error creating call_logger for ANSWER call with webhook data: {e}")
                                            import traceback
                                            logger.error(f"❌ Traceback: {traceback.format_exc()}")
                                else:
                                    # No call_logger found locally and webhook doesn't have both recfile AND billsec/end_time
                                    # However, if we have call_id in agent config and ANSWER disposition, websocket never connected
                                    # In this case, transcript will be empty, but we should still create logs with available data
                                    # Check if we have at least recfile OR billsec/end_time to create logs
                                    # But first, check if websocket connected in another container
                                    websocket_connected_partial = False
                                    if matched_call_id and matched_call_id in self.active_calls:
                                        call_status = self.active_calls[matched_call_id].get("status", "")
                                        # If status is "active" or "ANSWER", websocket definitely connected
                                        # If status is anything other than "initiated", websocket likely connected
                                        if call_status in ["active", "ANSWER"] or (call_status and call_status != "initiated"):
                                            websocket_connected_partial = True
                                            logger.info(f"📊 Websocket connected for call {matched_call_id} (status={call_status}) - skipping call_logger creation for partial data")
                                    
                                    # Also check MongoDB if matched_call_info exists (call was tracked)
                                    if not websocket_connected_partial and matched_call_info:
                                        try:
                                            import asyncio
                                            from agents.services.call_details import call_details_service
                                            
                                            # Get metadata call_id to check MongoDB
                                            metadata_call_id = None
                                            full_agent_config = matched_call_info.get("full_agent_config")
                                            if full_agent_config and isinstance(full_agent_config, dict):
                                                call_data = full_agent_config.get("callData", {})
                                                if isinstance(call_data, dict):
                                                    metadata = call_data.get("metadata", {})
                                                    if isinstance(metadata, dict):
                                                        metadata_call_id = metadata.get("call_id")
                                            
                                            # Wait a bit for the other container to send logs (up to 5 seconds)
                                            call_ids_to_check = []
                                            if metadata_call_id:
                                                call_ids_to_check.append(str(metadata_call_id))
                                            if matched_call_id:
                                                call_ids_to_check.append(str(matched_call_id))
                                            if linkedid:
                                                call_ids_to_check.append(str(linkedid))
                                            
                                            # Check multiple times with increasing delays
                                            for attempt in range(5):  # Check 5 times over ~5 seconds
                                                for check_call_id in call_ids_to_check:
                                                    existing_call = await call_details_service.get_call_by_id(check_call_id)
                                                    if existing_call:
                                                        webhook_status = existing_call.get("call_logs_status_code")
                                                        if webhook_status == 200:
                                                            websocket_connected_partial = True
                                                            logger.info(f"📊 Logs already sent for call {check_call_id} (status_code=200) - websocket connected in another container, skipping duplicate")
                                                            break
                                                
                                                if websocket_connected_partial:
                                                    break
                                                
                                                # Wait before next check (0.5s, 1s, 1.5s, 2s, 2.5s)
                                                if attempt < 4:
                                                    await asyncio.sleep(0.5 * (attempt + 1))
                                        
                                        except Exception as check_err:
                                            logger.debug(f"⚠️ Could not check if websocket connected via MongoDB: {check_err}")
                                    
                                    if websocket_connected_partial:
                                        logger.info(f"📊 ANSWER call webhook received but websocket connected - skipping call_logger creation for Linkedid {linkedid}")
                                    elif recfile or billsec_value or end_time_value:
                                        logger.info(f"📊 ANSWER call webhook received for Linkedid '{linkedid}' with partial data (recfile={bool(recfile)}, billsec={billsec_value}, end_time={bool(end_time_value)}) - creating call_logger with available data since websocket never connected")
                                        
                                        # Since websocket never connected, transcript will be empty
                                        # Create call_logger and send logs with available data (bill_sec and recfile_url)
                                        webhook_call_id = matched_call_id or linkedid
                                        logs_already_sent = False
                                        
                                        # Try to get metadata call_id from agent config to check MongoDB
                                        metadata_call_id = None
                                        if matched_call_info:
                                            full_agent_config = matched_call_info.get("full_agent_config")
                                            if full_agent_config and isinstance(full_agent_config, dict):
                                                call_data = full_agent_config.get("callData", {})
                                                if isinstance(call_data, dict):
                                                    metadata = call_data.get("metadata", {})
                                                    if isinstance(metadata, dict):
                                                        metadata_call_id = metadata.get("call_id")
                                        
                                        # Check if logs were already sent
                                        call_ids_to_check = []
                                        if metadata_call_id:
                                            call_ids_to_check.append(str(metadata_call_id))
                                        if webhook_call_id:
                                            call_ids_to_check.append(str(webhook_call_id))
                                        if linkedid:
                                            call_ids_to_check.append(str(linkedid))
                                        
                                        # Remove duplicates while preserving order
                                        seen = set()
                                        call_ids_to_check = [x for x in call_ids_to_check if x and (x not in seen and not seen.add(x))]
                                        
                                        if call_ids_to_check:
                                            try:
                                                from agents.services.call_details import call_details_service
                                                from services.call_logger import get_call_logger_by_id, get_call_logger_by_linkedid
                                                import asyncio
                                                
                                                # First, check if call_logger still exists in registry
                                                for check_id in call_ids_to_check:
                                                    existing_logger = get_call_logger_by_id(check_id) or get_call_logger_by_linkedid(check_id)
                                                    if existing_logger:
                                                        if hasattr(existing_logger, '_log_sent') and existing_logger._log_sent:
                                                            logs_already_sent = True
                                                            logger.info(f"📊 Call_logger exists and already sent logs for {check_id} - skipping duplicate")
                                                            break
                                                
                                                # If not found in registry, check MongoDB with retry
                                                if not logs_already_sent:
                                                    for attempt in range(3):
                                                        for check_call_id in call_ids_to_check:
                                                            existing_call = await call_details_service.get_call_by_id(check_call_id)
                                                            if existing_call:
                                                                webhook_status = existing_call.get("call_logs_status_code")
                                                                if webhook_status == 200:
                                                                    logs_already_sent = True
                                                                    logger.info(f"📊 Logs already sent for call {check_call_id} (status_code=200) - skipping duplicate log creation")
                                                                    break
                                                        
                                                        if logs_already_sent:
                                                            break
                                                        
                                                        if attempt < 2:
                                                            await asyncio.sleep(0.5 * (attempt + 1))
                                            
                                            except Exception as check_err:
                                                logger.warning(f"⚠️ Could not check if logs were already sent: {check_err}")
                                                import traceback
                                                logger.debug(f"⚠️ Traceback: {traceback.format_exc()}")
                                        
                                        if logs_already_sent:
                                            logger.info(f"📊 ANSWER call webhook received but logs already sent - skipping duplicate for Linkedid {linkedid}")
                                        else:
                                            # Create call_logger with available data (transcript will be empty since websocket never connected)
                                            try:
                                                # Get full agent config if available
                                                full_agent_config = matched_call_info.get("full_agent_config")
                                                agent_config = matched_call_info.get("agent_config")
                                                
                                                # Create call_logger with available info
                                                if full_agent_config:
                                                    call_logger = CallLogger.from_agent_config(
                                                        agent_config=full_agent_config,
                                                        call_id=webhook_call_id
                                                    )
                                                elif agent_config:
                                                    # Create a minimal full config structure
                                                    minimal_config = {
                                                        "callData": {
                                                            "agent_id": agent_config.get("assistant", {}).get("agent_id", "unknown"),
                                                            "from_phone": matched_call_info.get("from_phone", ""),
                                                            "to_phone": matched_call_info.get("to_phone", ""),
                                                            "agent_details": {"assistant": agent_config},
                                                            "status_callback": matched_call_info.get("full_agent_config", {}).get("callData", {}).get("status_callback")
                                                        }
                                                    }
                                                    call_logger = CallLogger.from_agent_config(
                                                        agent_config=minimal_config,
                                                        call_id=webhook_call_id
                                                    )
                                                else:
                                                    # Fallback: create basic call_logger
                                                    call_logger = CallLogger(
                                                        call_id=webhook_call_id,
                                                        from_number=matched_call_info.get("from_phone", ""),
                                                        to_number=matched_call_info.get("to_phone", ""),
                                                        stream_id=webhook_call_id,
                                                        assistant_id="unleashx-agent",
                                                        organization_id="unleashx"
                                                    )
                                                
                                                # Set status from disposition
                                                call_logger.set_status_from_disposition(disposition)
                                                
                                                # Add webhook data (this will capture billsec)
                                                call_logger.add_telephony_webhook(request_data)
                                                
                                                # Set timing from webhook
                                                start_time_parsed = parse_san_timestamp(start_time_value)
                                                if start_time_parsed:
                                                    call_logger.start_time = start_time_parsed
                                                
                                                end_time_parsed = parse_san_timestamp(end_time_value)
                                                if end_time_parsed:
                                                    call_logger.end_time = end_time_parsed
                                                elif start_time_parsed and billsec_value:
                                                    try:
                                                        bill_seconds = int(float(billsec_value))
                                                        call_logger.end_time = start_time_parsed + timedelta(seconds=bill_seconds)
                                                        logger.info(f"🕒 Estimated end_time using billsec for {linkedid}")
                                                    except (ValueError, TypeError):
                                                        logger.debug(f"⚠️ Could not parse billsec '{billsec_value}' for {linkedid}")
                                                        call_logger.end_time = datetime.now(timezone.utc)
                                                else:
                                                    call_logger.end_time = datetime.now(timezone.utc)
                                                
                                                # Extract and set SAN recording URL from webhook if available
                                                if recfile:
                                                    # Get provider-specific recording URL prefix
                                                    provider = matched_call_info.get("provider", 3)
                                                    provider_config = matched_call_info.get("provider_config") or get_provider_config(provider)
                                                    rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                                    # Construct full recording URL
                                                    san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                                    call_logger.set_san_recording_url(san_recording_url)
                                                    logger.info(f"📹 Set SAN recording URL for ANSWER call {webhook_call_id}: {san_recording_url}")
                                                
                                                # Mark call as ended (websocket never connected, so call is already ended)
                                                call_logger.mark_call_ended_via_san_stop()
                                                
                                                # Check if transcript is empty (it will be since websocket never connected)
                                                transcript_empty = not call_logger.transcript or len(call_logger.transcript) == 0
                                                if transcript_empty:
                                                    logger.info(f"📊 Transcript is empty for call {webhook_call_id} (websocket never connected) - creating logs with call_id, bill_sec={billsec_value}, and recfile_url={recfile}")
                                                
                                                # Send final log with billsec and recfile (transcript will be empty)
                                                asyncio.create_task(call_logger.send_final_log())
                                                logger.info(f"📊 Created call_logger and triggered final log send for ANSWER call {webhook_call_id} (websocket never connected, transcript empty) with bill_sec={billsec_value} and recfile_url={recfile}")
                                            
                                            except Exception as e:
                                                logger.error(f"❌ Error creating call_logger for ANSWER call with partial webhook data: {e}")
                                                import traceback
                                                logger.error(f"❌ Traceback: {traceback.format_exc()}")
                                    else:
                                        # No call_logger found locally - this is expected in multi-container setup
                                        # The webhook data is already stored in API, call handler will fetch it
                                        logger.info(f"📊 No local call_logger found (expected in multi-container) - webhook data stored in API, call handler will fetch it")
                    elif not matched_call_info:
                        # No matched_call_info found, but check if webhook has ANSWER with billsec and recfile
                        # This handles cases where websocket never connected but webhook has complete call data
                        recfile = request_data.get("recfile")
                        billsec_value = request_data.get("billsec") or request_data.get("duration")
                        end_time_value = request_data.get("end_time")
                        start_time_value = request_data.get("answer_time") or request_data.get("start_time")
                        
                        if disposition and disposition.upper() == "ANSWER" and recfile and (billsec_value or end_time_value):
                            # CRITICAL: Check if logs were already sent for this call to prevent duplicates
                            # Try to check by linkedid or call_id from webhook
                            logs_already_sent = False
                            webhook_call_id = linkedid or call_id
                            
                            # CRITICAL: Check if logs were already sent before creating new call_logger
                            # This prevents duplicates when webhook arrives at different container
                            call_ids_to_check = []
                            if webhook_call_id:
                                call_ids_to_check.append(str(webhook_call_id))
                            if linkedid:
                                call_ids_to_check.append(str(linkedid))
                            if call_id:
                                call_ids_to_check.append(str(call_id))
                            
                            # Remove duplicates while preserving order
                            seen = set()
                            call_ids_to_check = [x for x in call_ids_to_check if x and (x not in seen and not seen.add(x))]
                            
                            if call_ids_to_check:
                                try:
                                    from agents.services.call_details import call_details_service
                                    from services.call_logger import get_call_logger_by_id, get_call_logger_by_linkedid
                                    import asyncio
                                    
                                    # First, check if call_logger still exists in registry (might not be cleaned up yet)
                                    for check_id in call_ids_to_check:
                                        existing_logger = get_call_logger_by_id(check_id) or get_call_logger_by_linkedid(check_id)
                                        if existing_logger:
                                            # Check if it already sent logs
                                            if hasattr(existing_logger, '_log_sent') and existing_logger._log_sent:
                                                logs_already_sent = True
                                                logger.info(f"📊 Call_logger exists and already sent logs for {check_id} - skipping duplicate")
                                                break
                                    
                                    # If not found in registry, check MongoDB with retry
                                    if not logs_already_sent:
                                        for attempt in range(3):  # Try 3 times with delays
                                            for check_call_id in call_ids_to_check:
                                                existing_call = await call_details_service.get_call_by_id(check_call_id)
                                                if existing_call:
                                                    webhook_status = existing_call.get("call_logs_status_code")
                                                    if webhook_status == 200:
                                                        logs_already_sent = True
                                                        logger.info(f"📊 Logs already sent for call {check_call_id} (status_code=200) - skipping duplicate log creation")
                                                        break
                                            
                                            if logs_already_sent:
                                                break
                                            
                                            # If not found and not last attempt, wait a bit and retry
                                            if attempt < 2:
                                                await asyncio.sleep(0.5 * (attempt + 1))  # Increasing delays: 0.5s, 1s
                                    
                                except Exception as check_err:
                                    logger.warning(f"⚠️ Could not check if logs were already sent: {check_err}")
                                    import traceback
                                    logger.debug(f"⚠️ Traceback: {traceback.format_exc()}")
                            
                            if logs_already_sent:
                                logger.info(f"📊 ANSWER call webhook received but logs already sent - skipping duplicate for Linkedid {linkedid}")
                            else:
                                logger.info(f"📊 ANSWER call webhook received with recfile and billsec/end_time but no matched_call_info - creating call_logger and sending logs with bill_sec={billsec_value} and recfile_url={recfile}")
                                
                                try:
                                    # Use Linkedid (session_id) as call_id fallback - never generate call_id
                                    # Note: CallLogger is already imported at line 2729
                                    webhook_call_id = call_id or linkedid
                                    if not webhook_call_id:
                                        logger.error(f"❌ Cannot create call_logger for ANSWER call: missing both call_id and linkedid (session_id) in webhook")
                                        raise ValueError("Cannot create call_logger: webhook missing both call_id and linkedid (session_id) - cannot generate call_id")
                                    logger.info(f"🆔 Using linkedid (session_id) as call_id: {webhook_call_id}")
                                    
                                    # Extract phone numbers from webhook
                                    from_phone = request_data.get("did") or request_data.get("caller_id") or ""
                                    to_phone = request_data.get("call_to") or ""
                                    
                                    # Validate: Do not create CallLogger if both phone numbers are missing
                                    if not from_phone and not to_phone:
                                        logger.error(f"❌ Cannot create call_logger for ANSWER call {webhook_call_id}: both from_phone and to_phone are missing in webhook")
                                        raise ValueError("Cannot create call_logger: webhook missing both from_phone and to_phone - cannot create logger without phone numbers")
                                    
                                    # Create basic call_logger with webhook data
                                    call_logger = CallLogger(
                                        call_id=webhook_call_id,
                                        from_number=from_phone,
                                        to_number=to_phone,
                                        stream_id=webhook_call_id,
                                        assistant_id="unleashx-agent",
                                        organization_id="unleashx"
                                    )
                                    
                                    # Set status from disposition
                                    call_logger.set_status_from_disposition(disposition)
                                    
                                    # Add webhook data (this will capture billsec)
                                    call_logger.add_telephony_webhook(request_data)
                                    
                                    # Set timing from webhook
                                    start_time_parsed = parse_san_timestamp(start_time_value)
                                    if start_time_parsed:
                                        call_logger.start_time = start_time_parsed
                                    
                                    end_time_parsed = parse_san_timestamp(end_time_value)
                                    if end_time_parsed:
                                        call_logger.end_time = end_time_parsed
                                    elif start_time_parsed and billsec_value:
                                        try:
                                            bill_seconds = int(float(billsec_value))
                                            call_logger.end_time = start_time_parsed + timedelta(seconds=bill_seconds)
                                            logger.info(f"🕒 Estimated end_time using billsec for {linkedid}")
                                        except (ValueError, TypeError):
                                            logger.debug(f"⚠️ Could not parse billsec '{billsec_value}' for {linkedid}")
                                            call_logger.end_time = datetime.now(timezone.utc)
                                    else:
                                        call_logger.end_time = datetime.now(timezone.utc)
                                    
                                    # Extract and set SAN recording URL from webhook
                                    if recfile:
                                        # Try to get provider from appid or default to 3
                                        appid = request_data.get("appid")
                                        provider = 6 if appid and str(appid) == str(BAJAJ_SAN_APP_ID) else 3
                                        provider_config = get_provider_config(provider)
                                        rec_pre = provider_config.get("rec_pre", SAN_REC_PRE)
                                        san_recording_url = f"{rec_pre.rstrip('/')}/{recfile.lstrip('/')}"
                                        call_logger.set_san_recording_url(san_recording_url)
                                        logger.info(f"📹 Set SAN recording URL for ANSWER call {webhook_call_id}: {san_recording_url}")
                                    
                                    # Mark call as ended
                                    call_logger.mark_call_ended_via_san_stop()
                                    
                                    # Send final log with billsec and recfile
                                    asyncio.create_task(call_logger.send_final_log())
                                    logger.info(f"📊 Created call_logger and triggered final log send for ANSWER call {webhook_call_id} (no matched_call_info, websocket never connected) with bill_sec={billsec_value} and recfile_url={recfile}")
                                    
                                except Exception as e:
                                    logger.error(f"❌ Error creating call_logger for ANSWER call (no matched_call_info): {e}")
                                    import traceback
                                    logger.error(f"❌ Traceback: {traceback.format_exc()}")
                        else:
                            logger.warning(f"⚠️ Could not find call_logger or matching call_info for Linkedid {linkedid}")
                else:
                    logger.debug(f"📡 No disposition or Linkedid in webhook payload, skipping status update")
                
                # Return success response to SAN
                return JSONResponse(content={
                    "success": True,
                    "message": "Webhook received successfully"
                })
                
            except Exception as e:
                logger.error(f"❌ Error processing SAN status webhook: {e}")
                import traceback
                logger.error(f"❌ Traceback: {traceback.format_exc()}")
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Internal server error: {str(e)}"}
                )
            finally:
                # Clear call_id context when webhook processing ends
                if webhook_context_token is not None:
                    clear_call_id(webhook_context_token)
        
        @self.app.websocket("/ws")
        async def direct_websocket(websocket: WebSocket, call_id: str = "direct_test"):
            """Direct WebSocket endpoint for browser testing (no SAN)."""
            await websocket.accept()
            logger.info(f"🌐 Direct WebSocket connected from browser - call_id: {call_id}")
            
            try:
                # Wait for initial config message from browser
                config_message = await websocket.receive_json()
                logger.info(f"📋 Received config from browser: {config_message.get('type')}")
                
                if config_message.get('type') != 'config':
                    await websocket.send_json({"type": "error", "message": "First message must be config"})
                    await websocket.close()
                    return
                
                browser_config = config_message.get('config', {})
                flow_config = browser_config.get('flow')
                
                if not flow_config:
                    await websocket.send_json({"type": "error", "message": "No flow config provided"})
                    await websocket.close()
                    return
                
                logger.info(f"🎯 Flow config received with {len(flow_config.get('nodes', {}))} nodes")
                
                # Build agent_config from browser config with API keys from environment
                stt_config = browser_config.get('stt', {"service": "deepgram", "model_name": "nova-2"})
                stt_config["api_key"] = os.getenv("DEEPGRAM_API_KEY")  # Use real API key
                
                llm_config = browser_config.get('llm', {"service": "openai", "model_name": "gpt-4o-mini"})
                llm_config["api_key"] = os.getenv("OPENAI_API_KEY")  # Use real API key
                
                tts_config = browser_config.get('tts', {"service": "elevenlabs", "voice_id": "EXAVITQu4vr4xnSDxMaL"})
                tts_config["api_key"] = os.getenv("ELEVENLABS_API_KEY")  # Use real API key
                
                agent_config = {
                    "assistant": {
                        "name": "Flow Test Bot",
                        "prompt": "You are a helpful assistant testing the flow builder.",
                        "initial_message": "Hello! I'm ready to test the flow.",
                        "interruption": {"enabled": True, "interruption_value": 2},
                        "stt": stt_config,
                        "llm": llm_config,
                        "tts": tts_config,
                        "flow": flow_config,  # Add flow config
                        "voicemail": {"enabled": False},
                        "ideal_case": {"ideal_message": "Hello?", "silence_timeout": 30},
                        "call_settings": {
                            "call_recording": False,
                            "voice_activity_detection": True,
                            "tool_calling": False,
                            "max_call_duration": 300,
                            "disable_stt_mute": True  # Disable STT muting for browser tests
                        },
                        "transfer_settings": {"is_transferable": False}
                    }
                }
                
                # Create a simple audio handler for browser (no conversion needed)
                class BrowserAudioHandler:
                    def __init__(self, ws):
                        self.websocket = ws
                        self.call_id = call_id
                    
                    async def send_audio(self, audio_bytes):
                        """Send audio back to browser"""
                        try:
                            await self.websocket.send_bytes(audio_bytes)
                        except Exception as e:
                            logger.error(f"Error sending audio to browser: {e}")
                    
                    async def test_connection(self):
                        return True
                
                audio_handler = BrowserAudioHandler(websocket)
                
                # Notify browser that we're ready
                await websocket.send_json({"type": "ready", "message": "Flow builder ready!"})
                
                # Start the bot with flow config
                logger.info(f"🤖 Starting bot for direct browser test with flow builder")
                from agent import run_bot
                from unleashx.transports.network.fastapi_websocket import FastAPIWebsocketTransport, FastAPIWebsocketParams
                
                # Create transport for browser WebSocket
                params = FastAPIWebsocketParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                    add_wav_header=False,
                    audio_out_sample_rate=16000,
                    audio_in_sample_rate=16000,
                    audio_in_passthrough=True,
                    text_out_enabled=True,
                    text_in_enabled=True,
                    vad_analyzer=None,  # Will be configured in run_bot
                )
                transport = FastAPIWebsocketTransport(websocket, params)
                
                # Override transport output to send audio directly to browser websocket
                output_transport = transport.output()
                original_write_audio = output_transport.write_audio_frame
                
                async def browser_write_audio(frame):
                    """Send audio directly to browser websocket"""
                    logger.info(f"🔊 write_audio_frame called! Frame type: {type(frame)}, has audio: {hasattr(frame, 'audio')}")
                    if hasattr(frame, 'audio'):
                        try:
                            # Send raw audio bytes directly to browser
                            await websocket.send_bytes(frame.audio)
                            logger.info(f"📤 Sent {len(frame.audio)} bytes to browser")
                        except Exception as e:
                            logger.error(f"❌ Error sending audio to browser: {e}")
                    # Still call original to maintain transport state
                    try:
                        await original_write_audio(frame)
                    except Exception as e:
                        logger.debug(f"Original write_audio error (expected): {e}")
                
                output_transport.write_audio_frame = browser_write_audio
                logger.info("✅ Browser audio output configured (write_audio_frame override)")
                
                # Notify MCP server about browser test call (non-blocking)
                if agent_config:
                    async def _mcp_initialize_browser_background():
                        try:
                            from core.mcp_calling import call_mcp_initialize
                            # Build a minimal full_agent_config structure for browser test
                            browser_full_config = {
                                "callData": {
                                    "metadata": agent_config.get("assistant", {}).get("metadata", {}) if isinstance(agent_config.get("assistant"), dict) else {}
                                }
                            }
                            resp = await call_mcp_initialize(agent_config=browser_full_config, call_id=call_id)
                            if resp is not None:
                                logger.info("MCP initiated successfully for browser test")
                        except Exception as mcp_err:
                            logger.warning("MCP initialize failed for browser test: %s", mcp_err)
                    asyncio.create_task(_mcp_initialize_browser_background())
                
                # Run bot with flow config
                await run_bot(
                    call_id=call_id,
                    custom_transport=transport,
                    enable_interruptions=True,
                    agent_config=agent_config,
                    call_info=None,
                    unique_call_key=call_id
                )
                
                logger.info(f"✅ Direct browser test completed: {call_id}")
                
            except WebSocketDisconnect:
                logger.info(f"🌐 Browser disconnected: {call_id}")
            except Exception as e:
                logger.error(f"❌ Error in direct websocket: {e}", exc_info=True)
                try:
                    await websocket.send_json({"type": "error", "message": str(e)})
                except:
                    pass
            finally:
                try:
                    await websocket.close()
                except:
                    pass
        
        @self.app.websocket("/outbound")
        async def outbound_websocket(websocket: WebSocket):
            """WebSocket endpoint for outbound call events from SAN provider."""
            connection_start_time = time.time()
            client_ip = websocket.client.host if websocket.client else "unknown"
            client_port = websocket.client.port if websocket.client else "unknown"
            connection_id = f"{client_ip}:{client_port}-{int(connection_start_time * 1000)}"
            call_id = None
            bot_task = None
            
            # Log connection attempt with detailed information
            try:
                logger.info(
                    f"🔌 [WEBSOCKET CONNECTION ATTEMPT] "
                    f"connection_id={connection_id} | "
                    f"client_ip={client_ip} | "
                    f"client_port={client_port} | "
                    f"path={websocket.url.path} | "
                    f"query_params={dict(websocket.query_params)} | "
                    f"headers={dict(websocket.headers)}"
                )
            except Exception as log_error:
                # If logging fails, at least log basic info
                logger.warning(f"⚠️ Failed to log connection attempt details: {log_error}")
            
            try:
                # Attempt to accept the websocket connection with timeout
                # CRITICAL: Add timeout to prevent hanging indefinitely
                # This ensures connections are accepted quickly even under load
                ACCEPT_TIMEOUT = 10.0  # 10 seconds - faster than NGINX's 120s timeout
                try:
                    # Check connection state before accepting
                    if hasattr(websocket, 'client_state'):
                        current_state = websocket.client_state.name
                        if current_state not in ['CONNECTING', 'CONNECTED']:
                            logger.warning(
                                f"⚠️ [WEBSOCKET INVALID STATE] "
                                f"connection_id={connection_id} | "
                                f"state={current_state} | "
                                f"attempting_accept_anyway"
                            )
                    
                    # Accept with timeout to prevent blocking
                    await asyncio.wait_for(websocket.accept(), timeout=ACCEPT_TIMEOUT)
                    connection_accept_time = time.time()
                    connection_establish_time = (connection_accept_time - connection_start_time) * 1000  # ms
                    
                    logger.info(
                        f"✅ [WEBSOCKET CONNECTION SUCCESS] "
                        f"connection_id={connection_id} | "
                        f"client_ip={client_ip} | "
                        f"establish_time={connection_establish_time:.2f}ms | "
                        f"state={websocket.client_state.name if hasattr(websocket, 'client_state') else 'CONNECTED'}"
                    )
                    
                    logger.info("📡 Outbound WebSocket connected - SAN provider connected")
                except asyncio.TimeoutError:
                    # Connection acceptance timed out - critical failure
                    accept_duration = (time.time() - connection_start_time) * 1000
                    logger.error(
                        f"❌ [WEBSOCKET ACCEPT TIMEOUT] "
                        f"connection_id={connection_id} | "
                        f"client_ip={client_ip} | "
                        f"timeout={ACCEPT_TIMEOUT}s | "
                        f"accept_duration={accept_duration:.2f}ms | "
                        f"category=EVENT_LOOP_BLOCKING_OR_SLOW_CONNECTION"
                    )
                    # Re-raise to let FastAPI handle it
                    raise
                except Exception as accept_error:
                    # Connection acceptance failed - this is a critical failure
                    error_type = type(accept_error).__name__
                    error_message = str(accept_error)
                    accept_duration = (time.time() - connection_start_time) * 1000
                    
                    # Determine failure reason
                    failure_reason = "UNKNOWN"
                    if "timeout" in error_message.lower():
                        failure_reason = "ACCEPT_TIMEOUT"
                    elif "closed" in error_message.lower() or "connection" in error_message.lower():
                        failure_reason = "CONNECTION_CLOSED_BEFORE_ACCEPT"
                    elif "state" in error_message.lower():
                        failure_reason = "INVALID_WEBSOCKET_STATE"
                    else:
                        failure_reason = f"ACCEPT_ERROR_{error_type}"
                    
                    logger.error(
                        f"❌ [WEBSOCKET ACCEPT FAILED] "
                        f"connection_id={connection_id} | "
                        f"client_ip={client_ip} | "
                        f"failure_reason={failure_reason} | "
                        f"error_type={error_type} | "
                        f"error_message={error_message} | "
                        f"accept_duration={accept_duration:.2f}ms | "
                        f"category=NGINX_OR_APPLICATION_ERROR"
                    )
                    
                    # Re-raise to let FastAPI handle it
                    raise
                
                # Connection accepted successfully, now handle messages
                # Handle SAN events with timeout on receive to prevent hanging
                RECEIVE_TIMEOUT = 3600.0  # 1 hour - long timeout for active connections
                while True:
                    try:
                        # Add timeout to receive to prevent indefinite blocking
                        # Use a long timeout for active connections, but still have a timeout
                        message = await asyncio.wait_for(websocket.receive(), timeout=RECEIVE_TIMEOUT)
                        message_type = message.get("type")

                        if message_type == "websocket.disconnect":
                            disconnect_code = message.get("code", "unknown")
                            disconnect_reason = message.get("reason", "unknown")
                            logger.info(
                                f"📴 [WEBSOCKET DISCONNECT MESSAGE] "
                                f"connection_id={connection_id} | "
                                f"call_id={call_id} | "
                                f"code={disconnect_code} | "
                                f"reason={disconnect_reason}"
                            )
                            logger.info(f"📴 SAN websocket disconnect received for call {call_id} (code={disconnect_code})")
                            break
                        
                        if message_type == "websocket.receive":
                            if "text" in message:
                                try:
                                    event_data = json.loads(message["text"])
                                    event_type = event_data.get("event", "unknown")
                                    call_id = event_data.get("callId", "unknown")
                                    
                                    # Log detailed data only for "connected" and "start" events
                                    if event_type in ["connected", "start"]:
                                        logger.info(f"📡 SAN event received: {event_type} for call {call_id}")
                                        # Run heavy pretty-print in a worker thread so the
                                        # 5–50 KB agent_config payload formatting does not
                                        # stall the audio event loop on a new call connect.
                                        _event_data_pretty = await asyncio.to_thread(
                                            lambda d: json.dumps(d, indent=2, default=str), event_data
                                        )
                                        logger.info(f"📡 SAN event data: {_event_data_pretty}")
                                    
                                    if event_type == "start":
                                        # User picked up the call, start the bot
                                        logger.info(f"🎉 Call answered! Starting bot for call {call_id}")
                                        
                                        # Get FRESH settings and configuration for THIS specific call
                                        enable_interruptions = None
                                        agent_config = None
                                        full_agent_config = None
                                        matched_call_id = None
                                        websocket_context_token = None  # Track context token for cleanup
                                        
                                        # First try exact match
                                        if call_id in self.active_calls:
                                            matched_call_id = call_id
                                            # Transition to canonical "running" stage (lifecycle.STAGE_RUNNING).
                                            # Historical "active" still recognized by RUNNING_ALIASES for any
                                            # legacy reader, but new writes use the canonical value.
                                            self.active_calls[call_id]["status"] = "running"
                                            enable_interruptions = self.active_calls[call_id].get("enable_interruptions")
                                            agent_config = self.active_calls[call_id].get("agent_config")
                                            full_agent_config = self.active_calls[call_id].get("full_agent_config")
                                            logger.info(f"📋 Retrieved FRESH config for call {call_id} (exact match)")
                                        else:
                                            # Find MOST RECENT call by phone number (not the oldest!)
                                            # Extract phone number from SAN call_id (e.g., api-9-07860722131-1760339542445)
                                            matching_calls = []
                                            for stored_call_id, call_info in self.active_calls.items():
                                                to_phone = call_info.get("to_phone", "").replace("+", "").replace("-", "")
                                                # Match pending outbound calls that have not been bound to
                                                # SAN call_id yet. Provider 8/9 uses "triggered", others
                                                # often use "initiated".
                                                if to_phone in call_id and call_info.get("status") in {
                                                    "initiated",
                                                    "triggered",
                                                }:
                                                    matching_calls.append((stored_call_id, call_info))
                                            
                                            # Sort by timestamp to get MOST RECENT call (newest first)
                                            if matching_calls:
                                                matching_calls.sort(key=lambda x: x[1].get("timestamp", ""), reverse=True)
                                                matched_call_id, call_info = matching_calls[0]
                                                
                                                logger.info(f"📋 Found MOST RECENT call: {matched_call_id} -> {call_id}")
                                                call_info["status"] = "running"  # canonical lifecycle stage
                                                call_info["san_call_id"] = call_id
                                                enable_interruptions = call_info.get("enable_interruptions")
                                                agent_config = call_info.get("agent_config")
                                                full_agent_config = call_info.get("full_agent_config")
                                                logger.info(f"📋 Using FRESH config from MOST RECENT call")
                                                
                                                # Clean up OLD pending calls for same phone number
                                                if len(matching_calls) > 1:
                                                    for old_call_id, _ in matching_calls[1:]:
                                                        logger.info(f"🧹 Cleaning up OLD pending call: {old_call_id}")
                                                        self.active_calls.pop(old_call_id, None)
                                        
                                        if agent_config:
                                            logger.info(f"✅ FRESH config found - will use NEW configuration for THIS call")
                                        else:
                                            # Config not in local memory - fetch from API (multi-container support)
                                            logger.info(f"📡 Config not in local memory, fetching from API...")
                                            logger.info(f"📡 Looking up config for call_id: {call_id}")
                                            try:
                                                api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
                                                # Try to fetch by call_id first
                                                import httpx
                                                async with httpx.AsyncClient(timeout=5.0) as client:
                                                    logger.info(f"📡 Fetching from API: {api_url}/internal/get-config/{call_id}")
                                                    response = await client.get(f"{api_url}/internal/get-config/{call_id}")
                                                    logger.info(f"📡 API response status: {response.status_code}")
                                                    if response.status_code == 200:
                                                        result = response.json()
                                                        if result.get("status") == "found" and result.get("config"):
                                                            fetched_config = result["config"]
                                                            full_agent_config = fetched_config
                                                            # Extract assistant config but wrap it properly for agent.py
                                                            assistant_config = fetched_config.get("callData", {}).get("agent_details", {}).get("assistant")
                                                            if not assistant_config:
                                                                assistant_config = fetched_config.get("agent_details", {}).get("assistant")
                                                            # agent.py expects {"assistant": {...}} structure
                                                            if assistant_config:
                                                                agent_config = {"assistant": assistant_config}
                                                                # Log if flow config is present
                                                                if assistant_config.get("flow"):
                                                                    logger.info(f"✅ Flow config found in fetched config: {len(assistant_config.get('flow', {}).get('nodes', {}))} nodes")
                                                                else:
                                                                    logger.warning(f"⚠️ No flow config in fetched assistant_config")
                                                            # Store full config for later use
                                                            if matched_call_id:
                                                                self.active_calls[matched_call_id]["agent_config"] = agent_config
                                                                self.active_calls[matched_call_id]["full_agent_config"] = fetched_config
                                                            else:
                                                                # Store in active_calls with call_id as key
                                                                self.active_calls[call_id] = {
                                                                    "agent_config": agent_config,
                                                                    "full_agent_config": fetched_config,
                                                                    "status": "running",
                                                                }
                                                                matched_call_id = call_id
                                                            logger.info(f"✅ Fetched config from API for call {call_id}")
                                                        else:
                                                            logger.warning(f"⚠️ Config not found in API for call {call_id}")
                                                    else:
                                                        logger.warning(f"⚠️ API returned {response.status_code} for config fetch")
                                            except Exception as api_err:
                                                logger.warning(f"⚠️ Failed to fetch config from API: {api_err}")
                                        
                                        if not agent_config:
                                            logger.error(f"❌ CRITICAL: No config found for call {call_id}, bot will start with DEFAULT prompt (no flow builder)!")
                                            logger.error(f"❌ This means the bot will NOT use custom prompts or flow nodes!")
                                        else:
                                            logger.info(f"✅ Agent config ready with 'assistant' key: {'assistant' in agent_config if agent_config else False}")
                                            if agent_config and "assistant" in agent_config:
                                                if agent_config["assistant"].get("flow"):
                                                    logger.info(f"✅ Flow builder will be initialized with {len(agent_config['assistant']['flow'].get('nodes', {}))} nodes")
                                                else:
                                                    logger.warning(f"⚠️ Agent config found but NO flow config - bot will use single prompt mode")
                                        
                                        # Prepare call info for the logger from stored call data
                                        stored_call_info = self.active_calls.get(matched_call_id, {}) if matched_call_id else {}
                                        # If we fetched from API, use that full_agent_config
                                        if not stored_call_info.get("full_agent_config") and full_agent_config:
                                            stored_call_info["full_agent_config"] = full_agent_config
                                        
                                        # CRITICAL: Set call_id context early for log capture (before any more logging)
                                        # This ensures all logs from websocket handler onwards are captured
                                        final_full_config = stored_call_info.get("full_agent_config") or full_agent_config
                                        if final_full_config and isinstance(final_full_config, dict):
                                            call_data = final_full_config.get("callData", {})
                                            if isinstance(call_data, dict):
                                                # Extract agent_id and metadata call_id
                                                agent_id = call_data.get("agent_id")
                                                metadata = call_data.get("metadata", {})
                                                if isinstance(metadata, dict) and metadata.get("call_id"):
                                                    metadata_call_id = str(metadata["call_id"])
                                                    # Only set context if not already set (to avoid overwriting)
                                                    if not get_call_id():
                                                        websocket_context_token = set_call_id(metadata_call_id, str(agent_id) if agent_id else None)
                                                        logger.info(f"📝 Set call_id context in websocket handler: {metadata_call_id} (agent_id: {agent_id})")
                                        
                                        unique_call_key = stored_call_info.get("unique_call_key")
                                        logger_call_info = {
                                            "from_phone": stored_call_info.get("from_phone", ""),
                                            "to_phone": stored_call_info.get("to_phone", ""),
                                            "organization_id": "unleashx",
                                            "full_agent_config": stored_call_info.get("full_agent_config"),
                                            "call_status": stored_call_info.get("call_status", "completed")  # Pass call status (ANSWER, completed, etc.)
                                        }
                                        
                                        # Notify MCP server about the call and agent (non-blocking)
                                        _final_config = stored_call_info.get("full_agent_config") or full_agent_config
                                        # Notify MCP server about the call and agent (await before bot starts so tools can be registered)
                                        if _final_config:
                                            try:
                                                from core.mcp_calling import call_mcp_initialize
                                                # Extract call_id from metadata if available
                                                mcp_call_id = call_id
                                                if isinstance(_final_config, dict):
                                                    cd = _final_config.get("callData", {})
                                                    if isinstance(cd, dict):
                                                        metadata = cd.get("metadata", {})
                                                        if isinstance(metadata, dict) and metadata.get("call_id"):
                                                            mcp_call_id = str(metadata["call_id"])
                                                resp = await call_mcp_initialize(agent_config=_final_config, call_id=mcp_call_id)
                                                if resp is not None:
                                                    logger.info("MCP initiated successfully for call")
                                            except Exception as mcp_err:
                                                logger.warning("MCP initialize failed: %s", mcp_err)
                                        
                                        # CRITICAL: Set websocket_connected flag in MongoDB when websocket connects
                                        # This allows other containers to check if websocket connected
                                        # Run in background task to avoid delaying bot startup (non-blocking)
                                        async def _set_websocket_flag_background():
                                            """Background task to set websocket_connected flag without blocking bot startup."""
                                            try:
                                                from agents.services.call_details import set_websocket_connected
                                                await set_websocket_connected(call_id, connected=True)
                                                logger.info(f"✅ Set websocket_connected=true in MongoDB for call {call_id}")
                                            except Exception as ws_flag_err:
                                                logger.warning(f"⚠️ Failed to set websocket_connected flag: {ws_flag_err}")
                                        
                                        # Start background task (non-blocking - doesn't delay bot startup)
                                        asyncio.create_task(_set_websocket_flag_background())
                                        
                                        # Create a shared reference for the bot task
                                        bot_task_ref = {"task": None}
                                        
                                        # Start bot with SAN audio transport and agent config
                                        # Bot starts immediately without waiting for MongoDB flag update
                                        logger.info(f"🤖 Starting bot with SAN audio transport for call {call_id}")
                                        bot_task = asyncio.create_task(
                                            run_bot_with_san_audio(websocket, call_id, enable_interruptions, agent_config, logger_call_info, bot_task_ref, unique_call_key)
                                        )
                                        
                                        # Store the actual bot task in the shared reference
                                        bot_task_ref["task"] = bot_task
                                        logger.info(f"📝 Bot task created and stored for immediate stop handling: {call_id}")
                                        
                                        # Wait for bot to complete
                                        try:
                                            await bot_task
                                        except Exception as e:
                                            logger.error(f"❌ Bot task error: {e}")
                                        break
                                        
                                    elif event_type == "ANSWER" or event_type == "answer":
                                        logger.info(f"📞 ANSWER event received for call {call_id}")
                                        logger.info(f"📞 ANSWER event data: {event_data}")
                                        
                                        # Update call status to ANSWER
                                        if call_id in self.active_calls:
                                            self.active_calls[call_id]["status"] = "ANSWER"
                                            self.active_calls[call_id]["call_status"] = "ANSWER"
                                        else:
                                            # Find by phone number and update
                                            for stored_call_id, call_info in list(self.active_calls.items()):
                                                to_phone = str(call_info.get("to_phone", "")).replace("+", "").replace("-", "")
                                                is_pending_unbound = call_info.get("status") in {"initiated", "triggered"}
                                                # Fallback for provider-8/9 pending entries that may not yet have
                                                # san_call_id bound but can be identified by phone embedded in SAN call_id.
                                                if (
                                                    call_info.get("san_call_id") == call_id
                                                    or call_id in stored_call_id
                                                    or (is_pending_unbound and to_phone and to_phone in str(call_id))
                                                ):
                                                    self.active_calls[stored_call_id]["status"] = "ANSWER"
                                                    self.active_calls[stored_call_id]["call_status"] = "ANSWER"
                                                    self.active_calls[stored_call_id]["san_call_id"] = call_id
                                                    logger.info(f"📞 Updated call status to ANSWER for stored call {stored_call_id}")
                                                    break
                                        
                                        # If bot is already running, we need to update its call_logger status
                                        # This will be handled when call_info is checked in agent.py
                                        
                                    elif event_type == "stop":
                                        logger.info(f"🛑 SAN stop trigger received for call {call_id}")
                                        logger.info(f"🛑 Stop event data: {event_data}")
                                        
                                        # Try to find and update call_logger before cancelling bot
                                        from services.call_logger import get_call_logger_by_id
                                        call_logger = get_call_logger_by_id(call_id)
                                        if not call_logger:
                                            # Try to find by linkedid/stream_id
                                            linkedid = event_data.get("Linkedid") or event_data.get("linkedid")
                                            if linkedid:
                                                from services.call_logger import get_call_logger_by_linkedid
                                                call_logger = get_call_logger_by_linkedid(linkedid)
                                        
                                        if call_logger:
                                            stop_timestamp = parse_san_timestamp(event_data.get("timestamp"))
                                            if stop_timestamp:
                                                call_logger.end_time = stop_timestamp
                                                logger.info(f"🕒 Call end_time updated from SAN stop event for {call_id}")
                                        
                                        # Cancel bot task to trigger cleanup and call logging
                                        if bot_task and not bot_task.done():
                                            try:
                                                logger.info(f"🛑 Cancelling bot task due to stop trigger for {call_id}")
                                                bot_task.cancel()
                                                await bot_task
                                                logger.info(f"✅ Bot task cancelled and cleaned up for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️  Error cancelling bot task on stop trigger: {e}")
                                        
                                        # Ensure final log is sent even if bot task already completed
                                        if call_logger:
                                            try:
                                                asyncio.create_task(call_logger.send_final_log())
                                                logger.info(f"📊 Triggered final log send from stop event for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️ Error triggering final log from stop event: {e}")
                                        
                                        # Clean up call data and config
                                        removed_call = None
                                        if call_id in self.active_calls:
                                            removed_call = self.active_calls.pop(call_id)
                                        else:
                                            # Find by phone number and remove
                                            for stored_call_id, call_info in list(self.active_calls.items()):
                                                to_phone = str(call_info.get("to_phone", "")).replace("+", "").replace("-", "")
                                                is_pending_unbound = call_info.get("status") in {"initiated", "triggered"}
                                                if (
                                                    call_info.get("san_call_id") == call_id
                                                    or (is_pending_unbound and to_phone and to_phone in str(call_id))
                                                ):
                                                    removed_call = self.active_calls.pop(stored_call_id)
                                                    break
                                        
                                        if removed_call:
                                            logger.info(f"🧹 Cleaned up call data and config for {call_id}")
                                        break
                                        
                                    elif event_type == "end":
                                        logger.info(f"📞 Call ended: {call_id}")
                                        
                                        # Try to find and update call_logger before cancelling bot
                                        from services.call_logger import get_call_logger_by_id
                                        call_logger = get_call_logger_by_id(call_id)
                                        if not call_logger:
                                            linkedid = event_data.get("Linkedid") or event_data.get("linkedid")
                                            if linkedid:
                                                from services.call_logger import get_call_logger_by_linkedid
                                                call_logger = get_call_logger_by_linkedid(linkedid)
                                        
                                        if call_logger:
                                            end_timestamp = parse_san_timestamp(event_data.get("timestamp"))
                                            if end_timestamp:
                                                call_logger.end_time = end_timestamp
                                                logger.info(f"🕒 Call end_time updated from SAN end event for {call_id}")
                                        
                                        # Cancel bot task to trigger cleanup and call logging
                                        if bot_task and not bot_task.done():
                                            try:
                                                logger.info(f"🛑 Cancelling bot task due to call end for {call_id}")
                                                bot_task.cancel()
                                                await bot_task
                                                logger.info(f"✅ Bot task cancelled and cleaned up for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️ Error cancelling bot task on call end: {e}")
                                        
                                        # Ensure final log is sent even if bot task already completed
                                        if call_logger:
                                            try:
                                                asyncio.create_task(call_logger.send_final_log())
                                                logger.info(f"📊 Triggered final log send from end event for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️ Error triggering final log from end event: {e}")
                                        
                                        # Clean up call data and config
                                        removed_call = None
                                        if call_id in self.active_calls:
                                            removed_call = self.active_calls.pop(call_id)
                                        else:
                                            # Find by phone number and remove
                                            for stored_call_id, call_info in list(self.active_calls.items()):
                                                to_phone = str(call_info.get("to_phone", "")).replace("+", "").replace("-", "")
                                                is_pending_unbound = call_info.get("status") in {"initiated", "triggered"}
                                                if (
                                                    call_info.get("san_call_id") == call_id
                                                    or (is_pending_unbound and to_phone and to_phone in str(call_id))
                                                ):
                                                    removed_call = self.active_calls.pop(stored_call_id)
                                                    break
                                        
                                        if removed_call:
                                            logger.info(f"🧹 Cleaned up call data and config for {call_id}")
                                        break
                                        
                                    elif event_type == "error":
                                        error_msg = event_data.get("message", "Unknown error")
                                        logger.error(f"❌ Call error for {call_id}: {error_msg}")
                                        
                                        # Try to find call_logger before cancelling bot
                                        from services.call_logger import get_call_logger_by_id
                                        call_logger = get_call_logger_by_id(call_id)
                                        if not call_logger:
                                            linkedid = event_data.get("Linkedid") or event_data.get("linkedid")
                                            if linkedid:
                                                from services.call_logger import get_call_logger_by_linkedid
                                                call_logger = get_call_logger_by_linkedid(linkedid)
                                        
                                        if call_logger:
                                            call_logger.set_status("failed")
                                            logger.info(f"📞 Call status set to failed from error event for {call_id}")
                                        
                                        # Cancel bot task to trigger cleanup and call logging
                                        if bot_task and not bot_task.done():
                                            try:
                                                logger.info(f"🛑 Cancelling bot task due to call error for {call_id}")
                                                bot_task.cancel()
                                                await bot_task
                                                logger.info(f"✅ Bot task cancelled and cleaned up for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️ Error cancelling bot task on call error: {e}")
                                        
                                        # Ensure final log is sent even if bot task already completed
                                        if call_logger:
                                            try:
                                                asyncio.create_task(call_logger.send_final_log())
                                                logger.info(f"📊 Triggered final log send from error event for {call_id}")
                                            except Exception as e:
                                                logger.warning(f"⚠️ Error triggering final log from error event: {e}")
                                        
                                        # Clean up call data and config on error
                                        removed_call = None
                                        if call_id in self.active_calls:
                                            removed_call = self.active_calls.pop(call_id)
                                        else:
                                            # Find by phone number and remove
                                            for stored_call_id, call_info in list(self.active_calls.items()):
                                                to_phone = str(call_info.get("to_phone", "")).replace("+", "").replace("-", "")
                                                is_pending_unbound = call_info.get("status") in {"initiated", "triggered"}
                                                if (
                                                    call_info.get("san_call_id") == call_id
                                                    or (is_pending_unbound and to_phone and to_phone in str(call_id))
                                                ):
                                                    removed_call = self.active_calls.pop(stored_call_id)
                                                    break
                                        
                                        if removed_call:
                                            logger.info(f"🧹 Cleaned up call data after error for {call_id}")
                                        break
                                        
                                except json.JSONDecodeError:
                                    logger.warning(f"⚠️ Invalid JSON received: {message['text']}")
                            
                            elif "bytes" in message:
                                # Handle binary audio data
                                audio_data = message["bytes"]
                                logger.debug(f"🎵 Received {len(audio_data)} bytes of audio from SAN")
                        
                    except asyncio.TimeoutError:
                        # Receive timeout - connection may be idle or dead
                        # Check if connection is still alive before breaking
                        if TelephonyConnection._is_websocket_connected(websocket):
                            # Connection still alive, just no messages - continue waiting
                            logger.debug(
                                f"⏱️ [WEBSOCKET RECEIVE TIMEOUT] "
                                f"connection_id={connection_id} | "
                                f"call_id={call_id} | "
                                f"timeout={RECEIVE_TIMEOUT}s | "
                                f"state=CONNECTED | "
                                f"continuing_to_wait"
                            )
                            continue
                        else:
                            # Connection is not in CONNECTED state - break
                            current_state = websocket.client_state.name if hasattr(websocket, 'client_state') else 'UNKNOWN'
                            logger.info(
                                f"📴 [WEBSOCKET RECEIVE TIMEOUT - CONNECTION DEAD] "
                                f"connection_id={connection_id} | "
                                f"call_id={call_id} | "
                                f"state={current_state} | "
                                f"breaking_loop"
                            )
                            break
                    except WebSocketDisconnect as disconnect_error:
                        disconnect_code = getattr(disconnect_error, 'code', None)
                        disconnect_reason = getattr(disconnect_error, 'reason', None)
                        logger.info(
                            f"📴 [WEBSOCKET DISCONNECT IN LOOP] "
                            f"connection_id={connection_id} | "
                            f"call_id={call_id} | "
                            f"code={disconnect_code} | "
                            f"reason={disconnect_reason}"
                        )
                        logger.info(f"📴 SAN websocket disconnected during receive loop for call {call_id}")
                        break
                    except RuntimeError as e:
                        error_message = str(e)
                        if "disconnect message has been received" in error_message:
                            logger.info(
                                f"📴 [WEBSOCKET DISCONNECT DETECTED] "
                                f"connection_id={connection_id} | "
                                f"call_id={call_id} | "
                                f"reason=disconnect_message_received"
                            )
                            logger.info(f"📴 Receive attempted after disconnect for call {call_id}, stopping loop")
                            break
                        logger.error(
                            f"❌ [WEBSOCKET RUNTIME ERROR] "
                            f"connection_id={connection_id} | "
                            f"call_id={call_id} | "
                            f"error={error_message}"
                        )
                        logger.error(f"❌ Error processing message: {e}")
                    except Exception as e:
                        error_type = type(e).__name__
                        error_message = str(e)
                        logger.error(
                            f"❌ [WEBSOCKET MESSAGE ERROR] "
                            f"connection_id={connection_id} | "
                            f"call_id={call_id} | "
                            f"error_type={error_type} | "
                            f"error_message={error_message}"
                        )
                        logger.error(f"❌ Error processing message: {e}")
                        
            except WebSocketDisconnect as disconnect_error:
                disconnect_code = getattr(disconnect_error, 'code', None)
                disconnect_reason = getattr(disconnect_error, 'reason', None)
                connection_duration = time.time() - connection_start_time
                logger.info(
                    f"📡 [WEBSOCKET DISCONNECT] "
                    f"connection_id={connection_id} | "
                    f"call_id={call_id} | "
                    f"code={disconnect_code} | "
                    f"reason={disconnect_reason} | "
                    f"duration={connection_duration:.2f}s"
                )
                logger.info(f"📡 WebSocket disconnected for call {call_id}")
            except Exception as e:
                error_type = type(e).__name__
                error_message = str(e)
                error_traceback = None
                try:
                    import traceback
                    error_traceback = traceback.format_exc()
                except:
                    pass
                
                # Determine if it's a connection-level error or application-level error
                is_connection_error = any(keyword in error_message.lower() for keyword in [
                    'connection', 'timeout', 'refused', 'reset', 'closed', 
                    'network', 'socket', 'unreachable', 'handshake'
                ])
                error_category = "CONNECTION_ERROR" if is_connection_error else "APPLICATION_ERROR"
                
                logger.error(
                    f"❌ [WEBSOCKET ERROR] "
                    f"connection_id={connection_id} | "
                    f"call_id={call_id} | "
                    f"category={error_category} | "
                    f"error_type={error_type} | "
                    f"error_message={error_message} | "
                    f"duration={time.time() - connection_start_time:.2f}s"
                )
                if error_traceback:
                    logger.error(f"❌ [WEBSOCKET ERROR TRACEBACK] connection_id={connection_id}\n{error_traceback}")
                logger.error(f"❌ WebSocket error: {e}")
            finally:
                # Try to find call_logger and ensure final log is sent
                from services.call_logger import get_call_logger_by_id
                call_logger = get_call_logger_by_id(call_id) if call_id else None
                if not call_logger and call_id:
                    # Try to find by linkedid if available
                    try:
                        from services.call_logger import get_call_logger_by_linkedid
                        # Extract linkedid from call_id if it matches the pattern
                        if call_id.startswith("api-"):
                            call_logger = get_call_logger_by_linkedid(call_id)
                    except Exception:
                        pass
                
                if call_logger:
                    try:
                        # Only send final log if call has actually ended via SAN stop
                        # Otherwise, this might be a premature websocket closure
                        if hasattr(call_logger, '_call_ended_via_san_stop') and call_logger._call_ended_via_san_stop:
                            asyncio.create_task(call_logger.send_final_log())
                    except Exception as e:
                        logger.warning(f"⚠️ Error triggering final log from websocket finally: {e}")
                
                # Clean up bot task if running
                if bot_task and not bot_task.done():
                    try:
                        bot_task.cancel()
                        await bot_task
                        logger.info(f"🛑 Bot task cleaned up for call {call_id}")
                    except Exception as e:
                        logger.warning(f"⚠️ Error cleaning up bot task: {e}")
                
                # Clean up call data and config after call ends
                removed_call = None
                if call_id:
                    if call_id in self.active_calls:
                        removed_call = self.active_calls.pop(call_id)
                    else:
                        # Find by SAN call_id and remove
                        for stored_call_id, call_info in list(self.active_calls.items()):
                            to_phone = str(call_info.get("to_phone", "")).replace("+", "").replace("-", "")
                            is_pending_unbound = call_info.get("status") in {"initiated", "triggered"}
                            if (
                                call_info.get("san_call_id") == call_id
                                or (is_pending_unbound and to_phone and to_phone in str(call_id))
                            ):
                                removed_call = self.active_calls.pop(stored_call_id)
                                break
                    
                    if removed_call:
                        logger.info(f"🧹 Final cleanup: Removed call data and config for {call_id}")
                    else:
                        logger.warning(f"⚠️ Call {call_id} not found in active calls during cleanup")
        
        @self.app.get("/calls")
        async def get_active_calls():
            """Get status of active calls."""
            return JSONResponse(content={
                "active_calls": self.active_calls,
                "total_calls": len(self.active_calls),
                "server_info": {
                    "ip": SERVER_IP,
                    "websocket_url": f"ws://{SERVER_IP}/outbound"
                }
            })
        
        @self.app.post("/twilio/call/start")
        async def twillio_call_start(request: Request):
            try:
                call_data = await request.json()

                # Validate required fields
                uuid = call_data.get("uuid")
                if not uuid:
                    logger.error("❌ Twillio call start: missing required field 'uuid'")
                    return JSONResponse(
                        status_code=400,
                        content={"error": "Missing required field: uuid", "success": False}
                    )
                
                # Store in MongoDB
                success = await asterisk_calls_service.store_twillio_call_data_async(call_data)
                
                if success:
                    logger.info(f"✅ Stored Twillio call data for uuid: {uuid}")
                    return JSONResponse(
                        status_code=200,
                        content={
                            "message": "Twillio call data stored successfully",
                            "uuid": uuid,
                            "success": True
                        }
                    )
                else:
                    logger.error(f"❌ Failed to store Twillio call data for uuid: {uuid}")
                    return JSONResponse(
                        status_code=500,
                        content={
                            "error": "Failed to store Twillio call data",
                            "uuid": uuid,
                            "success": False
                        }
                    )

            except json.JSONDecodeError as e:
                logger.error(f"❌ Twillio call start: Invalid JSON payload: {e}")
                return JSONResponse(
                    status_code=400,
                    content={"error": f"Invalid JSON payload: {str(e)}", "success": False}
                )
            except Exception as e:
                logger.error(f"❌ Twillio call start: Unexpected error: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Internal server error: {str(e)}", "success": False}
                )
            
        # Register Asterisk AudioSocket routes
        # Pass active_calls reference so Asterisk handler can look up configs
        try:
            from agents.telephony.asterisk_audiosocket.connect import setup_asterisk_routes
            setup_asterisk_routes(self.app, active_calls=self.active_calls)
        except ImportError as e:
            logger.warning(f"⚠️ Asterisk AudioSocket integration not available: {e}")
        
        # Register Twilio WebSocket routes — outbound + inbound (provider 10)
        try:
            from agents.telephony.twilio.outbound import register_twilio_routes
            register_twilio_routes(
                self.app,
                active_calls=self.active_calls,
                server_ip=SERVER_IP,
            )
            logger.info(f"✅ Twilio WebSocket routes registered — outbound + inbound (provider 10)")
            logger.info(f"   WebSocket: ws://{SERVER_IP}/twilio-media-stream")
            logger.info(f"   Trigger:   http://{SERVER_IP}/trigger-twilio-call")
        except ImportError as e:
            logger.warning(f"⚠️ Twilio WebSocket outbound integration not available: {e}")

        # Register Vobiz WebSocket routes — outbound (provider 12)
        try:
            register_vobiz_routes(
                self.app,
                active_calls=self.active_calls,
                server_ip=SERVER_IP,
            )
            logger.info(f"✅ Vobiz WebSocket routes registered — outbound (provider 12)")
            logger.info(f"   WebSocket: ws://{SERVER_IP}/vobiz-media-stream")
            logger.info(f"   Trigger:   http://{SERVER_IP}/trigger-vobiz-call")
        except ImportError as e:
            logger.warning(f"⚠️ Vobiz WebSocket outbound integration not available: {e}")
        
        @self.app.get("/health")
        async def health_check():
            """Health check endpoint."""
            return JSONResponse(content={
                "status": "healthy", 
                "service": "telephony-bot",
                "server_ip": SERVER_IP,
                "websocket_endpoint": f"ws://{SERVER_IP}/outbound",
                "twilio_media_stream_endpoint": f"ws://{SERVER_IP}/twilio-media-stream",
                "vobiz_media_stream_endpoint": f"ws://{SERVER_IP}/vobiz-media-stream",
                "trigger_call_endpoint": f"http://{SERVER_IP}/trigger-call",
                "trigger_twilio_call_endpoint": f"http://{SERVER_IP}/trigger-twilio-call",
                "trigger_vobiz_call_endpoint": f"http://{SERVER_IP}/trigger-vobiz-call",
                "status_webhook_endpoint": SAN_STATUS_CALLBACK_URL
            })

        @self.app.get("/runtime-metrics")
        async def runtime_metrics():
            """Low-overhead runtime metrics for external dashboards."""
            active_calls_total = len(self.active_calls)
            try:
                from agents.services.call_logger import (
                    _active_call_loggers as _registry_active_call_loggers,
                    _metadata_call_loggers as _registry_metadata_call_loggers,
                )
                active_call_loggers_total = len(_registry_active_call_loggers)
                metadata_call_loggers_total = len(_registry_metadata_call_loggers)
            except Exception:
                active_call_loggers_total = 0
                metadata_call_loggers_total = 0
            agent_counts: Dict[str, int] = {}

            for call_info in self.active_calls.values():
                agent_id = "unknown"
                if isinstance(call_info, dict):
                    # Prefer top-level agent_id (preserved by _slim_active_call_entry
                    # for entries whose full_agent_config was stripped to free memory).
                    top_level_agent_id = call_info.get("agent_id")
                    if top_level_agent_id is not None:
                        agent_id = str(top_level_agent_id)
                    else:
                        full_cfg = call_info.get("full_agent_config") or {}
                        if isinstance(full_cfg, dict):
                            call_data = full_cfg.get("callData") or {}
                            if isinstance(call_data, dict):
                                if call_data.get("agent_id") is not None:
                                    agent_id = str(call_data.get("agent_id"))
                                else:
                                    metadata = call_data.get("metadata") or {}
                                    if isinstance(metadata, dict) and metadata.get("agent_id") is not None:
                                        agent_id = str(metadata.get("agent_id"))
                agent_counts[agent_id] = agent_counts.get(agent_id, 0) + 1

            # ru_maxrss is KB on Linux. Convert to MB.
            rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
            process_cpu_seconds = time.process_time()
            est_mem_per_call_mb = rss_mb / active_calls_total if active_calls_total else 0.0

            return JSONResponse(
                content={
                    "status": "ok",
                    "container_id": os.getenv("CONTAINER_ID", "unknown"),
                    "active_calls_total": active_calls_total,
                    "active_call_loggers_total": active_call_loggers_total,
                    "metadata_call_loggers_total": metadata_call_loggers_total,
                    "agent_concurrency": agent_counts,
                    "process_rss_mb": round(rss_mb, 2),
                    "process_cpu_seconds": round(process_cpu_seconds, 2),
                    "estimated_mem_per_call_mb": round(est_mem_per_call_mb, 2),
                }
            )

        @self.app.get("/internal/memory-diagnostics")
        async def memory_diagnostics(top_n: int = 30, heavy: int = 0):
            """Memory diagnostics for leak hunting.

            Default returns a quick snapshot in <50 ms: process RSS,
            cache/registry sizes, pending asyncio tasks, FDs, threads,
            tracemalloc top growers (if enabled via MongoDB ``config``).

            ``?heavy=1`` adds a ``gc.get_objects()`` walk bucketed by type.
            Walk runs in a thread via ``asyncio.to_thread`` and is bounded
            by ``MEMORY_DIAGNOSTICS_HEAVY_TIMEOUT_SECS`` (default 60s).
            """
            import sys
            try:
                import psutil  # type: ignore
                _proc = psutil.Process(os.getpid())
                rss_mb = _proc.memory_info().rss / (1024 * 1024)
                vms_mb = _proc.memory_info().vms / (1024 * 1024)
                num_fds = _proc.num_fds() if hasattr(_proc, "num_fds") else None
                num_threads = _proc.num_threads()
            except Exception:
                import resource
                rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
                vms_mb = None
                num_fds = None
                num_threads = None

            # All known module-level caches/registries — FAST (~ms).
            tracked: Dict[str, int] = {}
            try:
                from agents.services.call_logger import (
                    _active_call_loggers, _metadata_call_loggers,
                )
                tracked["call_logger._active_call_loggers"] = len(_active_call_loggers)
                tracked["call_logger._metadata_call_loggers"] = len(_metadata_call_loggers)
            except Exception:
                pass
            try:
                from agents.utils.call_context import (
                    _call_logs, _call_logs_first_seen, _call_agent_ids,
                )
                tracked["call_context._call_logs"] = len(_call_logs)
                tracked["call_context._call_logs_first_seen"] = len(_call_logs_first_seen)
                tracked["call_context._call_agent_ids"] = len(_call_agent_ids)
                tracked["call_context._call_logs_total_lines"] = sum(
                    len(v) for v in _call_logs.values() if isinstance(v, list)
                )
            except Exception:
                pass
            try:
                from core.mcp_calling import _mcp_responses, _mcp_base_urls, _mcp_tool_metadata
                tracked["mcp._mcp_responses"] = len(_mcp_responses)
                tracked["mcp._mcp_base_urls"] = len(_mcp_base_urls)
                tracked["mcp._mcp_tool_metadata"] = len(_mcp_tool_metadata)
            except Exception:
                pass
            try:
                from agents.services.agent_config import (
                    agent_configs, webhook_data, matched_configs,
                    provider_8_pending_calls,
                )
                tracked["agent_config.agent_configs"] = len(agent_configs)
                tracked["agent_config.webhook_data"] = len(webhook_data)
                tracked["agent_config.matched_configs"] = len(matched_configs)
                tracked["agent_config.provider_8_pending_calls"] = len(provider_8_pending_calls)
            except Exception:
                pass
            tracked["active_calls"] = len(self.active_calls)

            try:
                pending_tasks = len(asyncio.all_tasks())
            except Exception:
                pending_tasks = None

            import gc as _gc
            gc_counts = _gc.get_count()

            # Tracemalloc top growers (only if enabled via MongoDB config).
            tracemalloc_info: Dict[str, Any] = {"enabled": False}
            try:
                import tracemalloc
                if tracemalloc.is_tracing():
                    tracemalloc_info["enabled"] = True
                    # take_snapshot can be slow under heavy traced-allocation
                    # load (with frames=25). Bound it via a thread + timeout.
                    def _do_tm_snapshot(n: int) -> Dict[str, Any]:
                        snap = tracemalloc.take_snapshot()
                        stats = snap.statistics("lineno")[: max(1, n)]
                        return {
                            "traced_mb": round(tracemalloc.get_traced_memory()[0] / (1024 * 1024), 2),
                            "top_allocators": [
                                {
                                    "file": str(s.traceback[0].filename) if s.traceback else "<unknown>",
                                    "line": s.traceback[0].lineno if s.traceback else 0,
                                    "size_mb": round(s.size / (1024 * 1024), 3),
                                    "count": s.count,
                                }
                                for s in stats
                            ],
                        }
                    try:
                        tm_data = await asyncio.wait_for(
                            asyncio.to_thread(_do_tm_snapshot, 20),
                            timeout=10.0,
                        )
                        tracemalloc_info.update(tm_data)
                    except asyncio.TimeoutError:
                        tracemalloc_info["snapshot_skipped"] = "tracemalloc.take_snapshot timed out (>10s)"
            except Exception as _tm_err:
                tracemalloc_info["error"] = str(_tm_err)

            # Optional gc.get_objects() walk — expensive, opt-in via ?heavy=1.
            top_types: list = []
            heavy_skipped_reason: Optional[str] = None
            if int(heavy) == 1:
                _heavy_timeout = float(os.getenv("MEMORY_DIAGNOSTICS_HEAVY_TIMEOUT_SECS", "60"))

                def _do_heavy_walk(n: int) -> list:
                    counts: Dict[str, int] = {}
                    for obj in _gc.get_objects():
                        name = type(obj).__name__
                        counts[name] = counts.get(name, 0) + 1
                    return sorted(counts.items(), key=lambda kv: -kv[1])[: max(1, n)]

                try:
                    pairs = await asyncio.wait_for(
                        asyncio.to_thread(_do_heavy_walk, int(top_n)),
                        timeout=_heavy_timeout,
                    )
                    top_types = [{"type": t, "count": c} for t, c in pairs]
                except asyncio.TimeoutError:
                    heavy_skipped_reason = (
                        f"gc.get_objects walk exceeded {_heavy_timeout}s — try smaller top_n or "
                        f"set MEMORY_DIAGNOSTICS_HEAVY_TIMEOUT_SECS higher"
                    )
                except Exception as walk_err:
                    heavy_skipped_reason = f"gc walk failed: {walk_err}"
            else:
                heavy_skipped_reason = "use ?heavy=1 to run the gc.get_objects() walk (~10-30s)"

            try:
                from agents.utils.dynamic_config import snapshot as _dyn_snapshot
                dynamic_config = _dyn_snapshot()
            except Exception:
                dynamic_config = {}

            return JSONResponse(
                content={
                    "container_id": os.getenv("CONTAINER_ID", "unknown"),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "rss_mb": round(rss_mb, 2),
                    "vms_mb": round(vms_mb, 2) if vms_mb else None,
                    "num_fds": num_fds,
                    "num_threads": num_threads,
                    "pending_asyncio_tasks": pending_tasks,
                    "python_version": sys.version.split()[0],
                    "gc_counts_per_gen": list(gc_counts),
                    "tracked_caches": tracked,
                    "top_types": top_types,
                    "heavy_skipped_reason": heavy_skipped_reason,
                    "tracemalloc": tracemalloc_info,
                    "dynamic_config_snapshot": dynamic_config,
                }
            )

        @self.app.get("/internal/asyncio-tasks")
        async def asyncio_tasks(limit: int = 200, name_filter: str = ""):
            """Snapshot of all live asyncio tasks in this process.

            Use this to identify tasks that never complete and so retain
            references to call-scoped objects (audio frames, observers,
            llm context, etc.) past call end. The diagnostic snapshot
            showed 137 pending tasks with 0 active calls — most of those
            are likely the retainers behind ``InputAudioRawFrame=3686``.

            Each task entry includes its coroutine name, qualname, the
            file/line where the coroutine is currently suspended (top
            stack frame) and whether the task is done/cancelled. Sort by
            ``coro_name`` to spot duplicates (= leaking task spawners).
            """
            try:
                all_tasks = list(asyncio.all_tasks())
            except RuntimeError:
                return JSONResponse(content={"tasks": [], "total": 0, "error": "no running loop"})

            tasks_info: list = []
            counts_by_coro: Dict[str, int] = {}
            nf = (name_filter or "").strip().lower()

            for t in all_tasks:
                try:
                    coro = t.get_coro()
                    coro_name = getattr(coro, "__qualname__", None) or getattr(coro, "__name__", None) or "<unknown>"
                    counts_by_coro[coro_name] = counts_by_coro.get(coro_name, 0) + 1

                    if nf and nf not in coro_name.lower():
                        continue

                    # task.get_stack() walks the suspended coroutine's frame
                    # stack and returns the *inner* call site — far more
                    # informative than coro.cr_frame, which for pipecat's
                    # ``TaskManager.create_task.<locals>.run_coroutine``
                    # wrapper would only point at the wrapper's await line.
                    stack_frames: list = []
                    try:
                        for fr in t.get_stack(limit=4):
                            stack_frames.append({
                                "file": fr.f_code.co_filename,
                                "line": fr.f_lineno,
                                "func": fr.f_code.co_name,
                            })
                    except Exception:
                        stack_frames = []

                    tasks_info.append({
                        "name": t.get_name(),
                        "coro_name": coro_name,
                        "done": t.done(),
                        "cancelled": t.cancelled() if t.done() else False,
                        "stack": stack_frames,
                    })
                except Exception:
                    continue

            tasks_info.sort(key=lambda d: d.get("coro_name", ""))
            top_coros = sorted(counts_by_coro.items(), key=lambda kv: -kv[1])[:30]

            return JSONResponse(content={
                "container_id": os.getenv("CONTAINER_ID", "unknown"),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "total": len(all_tasks),
                "returned": len(tasks_info[: max(1, int(limit))]),
                "tasks": tasks_info[: max(1, int(limit))],
                "counts_by_coro_name": [
                    {"coro_name": n, "count": c} for n, c in top_coros
                ],
            })

    def run(self, host: str = "0.0.0.0", port: int = SERVER_PORT):
        """Run the telephony connection server with optimized settings for WebSocket connections."""
        logger.info(f"🚀 Starting Telephony Bot Server on {host}:{port}")
        logger.info(
            f"⚙️ Event loop: {'uvloop' if _UVLOOP_ENABLED else 'asyncio (default)'}"
        )
        logger.info(f"📞 Outbound WebSocket endpoint: ws://{SERVER_IP}/outbound")
        logger.info(f"📞 Twilio Media Stream endpoint: ws://{SERVER_IP}/twilio-media-stream")
        logger.info(f"📞 Vobiz Media Stream endpoint: ws://{SERVER_IP}/vobiz-media-stream")
        logger.info(f"🔗 Trigger call endpoint: http://{SERVER_IP}/trigger-call")
        logger.info(f"🔗 Trigger Twilio call endpoint: http://{SERVER_IP}/trigger-twilio-call")
        logger.info(f"🔗 Trigger Vobiz call endpoint: http://{SERVER_IP}/trigger-vobiz-call")
        logger.info(f"📡 Status webhook endpoint: {SAN_STATUS_CALLBACK_URL}")
        logger.info(f"🏥 Health check endpoint: http://{SERVER_IP}/health")
        logger.info(f"📊 Active calls endpoint: http://{SERVER_IP}/calls")
        
        # Configure uvicorn with optimized settings for high-concurrency WebSocket connections
        # These settings ensure WebSocket connections are always available and handled efficiently
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            timeout_keep_alive=600,  # Keep connections alive for 10 minutes
            backlog=2048,  # Match NGINX backlog for connection queue
            limit_concurrency=1000,  # Max concurrent connections (adjust based on server capacity)
            # limit_max_requests removed - workers run indefinitely (no automatic restart on request count)
            access_log=False,  # Disable access log (we use custom logging)
            log_level="info",  # Set log level
            # Note: Using single worker for WebSockets (multi-worker breaks WebSocket state)
            # For scaling, use multiple containers behind NGINX load balancer instead
        )

def _min_disk_free_mb_for_embedding() -> int:
    """Minimum free disk space (MB) needed to download local embedding models (e.g. BGE ~440 MB)."""
    return 500


def _check_embedding_cache_disk_space() -> bool:
    """Return True if there is enough free disk for Hugging Face cache (e.g. BGE model)."""
    try:
        import shutil
        cache_dir = os.path.expanduser(
            os.getenv("HF_HOME", os.getenv("TRANSFORMERS_CACHE", os.path.join("~", ".cache", "huggingface")))
        )
        cache_dir = os.path.abspath(cache_dir)
        stat = shutil.disk_usage(cache_dir)
        free_mb = stat.free / (1024 * 1024)
        if free_mb < _min_disk_free_mb_for_embedding():
            logger.warning(
                "⚠️ Skipping embedding pre-warm: low disk space at {} ({:.1f} MB free, need ~{} MB). "
                "Use EMBEDDING_PROVIDER=aws (or another cloud provider) or free disk space.",
                cache_dir, free_mb, _min_disk_free_mb_for_embedding(),
            )
            return False
        return True
    except Exception as e:  # noqa: BLE001
        logger.debug("Could not check disk space for embedding cache: {}", e)
        return True  # allow warmup attempt


def main():
    """Main function to start the telephony connection."""
    try:
        if hecttor_startup_bootstrap_enabled():
            logger.info("HECTTOR: bootstrapping SDK before connection startup")
            ensure_hecttor_sdk_ready()

        settings = EmbeddingSettings()
        provider = (settings.embedding_provider or "aws").lower()
        if provider in {"onnx", "optimum", "sentence_transformer", "sentence-transformer", "local"}:
            if not _check_embedding_cache_disk_space():
                logger.info("🧠 Embedding warmup skipped due to low disk space; use cloud provider if embeddings are required.")
            else:
                logger.info("🧠 Pre-warming embedding backend for provider='{}'", provider)
                warmup_embedding_backend()
        else:
            logger.debug("🧠 Skipping embedding warmup for provider='{}'", provider)
    except Exception as exc:  # noqa: BLE001
        logger.error("❌ Failed to pre-warm embedding backend: {}", exc)
        msg = str(exc).lower()
        if "disk" in msg or "free space" in msg or "does not appear to have a file" in msg:
            logger.info(
                "💡 Tip: Use EMBEDDING_PROVIDER=aws (or gemini/cohere) to avoid local model download, "
                "or free disk space in the Hugging Face cache (e.g. HF_HOME or ~/.cache/huggingface)."
            )

    connection = TelephonyConnection()
    connection.run()

if __name__ == "__main__":
    main()
