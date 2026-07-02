
import asyncio
import json
from typing import AsyncGenerator, List, Optional

from loguru import logger

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.stt_service import STTService
from unleashx.transcriptions.language import Language
from unleashx.utils.time import time_now_iso8601
from unleashx.utils.tracing.service_decorators import traced_stt

try:
    import websockets
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Soniox, you need to `pip install "websockets"`.')
    raise Exception(f"Missing module: {e}")


# Soniox raw-PCM audio_format tokens drop the "pcm_" prefix used elsewhere in
# this codebase (e.g. "pcm_s16le" -> "s16le").
_ENCODING_MAP = {
    "pcm_s16le": "s16le",
    "pcm_f32le": "f32le",
    "linear16": "s16le",
}

# Soniox control tokens emitted as part of the token stream (not transcript text).
_ENDPOINT_TOKEN = "<end>"
_FINISHED_TOKEN = "<fin>"


class SonioxSTTService(STTService):
    """Speech-to-text service using the Soniox real-time WebSocket API.

    Connects to Soniox, sends a JSON configuration message, then streams raw
    audio as binary frames. Soniox returns a ``tokens`` array per message where
    each token is either final (permanent) or non-final (interim). Final tokens
    are accumulated and flushed as a ``TranscriptionFrame`` when an endpoint
    marker token arrives; the live concatenation of committed-final plus current
    non-final tokens is pushed as ``InterimTranscriptionFrame``.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://stt-rt.soniox.com/transcribe-websocket",
        sample_rate: Optional[int] = None,
        model: str = "stt-rt-v4",
        language_hints: Optional[List[str]] = None,
        encoding: str = "pcm_s16le",
        enable_endpoint_detection: bool = True,
        enable_language_identification: bool = True,
        **kwargs,
    ):
        """Initialize the Soniox STT service.

        Args:
            api_key: Soniox API key (sent in the JSON config message).
            base_url: Soniox real-time WebSocket endpoint.
            sample_rate: Audio sample rate in Hz.
            model: Soniox real-time model identifier.
            language_hints: ISO language codes to bias recognition (e.g. ["hi", "en"]).
            encoding: Audio encoding; mapped to a Soniox audio_format token.
            enable_endpoint_detection: Whether Soniox should emit endpoint markers.
            enable_language_identification: Whether Soniox should identify languages.
            **kwargs: Additional arguments passed to the parent STTService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)

        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._language_hints = language_hints or ["hi", "en"]
        self._encoding = encoding
        self._enable_endpoint_detection = enable_endpoint_detection
        self._enable_language_identification = enable_language_identification

        self.set_model_name(model)

        self._websocket = None
        self._receiver_task = None

        # Aggregation state: committed final-token text not yet flushed, and the
        # language to stamp on emitted frames (from the first language-bearing token).
        self._final_buffer: str = ""
        self._frame_language: Optional[Language] = None

        # Cumulative audio duration (seconds) sent for transcription, across
        # reconnects. Reported via start_stt_usage_metrics so STT cost/duration
        # isn't 0. The cost tracker keeps the max reported value, so emitting the
        # running cumulative total is safe.
        self._audio_duration_sec: float = 0.0

        self._startup_connect_task = None  # Background connect launched in start()

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate processing metrics.

        Returns:
            True, indicating metrics are supported.
        """
        return True

    async def start(self, frame: StartFrame):
        """Start the STT service and establish the connection.

        Args:
            frame: Frame indicating the service should start.
        """
        await super().start(frame)
        # Connect in the background so STT setup doesn't block the pipeline's
        # StartFrame (and thus the initial greeting). run_stt lazily reconnects
        # if audio arrives before the connect completes, so no audio is lost.
        self._startup_connect_task = self.create_task(self._connect())

    async def stop(self, frame: EndFrame):
        """Stop the STT service and close the connection.

        Args:
            frame: Frame indicating the service should stop.
        """
        await self._cancel_startup_connect_task()
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the STT service and close the connection.

        Args:
            frame: Frame indicating the service should be cancelled.
        """
        await self._cancel_startup_connect_task()
        await super().cancel(frame)
        await self._disconnect()

    async def _cancel_startup_connect_task(self):
        """Cancel the background connect task launched in start(), if still pending."""
        if self._startup_connect_task is not None:
            task = self._startup_connect_task
            self._startup_connect_task = None
            if not task.done():
                await self.cancel_task(task)

    def _build_config_message(self) -> str:
        """Build the initial JSON configuration message sent before any audio."""
        # Map our encoding name to a Soniox audio_format, never empty/null
        # (Soniox rejects the config with "Missing audio format" otherwise).
        audio_format = _ENCODING_MAP.get(self._encoding, self._encoding) or "s16le"
        config = {
            "api_key": self._api_key,
            "model": self._model,
            "audio_format": audio_format,
            "sample_rate": self.sample_rate,
            "num_channels": 1,
            "language_hints": self._language_hints,
            "enable_endpoint_detection": self._enable_endpoint_detection,
            "enable_language_identification": self._enable_language_identification,
        }
        # One-time visibility into the exact config sent (api_key redacted).
        logger.info(f"{self}: Soniox config {dict(config, api_key='***')}")
        return json.dumps(config)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Process audio data for speech-to-text transcription.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            None - transcription results are handled via WebSocket responses.
        """
        # Track cumulative audio duration for cost/usage metrics.
        # 16-bit PCM mono => 2 bytes per sample.
        if self.sample_rate:
            self._audio_duration_sec += len(audio) / (self.sample_rate * 2)

        # If the connection isn't open (closed/closing/connecting, e.g. after a
        # server-side timeout), reconnect when the user starts speaking again.
        # Reconnecting re-sends the config message.
        if not self._websocket or self._websocket.state is not State.OPEN:
            await self._connect()

        try:
            await self._websocket.send(audio)
        except websockets.exceptions.ConnectionClosed as e:
            # The socket can finish its close handshake between the check above
            # and the send. Reconnect once and retry so we don't drop the stream.
            logger.warning(f"{self}: connection closed while sending ({e}); reconnecting")
            await self._connect()
            try:
                if self._websocket and self._websocket.state is State.OPEN:
                    await self._websocket.send(audio)
            except Exception as retry_error:
                logger.error(f"{self}: failed to send audio after reconnect: {retry_error}")
        yield None

    async def _connect(self):
        logger.debug(f"Connecting to Soniox: {self._base_url}")

        try:
            self._websocket = await websocket_connect(self._base_url)
            # Auth and session configuration live in the JSON config message,
            # which must be sent before any audio.
            await self._websocket.send(self._build_config_message())

            if self._receiver_task is None or self._receiver_task.done():
                self._receiver_task = asyncio.create_task(self._receive_messages())
            logger.debug("Connected to Soniox")
        except Exception as e:
            logger.error(f"{self}: unable to connect to Soniox: {e}")

    async def _receive_messages(self):
        try:
            while True:
                if not self._websocket or self._websocket.state is State.CLOSED:
                    break

                message = await self._websocket.recv()
                try:
                    data = json.loads(message)
                    await self._handle_message(data)
                except json.JSONDecodeError:
                    logger.warning(f"Received non-JSON message: {message}")
        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed as e:
            logger.info(f"{self}: Soniox closed the WebSocket: {e}")
        except Exception as e:
            logger.error(f"Error in message receiver: {e}")

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _flush_final(self):
        """Emit the accumulated final text as a TranscriptionFrame and reset."""
        transcript = self._final_buffer.strip()
        self._final_buffer = ""
        if not transcript:
            return

        await self.stop_ttfb_metrics()
        await self.push_frame(
            TranscriptionFrame(
                transcript,
                self._user_id,
                time_now_iso8601(),
                self._frame_language,
            )
        )
        await self._handle_transcription(transcript, True, self._frame_language)
        await self.stop_processing_metrics()

        # Report cumulative processed-audio duration (cost tracker keeps the max).
        if self._audio_duration_sec > 0:
            await self.start_stt_usage_metrics(self._audio_duration_sec)

    async def _handle_message(self, data: dict):
        if data.get("error_code"):
            logger.error(
                f"Soniox error {data.get('error_code')} "
                f"({data.get('error_type')}): {data.get('error_message')}"
            )
            return

        # The finished marker accompanies stream end; nothing to transcribe.
        if data.get("finished"):
            return

        tokens = data.get("tokens", [])
        if not tokens:
            return

        interim_tail = ""

        for token in tokens:
            text = token.get("text", "")

            # Capture language from the first language-bearing token in this batch.
            if self._frame_language is None and token.get("language"):
                try:
                    self._frame_language = Language(token["language"])
                except (ValueError, KeyError):
                    self._frame_language = None

            if text in (_ENDPOINT_TOKEN, _FINISHED_TOKEN):
                # Endpoint reached: flush the committed final text as a final frame.
                await self._flush_final()
                continue

            if token.get("is_final"):
                self._final_buffer += text
            else:
                interim_tail += text

        if interim_tail:
            interim_text = (self._final_buffer + interim_tail).strip()
            if interim_text:
                await self.stop_ttfb_metrics()
                await self.push_frame(
                    InterimTranscriptionFrame(
                        interim_text,
                        self._user_id,
                        time_now_iso8601(),
                        self._frame_language,
                    )
                )

    async def _disconnect(self):
        if self._receiver_task:
            self._receiver_task.cancel()
            try:
                await self._receiver_task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.exception(f"Unexpected exception while cancelling task: {e}")
            self._receiver_task = None

        if self._websocket and self._websocket.state is State.OPEN:
            logger.debug("Disconnecting from Soniox")
            try:
                # An empty binary frame signals end-of-stream to Soniox.
                await self._websocket.send(b"")
            except Exception as e:
                logger.debug(f"Error sending end-of-stream to Soniox: {e}")
            await self._websocket.close()

        # Emit the final cumulative duration so cost reflects the full stream
        # even if no endpoint flush happened near the end.
        if self._audio_duration_sec > 0:
            try:
                await self.start_stt_usage_metrics(self._audio_duration_sec)
            except Exception as e:
                logger.debug(f"{self}: failed to emit final STT usage metric: {e}")

        self._websocket = None
        self._final_buffer = ""
        self._frame_language = None
        self._audio_duration_sec = 0.0

    async def start_metrics(self):
        """Start performance metrics collection for transcription processing."""
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle speech events.

        Args:
            frame: The frame to process.
            direction: Direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            await self.start_metrics()
        # Finalization is driven by Soniox endpoint detection; no command needed
        # on UserStoppedSpeakingFrame.
