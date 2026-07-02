"""Soniox real-time text-to-speech WebSocket service.

Streams synthesized speech from Soniox's real-time TTS API
(``wss://tts-rt.soniox.com/tts-websocket``). Each utterance is sent as its own
stream (a JSON config message followed by the text), and audio is returned as
base64-encoded JSON chunks. Soniox TTS provides no word timestamps, so this
service extends ``InterruptibleTTSService`` (like Smallest), not the
context/word-timestamp base used by Cartesia.
"""

import asyncio
import base64
import json
import uuid
from typing import Any, AsyncGenerator, Mapping, Optional
from loguru import logger
from pydantic import BaseModel
from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    StartFrame,
    StartInterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.tts_service import InterruptibleTTSService
from unleashx.transcriptions.language import Language
from unleashx.utils.tracing.service_decorators import traced_tts

try:
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Soniox TTS, you need to install the websockets package.")
    raise Exception(f"Missing module: {e}")

DEFAULT_SONIOX_TTS_URL = "wss://tts-rt.soniox.com/tts-websocket"
DEFAULT_SONIOX_TTS_MODEL = "tts-rt-v1"
DEFAULT_SONIOX_VOICE = "Adrian"


def language_to_soniox_language(language: Language | str | None) -> Optional[str]:
    """Normalize a repo language value to a Soniox short ISO code (e.g. en, hi).

    Lowercases and strips any BCP-47 region (en-US -> en). Returns None for
    empty/missing input so the caller can fall back to a default.
    """
    if not language:
        return None
    code = (language.value if isinstance(language, Language) else str(language)).strip().lower()
    if not code:
        return None
    return code.split("-")[0]


class SonioxTTSService(InterruptibleTTSService):
    """WebSocket-based Soniox real-time streaming TTS service."""

    class InputParams(BaseModel):
        """Configuration parameters for Soniox streaming TTS."""

        language: Optional[Language | str] = Language.EN

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_SONIOX_TTS_MODEL,
        voice_id: str = DEFAULT_SONIOX_VOICE,
        sample_rate: Optional[int] = None,
        base_url: str = DEFAULT_SONIOX_TTS_URL,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        """Initialize the Soniox TTS service.

        Args:
            api_key: Soniox API key (sent in the JSON config message).
            model: Soniox real-time TTS model identifier.
            voice_id: Voice name to synthesize with.
            sample_rate: Output audio sample rate in Hz.
            base_url: Soniox TTS WebSocket endpoint.
            params: Additional input parameters (language).
            **kwargs: Additional arguments passed to the parent service.
        """
        super().__init__(
            aggregate_sentences=True,
            push_text_frames=True,
            push_stop_frames=False,
            pause_frame_processing=True,
            sample_rate=sample_rate,
            **kwargs,
        )

        params = params or SonioxTTSService.InputParams()

        self._api_key = api_key
        self._url = base_url
        self._model = str(model).strip() or DEFAULT_SONIOX_TTS_MODEL
        # Raw PCM so decoded audio can be pushed directly as TTSAudioRawFrame.
        # A container format like "wav" would inject a header and corrupt playback.
        self._audio_format = "pcm_s16le"

        self._settings = {
            "language": language_to_soniox_language(params.language) or "en",
        }

        self._websocket = None
        self._receive_task = None
        self._keepalive_task = None
        self._disconnecting = False
        self._started = False
        self._stream_id = None
        # Set by the receive task when the active stream terminates (or errors).
        # run_tts awaits this so a new stream is never opened while the previous
        # one is still streaming, which would exceed Soniox's per-org concurrency
        # limit (429) and interleave audio from overlapping streams (muffled).
        self._stream_done: Optional[asyncio.Event] = None
        # Upper bound on how long to wait for one utterance's stream to finish
        # before giving up and freeing the slot for the next utterance.
        self._stream_timeout_s = 30.0

        self.set_model_name(self._model)
        self.set_voice(voice_id)

    def can_generate_metrics(self) -> bool:
        """Whether this service can generate processing metrics."""
        return True

    def language_to_service_language(self, language: Language) -> Optional[str]:
        """Convert a Language enum to a Soniox short ISO language code."""
        return language_to_soniox_language(language)

    async def start(self, frame: StartFrame):
        """Start the service and open the WebSocket connection."""
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close the connection."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close the connection."""
        await super().cancel(frame)
        await self._disconnect()

    async def flush_audio(self):
        """No-op: each utterance is sent complete with text_end=True."""
        return

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Track started state so each utterance brackets Started/Stopped frames."""
        await super().push_frame(frame, direction)
        if isinstance(frame, (TTSStoppedFrame, StartInterruptionFrame)):
            self._started = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Flush on end-of-LLM-response / end frames."""
        await super().process_frame(frame, direction)
        if isinstance(frame, (LLMFullResponseEndFrame, EndFrame)):
            await self.flush_audio()

    async def _update_settings(self, settings: Mapping[str, Any]):
        previous_voice = self._voice_id
        await super()._update_settings(settings)
        if previous_voice != self._voice_id:
            logger.info(f"Switching Soniox TTS voice to: [{self._voice_id}]")

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()

        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

        if self._websocket and not self._keepalive_task:
            self._keepalive_task = self.create_task(self._keepalive_task_handler())

    async def _disconnect(self):
        await super()._disconnect()

        try:
            self._disconnecting = True
            # Release any run_tts still waiting on a stream we're tearing down.
            self._signal_stream_done()

            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=2.0)
                self._receive_task = None

            if self._keepalive_task:
                await self.cancel_task(self._keepalive_task, timeout=2.0)
                self._keepalive_task = None

            await self._disconnect_websocket()
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Soniox TTS disconnect error: {exc}"))
        finally:
            self._started = False
            self._stream_id = None
            self._websocket = None
            self._disconnecting = False

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            # Auth and session config live in the JSON config message, not the URL.
            self._websocket = await websocket_connect(self._url)
            logger.debug(f"Connected to Soniox TTS WebSocket [{self._model}]")
            await self._call_event_handler("on_connected")
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Error connecting to Soniox TTS WebSocket: {exc}"))
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{exc}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Soniox TTS WebSocket close error: {exc}"))
        finally:
            self._started = False
            self._stream_id = None
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("WebSocket not connected")

    async def _keepalive_task_handler(self):
        while True:
            await asyncio.sleep(20)
            await self._send_keepalive()

    async def _send_keepalive(self):
        if self._disconnecting:
            return
        if self._websocket and self._websocket.state is State.OPEN:
            await self._websocket.ping()

    def _build_config_message(self, stream_id: str) -> str:
        config = {
            "api_key": self._api_key,
            "model": self._model,
            "voice": self._voice_id,
            "language": self._settings.get("language") or "en",
            "audio_format": self._audio_format,
            "sample_rate": self.sample_rate,
            "stream_id": stream_id,
        }
        return json.dumps(config)

    def _signal_stream_done(self):
        """Unblock run_tts: the current stream has finished (or errored)."""
        if self._stream_done is not None:
            self._stream_done.set()

    async def _receive_messages(self):
        async for message in self._get_websocket():
            if not isinstance(message, str):
                continue

            payload = json.loads(message)

            audio_b64 = payload.get("audio")
            if audio_b64:
                await self.stop_ttfb_metrics()
                audio = base64.b64decode(audio_b64)
                await self.push_frame(TTSAudioRawFrame(audio, self.sample_rate, 1))
                continue

            if payload.get("error_code"):
                error_message = (
                    f"Soniox TTS error {payload.get('error_code')} "
                    f"({payload.get('error_type')}): {payload.get('error_message')} "
                    f"[stream_id={payload.get('stream_id')}]"
                )
                logger.error(error_message)
                self._stream_id = None
                self._signal_stream_done()
                await self.push_error(ErrorFrame(error=error_message))
                await self.push_frame(TTSStoppedFrame())
                continue

            if payload.get("terminated"):
                # Stream complete (after audio_end). Free the stream so we never
                # cancel/reference a terminated stream_id later.
                logger.debug(f"Soniox TTS stream terminated [stream_id={payload.get('stream_id')}]")
                if payload.get("stream_id") == self._stream_id:
                    self._stream_id = None
                self._signal_stream_done()
                await self.push_frame(TTSStoppedFrame())
                continue

            # Any other message (e.g. audio_end without audio) — log for visibility.
            logger.debug(f"Soniox TTS message: {payload}")

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Synthesize speech for one utterance as its own Soniox stream."""
        logger.debug(f"Generating Soniox TTS [{self._model}]: [{text}]")

        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()

            try:
                if not self._started:
                    await self.start_ttfb_metrics()
                    yield TTSStartedFrame()
                    self._started = True

                # Each utterance is its own stream: send config, then text+text_end.
                self._stream_id = uuid.uuid4().hex
                self._stream_done = asyncio.Event()
                config_msg = self._build_config_message(self._stream_id)
                logger.info(
                    f"Soniox TTS start: {dict(json.loads(config_msg), api_key='***')}"
                )
                await self._get_websocket().send(config_msg)
                await self._get_websocket().send(
                    json.dumps({"text": text, "text_end": True, "stream_id": self._stream_id})
                )
                logger.debug(f"Soniox TTS text sent [stream_id={self._stream_id}]: {text!r}")
                await self.start_tts_usage_metrics(text)
            except Exception as exc:  # pylint: disable=broad-except
                self._started = False
                yield ErrorFrame(error=f"Soniox TTS error occurred: {exc}")
                yield TTSStoppedFrame()
                await self._disconnect()
                await self._connect()
                return

            # Wait for this stream to terminate before returning. Returning early
            # would let the next sentence open a second concurrent Soniox stream,
            # which exceeds the org concurrency limit (429) and interleaves audio
            # from overlapping streams (muffled playback). The receive task drives
            # audio frames independently, so this only serializes stream creation.
            try:
                await asyncio.wait_for(
                    self._stream_done.wait(), timeout=self._stream_timeout_s
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"Soniox TTS stream did not terminate within "
                    f"{self._stream_timeout_s}s [stream_id={self._stream_id}]"
                )
                self._stream_id = None

            yield None
        except Exception as exc:  # pylint: disable=broad-except
            self._started = False
            yield ErrorFrame(error=f"Soniox TTS error occurred: {exc}")

    async def _handle_interruption(self, frame: StartInterruptionFrame, direction: FrameDirection):
        # Cancel the active stream before the base class reconnects (if speaking).
        # Clear _stream_id afterward so we never cancel a stream twice (which
        # Soniox rejects with "Stream not found").
        if self._stream_id and self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(
                    json.dumps({"stream_id": self._stream_id, "cancel": True})
                )
            except Exception as exc:  # pylint: disable=broad-except
                logger.debug(f"Soniox TTS cancel send failed: {exc}")
        self._stream_id = None
        # Release any run_tts waiting on the cancelled stream.
        self._signal_stream_done()
        await super()._handle_interruption(frame, direction)
