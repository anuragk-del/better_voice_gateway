"""MiniMax text-to-speech service implementation.

Streaming TTS over MiniMax's T2A v2 WebSocket API.

Docs: https://platform.minimax.io/docs/api-reference/speech-t2a-websocket

The connection uses a small handshake:

    connect -> server sends ``connected_success``
    client sends ``task_start`` -> server replies ``task_started``
    client sends ``task_continue`` (per sentence) -> server streams
        ``task_continued`` events carrying hex-encoded audio until ``is_final``
    client sends ``task_finish`` on shutdown -> server replies ``task_finished``

We request raw ``pcm`` audio (16-bit signed little-endian, mono) directly at the
pipeline's output sample rate, so the hex payload decodes straight into a
``TTSAudioRawFrame`` with no mp3 decoding and no external player (e.g. mpv).
"""

import asyncio
import json
from typing import AsyncGenerator, Optional

from loguru import logger
from pydantic import BaseModel, Field

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    StartInterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.tts_service import InterruptibleTTSService
from unleashx.utils.tracing.service_decorators import traced_tts

try:
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use MiniMax, you need to `pip install websockets`.")
    raise Exception(f"Missing module: {e}")


# Seconds to wait for each handshake reply (connected_success / task_started)
# before giving up so a hung server doesn't block the connect path forever.
_HANDSHAKE_TIMEOUT_S = 10.0


class MinimaxTTSService(InterruptibleTTSService):
    """MiniMax streaming TTS service using the T2A v2 WebSocket API.

    Maintains a single WebSocket session and sends one ``task_continue`` event
    per aggregated sentence. Audio is requested as raw PCM and pushed as
    ``TTSAudioRawFrame`` chunks as they stream back.
    """

    class InputParams(BaseModel):
        """Voice/audio configuration for MiniMax TTS.

        Parameters:
            speed: Speech rate. 0.5 (slowest) to 2.0 (fastest).
            vol: Volume. Greater than 0, up to 10.0.
            pitch: Pitch offset in semitone-like steps, -12 to 12 (0 = default).
            emotion: Optional emotion, e.g. "happy", "sad", "angry", "fearful",
                "disgusted", "surprised", "calm", "neutral".
            language_boost: Optional language hint to improve recognition of a
                specific language/dialect, e.g. "English", "Chinese", "auto".
            english_normalization: Improve number reading in English at a small
                latency cost.
        """

        speed: Optional[float] = Field(default=1.0, ge=0.5, le=2.0)
        vol: Optional[float] = Field(default=1.0, gt=0.0, le=10.0)
        pitch: Optional[int] = Field(default=0, ge=-12, le=12)
        emotion: Optional[str] = None
        language_boost: Optional[str] = None
        english_normalization: Optional[bool] = None

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str = "male-qn-qingse",
        model: str = "speech-02-turbo",
        url: str = "wss://api.minimax.io/ws/v1/t2a_v2",
        sample_rate: Optional[int] = None,
        aggregate_sentences: Optional[bool] = True,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        """Initialize the MiniMax TTS service.

        Args:
            api_key: MiniMax API key (used as a Bearer token).
            voice_id: Voice identifier to synthesize with.
            model: MiniMax speech model, e.g. "speech-02-turbo", "speech-02-hd".
            url: T2A v2 WebSocket endpoint.
            sample_rate: Output sample rate. If None, uses the pipeline default.
            aggregate_sentences: Whether to aggregate text into sentences before
                synthesis.
            params: Voice/audio customization parameters.
            **kwargs: Additional arguments passed to the parent service.
        """
        super().__init__(
            aggregate_sentences=aggregate_sentences,
            push_text_frames=True,
            pause_frame_processing=True,
            sample_rate=sample_rate,
            **kwargs,
        )

        params = params or MinimaxTTSService.InputParams()

        self._api_key = api_key
        self._url = url
        self.set_model_name(model)
        self.set_voice(voice_id)

        self._settings = {
            "speed": params.speed,
            "vol": params.vol,
            "pitch": params.pitch,
            "emotion": params.emotion,
            "language_boost": params.language_boost,
            "english_normalization": params.english_normalization,
        }

        self._started = False
        self._receive_task = None

    def can_generate_metrics(self) -> bool:
        """Whether this service emits processing/TTFB metrics.

        Returns:
            True, MiniMax supports metrics generation.
        """
        return True

    def _build_task_start(self) -> dict:
        """Build the ``task_start`` payload from the current settings."""
        voice_setting = {
            "voice_id": self._voice_id,
            "speed": self._settings["speed"],
            "vol": self._settings["vol"],
            "pitch": self._settings["pitch"],
        }
        if self._settings.get("emotion"):
            voice_setting["emotion"] = self._settings["emotion"]
        if self._settings.get("english_normalization") is not None:
            voice_setting["english_normalization"] = self._settings["english_normalization"]

        msg = {
            "event": "task_start",
            "model": self.model_name,
            "voice_setting": voice_setting,
            # Raw PCM (16-bit signed LE, mono) at the pipeline's output rate so
            # the streamed bytes need no decoding before becoming audio frames.
            "audio_setting": {
                "sample_rate": self.sample_rate,
                "format": "pcm",
                "channel": 1,
            },
        }
        if self._settings.get("language_boost"):
            msg["language_boost"] = self._settings["language_boost"]
        return msg

    async def start(self, frame: StartFrame):
        """Start the service and open the WebSocket session."""
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close the WebSocket session."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close the WebSocket session."""
        await super().cancel(frame)
        await self._disconnect()

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame downstream, resetting started state on stop/interrupt."""
        await super().push_frame(frame, direction)
        if isinstance(frame, (TTSStoppedFrame, StartInterruptionFrame)):
            # Next utterance should emit a fresh TTSStartedFrame.
            self._started = False

    async def _connect(self):
        await self._connect_websocket()

        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            logger.debug("Connecting to MiniMax TTS WebSocket")
            self._websocket = await websocket_connect(
                self._url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )

            # 1. Server acknowledges the connection.
            connected = json.loads(
                await asyncio.wait_for(self._websocket.recv(), _HANDSHAKE_TIMEOUT_S)
            )
            if connected.get("event") != "connected_success":
                raise Exception(f"unexpected connect response: {connected}")

            # 2. Open a synthesis task with our voice/audio settings.
            await self._websocket.send(json.dumps(self._build_task_start()))
            started = json.loads(
                await asyncio.wait_for(self._websocket.recv(), _HANDSHAKE_TIMEOUT_S)
            )
            if started.get("event") != "task_started":
                raise Exception(f"task_start failed: {started}")

            logger.debug("MiniMax TTS task started")
        except Exception as e:
            logger.error(f"{self} initialization error: {e}")
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()

            if self._websocket and self._websocket.state is State.OPEN:
                logger.debug("Disconnecting from MiniMax TTS")
                try:
                    await self._websocket.send(json.dumps({"event": "task_finish"}))
                except Exception:
                    pass
                await self._websocket.close()
        except Exception as e:
            logger.error(f"{self} error closing websocket: {e}")
        finally:
            self._started = False
            self._websocket = None

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def _send_text(self, text: str):
        if self._websocket and self._websocket.state is State.OPEN:
            await self._websocket.send(json.dumps({"event": "task_continue", "text": text}))
        else:
            logger.warning("MiniMax WebSocket not ready, cannot send text")

    async def _receive_messages(self):
        async for message in self._get_websocket():
            if not isinstance(message, str):
                continue

            msg = json.loads(message)
            event = msg.get("event")

            if event == "task_continued":
                audio_hex = (msg.get("data") or {}).get("audio")
                if audio_hex:
                    await self.stop_ttfb_metrics()
                    frame = TTSAudioRawFrame(
                        audio=bytes.fromhex(audio_hex),
                        sample_rate=self.sample_rate,
                        num_channels=1,
                    )
                    await self.push_frame(frame)
                # A finished chunk marks the end of this sentence's audio.
                if msg.get("is_final"):
                    await self.stop_ttfb_metrics()
                    await self.push_frame(TTSStoppedFrame())
            elif event == "task_failed":
                base_resp = msg.get("base_resp") or {}
                error_msg = base_resp.get("status_msg") or "unknown error"
                logger.error(f"{self} task failed: {msg}")
                await self.stop_all_metrics()
                await self.push_frame(TTSStoppedFrame())
                await self.push_error(ErrorFrame(error=f"MiniMax TTS error: {error_msg}"))

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using MiniMax's streaming WebSocket API.

        Args:
            text: The text to synthesize into speech.

        Yields:
            Frame: Audio frames containing the synthesized speech.
        """
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()

            try:
                if not self._started:
                    await self.start_ttfb_metrics()
                    yield TTSStartedFrame()
                    self._started = True

                await self._send_text(text)
                await self.start_tts_usage_metrics(text)
            except Exception as e:
                logger.error(f"{self} error sending message: {e}")
                yield TTSStoppedFrame()
                await self._disconnect()
                await self._connect()
                return

            yield None
        except Exception as e:
            logger.error(f"{self} exception: {e}")
