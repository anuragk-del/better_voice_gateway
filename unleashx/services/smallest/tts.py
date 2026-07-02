"""Smallest AI text-to-speech WebSocket service."""

import asyncio
import base64
import json
from typing import Any, AsyncGenerator, Mapping, Optional

from loguru import logger
from pydantic import BaseModel, Field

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
    logger.error("In order to use Smallest AI, you need to install the websockets package.")
    raise Exception(f"Missing module: {e}")

DEFAULT_SMALLEST_MODEL = "lightning-v3.1"
DEFAULT_SMALLEST_URL = "wss://api.smallest.ai/waves/v1"


def language_to_smallest_language(language: Language | str | None, model: str) -> Optional[str]:
    """Convert repo language values to Smallest language codes."""
    if language is None:
        return None

    language_map = {
        "ar": "ar",
        "bn": "bn",
        "de": "de",
        "en": "en",
        "en-in": "en",
        "en-us": "en",
        "es": "es",
        "fr": "fr",
        "gu": "gu",
        "he": "he",
        "hi": "hi",
        "hi-in": "hi",
        "it": "it",
        "kn": "kn",
        "ml": "ml",
        "mr": "mr",
        "nl": "nl",
        "pl": "pl",
        "ru": "ru",
        "ta": "ta",
        "ta-in": "ta",
        "te": "te",
    }

    raw = str(language.value if isinstance(language, Language) else language).strip().lower()
    candidate = language_map.get(raw)
    if not candidate and "-" in raw:
        candidate = language_map.get(raw.split("-", 1)[0])
    if not candidate:
        return None

    if model == "lightning-v3.1" and candidate not in {"en", "es", "hi", "ta"}:
        logger.warning(
            f"⚠️  Language '{raw}' is not documented for Smallest {model}. Omitting language override."
        )
        return None

    return candidate


class SmallestTTSService(InterruptibleTTSService):
    """WebSocket-based Smallest AI streaming TTS service."""

    class InputParams(BaseModel):
        """Configuration parameters for Smallest streaming TTS."""

        language: Optional[Language | str] = Language.EN
        speed: Optional[float] = Field(default=1.0, ge=0.5, le=2.0)

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_SMALLEST_MODEL,
        voice_id: str = "magnus",
        sample_rate: Optional[int] = None,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        super().__init__(
            aggregate_sentences=True,
            push_text_frames=True,
            push_stop_frames=False,
            pause_frame_processing=True,
            sample_rate=sample_rate,
            **kwargs,
        )

        params = params or SmallestTTSService.InputParams()
        normalized_model = str(model).strip() or DEFAULT_SMALLEST_MODEL
        language = language_to_smallest_language(params.language, normalized_model)

        self._api_key = api_key
        self._url = DEFAULT_SMALLEST_URL
        self._model = normalized_model
        self._websocket_url = f"{self._url}/{self._model}/get_speech/stream"
        self._receive_task = None
        self._keepalive_task = None
        self._disconnecting = False
        self._request_active = False
        self._received_audio_for_request = False
        self._started = False
        self._request_id = 0

        self._settings = {
            "language": language,
            "speed": params.speed,
        }

        self.set_model_name(normalized_model)
        self.set_voice(voice_id)

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> Optional[str]:
        return language_to_smallest_language(language, self._model)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def flush_audio(self):
        # This integration sends complete one-shot requests with continue=False,
        # so there is no provider-side text buffer to flush.
        return

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        await super().push_frame(frame, direction)
        if isinstance(frame, (TTSStoppedFrame, StartInterruptionFrame)):
            self._started = False
            self._request_active = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (LLMFullResponseEndFrame, EndFrame)):
            await self.flush_audio()

    async def _update_settings(self, settings: Mapping[str, Any]):
        previous_voice = self._voice_id
        await super()._update_settings(settings)
        if previous_voice != self._voice_id:
            logger.info(f"Switching Smallest TTS voice to: [{self._voice_id}]")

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

            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=2.0)
                self._receive_task = None

            if self._keepalive_task:
                await self.cancel_task(self._keepalive_task, timeout=2.0)
                self._keepalive_task = None

            await self._disconnect_websocket()
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Smallest disconnect error: {exc}"))
        finally:
            self._started = False
            self._request_active = False
            self._websocket = None
            self._disconnecting = False

    async def _connect_websocket(self):
        headers = {
            "Authorization": f"Bearer {self._api_key}",
        }

        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            self._websocket = await websocket_connect(
                self._websocket_url,
                additional_headers=headers,
            )
            logger.debug(f"Connected to Smallest TTS WebSocket [{self._model}]")
            await self._call_event_handler("on_connected")
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(
                ErrorFrame(error=f"Error connecting to Smallest TTS WebSocket: {exc}")
            )
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{exc}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Smallest WebSocket close error: {exc}"))
        finally:
            self._started = False
            self._request_active = False
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("WebSocket not connected")

    async def _receive_messages(self):
        async for message in self._get_websocket():
            if not isinstance(message, str):
                continue

            payload = json.loads(message)
            status = payload.get("status")

            if status == "chunk":
                audio_b64 = ((payload.get("data") or {}).get("audio"))
                if not audio_b64:
                    continue

                await self.stop_ttfb_metrics()
                self._received_audio_for_request = True
                audio = base64.b64decode(audio_b64)
                await self.push_frame(TTSAudioRawFrame(audio, self.sample_rate, 1))
            elif status == "complete":
                self._request_active = False
                if not self._received_audio_for_request:
                    message = payload.get("message") or payload.get("detail") or "No audio chunks received before completion"
                    await self.push_error(
                        ErrorFrame(
                            error=(
                                f"Smallest TTS completed without audio for model '{self._model}' "
                                f"and voice '{self._voice_id}'. {message}. "
                                "Voice IDs are model-specific on Smallest; verify this voice exists for the selected model."
                            )
                        )
                    )
                await self.push_frame(TTSStoppedFrame())
            elif payload.get("error") or payload.get("message") or payload.get("detail"):
                error_message = payload.get("error") or payload.get("message") or payload.get("detail")
                self._request_active = False
                await self.push_error(ErrorFrame(error=f"Smallest TTS error: {error_message}"))
                await self.push_frame(ErrorFrame(error=f"Smallest TTS error: {error_message}"))
            else:
                logger.warning(f"Smallest TTS received unexpected payload: {payload}")

    async def _keepalive_task_handler(self):
        keepalive_sleep = 20
        while True:
            await asyncio.sleep(keepalive_sleep)
            await self._send_keepalive()

    async def _send_keepalive(self):
        if self._disconnecting:
            return
        if self._websocket and self._websocket.state == State.OPEN:
            await self._websocket.ping()

    def _build_request(self, text: str, *, flush: bool = False, continue_generation: bool = False) -> dict:
        request: dict[str, Any] = {
            "voice_id": self._voice_id,
            "text": text,
        }

        for key in ("language", "speed"):
            value = self._settings.get(key)
            if value is not None:
                request[key] = value

        if self.sample_rate:
            request["sample_rate"] = self.sample_rate

        if flush:
            request["flush"] = True
        if continue_generation:
            request["continue"] = True

        self._request_id += 1
        request["request_id"] = f"smallest-{self._request_id}"
        return request

    async def _send_request(self, text: str, *, flush: bool = False, continue_generation: bool = False):
        if self._disconnecting:
            logger.warning("Smallest service is disconnecting, ignoring request send")
            return
        if not self._websocket or self._websocket.state != State.OPEN:
            raise Exception("Smallest WebSocket not ready")

        request = self._build_request(
            text,
            flush=flush,
            continue_generation=continue_generation,
        )
        await self._websocket.send(json.dumps(request))

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"Generating Smallest TTS [{self._model}]: [{text}]")

        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()

            try:
                if not self._started:
                    await self.start_ttfb_metrics()
                    yield TTSStartedFrame()
                    self._started = True

                self._request_active = True
                self._received_audio_for_request = False
                await self._send_request(text, continue_generation=False)
                await self.start_tts_usage_metrics(text)
            except Exception as exc:  # pylint: disable=broad-except
                self._request_active = False
                self._received_audio_for_request = False
                self._started = False
                yield ErrorFrame(error=f"Unknown Smallest TTS error occurred: {exc}")
                yield TTSStoppedFrame()
                await self._disconnect()
                await self._connect()
                return

            yield None
        except Exception as exc:  # pylint: disable=broad-except
            self._request_active = False
            self._received_audio_for_request = False
            self._started = False
            yield ErrorFrame(error=f"Unknown Smallest TTS error occurred: {exc}")