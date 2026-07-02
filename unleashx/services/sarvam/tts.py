"""Sarvam AI text-to-speech service implementations."""

import asyncio
import base64
import json
from typing import Any, AsyncGenerator, Mapping, Optional

import aiohttp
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
from unleashx.services.sarvam._sdk import sdk_headers
from unleashx.services.tts_service import InterruptibleTTSService, TTSService
from unleashx.transcriptions.language import Language
from unleashx.utils.tracing.service_decorators import traced_tts

try:
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Sarvam, you need to `pip install unleashx-ai[sarvam]`.")
    raise Exception(f"Missing module: {e}")


def language_to_sarvam_language(language: Language) -> Optional[str]:
    """Convert Language enum to Sarvam language codes."""
    sarvam_map = {
        "bn": "bn-IN",
        "bn-IN": "bn-IN",
        "en": "en-IN",
        "en-IN": "en-IN",
        "gu": "gu-IN",
        "gu-IN": "gu-IN",
        "hi": "hi-IN",
        "hi-IN": "hi-IN",
        "kn": "kn-IN",
        "kn-IN": "kn-IN",
        "ml": "ml-IN",
        "ml-IN": "ml-IN",
        "mr": "mr-IN",
        "mr-IN": "mr-IN",
        "or": "od-IN",
        "or-IN": "od-IN",
        "pa": "pa-IN",
        "pa-IN": "pa-IN",
        "ta": "ta-IN",
        "ta-IN": "ta-IN",
        "te": "te-IN",
        "te-IN": "te-IN",
    }

    lang_str = str(language.value) if isinstance(language, Language) else str(language)
    if lang_str in sarvam_map:
        return sarvam_map[lang_str]
    base_code = lang_str.split("-")[0].lower()
    return sarvam_map.get(base_code)


class SarvamHttpTTSService(TTSService):
    """Text-to-Speech service using Sarvam AI's HTTP API."""

    class InputParams(BaseModel):
        """Input parameters for Sarvam HTTP TTS."""

        language: Optional[Language] = Language.EN
        pitch: Optional[float] = Field(default=0.0, ge=-0.75, le=0.75)
        pace: Optional[float] = Field(default=1.0, ge=0.3, le=3.0)
        loudness: Optional[float] = Field(default=1.0, ge=0.1, le=3.0)
        enable_preprocessing: Optional[bool] = False
        temperature: Optional[float] = Field(
            default=0.6,
            ge=0.01,
            le=1.0,
            description="Randomness for bulbul v3 beta/v3.",
        )

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: Optional[aiohttp.ClientSession] = None,
        voice_id: str = "anushka",
        model: str = "bulbul:v2",
        base_url: str = "https://api.sarvam.ai",
        sample_rate: Optional[int] = None,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)

        params = params or SarvamHttpTTSService.InputParams()

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = aiohttp_session
        self._session_owned = aiohttp_session is None

        self._settings = {
            "language": language_to_sarvam_language(params.language) if params.language else "en-IN",
            "enable_preprocessing": params.enable_preprocessing,
        }

        if model in ("bulbul:v3-beta", "bulbul:v3"):
            self._settings.update(
                {
                    "temperature": getattr(params, "temperature", 0.6),
                    "model": model,
                }
            )
        else:
            self._settings.update(
                {
                    "pitch": params.pitch,
                    "pace": params.pace,
                    "loudness": params.loudness,
                    "model": model,
                }
            )

        self.set_model_name(model)
        self.set_voice(voice_id)

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._settings["sample_rate"] = self.sample_rate

    def language_to_service_language(self, language: Language) -> Optional[str]:
        return language_to_sarvam_language(language)

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session:
            return self._session
        self._session = aiohttp.ClientSession()
        self._session_owned = True
        return self._session

    async def _close_session(self):
        if self._session and self._session_owned:
            await self._session.close()
            self._session = None
            self._session_owned = False

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating Sarvam HTTP TTS [{text}]")

        session = await self._ensure_session()

        try:
            await self.start_ttfb_metrics()

            payload = {
                "text": text,
                "target_language_code": self._settings["language"],
                "speaker": self._voice_id,
                "sample_rate": self.sample_rate,
                "enable_preprocessing": self._settings["enable_preprocessing"],
                "model": self._model_name,
            }

            if self._settings.get("pitch") is not None:
                payload["pitch"] = self._settings["pitch"]
            if self._settings.get("pace") is not None:
                payload["pace"] = self._settings["pace"]
            if self._settings.get("loudness") is not None:
                payload["loudness"] = self._settings["loudness"]
            if self._settings.get("temperature") is not None:
                payload["temperature"] = self._settings["temperature"]

            headers = {
                "api-subscription-key": self._api_key,
                "Content-Type": "application/json",
                **sdk_headers(),
            }

            url = f"{self._base_url}/text-to-speech"

            yield TTSStartedFrame()

            async with session.post(url, json=payload, headers=headers) as response:
                if response.status != 200:
                    error_text = await response.text()
                    yield ErrorFrame(error=f"Sarvam API error: {error_text}")
                    return

                response_data = await response.json()

            await self.start_tts_usage_metrics(text)

            audios = response_data.get("audios", [])
            if not audios:
                yield ErrorFrame(error="No audio data received from Sarvam")
                return

            audio_data = base64.b64decode(audios[0])

            if audio_data.startswith(b"RIFF"):
                audio_data = audio_data[44:]

            frame = TTSAudioRawFrame(
                audio=audio_data,
                sample_rate=self.sample_rate,
                num_channels=1,
            )

            yield frame

        except Exception as exc:  # pylint: disable=broad-except
            yield ErrorFrame(error=f"Error generating Sarvam TTS: {exc}")
        finally:
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()
            if self._session_owned:
                await self._close_session()


class SarvamTTSService(InterruptibleTTSService):
    """WebSocket-based Sarvam streaming TTS service."""

    class InputParams(BaseModel):
        """Configuration parameters for Sarvam streaming TTS."""

        pitch: Optional[float] = Field(default=0.0, ge=-0.75, le=0.75)
        pace: Optional[float] = Field(default=1.0, ge=0.3, le=3.0)
        loudness: Optional[float] = Field(default=1.0, ge=0.1, le=3.0)
        enable_preprocessing: Optional[bool] = False
        min_buffer_size: Optional[int] = 50
        max_chunk_length: Optional[int] = 200
        output_audio_codec: Optional[str] = "linear16"
        output_audio_bitrate: Optional[str] = "128k"
        language: Optional[Language] = Language.EN
        temperature: Optional[float] = Field(
            default=0.6,
            ge=0.01,
            le=1.0,
            description="Randomness for bulbul v3 beta/v3.",
        )

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "bulbul:v2",
        voice_id: str = "anushka",
        url: str = "wss://api.sarvam.ai/text-to-speech/ws",
        aggregate_sentences: Optional[bool] = True,
        sample_rate: Optional[int] = None,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        super().__init__(
            aggregate_sentences=aggregate_sentences,
            push_text_frames=True,
            pause_frame_processing=True,
            push_stop_frames=True,
            sample_rate=sample_rate,
            **kwargs,
        )
        params = params or SarvamTTSService.InputParams()

        self._websocket_url = f"{url}?model={model}"
        self._api_key = api_key
        self.set_model_name(model)
        self.set_voice(voice_id)

        self._settings = {
            "target_language_code": (
                language_to_sarvam_language(params.language) if params.language else "en-IN"
            ),
            "speaker": voice_id,
            "speech_sample_rate": 0,
            "enable_preprocessing": params.enable_preprocessing,
            "min_buffer_size": params.min_buffer_size,
            "max_chunk_length": params.max_chunk_length,
            "output_audio_codec": params.output_audio_codec,
            "output_audio_bitrate": params.output_audio_bitrate,
        }

        if model in ("bulbul:v3-beta", "bulbul:v3"):
            self._settings.update(
                {
                    "temperature": getattr(params, "temperature", 0.6),
                    "model": model,
                }
            )
        else:
            self._settings.update(
                {
                    "pitch": params.pitch,
                    "pace": params.pace,
                    "loudness": params.loudness,
                    "model": model,
                }
            )

        self._started = False
        self._receive_task = None
        self._keepalive_task = None
        self._disconnecting = False

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> Optional[str]:
        return language_to_sarvam_language(language)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._settings["speech_sample_rate"] = self.sample_rate
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def flush_audio(self):
        if self._websocket:
            msg = {"type": "flush"}
            await self._websocket.send(json.dumps(msg))

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        await super().push_frame(frame, direction)
        if isinstance(frame, (TTSStoppedFrame, StartInterruptionFrame)):
            self._started = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (LLMFullResponseEndFrame, EndFrame)):
            await self.flush_audio()

    async def _update_settings(self, settings: Mapping[str, Any]):
        prev_voice = self._voice_id
        await super()._update_settings(settings)
        if not prev_voice == self._voice_id:
            logger.info(f"Switching Sarvam TTS voice to: [{self._voice_id}]")
            await self._send_config()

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
            await self.push_error(ErrorFrame(error=f"Sarvam disconnect error: {exc}"))
        finally:
            self._started = False
            self._websocket = None
            self._disconnecting = False

    async def _connect_websocket(self):
        headers = {
            "api-subscription-key": self._api_key,
            **sdk_headers(),
        }

        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            # websockets library uses additional_headers
            self._websocket = await websocket_connect(
                self._websocket_url,
                additional_headers=headers,
            )
            logger.debug("Connected to Sarvam TTS Websocket")
            await self._send_config()

            await self._call_event_handler("on_connected")
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(
                ErrorFrame(error=f"Error connecting to Sarvam TTS Websocket: {exc}")
            )
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{exc}")

    async def _send_config(self):
        if not self._websocket:
            raise Exception("WebSocket not connected")
        self._settings["speaker"] = self._voice_id
        config_message = {"type": "config", "data": self._settings}

        try:
            await self._websocket.send(json.dumps(config_message))
            logger.debug("Sarvam configuration sent successfully")
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Sarvam send config error: {exc}"))
            raise

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()

            if self._websocket:
                await self._websocket.close()
        except Exception as exc:  # pylint: disable=broad-except
            await self.push_error(ErrorFrame(error=f"Sarvam websocket close error: {exc}"))
        finally:
            self._started = False
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def _receive_messages(self):
        async for message in self._get_websocket():
            if isinstance(message, str):
                msg = json.loads(message)
                if msg.get("type") == "audio":
                    await self.stop_ttfb_metrics()
                    audio = base64.b64decode(msg["data"]["audio"])
                    frame = TTSAudioRawFrame(audio, self.sample_rate, 1)
                    await self.push_frame(frame)
                elif msg.get("type") == "error":
                    error_msg = msg["data"]["message"]
                    await self.push_error(ErrorFrame(error=f"TTS Error: {error_msg}"))
                    await self.push_frame(ErrorFrame(error=f"TTS Error: {error_msg}"))

    async def _keepalive_task_handler(self):
        KEEPALIVE_SLEEP = 20
        while True:
            await asyncio.sleep(KEEPALIVE_SLEEP)
            await self._send_keepalive()

    async def _send_keepalive(self):
        if self._disconnecting:
            return

        if self._websocket and self._websocket.state == State.OPEN:
            msg = {"type": "ping"}
            await self._websocket.send(json.dumps(msg))

    async def _send_text(self, text: str):
        if self._disconnecting:
            logger.warning("Sarvam service is disconnecting, ignoring text send")
            return

        if self._websocket and self._websocket.state == State.OPEN:
            msg = {"type": "text", "data": {"text": text}}
            await self._websocket.send(json.dumps(msg))
        else:
            logger.warning("Sarvam WebSocket not ready, cannot send text")

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"Generating Sarvam TTS: [{text}]")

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
            except Exception as exc:  # pylint: disable=broad-except
                yield ErrorFrame(error=f"Unknown error occurred: {exc}")
                yield TTSStoppedFrame()
                await self._disconnect()
                await self._connect()
                return
            yield None
        except Exception as exc:  # pylint: disable=broad-except
            yield ErrorFrame(error=f"Unknown error occurred: {exc}")
