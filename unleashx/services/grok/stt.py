"""xAI Grok streaming speech-to-text service implementation."""

import asyncio
import json
from typing import AsyncGenerator, Optional
from urllib.parse import urlencode

from loguru import logger

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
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
    from websockets.exceptions import InvalidStatus
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Grok STT, you need to `pip install "websockets"`.')
    raise Exception(f"Missing module: {e}")


class GrokSTTService(STTService):
    """Speech-to-text service using xAI STT streaming WebSocket API."""

    def __init__(
        self,
        *,
        api_key: str,
        sample_rate: Optional[int] = None,
        model_name: str = "grok-voice-fast-1.0",
        language: Optional[str] = None,
        base_url: str = "wss://api.x.ai/v1/stt",
        encoding: str = "pcm",
        interim_results: bool = True,
        endpointing: int = 10,
        diarize: bool = False,
        multichannel: bool = False,
        channels: int = 1,
        chunk_size_bytes: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)

        self._api_key = api_key
        self._base_url = base_url
        self._encoding = encoding
        self._interim_results = interim_results
        self._endpointing = endpointing
        self._language = language
        self._diarize = diarize
        self._multichannel = multichannel
        self._channels = channels
        self._chunk_size_bytes = chunk_size_bytes

        self._websocket = None
        self._receiver_task = None
        self._ready_event = asyncio.Event()
        self._transcript_done_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._audio_buffer = bytearray()
        self._audio_done_sent = False
        self._last_final_text = ""

        self.set_model_name(model_name)

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._chunk_size_bytes is None:
            self._chunk_size_bytes = self._resolve_chunk_size(self.sample_rate, self._channels)

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._finish_utterance()
        await self._disconnect(send_close=False)

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect(send_close=False)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._finish_utterance()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not self._websocket or self._websocket.state is State.CLOSED:
            await self._connect()

        self._audio_buffer.extend(audio)

        while len(self._audio_buffer) >= self._chunk_size_bytes:
            chunk = bytes(self._audio_buffer[: self._chunk_size_bytes])
            self._audio_buffer = self._audio_buffer[self._chunk_size_bytes :]
            await self._send_audio_chunk(chunk)

        yield None

    @staticmethod
    def _resolve_chunk_size(sample_rate: int, channels: int) -> int:
        # Target ~100ms chunks as recommended by xAI STT streaming docs.
        chunk_bytes = int(sample_rate * 0.1 * 2 * channels)
        return max(320, min(8192, chunk_bytes))

    def _build_ws_url(
        self,
        *,
        include_language: bool = True,
        include_endpointing: bool = True,
    ) -> str:
        params = {
            "sample_rate": str(self.sample_rate),
            "encoding": self._encoding,
            "interim_results": str(self._interim_results).lower(),
        }

        if include_endpointing:
            params["endpointing"] = str(self._endpointing)

        if include_language and self._language:
            params["language"] = self._language
        if self._diarize:
            params["diarize"] = "true"
        if self._multichannel:
            params["multichannel"] = "true"
            params["channels"] = str(max(2, self._channels))

        return f"{self._base_url}?{urlencode(params)}"

    async def _connect(self):
        headers = {"Authorization": f"Bearer {self._api_key}"}

        self._ready_event.clear()
        self._transcript_done_event.clear()
        self._audio_done_sent = False

        # Some deployments reject optional query params. Try progressively simpler handshakes.
        candidate_urls = [
            self._build_ws_url(include_language=True, include_endpointing=True),
            self._build_ws_url(include_language=False, include_endpointing=True),
            self._build_ws_url(include_language=False, include_endpointing=False),
            self._base_url,
        ]

        last_exc = None
        last_status = "unknown"
        last_reason = ""
        attempted_urls = []
        for idx, ws_url in enumerate(candidate_urls, start=1):
            attempted_urls.append(ws_url)
            try:
                self._websocket = await websocket_connect(ws_url, additional_headers=headers)
                self._receiver_task = self.create_task(self._receive_messages())
                logger.debug(f"Connected to Grok STT streaming WebSocket: {ws_url}")
                if idx > 1:
                    logger.warning(
                        f"Grok STT connected using fallback handshake variant #{idx}"
                    )
                return
            except InvalidStatus as e:
                response = getattr(e, "response", None)
                last_status = getattr(response, "status_code", "unknown")
                last_reason = getattr(response, "reason_phrase", "")
                last_exc = e
                continue

        if last_exc:
            logger.error(
                "Grok STT websocket handshake failed after all attempts: "
                f"status={last_status} reason={last_reason} attempted_urls={attempted_urls}"
            )
            raise last_exc

    async def _disconnect(self, *, send_close: bool):
        if self._receiver_task:
            self._receiver_task.cancel()
            try:
                await self._receiver_task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.debug(f"Grok STT receiver cancellation warning: {e}")
            self._receiver_task = None

        if not self._websocket or self._websocket.state is State.CLOSED:
            self._websocket = None
            return

        try:
            if send_close and not self._audio_done_sent:
                await self._websocket.send(json.dumps({"type": "audio.done"}))
                self._audio_done_sent = True
        except Exception as e:
            logger.debug(f"Grok STT close signal warning: {e}")
        finally:
            await self._websocket.close()
            self._websocket = None

    async def _send_audio_chunk(self, chunk: bytes):
        if not chunk:
            return

        async with self._send_lock:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()

            await self._wait_until_ready()

            try:
                await self._websocket.send(chunk)
            except websockets.exceptions.ConnectionClosed as exc:
                logger.warning(f"Grok STT send failed; reconnecting once: {exc}")
                await self._disconnect(send_close=False)
                await self._connect()
                await self._wait_until_ready()
                await self._websocket.send(chunk)

    async def _wait_until_ready(self):
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=5)
        except asyncio.TimeoutError as e:
            raise RuntimeError("Timed out waiting for transcript.created from Grok STT") from e

    async def _receive_messages(self):
        try:
            while self._websocket and self._websocket.state is not State.CLOSED:
                message = await self._websocket.recv()
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"Grok STT received non-JSON message: {message}")
                    continue

                await self._process_response(data)
        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed as e:
            logger.debug(f"Grok STT WebSocket closed: {e}")
        except Exception as e:
            logger.error(f"Error in Grok STT receiver loop: {e}")
            await self.push_error(ErrorFrame(f"Grok STT receive error: {e}"))
        finally:
            self._ready_event.clear()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _process_response(self, data: dict):
        event_type = data.get("type")

        if event_type == "transcript.created":
            self._ready_event.set()
            return

        if event_type == "error":
            message = data.get("message", "Unknown Grok STT error")
            logger.error(f"Grok STT error: {message}")
            await self.push_error(ErrorFrame(message))
            self._transcript_done_event.set()
            return

        if event_type == "transcript.partial":
            transcript = (data.get("text") or "").strip()
            if not transcript:
                return

            is_final = bool(data.get("is_final", False))
            speech_final = bool(data.get("speech_final", False))
            language = data.get("language") or self._language

            await self.stop_ttfb_metrics()

            if is_final:
                await self.push_frame(
                    TranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=data,
                    )
                )
                self._last_final_text = transcript
                await self._handle_transcription(transcript, True, language)
                if speech_final:
                    await self.stop_processing_metrics()
            else:
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=data,
                    )
                )
            return

        if event_type == "transcript.done":
            transcript = (data.get("text") or "").strip()
            language = data.get("language") or self._language

            if transcript and transcript != self._last_final_text:
                await self.push_frame(
                    TranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=data,
                    )
                )
                await self._handle_transcription(transcript, True, language)
                self._last_final_text = transcript

            await self.stop_processing_metrics()
            self._transcript_done_event.set()
            return

    async def _finish_utterance(self):
        if not self._websocket or self._websocket.state is State.CLOSED:
            self._audio_buffer.clear()
            return

        if len(self._audio_buffer) > 0:
            await self._send_audio_chunk(bytes(self._audio_buffer))
            self._audio_buffer.clear()

        if not self._audio_done_sent:
            try:
                await self._websocket.send(json.dumps({"type": "audio.done"}))
                self._audio_done_sent = True
            except Exception as e:
                logger.warning(f"Grok STT audio.done failed: {e}")

        try:
            await asyncio.wait_for(self._transcript_done_event.wait(), timeout=3)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for Grok transcript.done; closing socket")
        finally:
            await self._disconnect(send_close=False)