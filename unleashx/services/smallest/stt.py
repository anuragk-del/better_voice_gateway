
"""Smallest AI Pulse speech-to-text service implementation.

This module provides a WebSocket-based STT service that integrates with
Smallest AI's Pulse real-time transcription API.
"""

import asyncio
import json
import os
from typing import AsyncGenerator, Optional
from urllib.parse import urlencode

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
    logger.error('In order to use Smallest STT, you need to `pip install "unleashx-ai[smallest]"`.')
    raise Exception(f"Missing module: {e}")


class SmallestPulseSTTService(STTService):
    """Speech-to-text service using Smallest AI Pulse WebSocket API."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: Optional[str] = None,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        encoding: str = "linear16",
        chunk_size_bytes: Optional[int] = None,
        model_name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)

        self._api_key = api_key
        env_base_url = os.getenv("SMALLEST_STT_BASE_URL", "")
        self._base_url = (base_url or env_base_url).strip()
        if not self._base_url:
            raise ValueError("Smallest STT base_url is required (SMALLEST_STT_BASE_URL env)")
        self._language = language
        self._encoding = encoding
        self._chunk_size_bytes = chunk_size_bytes
        self._model_name = model_name or "pulse"

        self._connection = None
        self._receiver_task = None
        self._audio_buffer = bytearray()
        self._session_id = None
        self._bytes_sent = 0

        self.set_model_name(self._model_name)

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._chunk_size_bytes is None:
            self._chunk_size_bytes = self._resolve_chunk_size(self.sample_rate)

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect(send_close=True)

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect(send_close=True)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not self._connection or self._connection.state is State.CLOSED:
            await self._connect()

        self._audio_buffer.extend(audio)
        while len(self._audio_buffer) >= self._chunk_size_bytes:
            chunk = bytes(self._audio_buffer[: self._chunk_size_bytes])
            self._audio_buffer = self._audio_buffer[self._chunk_size_bytes :]
            try:
                await self._connection.send(chunk)
                self._bytes_sent += len(chunk)
                if self._bytes_sent % (self._chunk_size_bytes * 50) == 0:
                    logger.debug("Smallest STT sent audio")
            except websockets.exceptions.ConnectionClosed as exc:
                logger.warning(f"Smallest STT send failed; reconnecting: {exc}")
                self._audio_buffer = bytearray(chunk) + self._audio_buffer
                await self._reconnect()
                break

        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            await self.start_metrics()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._send_finalize()

    async def start_metrics(self):
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()

    async def _report_usage(self):
        """Report cumulative processed-audio duration for cost/usage metrics.

        Derived from bytes sent (16-bit PCM mono => 2 bytes/sample), cumulative
        across reconnects. The cost tracker keeps the max reported value, so
        emitting the running total repeatedly is safe.
        """
        if self.sample_rate and self._bytes_sent > 0:
            try:
                await self.start_stt_usage_metrics(self._bytes_sent / (self.sample_rate * 2))
            except Exception as e:
                logger.debug(f"Smallest STT failed to emit usage metric: {e}")

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _connect(self):
        ws_url = self._build_ws_url()
        headers = {"Authorization": f"Bearer {self._api_key}"}

        try:
            self._connection = await websocket_connect(ws_url, additional_headers=headers)
            if self._receiver_task is None or self._receiver_task.done():
                self._receiver_task = self.create_task(self._receive_messages())
            logger.debug(
                "Connected to Smallest Pulse STT: "
                f"url={ws_url}, chunk_size={self._chunk_size_bytes}"
            )
        except Exception as e:
            logger.error(f"{self}: unable to connect to Smallest Pulse STT: {e}")
            raise

    @staticmethod
    def _resolve_chunk_size(sample_rate: int) -> int:
        # Target ~50ms chunks for faster first audio on 8kHz telephony streams.
        chunk_bytes = int(sample_rate * 0.05 * 2)
        return max(320, min(4096, chunk_bytes))

    async def _reconnect(self):
        await self._disconnect(send_close=False)
        await self._connect()

    def _build_ws_url(self) -> str:
        params = {
            "encoding": self._encoding,
            "sample_rate": str(self.sample_rate),
        }

        language = self._normalize_language(self._language)
        if language:
            params["language"] = language

        return f"{self._base_url}?{urlencode(params)}"

    async def _receive_messages(self):
        try:
            while True:
                if not self._connection or self._connection.state is State.CLOSED:
                    break

                message = await self._connection.recv()
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"Smallest STT received non-JSON message: {message}")
                    continue

                await self._process_response(data)
        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed as e:
            logger.debug(f"Smallest STT WebSocket closed: {e}")
            self._connection = None
        except Exception as e:
            logger.error(f"Error in Smallest STT message receiver: {e}")

    async def _process_response(self, data: dict):
        transcript = (data.get("transcript") or "").strip()
        is_final = bool(data.get("is_final"))
        is_last = bool(data.get("is_last"))

        if data.get("session_id") and self._session_id != data.get("session_id"):
            self._session_id = data.get("session_id")
            logger.debug(f"Smallest STT session id: {self._session_id}")

        language = None
        if data.get("language"):
            try:
                language = Language(data["language"])
            except Exception:
                language = data["language"]

        if not transcript:
            return

        await self.stop_ttfb_metrics()
        if is_final or is_last:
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
            await self.stop_processing_metrics()
            await self._report_usage()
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

    async def _send_finalize(self):
        if not self._connection or self._connection.state is State.CLOSED:
            return
        try:
            await self._connection.send(json.dumps({"type": "finalize"}))
        except Exception as e:
            logger.debug(f"Smallest STT finalize failed: {e}")

    async def _disconnect(self, *, send_close: bool):
        if self._receiver_task:
            self._receiver_task.cancel()
            try:
                await self._receiver_task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.exception(f"Unexpected exception while cancelling task: {e}")
            self._receiver_task = None

        # Report cumulative duration (cost tracker keeps the max), covering both
        # the normal close and the already-closed early-return path below.
        await self._report_usage()

        if not self._connection or self._connection.state is State.CLOSED:
            self._connection = None
            return

        try:
            if len(self._audio_buffer) > 0:
                await self._connection.send(bytes(self._audio_buffer))
                self._bytes_sent += len(self._audio_buffer)
                self._audio_buffer.clear()

            if send_close:
                await self._connection.send(json.dumps({"type": "close_stream"}))
        except Exception as e:
            logger.debug(f"Smallest STT disconnect flush failed: {e}")
        finally:
            await self._connection.close()
            self._connection = None

    @staticmethod
    def _normalize_language(language: Optional[str]) -> Optional[str]:
        if not language:
            return None
        if isinstance(language, Language):
            return language.value

        normalized = str(language).strip().lower()
        if normalized in ("auto", "auto-detect", "auto_detect", "auto detect"):
            return None
        if normalized == "english":
            return "en"
        if normalized == "hindi":
            return "hi"

        return str(language)
