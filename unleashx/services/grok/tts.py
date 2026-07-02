"""Grok (xAI) HTTP text-to-speech service."""
# --- Streaming WebSocket-based Grok TTS implementation ---
import asyncio
import base64
import json
import websockets
import io
import wave
from typing import AsyncGenerator, Optional

import aiohttp
from loguru import logger
from pydantic import BaseModel, Field

from unleashx.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame
from unleashx.services.tts_service import TTSService
from unleashx.utils.tracing.service_decorators import traced_tts




class GrokTTSService(TTSService):
    """Streaming Text-to-Speech service using Grok's xAI WebSocket API."""

    class InputParams(BaseModel):
        speed: Optional[float] = Field(default=None, ge=0.25, le=4.0)
        language: str = "en"
        codec: str = "pcm"
        bit_rate: Optional[int] = None
        optimize_streaming_latency: Optional[int] = None
        text_normalization: Optional[bool] = None

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "grok",
        voice_id: str = "eve",
        base_url: str = "wss://api.x.ai/v1/tts",
        sample_rate: Optional[int] = 16000,
        timeout_seconds: float = 30.0,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        params = params or GrokTTSService.InputParams()
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._settings = params
        self.set_model_name(model_name)
        self.set_voice(voice_id)

    def set_model_name(self, model_name: str):
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return getattr(self, "_model_name", "")

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Streaming Grok TTS [{text}]")
        # Build query params per xAI docs
        params = {
            "language": self._settings.language,
            "voice": self._voice_id,
            "codec": self._settings.codec,
            "sample_rate": str(self.sample_rate),
        }
        if self._settings.bit_rate:
            params["bit_rate"] = str(self._settings.bit_rate)
        if self._settings.optimize_streaming_latency is not None:
            params["optimize_streaming_latency"] = str(self._settings.optimize_streaming_latency)
        if self._settings.text_normalization is not None:
            params["text_normalization"] = str(self._settings.text_normalization).lower()
        # Compose URL without Authorization query parameter
        query = "&".join(f"{k}={v}" for k, v in params.items())
        ws_url = f"{self._base_url}?{query}"

        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)
            yield TTSStartedFrame()

            # Pass Authorization header during WebSocket handshake
            async with websockets.connect(ws_url, ping_interval=None, additional_headers=[("Authorization", f"Bearer {self._api_key}")]) as ws:
                # Send text.delta (official protocol: field is 'delta')
                await ws.send(json.dumps({"type": "text.delta", "delta": text}))
                # Send text.done
                await ws.send(json.dumps({"type": "text.done"}))

                while True:
                    msg = await ws.recv()
                    data = json.loads(msg)
                    msg_type = data.get("type")
                    if msg_type == "audio.delta":
                        chunk = base64.b64decode(data["delta"])
                        yield TTSAudioRawFrame(
                            audio=chunk,
                            sample_rate=self.sample_rate,
                            num_channels=1,
                        )
                    elif msg_type == "audio.done":
                        break
                    elif msg_type == "error":
                        yield ErrorFrame(error=f"Grok TTS error: {data.get('message')}")
                        break

            await self.stop_ttfb_metrics()

        except Exception as exc:
            yield ErrorFrame(error=f"Error streaming Grok TTS: {exc}")
        finally:
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()
