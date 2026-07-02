#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Google Gemini streaming Text-to-Speech service.

This module provides :class:`GeminiLiveTTSService`, which streams audio over the
Gemini **Live API** WebSocket (https://ai.google.dev/gemini-api/docs/live) via
the ``google-genai`` SDK (API key auth). Unlike
:mod:`unleashx.services.google.tts` (Google *Cloud* Text-to-Speech), it talks to
the Gemini API directly.

It uses live/dialogue models (e.g. ``gemini-3.1-flash-live-preview``) for lowest
latency — audio is emitted as it is generated, not after the full clip. Because
live models are conversational, a strict "read verbatim" system instruction is
used to keep them from paraphrasing the input.

Output is 24 kHz, 16-bit, mono PCM, resampled to the pipeline's output sample
rate before being pushed downstream.
"""

import os
from typing import AsyncGenerator, Optional

from loguru import logger
from pydantic import BaseModel

from unleashx.audio.utils import create_stream_resampler
from unleashx.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from unleashx.services.tts_service import TTSService
from unleashx.utils.tracing.service_decorators import traced_tts

try:
    from google import genai
    from google.genai import types
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "In order to use Google Gemini TTS, you need to `pip install google-genai`. "
        "Also set the `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) environment variable."
    )
    raise Exception(f"Missing module: {e}")


__all__ = ["GeminiLiveTTSService", "GEMINI_TTS_VOICES"]


# Gemini TTS always returns 24 kHz, 16-bit, mono PCM regardless of the requested
# output rate, so we resample from this fixed rate to the pipeline's rate.
GEMINI_TTS_SAMPLE_RATE = 24000

# Default Live API model used by GeminiLiveTTSService. Must be a "live" model;
# the dedicated *-tts models do NOT work with the Live API. Served on v1alpha
# (see the client's http_options below). Use the Gemini Developer API model
# name, NOT the Vertex name (e.g. "gemini-2.5-flash-live-preview" is
# Vertex-only and 1008s here).
GEMINI_LIVE_DEFAULT_MODEL = "gemini-3.1-flash-live-preview"

# System instruction that turns a conversational live model into a verbatim TTS
# engine. Live models are built to respond, so without this they may paraphrase.
GEMINI_LIVE_VERBATIM_INSTRUCTION = (
    "You are a text-to-speech engine. Read the user's message aloud exactly as "
    "written, word for word. Do not answer, reply, translate, summarize, explain, "
    "or add or remove any words. Speak only the provided text and nothing else."
)

# Prebuilt voices available for Gemini TTS. See:
# https://ai.google.dev/gemini-api/docs/speech-generation#voices
GEMINI_TTS_VOICES = (
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede",
    "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)


class GeminiLiveTTSService(TTSService):
    """Streaming Gemini text-to-speech over the Live API (WebSocket).

    Opens a Gemini Live API session (``client.aio.live.connect``) per utterance,
    sends the text as a turn, and streams the audio out as it is generated —
    lowest latency of the two Gemini variants.

    Live models are conversational, not verbatim TTS engines, so a strict
    "read this exactly" system instruction is supplied to stop the model from
    paraphrasing or answering the input. The model MUST be a Live API model
    (e.g. ``gemini-3.1-flash-live-preview``); the dedicated ``*-tts`` models do
    not work with the Live API.

    Note:
        Requires a Gemini API key (``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``).
        A fresh session per utterance keeps each utterance independent (no
        conversational context bleed) at the cost of a WebSocket handshake per
        call; for very short utterances that handshake may offset the streaming
        latency win.

    Example::

        tts = GeminiLiveTTSService(
            api_key="...",
            voice_id="Kore",
            model="gemini-3.1-flash-live-preview",
        )
    """

    class InputParams(BaseModel):
        """Input parameters for Gemini Live TTS configuration.

        Parameters:
            language_code: Optional BCP-47 language hint (e.g. "en", "hi"). The
                model auto-detects language when unset; only set it to constrain
                output to one language.
            style: Code-level default tone direction folded into the system
                instruction (e.g. "Speak slowly in a calm tone"). None means no
                special direction.
        """

        language_code: Optional[str] = None
        style: Optional[str] = None

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str = "Kore",
        model: str = GEMINI_LIVE_DEFAULT_MODEL,
        sample_rate: Optional[int] = None,
        system_instruction: Optional[str] = None,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        """Initialize the Gemini Live (streaming) TTS service.

        Args:
            api_key: Gemini API key (from Google AI Studio).
            voice_id: Prebuilt voice name (e.g. "Kore"). See ``GEMINI_TTS_VOICES``.
            model: Live API model name (must be a "live" model).
            sample_rate: Output sample rate in Hz. If None, uses the pipeline default.
            system_instruction: Override for the verbatim system instruction.
            params: Voice/style configuration parameters.
            **kwargs: Additional arguments passed to parent TTSService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)

        params = params or GeminiLiveTTSService.InputParams()

        self.set_model_name(model)
        self.set_voice(voice_id)

        self._system_instruction = system_instruction or GEMINI_LIVE_VERBATIM_INSTRUCTION
        self._settings = {
            "language_code": params.language_code,
            "style": params.style,
        }

        # The Live API's preview / native-audio models are served on v1alpha,
        # not the SDK's default v1beta, so pin the API version on the client.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1alpha"),
        )
        self._resampler = create_stream_resampler()

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Gemini Live TTS reports timing and usage metrics.
        """
        return True

    def _system_instruction_text(self) -> str:
        """Build the system instruction, folding in an optional style direction."""
        instruction = self._system_instruction
        style = self._settings.get("style")
        if style:
            instruction += f" Speak in this manner: {style}."
        return instruction

    def _build_live_config(self) -> "types.LiveConnectConfig":
        """Build the LiveConnectConfig for an audio-out, verbatim session."""
        speech_kwargs = {
            "voice_config": types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self._voice_id)
            )
        }
        if self._settings["language_code"]:
            speech_kwargs["language_code"] = self._settings["language_code"]

        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(**speech_kwargs),
            system_instruction=types.Content(
                parts=[types.Part(text=self._system_instruction_text())]
            ),
        )

    @staticmethod
    def _response_audio(response) -> Optional[bytes]:
        """Pull raw PCM bytes out of a Live API response message, if any."""
        data = getattr(response, "data", None)
        if data:
            return data
        server_content = getattr(response, "server_content", None)
        model_turn = getattr(server_content, "model_turn", None) if server_content else None
        parts = getattr(model_turn, "parts", None) or [] if model_turn else []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                return inline_data.data
        return None

    @staticmethod
    def _turn_complete(response) -> bool:
        """Whether this Live API message signals the end of the model's turn."""
        server_content = getattr(response, "server_content", None)
        return bool(server_content and getattr(server_content, "turn_complete", False))

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Stream speech from text using the Gemini Live API.

        Args:
            text: The text to synthesize into speech.

        Yields:
            Frame: Audio frames streamed as the speech is generated.
        """
        logger.debug(f"{self}: Generating streaming TTS [{text}]")

        try:
            await self.start_ttfb_metrics()

            started = False
            async with self._client.aio.live.connect(
                model=self.model_name, config=self._build_live_config()
            ) as session:
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=text)]),
                    turn_complete=True,
                )
                await self.start_tts_usage_metrics(text)

                async for response in session.receive():
                    audio = self._response_audio(response)
                    if audio:
                        if GEMINI_TTS_SAMPLE_RATE != self.sample_rate:
                            audio = await self._resampler.resample(
                                audio, GEMINI_TTS_SAMPLE_RATE, self.sample_rate
                            )
                        if not started:
                            await self.stop_ttfb_metrics()
                            yield TTSStartedFrame()
                            started = True
                        yield TTSAudioRawFrame(audio, self.sample_rate, 1)

                    # End the loop once the model has finished this turn so we exit
                    # the session context and close the WebSocket.
                    if self._turn_complete(response):
                        break

            if not started:
                logger.warning(f"{self}: No audio returned for [{text}]")
                yield ErrorFrame(error="Gemini Live TTS error: no audio in response")

        except Exception as e:
            logger.exception(f"{self} error generating streaming TTS: {e}")
            yield ErrorFrame(error=f"Gemini Live TTS error: {str(e)}")
        finally:
            yield TTSStoppedFrame()
