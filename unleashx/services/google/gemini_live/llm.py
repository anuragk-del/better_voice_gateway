#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Google Gemini Live API service implementation (speech-to-speech).

This module provides real-time conversational AI capabilities using Google's
Gemini Live API, supporting audio (and optionally text) modalities with voice
transcription, streaming responses, and tool usage.

This is the unleashx-native port of pipecat's Gemini Live service. It is built
against unleashx's conventions (``OpenAILLMContext``, ``InputParams``, dict-based
``_settings``, ``StartInterruptionFrame``) rather than pipecat's newer universal
``LLMContext`` / ``LLMSettings`` architecture.
"""

import asyncio
import base64
import io
import os
import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field

from unleashx.adapters.schemas.direct_function import DirectFunctionWrapper
from unleashx.adapters.schemas.tools_schema import ToolsSchema
from unleashx.adapters.services.gemini_adapter import GeminiLLMAdapter
from unleashx.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InputImageRawFrame,
    InputTextRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    StartFrame,
    StartInterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from unleashx.metrics.metrics import LLMTokenUsage
from unleashx.processors.aggregators.openai_llm_context import (
    OpenAILLMContext,
    OpenAILLMContextFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.google.frames import (
    LLMSearchOrigin,
    LLMSearchResponseFrame,
    LLMSearchResult,
)
from unleashx.services.llm_service import FunctionCallParams, LLMService
from unleashx.transcriptions.language import Language
from unleashx.utils.string import match_endofsentence
from unleashx.utils.time import time_now_iso8601
from unleashx.utils.tracing.service_decorators import traced_gemini_live, traced_stt

# Suppress gRPC fork warnings
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "false")

try:
    from google.genai import Client
    from google.genai.live import AsyncSession
    from google.genai.types import (
        ActivityEnd,
        ActivityStart,
        AudioTranscriptionConfig,
        AutomaticActivityDetection,
        Blob,
        Content,
        ContextWindowCompressionConfig,
        EndSensitivity,
        FunctionResponse,
        GenerationConfig,
        GroundingMetadata,
        HttpOptions,
        LiveConnectConfig,
        LiveServerMessage,
        MediaResolution,
        Modality,
        Part,
        RealtimeInputConfig,
        SessionResumptionConfig,
        SlidingWindow,
        SpeechConfig,
        StartSensitivity,
        VoiceConfig,
    )
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Google AI, you need to `pip install unleashx-ai[google]`.")
    raise Exception(f"Missing module: {e}")


# Connection management constants
MAX_CONSECUTIVE_FAILURES = 3
CONNECTION_ESTABLISHED_THRESHOLD = 10.0  # seconds


def language_to_gemini_language(language: Union[Language, str, None]) -> str:
    """Map a Language enum value to a Gemini Live supported language code.

    Args:
        language: The language enum value (or raw code string) to convert.

    Returns:
        The Gemini language code string. Falls back to ``"en-US"`` if the
        language is not in the verified mapping.
    """
    if language is None:
        return "en-US"
    # Allow callers to pass a raw code string directly.
    if isinstance(language, str) and not isinstance(language, Language):
        return language

    LANGUAGE_MAP = {
        Language.AR: "ar-XA",
        Language.BN_IN: "bn-IN",
        Language.CMN: "cmn-CN",
        Language.CMN_CN: "cmn-CN",
        Language.ZH: "cmn-CN",
        Language.ZH_CN: "cmn-CN",
        Language.DE: "de-DE",
        Language.DE_DE: "de-DE",
        Language.EN: "en-US",
        Language.EN_US: "en-US",
        Language.EN_AU: "en-AU",
        Language.EN_GB: "en-GB",
        Language.EN_IN: "en-IN",
        Language.ES: "es-ES",
        Language.ES_ES: "es-ES",
        Language.ES_US: "es-US",
        Language.FR: "fr-FR",
        Language.FR_FR: "fr-FR",
        Language.FR_CA: "fr-CA",
        Language.GU: "gu-IN",
        Language.GU_IN: "gu-IN",
        Language.HI: "hi-IN",
        Language.HI_IN: "hi-IN",
        Language.ID: "id-ID",
        Language.ID_ID: "id-ID",
        Language.IT: "it-IT",
        Language.IT_IT: "it-IT",
        Language.JA: "ja-JP",
        Language.JA_JP: "ja-JP",
        Language.KN: "kn-IN",
        Language.KN_IN: "kn-IN",
        Language.KO: "ko-KR",
        Language.KO_KR: "ko-KR",
        Language.ML: "ml-IN",
        Language.ML_IN: "ml-IN",
        Language.MR: "mr-IN",
        Language.MR_IN: "mr-IN",
        Language.NL: "nl-NL",
        Language.NL_NL: "nl-NL",
        Language.PL: "pl-PL",
        Language.PL_PL: "pl-PL",
        Language.PT_BR: "pt-BR",
        Language.RU: "ru-RU",
        Language.RU_RU: "ru-RU",
        Language.TA: "ta-IN",
        Language.TA_IN: "ta-IN",
        Language.TE: "te-IN",
        Language.TE_IN: "te-IN",
        Language.TH: "th-TH",
        Language.TH_TH: "th-TH",
        Language.TR: "tr-TR",
        Language.TR_TR: "tr-TR",
        Language.VI: "vi-VN",
        Language.VI_VN: "vi-VN",
    }

    result = LANGUAGE_MAP.get(language)
    if result is None:
        logger.warning(f"Language {language} not in Gemini Live verified map; defaulting to en-US")
        return "en-US"
    return result


class GeminiModalities(str, Enum):
    """Supported modalities for Gemini Live.

    Parameters:
        TEXT: Text responses.
        AUDIO: Audio responses.
    """

    TEXT = "TEXT"
    AUDIO = "AUDIO"


class GeminiMediaResolution(str, Enum):
    """Media resolution options for Gemini Live.

    Parameters:
        UNSPECIFIED: Use default resolution setting.
        LOW: Low resolution with 64 tokens.
        MEDIUM: Medium resolution with 256 tokens.
        HIGH: High resolution with zoomed reframing and 256 tokens.
    """

    UNSPECIFIED = "MEDIA_RESOLUTION_UNSPECIFIED"
    LOW = "MEDIA_RESOLUTION_LOW"
    MEDIUM = "MEDIA_RESOLUTION_MEDIUM"
    HIGH = "MEDIA_RESOLUTION_HIGH"


class GeminiVADParams(BaseModel):
    """Voice Activity Detection parameters for Gemini Live.

    Parameters:
        disabled: Whether to disable server-side VAD. Defaults to None.
        start_sensitivity: Sensitivity for speech start detection. Defaults to None.
        end_sensitivity: Sensitivity for speech end detection. Defaults to None.
        prefix_padding_ms: Prefix padding in milliseconds. Defaults to None.
        silence_duration_ms: Silence duration threshold in milliseconds. Defaults to None.
    """

    disabled: Optional[bool] = Field(default=None)
    start_sensitivity: Optional[StartSensitivity] = Field(default=None)
    end_sensitivity: Optional[EndSensitivity] = Field(default=None)
    prefix_padding_ms: Optional[int] = Field(default=None)
    silence_duration_ms: Optional[int] = Field(default=None)


class ContextWindowCompressionParams(BaseModel):
    """Parameters for context window compression in Gemini Live.

    Parameters:
        enabled: Whether compression is enabled. Defaults to False.
        trigger_tokens: Token count to trigger compression. None uses the server default.
    """

    enabled: bool = Field(default=False)
    trigger_tokens: Optional[int] = Field(default=None)


class GeminiLiveLLMService(LLMService):
    """Provides access to Google's Gemini Live API (speech-to-speech).

    This service enables real-time conversations with Gemini, supporting audio
    (and optionally text) modalities. It handles voice transcription, streaming
    audio responses, and tool usage. Gemini Live combines LLM and TTS in a
    single bidirectional streaming connection.
    """

    # Use the Gemini tool-schema adapter.
    adapter_class = GeminiLLMAdapter

    # Marks this as a speech-to-speech service: it consumes raw input audio and
    # produces output audio directly, replacing both STT and TTS in a pipeline.
    # Pipeline builders use this to omit separate STT/TTS services.
    produces_audio = True
    is_speech_to_speech = True

    class InputParams(BaseModel):
        """Input parameters for Gemini Live generation.

        Parameters:
            frequency_penalty: Frequency penalty for generation (0.0-2.0). Defaults to None.
            max_tokens: Maximum tokens to generate. Must be >= 1. Defaults to 4096.
            presence_penalty: Presence penalty for generation (0.0-2.0). Defaults to None.
            temperature: Sampling temperature (0.0-2.0). Defaults to None.
            top_k: Top-k sampling parameter. Must be >= 0. Defaults to None.
            top_p: Top-p sampling parameter (0.0-1.0). Defaults to None.
            modalities: Response modalities. Defaults to AUDIO.
            language: Language for generation. Defaults to EN_US.
            media_resolution: Media resolution setting. Defaults to UNSPECIFIED.
            vad: Voice activity detection parameters. Defaults to None.
            context_window_compression: Context compression settings. Defaults to None.
            extra: Additional parameters. Defaults to empty dict.
        """

        frequency_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
        max_tokens: Optional[int] = Field(default=4096, ge=1)
        presence_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
        temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
        top_k: Optional[int] = Field(default=None, ge=0)
        top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
        modalities: GeminiModalities = Field(default=GeminiModalities.AUDIO)
        language: Optional[Language] = Field(default=Language.EN_US)
        media_resolution: GeminiMediaResolution = Field(
            default=GeminiMediaResolution.UNSPECIFIED
        )
        vad: Optional[GeminiVADParams] = Field(default=None)
        context_window_compression: Optional[ContextWindowCompressionParams] = Field(default=None)
        extra: Optional[Dict[str, Any]] = Field(default_factory=dict)

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.1-flash-live-preview",
        voice_id: str = "Charon",
        start_audio_paused: bool = False,
        start_video_paused: bool = False,
        system_instruction: Optional[str] = None,
        tools: Optional[Union[List[dict], ToolsSchema]] = None,
        params: Optional[InputParams] = None,
        inference_on_context_initialization: bool = True,
        http_options: Optional[HttpOptions] = None,
        api_version: Optional[str] = None,
        **kwargs,
    ):
        """Initialize the Gemini Live LLM service.

        Args:
            api_key: Google AI API key for authentication.
            model: Model identifier to use.
            voice_id: TTS voice identifier. Defaults to "Charon".
            start_audio_paused: Whether to start with audio input paused.
            start_video_paused: Whether to start with video input paused.
            system_instruction: System prompt for the model.
            tools: Tools/functions available to the model.
            params: Configuration parameters for the model.
            inference_on_context_initialization: Whether to generate a response
                when the context is first set (e.g. an opening greeting).
            http_options: HTTP options for the client. Takes precedence over
                ``api_version`` if both are provided.
            api_version: Gemini API version to use (e.g. ``"v1beta"`` or
                ``"v1alpha"``). Native-audio / affective-dialog models typically
                require ``"v1alpha"``. Ignored if ``http_options`` is provided.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        super().__init__(**kwargs)

        params = params or GeminiLiveLLMService.InputParams()

        self.set_model_name(model)
        self._api_key = api_key
        if http_options is None and api_version:
            http_options = HttpOptions(api_version=api_version)
        self._http_options = http_options
        self._system_instruction = system_instruction
        self._tools_from_init = tools
        self._inference_on_context_initialization = inference_on_context_initialization

        self._voice_id = voice_id
        self._language = params.language
        self._language_code = language_to_gemini_language(params.language)

        # Dict-based settings (consumed by the traced_gemini_live decorator).
        self._settings = {
            "frequency_penalty": params.frequency_penalty,
            "max_tokens": params.max_tokens,
            "presence_penalty": params.presence_penalty,
            "temperature": params.temperature,
            "top_k": params.top_k,
            "top_p": params.top_p,
            "modalities": params.modalities,
            "media_resolution": params.media_resolution,
            "vad": params.vad,
            "context_window_compression": params.context_window_compression,
            "extra": params.extra if isinstance(params.extra, dict) else {},
        }

        if params.modalities == GeminiModalities.TEXT:
            logger.warning(
                f"Modality {params.modalities.value!r} may not be supported by recent "
                "Gemini Live models."
            )

        self._audio_input_paused = start_audio_paused
        self._video_input_paused = start_video_paused
        self._ready_for_realtime_input = False
        self._context: Optional[OpenAILLMContext] = None

        self._session: Optional[AsyncSession] = None
        self._connection_task = None
        self._disconnecting = False
        # Optional transport reference, set by the pipeline builder, used to
        # stop the telephony audio queue immediately on a real-time barge-in.
        self._transport = None
        self._run_llm_when_session_ready = False
        self._needs_initial_turn_complete_message = False

        self._user_is_speaking = False
        self._bot_is_responding = False
        self._user_audio_buffer = bytearray()
        self._user_transcription_buffer = ""
        self._bot_text_buffer = ""
        self._transcription_timeout_task = None
        self._last_sent_time = 0

        self._sample_rate = 24000

        vad = params.vad
        self._vad_disabled = bool(vad and vad.disabled)

        # Reconnection tracking
        self._consecutive_failures = 0
        self._connection_start_time = None

        # Grounding metadata tracking
        self._search_result_buffer = ""
        self._accumulated_grounding_metadata = None

        # Session resumption
        self._session_resumption_handle: Optional[str] = None

        # tool_call_id -> tool_name
        self._tool_call_id_to_name: Dict[str, str] = {}

        self.create_client()

    def create_client(self):
        """Create the Gemini API client instance."""
        if self._http_options is not None:
            self._client = Client(api_key=self._api_key, http_options=self._http_options)
        else:
            self._client = Client(api_key=self._api_key)

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True, as Gemini Live supports token usage metrics.
        """
        return True

    @property
    def _is_gemini_3(self) -> bool:
        """Whether the configured model is a Gemini 3.x model.

        Gemini 3.x differs from 2.x/2.5 in how it handles seeded history: it
        merges seeded turns and audio cleanly (no "seed must end with a user
        turn" requirement, no audio/history-recall workaround), but it will not
        run inference on seeded content unless a realtime-input nudge follows
        the ``send_client_content`` call.
        """
        return "gemini-3" in (self.model_name or "")

    #
    # settings helpers
    #

    def set_audio_input_paused(self, paused: bool):
        """Set the audio input pause state."""
        self._audio_input_paused = paused

    def set_video_input_paused(self, paused: bool):
        """Set the video input pause state."""
        self._video_input_paused = paused

    def set_model_modalities(self, modalities: GeminiModalities):
        """Set the model response modalities."""
        if modalities == GeminiModalities.TEXT:
            logger.warning(
                f"Modality {modalities.value!r} may not be supported by recent Gemini Live models."
            )
        self._settings["modalities"] = modalities

    def set_tools_schema(self, tools: Optional[Union[List[dict], ToolsSchema]]):
        """Set the tools/functions exposed to the model.

        Must be called before the live session connects (i.e. before the
        pipeline's StartFrame) for the tools to be included in the initial
        connection config.

        Args:
            tools: A ToolsSchema or provider-format tool list.
        """
        self._tools_from_init = tools

    def set_language(self, language: Language):
        """Set the language for generation."""
        self._language = language
        self._language_code = language_to_gemini_language(language)
        logger.info(f"Set Gemini language to: {self._language_code}")

    #
    # standard AIService frame handling
    #

    async def start(self, frame: StartFrame):
        """Start the service and establish connection."""
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close connections."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close connections."""
        await super().cancel(frame)
        await self._disconnect()

    #
    # speech and interruption handling
    #

    async def _handle_interruption(self):
        if self._bot_is_responding:
            self._bot_is_responding = False
            if self._settings["modalities"] == GeminiModalities.AUDIO:
                await self.push_frame(TTSStoppedFrame())

    def _stop_telephony_audio(self):
        """Immediately stop/flush the telephony audio queue, if available.

        On telephony transports (e.g. Asterisk/Ozonetel, SAN) the actually-
        playing audio lives in a provider audio pipeline whose queue is NOT
        cleared by a StartInterruptionFrame — only by an explicit
        ``stop_sending_audio()`` call. In a cascade that call is made by the
        transcription-gated AudioPipelineInterruptionObserver. For speech-to-
        speech the model detects barge-in in real time (its ``interrupted``
        signal) while that observer is still waiting on the lagged transcript,
        so we must stop the queue here directly to get sub-second barge-in.
        """
        transport = getattr(self, "_transport", None)
        if not transport:
            return
        for attr in ("_audio_pipeline", "_san_audio_handler"):
            component = getattr(transport, attr, None)
            if component is not None and hasattr(component, "stop_sending_audio"):
                try:
                    component.stop_sending_audio()
                    logger.debug(f"Stopped telephony audio via {attr}.stop_sending_audio()")
                except Exception as e:
                    logger.warning(f"Failed to stop telephony audio via {attr}: {e}")
                return

    async def _broadcast_interruption(self):
        """Broadcast a barge-in interruption through the pipeline.

        Stops the telephony audio queue immediately (real-time barge-in driven
        by the model's own detection, since the local transcription-gated
        observer lags by seconds), flushes downstream output, and resets our
        per-turn response state. Without the reset, ``_bot_is_responding`` stays
        True and the next model turn skips its ``TTSStartedFrame`` /
        ``LLMFullResponseStartFrame`` framing — leaving the output transport and
        aggregators in a confused bot-speaking state and producing choppy or
        dropped post-interruption audio.
        """
        # Stop the provider audio queue right away (sub-second barge-in).
        self._stop_telephony_audio()
        await self._start_interruption()
        await self.push_frame(StartInterruptionFrame())
        await self.push_frame(StartInterruptionFrame(), FrameDirection.UPSTREAM)
        # Reset turn state so the next model response is framed as a fresh turn.
        self._bot_is_responding = False
        self._bot_text_buffer = ""
        self._search_result_buffer = ""
        self._accumulated_grounding_metadata = None

    async def _handle_user_started_speaking(self, frame):
        # Ignore EMULATED user-speaking events. Those are synthesized by the
        # user context aggregator when a TranscriptionFrame arrives without a
        # matching VAD turn. With Gemini Live the transcription lags the audio
        # by seconds, so the emulated event fires long after the user actually
        # stopped — sending activity_start for it desyncs Gemini's turn state
        # (it thinks the user keeps starting to speak) and stalls/cancels the
        # model's audio response. Gemini already heard the real audio; only
        # real VAD events should drive manual activity signaling.
        if getattr(frame, "emulated", False):
            return
        self._user_is_speaking = True
        if self._vad_disabled and self._session and self._ready_for_realtime_input:
            try:
                await self._session.send_realtime_input(activity_start=ActivityStart())
            except Exception as e:
                await self._handle_send_error(e)

    async def _handle_user_stopped_speaking(self, frame):
        if getattr(frame, "emulated", False):
            return
        self._user_is_speaking = False
        self._user_audio_buffer = bytearray()
        await self.start_ttfb_metrics()
        if self._vad_disabled and self._session and self._ready_for_realtime_input:
            try:
                await self._session.send_realtime_input(activity_end=ActivityEnd())
            except Exception as e:
                await self._handle_send_error(e)
        if self._needs_initial_turn_complete_message and self._session:
            self._needs_initial_turn_complete_message = False
            # Without this, the model ignores the context it's been seeded with
            # before the user started speaking.
            try:
                await self._session.send_client_content(turn_complete=True)
            except Exception as e:
                await self._handle_send_error(e)

    #
    # frame processing
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames for the Gemini Live service."""
        await super().process_frame(frame, direction)

        if isinstance(frame, OpenAILLMContextFrame):
            await self._handle_context(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputTextRawFrame):
            await self._send_user_text(frame.text)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputImageRawFrame):
            await self._send_user_video(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, StartInterruptionFrame):
            await self._handle_interruption()
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStartedSpeakingFrame):
            await self._handle_user_started_speaking(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._handle_user_stopped_speaking(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            # Use the serverContent API messages for bot speaking state instead.
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._create_single_response(frame.messages)
        elif isinstance(frame, LLMUpdateSettingsFrame):
            await self._update_settings(frame.settings)
        elif isinstance(frame, LLMSetToolsFrame):
            # Runtime tool updates are not supported for Gemini Live.
            pass
        else:
            await self.push_frame(frame, direction)

    async def _update_settings(self, settings: Dict[str, Any]):
        for key, value in settings.items():
            if key in self._settings:
                logger.info(f"Updating Gemini Live setting {key} to {value}")
                self._settings[key] = value
            elif key == "model":
                self.set_model_name(value)
            elif key == "voice":
                self._voice_id = value
            elif key == "language":
                self.set_language(value)
            else:
                logger.warning(f"Unknown Gemini Live setting: {key}")

    async def _handle_context(self, context: OpenAILLMContext):
        if not self._context:
            # We got our initial context.
            self._context = context
            await self._create_initial_response()
        else:
            # Updated context: send results for any newly-completed tool calls.
            self._context = context

    #
    # connection management
    #

    def _build_config(self) -> LiveConnectConfig:
        modalities = self._settings["modalities"]
        media_resolution = self._settings["media_resolution"]

        # Pin a language only if one is configured. When _language_code is None
        # (multilingual / "auto" mode) we omit language_code so the model
        # auto-detects the spoken language and replies in kind (code-switching).
        speech_config = SpeechConfig(
            voice_config=VoiceConfig(prebuilt_voice_config={"voice_name": self._voice_id})
        )
        if self._language_code:
            speech_config.language_code = self._language_code
        else:
            logger.debug("No language_code set — Gemini Live will auto-detect (multilingual)")

        generation_config = GenerationConfig(
            frequency_penalty=self._settings["frequency_penalty"],
            max_output_tokens=self._settings["max_tokens"],
            presence_penalty=self._settings["presence_penalty"],
            temperature=self._settings["temperature"],
            top_k=self._settings["top_k"],
            top_p=self._settings["top_p"],
            response_modalities=[Modality(modalities.value)],
            speech_config=speech_config,
            media_resolution=MediaResolution(media_resolution.value),
        )

        config = LiveConnectConfig(
            generation_config=generation_config,
            input_audio_transcription=AudioTranscriptionConfig(),
            output_audio_transcription=AudioTranscriptionConfig(),
            session_resumption=SessionResumptionConfig(
                handle=self._session_resumption_handle
            ),
        )

        # Context window compression, if enabled.
        cwc = self._settings.get("context_window_compression")
        if cwc and cwc.enabled:
            compression_config = ContextWindowCompressionConfig()
            compression_config.sliding_window = SlidingWindow()
            if cwc.trigger_tokens is not None:
                compression_config.trigger_tokens = cwc.trigger_tokens
            config.context_window_compression = compression_config

        # VAD configuration, if provided.
        vad_params = self._settings.get("vad")
        if vad_params:
            vad_config = AutomaticActivityDetection()
            has_vad_settings = False
            if vad_params.disabled is not None:
                vad_config.disabled = vad_params.disabled
                has_vad_settings = True
            if vad_params.start_sensitivity:
                vad_config.start_of_speech_sensitivity = vad_params.start_sensitivity
                has_vad_settings = True
            if vad_params.end_sensitivity:
                vad_config.end_of_speech_sensitivity = vad_params.end_sensitivity
                has_vad_settings = True
            if vad_params.prefix_padding_ms is not None:
                vad_config.prefix_padding_ms = vad_params.prefix_padding_ms
                has_vad_settings = True
            if vad_params.silence_duration_ms is not None:
                vad_config.silence_duration_ms = vad_params.silence_duration_ms
                has_vad_settings = True
            if has_vad_settings:
                config.realtime_input_config = RealtimeInputConfig(
                    automatic_activity_detection=vad_config
                )

        # System instruction and tools.
        system_instruction = self._get_system_instruction()
        if system_instruction:
            logger.debug(f"Setting system instruction: {system_instruction[:120]}...")
            config.system_instruction = system_instruction

        tools = self._get_tools()
        if tools:
            logger.debug(f"Setting tools: {tools}")
            config.tools = tools

        return config

    def _get_system_instruction(self) -> Optional[str]:
        """Resolve the system instruction from init or the current context."""
        if self._system_instruction:
            return self._system_instruction
        if self._context:
            # GoogleLLMContext keeps the system message separate.
            system_message = getattr(self._context, "system_message", None)
            if isinstance(system_message, str) and system_message:
                return system_message
            if isinstance(system_message, Content) and system_message.parts:
                text = " ".join(p.text for p in system_message.parts if getattr(p, "text", None))
                if text:
                    return text
            # Fallback: OpenAI-format dict messages.
            for message in self._context.get_messages():
                if isinstance(message, dict) and message.get("role") == "system":
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        return " ".join(
                            part.get("text", "")
                            for part in content
                            if isinstance(part, dict) and part.get("type") == "text"
                        )
        return None

    def _get_tools(self) -> Optional[List[Dict[str, Any]]]:
        """Resolve tools from init, converting a ToolsSchema if needed."""
        tools = self._tools_from_init
        if tools is None:
            return None
        if isinstance(tools, ToolsSchema):
            return self.get_llm_adapter().to_provider_tools_format(tools)
        return tools

    async def _connect(self, session_resumption_handle: Optional[str] = None):
        """Establish a client connection to the Gemini Live API."""
        if self._session:
            return

        if session_resumption_handle:
            logger.info(
                f"Connecting to Gemini Live with session_resumption_handle: "
                f"{session_resumption_handle}"
            )
        else:
            logger.info("Connecting to Gemini Live")

        try:
            config = self._build_config()
            self._connection_task = self.create_task(self._connection_task_handler(config=config))
        except Exception as e:
            await self.push_error(ErrorFrame(error=f"Initialization error: {e}"))

    @traced_gemini_live(operation="llm_setup")
    async def _handle_session_ready(self, session: AsyncSession):
        """Handle the session becoming ready."""
        self._session = session
        if self._run_llm_when_session_ready:
            self._run_llm_when_session_ready = False
            await self._create_initial_response()
        elif self._session_resumption_handle:
            self._ready_for_realtime_input = True
        elif self._context:
            await self._create_initial_response(for_reconnect=True)
        # else: initial connect, session ready before context — _handle_context
        # will create the initial response once the context arrives.

    async def _connection_task_handler(self, config: LiveConnectConfig):
        model = self.model_name
        if not model:
            raise ValueError("Gemini Live model must be specified")

        async with self._client.aio.live.connect(model=model, config=config) as session:
            logger.info("Connected to Gemini Live")
            self._connection_start_time = time.time()
            await self._handle_session_ready(session)

            while True:
                try:
                    turn = self._session.receive()
                    async for message in turn:
                        self._check_and_reset_failure_counter()

                        sc = message.server_content
                        if sc and sc.interrupted:
                            logger.debug("Gemini VAD: interrupted signal received")
                            await self._broadcast_interruption()
                        if sc and sc.model_turn:
                            await self._handle_msg_model_turn(message)
                        if sc and sc.input_transcription:
                            await self._handle_msg_input_transcription(message)
                        if sc and sc.output_transcription:
                            await self._handle_msg_output_transcription(message)
                        if (
                            sc
                            and sc.grounding_metadata
                            and not sc.model_turn
                            and not sc.output_transcription
                        ):
                            await self._handle_msg_grounding_metadata(message)
                        if sc and sc.turn_complete:
                            await self._handle_msg_turn_complete(message)
                            if message.usage_metadata:
                                await self._handle_msg_usage_metadata(message)
                        if message.tool_call:
                            await self._handle_msg_tool_call(message)
                        if message.session_resumption_update:
                            self._handle_msg_resumption_update(message)
                except Exception as e:
                    if not self._disconnecting:
                        should_reconnect = await self._handle_connection_error(e)
                        if should_reconnect:
                            await self._reconnect()
                            return
                    break

    def _check_and_reset_failure_counter(self):
        if (
            self._connection_start_time
            and self._consecutive_failures > 0
            and time.time() - self._connection_start_time >= CONNECTION_ESTABLISHED_THRESHOLD
        ):
            logger.info(
                f"Connection stable for {CONNECTION_ESTABLISHED_THRESHOLD}s, "
                f"resetting failure counter from {self._consecutive_failures} to 0"
            )
            self._consecutive_failures = 0

    async def _handle_connection_error(self, error: Exception) -> bool:
        self._consecutive_failures += 1
        logger.warning(
            f"Connection error (failure {self._consecutive_failures}/"
            f"{MAX_CONSECUTIVE_FAILURES}): {error}"
        )
        if self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            error_msg = (
                f"Max consecutive failures ({MAX_CONSECUTIVE_FAILURES}) reached, "
                "treating as fatal error"
            )
            await self.push_error(ErrorFrame(error=error_msg, fatal=True))
            return False
        logger.info(
            f"Attempting reconnection ({self._consecutive_failures}/{MAX_CONSECUTIVE_FAILURES})"
        )
        return True

    async def _reconnect(self):
        await self._disconnect()
        await self._connect(session_resumption_handle=self._session_resumption_handle)

    async def _disconnect(self):
        logger.info("Disconnecting from Gemini Live")
        try:
            self._disconnecting = True
            await self.stop_all_metrics()
            if self._connection_task:
                await self.cancel_task(self._connection_task, timeout=1.0)
                self._connection_task = None
            if self._transcription_timeout_task:
                await self.cancel_task(self._transcription_timeout_task)
                self._transcription_timeout_task = None
            if self._session:
                await self._session.close()
                self._session = None
            self._tool_call_id_to_name = {}
            self._ready_for_realtime_input = False
            self._disconnecting = False
        except Exception as e:
            await self.push_error(ErrorFrame(error=f"Error disconnecting: {e}"))

    #
    # sending input
    #

    async def _send_user_audio(self, frame):
        if (
            self._audio_input_paused
            or self._disconnecting
            or not self._session
            or not self._ready_for_realtime_input
        ):
            return

        try:
            await self._session.send_realtime_input(
                audio=Blob(data=frame.audio, mime_type=f"audio/pcm;rate={frame.sample_rate}")
            )
        except Exception as e:
            await self._handle_send_error(e)

        audio = frame.audio
        if self._user_is_speaking:
            self._user_audio_buffer.extend(audio)
        else:
            self._user_audio_buffer.extend(audio)
            length = int((frame.sample_rate * frame.num_channels * 2) * 0.5)
            self._user_audio_buffer = self._user_audio_buffer[-length:]

    async def _send_user_text(self, text: str):
        if self._disconnecting or not self._session or not self._ready_for_realtime_input:
            return
        try:
            await self._session.send_realtime_input(text=text)
        except Exception as e:
            await self._handle_send_error(e)

    async def _send_user_video(self, frame):
        if (
            self._video_input_paused
            or self._disconnecting
            or not self._session
            or not self._ready_for_realtime_input
        ):
            return

        now = time.time()
        if now - self._last_sent_time < 1:
            return
        self._last_sent_time = now

        buffer = io.BytesIO()
        Image.frombytes(frame.format, frame.size, frame.image).save(buffer, format="JPEG")
        data = base64.b64encode(buffer.getvalue()).decode("utf-8")
        try:
            await self._session.send_realtime_input(video=Blob(data=data, mime_type="image/jpeg"))
        except Exception as e:
            await self._handle_send_error(e)

    def _context_to_contents(self) -> List[Content]:
        """Collect non-system context messages as Gemini Content turns.

        The context is normally a GoogleLLMContext, whose ``get_messages()``
        already returns google.genai ``Content`` objects (system is held
        separately). For a plain OpenAILLMContext the messages are OpenAI-format
        dicts, which we convert. Both shapes are handled here.
        """
        contents: List[Content] = []
        if not self._context:
            return contents
        for message in self._context.get_messages():
            # Already a Gemini Content (GoogleLLMContext) — use directly.
            if isinstance(message, Content):
                if message.role == "system":
                    continue
                contents.append(message)
                continue
            # OpenAI-format dict (plain OpenAILLMContext) — convert.
            if isinstance(message, dict):
                role = message.get("role")
                if role == "system":
                    continue
                grole = "model" if role == "assistant" else "user"
                content = message.get("content")
                text = ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = " ".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                if text:
                    contents.append(Content(role=grole, parts=[Part(text=text)]))
        return contents

    async def _create_initial_response(self, for_reconnect: bool = False):
        """Seed conversation history and optionally trigger an initial response."""
        if self._disconnecting:
            return
        if not self._session:
            self._run_llm_when_session_ready = True
            return

        messages = self._context_to_contents()

        if not messages:
            # Nothing to seed; if we have a system instruction and want an
            # opening response, seed an empty user turn to trigger one.
            if self._inference_on_context_initialization and self._get_system_instruction():
                await self.start_ttfb_metrics()
                try:
                    await self._session.send_client_content(
                        turns=[Content(role="user", parts=[Part(text=" ")])],
                        turn_complete=True,
                    )
                    # Gemini 3.x won't run inference without a realtime input.
                    if self._is_gemini_3:
                        await self._session.send_realtime_input(text=" ")
                except Exception as e:
                    await self._handle_send_error(e)
            self._ready_for_realtime_input = True
            return

        # On reconnect, Gemini 2.5 needs us to force an inference so the user
        # doesn't momentarily experience a "forgotten" assistant. Gemini 3.x
        # has no such limitation. Otherwise honor the configured setting.
        if for_reconnect:
            trigger_inference = not self._is_gemini_3
        else:
            trigger_inference = self._inference_on_context_initialization

        logger.debug(f"Creating initial response with {len(messages)} seed turn(s)")

        # Gemini 2.5 requires the seed to end with a user turn; Gemini 3.x does not.
        seed_messages = messages
        if not self._is_gemini_3 and getattr(messages[-1], "role", None) != "user":
            seed_messages = messages + [Content(role="user", parts=[Part(text=" ")])]

        await self.start_ttfb_metrics()
        try:
            await self._session.send_client_content(
                turns=seed_messages,
                turn_complete=trigger_inference,
            )
            # Gemini 3.x wants turn_complete=True but also won't run inference
            # without a realtime input nudge.
            if self._is_gemini_3 and trigger_inference:
                await self._session.send_realtime_input(text=" ")
        except Exception as e:
            await self._handle_send_error(e)

        # Gemini 2.5-only workaround: when we've seeded without triggering
        # inference, flag that the next user_stopped_speaking should send
        # turn_complete=True so 2.5 picks up the seeded history.
        if not trigger_inference and not self._is_gemini_3:
            self._needs_initial_turn_complete_message = True

        self._ready_for_realtime_input = True

    async def _create_single_response(self, messages_list):
        """Create a single response from a list of OpenAI-format messages.

        Supports kicking off a conversation via LLMMessagesAppendFrame when no
        context aggregators are present in the pipeline.
        """
        if self._disconnecting or not self._session:
            return

        contents: List[Content] = []
        for message in messages_list:
            role = message.get("role")
            if role == "system":
                continue
            grole = "model" if role == "assistant" else "user"
            content = message.get("content")
            text = content if isinstance(content, str) else ""
            if text:
                contents.append(Content(role=grole, parts=[Part(text=text)]))

        if not contents:
            return

        await self.start_ttfb_metrics()
        try:
            await self._session.send_client_content(turns=contents, turn_complete=True)
            # Gemini 3.x won't run inference without a realtime input nudge.
            if self._is_gemini_3:
                await self._session.send_realtime_input(text=" ")
        except Exception as e:
            await self._handle_send_error(e)

    #
    # tool calls
    #

    @traced_gemini_live(operation="llm_tool_call")
    async def _handle_msg_tool_call(self, message: LiveServerMessage):
        """Handle tool-call messages from the model."""
        function_calls = message.tool_call.function_calls
        if not function_calls:
            return
        if not self._context:
            logger.error("Function calls are not supported without a context object.")
            return

        function_calls_llm = [
            FunctionCallFromLLM(
                context=self._context,
                # Vertex AI may not provide server-side tool-call IDs.
                tool_call_id=(f.id or str(uuid.uuid4())),
                function_name=f.name,
                arguments=f.args or {},
            )
            for f in function_calls
        ]

        for fc in function_calls_llm:
            self._tool_call_id_to_name[fc.tool_call_id] = fc.function_name

        await self._run_tool_calls(function_calls_llm)

    async def _run_tool_calls(self, function_calls: List[FunctionCallFromLLM]):
        """Execute tool calls and route results back to the Gemini session.

        This mirrors LLMService.run_function_calls but installs a result
        callback that delivers the tool result to the live session (and still
        pushes FunctionCall* frames so local context aggregators stay in sync).
        """
        if not function_calls:
            return

        await self._call_event_handler("on_function_calls_started", function_calls)

        for function_call in function_calls:
            if function_call.function_name in self._functions:
                item = self._functions[function_call.function_name]
            elif None in self._functions:
                item = self._functions[None]
            else:
                logger.warning(
                    f"{self} is calling '{function_call.function_name}', but it's not registered."
                )
                continue

            await self.push_frame(
                FunctionCallInProgressFrame(
                    function_name=function_call.function_name,
                    tool_call_id=function_call.tool_call_id,
                    arguments=function_call.arguments,
                    cancel_on_interruption=item.cancel_on_interruption,
                ),
                FrameDirection.DOWNSTREAM,
            )
            await self.push_frame(
                FunctionCallInProgressFrame(
                    function_name=function_call.function_name,
                    tool_call_id=function_call.tool_call_id,
                    arguments=function_call.arguments,
                    cancel_on_interruption=item.cancel_on_interruption,
                ),
                FrameDirection.UPSTREAM,
            )

            tool_call_id = function_call.tool_call_id
            function_name = function_call.function_name
            arguments = function_call.arguments

            async def result_callback(
                result: Any,
                *,
                properties: Optional[FunctionCallResultProperties] = None,
                _tool_call_id=tool_call_id,
                _function_name=function_name,
                _arguments=arguments,
            ):
                # Send the result back to the Gemini session.
                await self._tool_result(_tool_call_id, _function_name, result)

                # Keep local context aggregators in sync.
                await self.push_frame(
                    FunctionCallResultFrame(
                        function_name=_function_name,
                        tool_call_id=_tool_call_id,
                        arguments=_arguments,
                        result=result,
                        run_llm=False,
                        properties=properties,
                    ),
                    FrameDirection.DOWNSTREAM,
                )
                await self.push_frame(
                    FunctionCallResultFrame(
                        function_name=_function_name,
                        tool_call_id=_tool_call_id,
                        arguments=_arguments,
                        result=result,
                        run_llm=False,
                        properties=properties,
                    ),
                    FrameDirection.UPSTREAM,
                )

            params = FunctionCallParams(
                function_name=function_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                llm=self,
                context=function_call.context,
                result_callback=result_callback,
            )

            try:
                if isinstance(item.handler, DirectFunctionWrapper):
                    await item.handler.invoke(args=arguments, params=params)
                elif item.handler_deprecated:
                    await item.handler(
                        function_name,
                        tool_call_id,
                        arguments,
                        self,
                        function_call.context,
                        result_callback,
                    )
                else:
                    await item.handler(params)
            except Exception as e:
                logger.exception(f"Error running tool call {function_name}: {e}")

    @traced_gemini_live(operation="llm_tool_result")
    async def _tool_result(self, tool_call_id: str, tool_name: str, result: Any):
        """Send a tool result back to the Gemini Live API."""
        if self._disconnecting or not self._session:
            return

        if isinstance(result, dict):
            response_payload = result
        else:
            response_payload = {"result": result}

        logger.debug(
            f"Sending tool result to Gemini Live for tool_call_id={tool_call_id}, "
            f"tool_name={tool_name}"
        )

        response = FunctionResponse(
            name=tool_name, id=tool_call_id, response=response_payload
        )
        try:
            await self._session.send_tool_response(function_responses=response)
        except Exception as e:
            await self._handle_send_error(e)

    #
    # receiving messages
    #

    async def _handle_msg_model_turn(self, msg: LiveServerMessage):
        """Handle a model-turn message (text and/or audio)."""
        parts = msg.server_content.model_turn.parts
        if not parts:
            return
        part = parts[0]
        if not part:
            return

        await self.stop_ttfb_metrics()

        # part.text is present when modalities is TEXT.
        text = part.text
        if text:
            if not self._bot_is_responding:
                self._bot_is_responding = True
                await self.push_frame(LLMFullResponseStartFrame())
            self._bot_text_buffer += text
            self._search_result_buffer += text
            await self.push_frame(LLMTextFrame(text=text))

        if msg.server_content and msg.server_content.grounding_metadata:
            self._accumulated_grounding_metadata = msg.server_content.grounding_metadata

        inline_data = part.inline_data
        if not inline_data:
            return

        expected_mime_type = f"audio/pcm;rate={self._sample_rate}"
        if inline_data.mime_type == expected_mime_type:
            pass
        elif inline_data.mime_type == "audio/pcm":
            if not hasattr(self, "_sample_rate_warning_logged"):
                logger.warning(
                    f"Sample rate not provided in mime type '{inline_data.mime_type}', "
                    f"assuming rate of {self._sample_rate}"
                )
                self._sample_rate_warning_logged = True
        else:
            logger.warning(f"Unrecognized server_content format {inline_data.mime_type}")
            return

        audio = inline_data.data
        if not audio:
            return

        if not self._bot_is_responding:
            self._bot_is_responding = True
            await self.push_frame(TTSStartedFrame())
            await self.push_frame(LLMFullResponseStartFrame())

        frame = TTSAudioRawFrame(
            audio=audio,
            sample_rate=self._sample_rate,
            num_channels=1,
        )
        await self.push_frame(frame)

    @traced_gemini_live(operation="llm_response")
    async def _handle_msg_turn_complete(self, message: LiveServerMessage):
        """Handle the turn-complete message."""
        text = self._bot_text_buffer
        self._bot_text_buffer = ""

        if self._accumulated_grounding_metadata:
            await self._process_grounding_metadata(
                self._accumulated_grounding_metadata, self._search_result_buffer
            )
        self._search_result_buffer = ""
        self._accumulated_grounding_metadata = None

        if self._bot_is_responding:
            self._bot_is_responding = False
            if not text:
                # AUDIO modality.
                await self.push_frame(TTSStoppedFrame())
                await self.push_frame(LLMFullResponseEndFrame())
            else:
                # TEXT modality.
                await self.push_frame(LLMFullResponseEndFrame())

    @traced_stt
    async def _handle_user_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Hook for STT tracing of user transcriptions."""
        pass

    async def _push_user_transcription(
        self, text: str, result: Optional[LiveServerMessage] = None
    ):
        await self._handle_user_transcription(text, True, self._language)
        await self.push_frame(
            TranscriptionFrame(
                text=text,
                user_id="",
                timestamp=time_now_iso8601(),
                language=self._language if isinstance(self._language, Language) else None,
                result=result,
            ),
            FrameDirection.UPSTREAM,
        )

    async def _transcription_timeout_handler(self):
        try:
            await asyncio.sleep(0.5)
            if self._user_transcription_buffer:
                complete_sentence = self._user_transcription_buffer
                self._user_transcription_buffer = ""
                await self._push_user_transcription(complete_sentence, result=None)
        except Exception:
            raise

    async def _handle_msg_input_transcription(self, message: LiveServerMessage):
        """Aggregate and emit user (input) transcription frames."""
        if not message.server_content.input_transcription:
            return
        text = message.server_content.input_transcription.text
        if not text:
            return

        if self._transcription_timeout_task:
            await self.cancel_task(self._transcription_timeout_task)
            self._transcription_timeout_task = None

        if text.startswith(" ") and not self._user_transcription_buffer:
            text = text.lstrip()

        self._user_transcription_buffer += text

        while True:
            eos_end_marker = match_endofsentence(self._user_transcription_buffer)
            if not eos_end_marker:
                break
            complete_sentence = self._user_transcription_buffer[:eos_end_marker]
            self._user_transcription_buffer = self._user_transcription_buffer[eos_end_marker:]
            logger.debug(f"[Transcription:user] [{complete_sentence}]")
            await self._push_user_transcription(complete_sentence, result=message)

        if self._user_transcription_buffer:
            self._transcription_timeout_task = self.create_task(
                self._transcription_timeout_handler()
            )
            await asyncio.sleep(0)

    async def _handle_msg_output_transcription(self, message: LiveServerMessage):
        """Handle bot (output) transcription — the text of the spoken audio."""
        if not message.server_content.output_transcription:
            return
        text = message.server_content.output_transcription.text
        if not text:
            return

        self._search_result_buffer += text

        if message.server_content and message.server_content.grounding_metadata:
            self._accumulated_grounding_metadata = message.server_content.grounding_metadata

        # When using Vertex AI, output transcription can arrive before the
        # model_turn audio messages, so make sure response frames are open.
        if not self._bot_is_responding:
            self._bot_is_responding = True
            await self.push_frame(TTSStartedFrame())
            await self.push_frame(LLMFullResponseStartFrame())

        # Push as an LLMTextFrame so the assistant context aggregator records
        # the spoken text into the conversation context.
        await self.push_frame(LLMTextFrame(text))

    async def _handle_msg_grounding_metadata(self, message: LiveServerMessage):
        if message.server_content and message.server_content.grounding_metadata:
            grounding_metadata = message.server_content.grounding_metadata
            await self._process_grounding_metadata(grounding_metadata, self._search_result_buffer)

    async def _process_grounding_metadata(
        self, grounding_metadata: GroundingMetadata, search_result: str = ""
    ):
        if not grounding_metadata:
            return

        rendered_content = None
        if (
            grounding_metadata.search_entry_point
            and grounding_metadata.search_entry_point.rendered_content
        ):
            rendered_content = grounding_metadata.search_entry_point.rendered_content

        origins: List[LLMSearchOrigin] = []
        if grounding_metadata.grounding_chunks and grounding_metadata.grounding_supports:
            chunk_to_origin: Dict[int, LLMSearchOrigin] = {}
            for index, chunk in enumerate(grounding_metadata.grounding_chunks):
                if chunk.web:
                    origin = LLMSearchOrigin(
                        site_uri=chunk.web.uri, site_title=chunk.web.title, results=[]
                    )
                    chunk_to_origin[index] = origin
                    origins.append(origin)

            for support in grounding_metadata.grounding_supports:
                if support.segment and support.grounding_chunk_indices:
                    text = support.segment.text or ""
                    confidence_scores = support.confidence_scores or []
                    for chunk_index in support.grounding_chunk_indices:
                        if chunk_index in chunk_to_origin:
                            result = LLMSearchResult(text=text, confidence=confidence_scores)
                            chunk_to_origin[chunk_index].results.append(result)

        search_frame = LLMSearchResponseFrame(
            search_result=search_result, origins=origins, rendered_content=rendered_content
        )
        await self.push_frame(search_frame)

    async def _handle_msg_usage_metadata(self, message: LiveServerMessage):
        if not message.usage_metadata:
            return
        usage = message.usage_metadata
        prompt_tokens = usage.prompt_token_count or 0
        completion_tokens = usage.response_token_count or 0
        total_tokens = usage.total_token_count or (prompt_tokens + completion_tokens)
        tokens = LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_read_input_tokens=usage.cached_content_token_count,
            reasoning_tokens=usage.thoughts_token_count,
        )
        await self.start_llm_usage_metrics(tokens)

    def _handle_msg_resumption_update(self, message: LiveServerMessage):
        update = message.session_resumption_update
        if update.resumable and update.new_handle:
            self._session_resumption_handle = update.new_handle

    async def _handle_send_error(self, error: Exception):
        if self._disconnecting or not self._session:
            return
        await self.push_error(ErrorFrame(error=f"Send error: {error}"))

    #
    # context aggregator
    #

    def create_context_aggregator(
        self,
        context: OpenAILLMContext,
        *,
        user_params=None,
        assistant_params=None,
    ):
        """Create a context aggregator pair for Gemini Live.

        Reuses the Google context aggregators (which convert to/from Google's
        message format and handle function-call bookkeeping).

        Args:
            context: The LLM context to aggregate into.
            user_params: Parameters for user message aggregation.
            assistant_params: Parameters for assistant message aggregation.

        Returns:
            A GoogleContextAggregatorPair.
        """
        # Imported lazily to avoid a circular import at module load time.
        from unleashx.processors.aggregators.llm_response import (
            LLMAssistantAggregatorParams,
            LLMUserAggregatorParams,
        )
        from unleashx.services.google.llm import (
            GoogleAssistantContextAggregator,
            GoogleContextAggregatorPair,
            GoogleLLMContext,
            GoogleUserContextAggregator,
        )

        class _GeminiLiveUserContextAggregator(GoogleUserContextAggregator):
            """User aggregator that ALWAYS records the user's turn to context.

            The standard aggregator drops the user aggregation when "not
            interrupting while the bot is speaking" (the interruption strategy
            says no, or emulated-VAD interruptions are off). For speech-to-speech
            that loses most user transcripts: the model's transcription lags its
            audio by ~1s, so a user turn usually arrives while the bot is already
            replying. Interruption here is driven by the model's own real-time
            signal (see ``_broadcast_interruption``), not by this aggregator, so
            we record the user's turn unconditionally and never interrupt from
            here.
            """

            async def push_aggregation(self):
                if len(self._aggregation) > 0:
                    await self._process_aggregation()

        context.set_llm_adapter(self.get_llm_adapter())
        if isinstance(context, OpenAILLMContext):
            context = GoogleLLMContext.upgrade_to_google(context)

        # Ensure a late transcript that arrives while the bot is speaking is
        # still bracketed into a user turn (emulated) rather than dropped before
        # it can be recorded. The actual interruption is gated separately by the
        # interruption strategy (NeverInterruptStrategy for S2S), so enabling
        # this does not cause the bot to be interrupted.
        up = user_params or LLMUserAggregatorParams()
        try:
            up.enable_emulated_vad_interruptions = True
        except Exception:
            pass

        user = _GeminiLiveUserContextAggregator(context, params=up)
        assistant = GoogleAssistantContextAggregator(
            context, params=assistant_params or LLMAssistantAggregatorParams()
        )
        return GoogleContextAggregatorPair(_user=user, _assistant=assistant)
