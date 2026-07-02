
"""Azure Speech-to-Text service implementation for unleashx.

This module provides speech-to-text functionality using Azure Cognitive Services
Speech SDK for real-time audio transcription.
"""

import asyncio
from typing import AsyncGenerator, List, Optional

from loguru import logger

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    StartFrame,
    TranscriptionFrame,
)
from unleashx.services.azure.common import language_to_azure_language
from unleashx.services.stt_service import STTService
from unleashx.transcriptions.language import Language
from unleashx.utils.time import time_now_iso8601
from unleashx.utils.tracing.service_decorators import traced_stt

try:
    from azure.cognitiveservices.speech import (
        CancellationReason,
        PropertyId,
        ResultReason,
        SpeechConfig,
        SpeechRecognizer,
    )
    from azure.cognitiveservices.speech.audio import (
        AudioStreamFormat,
        PushAudioInputStream,
    )
    from azure.cognitiveservices.speech.dialog import AudioConfig
    from azure.cognitiveservices.speech.languageconfig import AutoDetectSourceLanguageConfig
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Azure, you need to `pip install unleashx-ai[azure]`.")
    raise Exception(f"Missing module: {e}")


class AzureSTTService(STTService):
    """Azure Speech-to-Text service for real-time audio transcription.

    This service uses Azure Cognitive Services Speech SDK to convert speech
    audio into text transcriptions. It supports continuous recognition and
    provides real-time transcription results with timing information.
    """

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        language: Language = Language.EN_US,
        sample_rate: Optional[int] = None,
        endpoint_id: Optional[str] = None,
        candidate_languages: Optional[List[Language]] = None,
        continuous_language_id: bool = True,
        **kwargs,
    ):
        """Initialize the Azure STT service.

        Args:
            api_key: Azure Cognitive Services subscription key.
            endpoint: Azure Speech service endpoint URL.
            language: Language for speech recognition when not using candidate_languages.
            sample_rate: Audio sample rate in Hz. If None, uses service default.
            endpoint_id: Custom model endpoint id.
            candidate_languages: Optional list of candidate languages for auto-detection.
                When set, uses SpeechRecognizer with AutoDetectSourceLanguageConfig
                (up to 4 for at-start or 10 for continuous identification).
            continuous_language_id: When using candidate_languages, use continuous language
                detection (default True). If False, language is detected only at start.
            **kwargs: Additional arguments passed to parent STTService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)

        # Use the same approach as the working test file
        # The endpoint should be like: wss://centralindia.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1
        if endpoint.startswith("https://"):
            # Convert to the proper STT endpoint format like the working test
            if "api.cognitive.microsoft.com" in endpoint:
                wss_endpoint = endpoint.replace("https://", "wss://")
                wss_endpoint = wss_endpoint.replace("api.cognitive.microsoft.com", "stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1")
            else:
                wss_endpoint = endpoint
        else:
            wss_endpoint = endpoint

        logger.info(f"Azure STT: Using endpoint: {wss_endpoint}")
        self._speech_config = SpeechConfig(
            subscription=api_key,
            endpoint=wss_endpoint
        )

        self._candidate_languages = candidate_languages
        self._continuous_language_id = continuous_language_id
        self._auto_detect_config = None

        if candidate_languages and len(candidate_languages) > 0:
            # Build Azure locale strings for candidate languages
            azure_locales = []
            for lang in candidate_languages:
                locale = language_to_azure_language(lang)
                if locale and locale not in azure_locales:
                    azure_locales.append(locale)
            if azure_locales:
                self._auto_detect_config = AutoDetectSourceLanguageConfig(languages=azure_locales)
                if continuous_language_id:
                    self._speech_config.set_property(
                        PropertyId.SpeechServiceConnection_LanguageIdMode, "Continuous"
                    )
                logger.info(
                    f"Azure STT: Using candidate languages (continuous={continuous_language_id}): {azure_locales}"
                )
            else:
                self._candidate_languages = None

        if not self._auto_detect_config:
            self._speech_config.speech_recognition_language = language_to_azure_language(language)

        if endpoint_id:
            self._speech_config.endpoint_id = endpoint_id

        self._audio_stream = None
        self._speech_recognizer = None
        self._settings = {
            "endpoint": endpoint,
            "language": language_to_azure_language(language),
            "sample_rate": sample_rate,
        }

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate performance metrics.

        Returns:
            True as this service supports metrics generation.
        """
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Process audio data for speech-to-text conversion.

        Feeds audio data to the Azure speech recognizer for processing.
        Recognition results are handled asynchronously through callbacks.

        Args:
            audio: Raw audio bytes to process.

        Yields:
            None - actual transcription frames are pushed via callbacks.
        """
        await self.start_processing_metrics()
        await self.start_ttfb_metrics()
        if self._audio_stream:
            self._audio_stream.write(audio)
        else:
            logger.warning("Azure STT: Audio stream not initialized")
        yield None

    async def start(self, frame: StartFrame):
        """Start the speech recognition service.

        Initializes the Azure speech recognizer with audio stream configuration
        and begins continuous speech recognition.

        Args:
            frame: Frame indicating the start of processing.
        """
        await super().start(frame)

        if self._audio_stream:
            return

        logger.info(f"Azure STT: Initializing with sample_rate={self.sample_rate}, endpoint={self._settings['endpoint']}")
        
        stream_format = AudioStreamFormat(samples_per_second=self.sample_rate, channels=1)
        self._audio_stream = PushAudioInputStream(stream_format)

        audio_config = AudioConfig(stream=self._audio_stream)

        # Use SpeechRecognizer for both single-language and candidate-languages (like Vocode).
        # With auto_detect_source_language_config, SpeechRecognizer supports language ID and full event API.
        if self._auto_detect_config:
            self._speech_recognizer = SpeechRecognizer(
                speech_config=self._speech_config,
                audio_config=audio_config,
                auto_detect_source_language_config=self._auto_detect_config,
            )
        else:
            self._speech_recognizer = SpeechRecognizer(
                speech_config=self._speech_config, audio_config=audio_config
            )
        self._speech_recognizer.recognized.connect(self._on_handle_recognized)
        self._speech_recognizer.recognizing.connect(self._on_handle_recognizing)
        self._speech_recognizer.canceled.connect(self._on_handle_canceled)
        self._speech_recognizer.session_started.connect(self._on_session_started)
        self._speech_recognizer.session_stopped.connect(self._on_session_stopped)
        logger.info("Azure STT: Starting continuous recognition...")
        self._speech_recognizer.start_continuous_recognition_async()
        logger.info("Azure STT: Continuous recognition started")

    async def stop(self, frame: EndFrame):
        """Stop the speech recognition service.

        Cleanly shuts down the Azure speech recognizer and closes audio streams.

        Args:
            frame: Frame indicating the end of processing.
        """
        await super().stop(frame)

        if self._speech_recognizer:
            self._speech_recognizer.stop_continuous_recognition_async()

        if self._audio_stream:
            self._audio_stream.close()

    async def cancel(self, frame: CancelFrame):
        """Cancel the speech recognition service.

        Immediately stops recognition and closes resources.

        Args:
            frame: Frame indicating cancellation.
        """
        await super().cancel(frame)

        if self._speech_recognizer:
            self._speech_recognizer.stop_continuous_recognition_async()

        if self._audio_stream:
            self._audio_stream.close()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Handle a transcription result with tracing."""
        await self.stop_ttfb_metrics()
        await self.stop_processing_metrics()

    def _on_handle_recognized(self, event):
        logger.debug(f"Azure STT event received: reason={event.result.reason}, text='{event.result.text}'")

        if event.result.reason == ResultReason.RecognizedSpeech and len(event.result.text) > 0:
            logger.info(f"Azure STT recognized: '{event.result.text}'")
            # When using candidate_languages, detected language is in result properties
            language = None
            if hasattr(event.result, "properties") and event.result.properties.get(
                PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult
            ):
                language = event.result.properties[
                    PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult
                ]
            if not language:
                language = getattr(event.result, "language", None) or self._settings.get("language")
            frame = TranscriptionFrame(
                event.result.text,
                self._user_id,
                time_now_iso8601(),
                language,
                result=event,
            )
            asyncio.run_coroutine_threadsafe(
                self._handle_transcription(event.result.text, True, language), self.get_event_loop()
            )
            asyncio.run_coroutine_threadsafe(self.push_frame(frame), self.get_event_loop())
        elif event.result.reason == ResultReason.NoMatch:
            logger.warning(f"Azure STT no match: {event.result.no_match_details}")
        elif event.result.reason == ResultReason.Canceled:
            logger.error(f"Azure STT canceled: {event.result.cancellation_details.reason}")
            if event.result.cancellation_details.reason == CancellationReason.Error:
                logger.error(f"Azure STT error: {event.result.cancellation_details.error_details}")
        else:
            logger.debug(f"Azure STT other reason: {event.result.reason}")

    def _on_handle_recognizing(self, event):
        """Handle interim recognition results."""
        if event.result and event.result.text.strip():
            logger.debug(f"Azure STT recognizing: '{event.result.text}'")

    def _on_handle_canceled(self, event):
        """Handle recognition cancellation."""
        logger.error(f"Azure STT canceled: {event.result.cancellation_details.reason}")
        if event.result.cancellation_details.reason == CancellationReason.Error:
            logger.error(f"Azure STT error details: {event.result.cancellation_details.error_details}")

    def _on_session_started(self, event):
        """Handle session start."""
        logger.info("Azure STT: Session started")

    def _on_session_stopped(self, event):
        """Handle session stop."""
        logger.info("Azure STT: Session stopped")