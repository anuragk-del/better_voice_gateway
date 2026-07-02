#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Google Gemini Live API streaming Speech-to-Text service.

This module provides :class:`GeminiLiveSTTService`, which transcribes caller
audio using the Gemini **Live API** (``client.aio.live.connect``, WebSocket) via
the ``google-genai`` SDK (API key auth). Unlike
:mod:`unleashx.services.google.stt` (Google *Cloud* Speech-to-Text V2, gRPC +
service account), this talks to the Gemini API directly.

Gemini has no purpose-built streaming STT. Instead, the Live API — a
*conversational* speech model — exposes **input audio transcription** as a
side-channel. We enable it, stream the caller's audio in, and consume only the
``input_transcription`` text, deliberately IGNORING the model's own generated
reply (``model_turn`` / ``response.data``).

Tuned for **low latency**:

* The model's auto-response is **suppressed** (automatic activity detection is
  disabled and we never send an activity-end), so no compute/latency/cost is
  spent generating a reply we would only discard.
* Finalization is driven by the **pipeline's VAD** (``UserStoppedSpeakingFrame``)
  plus a short grace window to catch trailing transcription, rather than the Live
  API's ``turn_complete`` (which only fires after the discarded reply generates).
  Interim deltas are emitted as ``InterimTranscriptionFrame`` as they arrive.
* The Live API auto-detects the input language. The configured language is used
  to stamp emitted frames (and as a best-effort label); it is not currently
  passed to the API as a hard constraint.

Note: this requires VAD enabled in the pipeline (it drives finalization). The
Live API input audio is fixed at 16 kHz, 16-bit, mono PCM, so incoming audio is
resampled to that rate before being sent.
"""

import asyncio
from typing import AsyncGenerator, Optional

from loguru import logger
from pydantic import BaseModel

from unleashx.audio.utils import create_stream_resampler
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
from unleashx.utils.asyncio.watchdog_async_iterator import WatchdogAsyncIterator
from unleashx.utils.network import exponential_backoff_time
from unleashx.utils.time import time_now_iso8601
from unleashx.utils.tracing.service_decorators import traced_stt

try:
    from google import genai
    from google.genai import types
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "In order to use Google Gemini Live STT, you need to `pip install google-genai`. "
        "Also set the `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) environment variable."
    )
    raise Exception(f"Missing module: {e}")


__all__ = ["GeminiLiveSTTService", "GEMINI_LIVE_STT_DEFAULT_MODEL"]


# Default Live API model. Must be a "live" model; the dedicated *-tts and Cloud
# STT models do NOT work with the Live API.
GEMINI_LIVE_STT_DEFAULT_MODEL = "gemini-live-2.5-flash"

# The Live API always consumes 16 kHz, 16-bit, mono PCM input, so we resample
# incoming audio (e.g. 8 kHz telephony) to this rate before sending.
GEMINI_LIVE_INPUT_SAMPLE_RATE = 16000

# After the pipeline VAD says the caller stopped, wait this long for trailing
# transcription deltas before emitting the final, so we don't clip the last word.
GEMINI_LIVE_STT_FINAL_GRACE_S = 0.3


class GeminiLiveSTTService(STTService):
    """Streaming speech-to-text over the Gemini Live API (WebSocket).

    Opens a persistent Live session for the duration of the call, streams caller
    audio in via ``send_realtime_input``, and emits transcription frames from the
    session's ``input_transcription`` channel. The session is reconnected
    automatically if it expires mid-call.

    Note:
        Requires a Gemini API key (``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``). The
        model MUST be a Live API model (e.g. ``gemini-2.0-flash-live-001``).
        See the module docstring for cost and behavior trade-offs.
    """

    class InputParams(BaseModel):
        """Input parameters for Gemini Live STT configuration.

        Parameters:
            language: BCP-47 language code from config (e.g. "hi", "en"). Used to
                stamp emitted transcription frames. The Live API auto-detects the
                spoken language; this is not currently a hard constraint.
            disable_model_response: Deprecated / no-op. The 2.5 live models only
                emit input_transcription under automatic activity detection, so
                VAD is now always enabled and the model's generated reply is
                discarded by the receive loop. Kept for backward compatibility.
        """

        language: Optional[str] = None
        disable_model_response: bool = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str = GEMINI_LIVE_STT_DEFAULT_MODEL,
        sample_rate: Optional[int] = None,
        api_version: str = "v1beta",
        final_grace_s: float = GEMINI_LIVE_STT_FINAL_GRACE_S,
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        """Initialize the Gemini Live STT service.

        Args:
            api_key: Gemini API key (from Google AI Studio).
            model: Live API model name (must be a "live" model).
            sample_rate: Pipeline input sample rate in Hz. If None, taken from the
                StartFrame. Audio is resampled to 16 kHz before being sent.
            api_version: Gemini API version for the Live API. The 2.5 live models
                are served under "v1beta" (the SDK default); "v1alpha" is only
                needed for advanced features (affective/proactive audio) and
                reports the 2.5 models "not found for API version v1alpha".
            final_grace_s: Seconds to wait after VAD-stop for trailing
                transcription before emitting the final frame.
            params: Language / behavior configuration parameters.
            **kwargs: Additional arguments passed to parent STTService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)

        params = params or GeminiLiveSTTService.InputParams()

        self.set_model_name(model)
        self._settings = {
            "language": params.language,
            "disable_model_response": params.disable_model_response,
        }
        self._final_grace_s = final_grace_s

        # The 2.5 live models are served under v1beta (the SDK default); v1alpha
        # only adds advanced features and reports them "not found".
        self._client = genai.Client(
            api_key=api_key, http_options={"api_version": api_version}
        )
        self._resampler = create_stream_resampler()
        # Built once so a missing SDK type fails fast at construction, not in a
        # silent reconnect loop.
        self._live_config = self._build_live_config()

        # Streaming state.
        self._session = None
        self._session_task = None
        self._audio_queue: Optional[asyncio.Queue] = None
        self._interim_buffer: str = ""
        self._audio_duration_sec: float = 0.0
        self._final_task = None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Gemini Live STT reports timing and usage metrics.
        """
        return True

    async def set_language(self, language: Language):
        """Update the language stamped on transcription frames.

        The Live API auto-detects the spoken language, so this only affects the
        label on emitted frames; no reconnect is required.

        Args:
            language: The language to record on transcriptions.
        """
        logger.info(f"{self}: switching STT language to [{language}]")
        self._settings["language"] = language.value if isinstance(language, Language) else language

    def _frame_language(self) -> Optional[Language]:
        """Resolve the configured language string to a Language enum (or None)."""
        lang = self._settings.get("language")
        if not lang:
            return None
        try:
            return Language(lang)
        except ValueError:
            return None

    def _build_live_config(self) -> "types.LiveConnectConfig":
        """Build the LiveConnectConfig for a transcription-only session.

        ``input_audio_transcription`` is the STT output channel we consume; it is
        produced regardless of response modality. ``response_modalities`` is set
        to ["AUDIO"] because that is the only modality supported by *all* Live
        models (native-audio models reject TEXT with a 1007 error).

        Automatic activity detection (VAD) is left ENABLED: it segments the
        caller's speech so the model emits ``input_transcription``. The 2.5 live
        models do not emit transcription under the old manual-activity trick
        (open one window, never close it), so we rely on automatic VAD instead.
        The model's own generated audio reply is ignored by ``_receive_loop``.
        """
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )

    async def start(self, frame: StartFrame):
        """Start the service and open the Live session.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close the Live session.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close the Live session.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def _connect(self):
        """Start the background session task and the audio queue."""
        if self._session_task:
            return
        self._audio_queue = asyncio.Queue()
        self._interim_buffer = ""
        self._session_task = self.create_task(self._session_loop())

    async def _disconnect(self):
        """Tear down the session task and flush the final usage metric."""
        await self._cancel_pending_final()
        if self._session_task:
            await self.cancel_task(self._session_task)
            self._session_task = None
        self._session = None

        # Emit the cumulative duration so cost reflects the full stream even if no
        # final flush happened near the end (the cost tracker keeps the max).
        if self._audio_duration_sec > 0:
            try:
                await self.start_stt_usage_metrics(self._audio_duration_sec)
            except Exception as e:
                logger.debug(f"{self}: failed to emit final STT usage metric: {e}")

        self._interim_buffer = ""
        self._audio_duration_sec = 0.0
        self._audio_queue = None

    async def _session_loop(self):
        """Maintain a persistent Live session, reconnecting on expiry/error."""
        reconnects = 0
        while True:
            try:
                async with self._client.aio.live.connect(
                    model=self.model_name, config=self._live_config
                ) as session:
                    self._session = session
                    reconnects = 0
                    logger.debug(f"{self}: Gemini Live STT session connected")
                    await self._run_session(session)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"{self}: Gemini Live STT session ended, reconnecting: {e}")
            finally:
                self._session = None
                # Don't stitch a partial utterance across a reconnect gap.
                self._interim_buffer = ""

            reconnects += 1
            await asyncio.sleep(exponential_backoff_time(reconnects))
            self.reset_watchdog()

    async def _run_session(self, session):
        """Run the send and receive loops until either ends, then tear both down."""
        # Automatic activity detection (VAD) is enabled in the live config, so we
        # do not send manual activity_start/activity_end — the model segments
        # speech itself and streams input_transcription as audio arrives.
        send_task = asyncio.create_task(self._send_loop(session))
        receive_task = asyncio.create_task(self._receive_loop(session))
        tasks = {send_task, receive_task}
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            # Re-raise any error so the session loop reconnects.
            for task in done:
                exc = task.exception()
                if exc is not None:
                    raise exc
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            for task in tasks:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

    async def _send_loop(self, session):
        """Drain the audio queue into the open Live session."""
        while True:
            audio = await self._audio_queue.get()
            await session.send_realtime_input(
                audio=types.Blob(
                    data=audio,
                    mime_type=f"audio/pcm;rate={GEMINI_LIVE_INPUT_SAMPLE_RATE}",
                )
            )

    async def _receive_loop(self, session):
        """Consume input-transcription messages and emit transcription frames.

        Only ``server_content.input_transcription`` (the caller's audio) is used;
        the model's generated reply (``model_turn`` / ``response.data``) is
        ignored so it is never mistaken for the caller's words.
        """
        async for response in WatchdogAsyncIterator(
            session.receive(), manager=self.task_manager
        ):
            server_content = getattr(response, "server_content", None)
            if server_content is None:
                continue

            transcription = getattr(server_content, "input_transcription", None)
            text = getattr(transcription, "text", None) if transcription else None
            if text:
                self._interim_buffer += text
                await self.stop_ttfb_metrics()
                await self.push_frame(
                    InterimTranscriptionFrame(
                        self._interim_buffer.strip(),
                        self._user_id,
                        time_now_iso8601(),
                        self._frame_language(),
                    )
                )

            # Finalization is VAD-driven (see process_frame); we don't wait on
            # the API's turn_complete, which only fires after the (discarded)
            # model reply is generated.

    async def _flush_final(self):
        """Emit the accumulated buffer as a final TranscriptionFrame and reset."""
        transcript = self._interim_buffer.strip()
        self._interim_buffer = ""
        if not transcript:
            return

        await self.stop_ttfb_metrics()
        await self.push_frame(
            TranscriptionFrame(
                transcript,
                self._user_id,
                time_now_iso8601(),
                self._frame_language(),
            )
        )
        await self.stop_processing_metrics()
        await self._handle_transcription(transcript, is_final=True, language=self._frame_language())

        if self._audio_duration_sec > 0:
            await self.start_stt_usage_metrics(self._audio_duration_sec)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Tracing hook for final transcriptions (no-op body, see @traced_stt)."""
        pass

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Queue an audio chunk for streaming transcription.

        Audio is resampled to 16 kHz and enqueued; transcription frames are
        pushed asynchronously by the background receive loop.

        Args:
            audio: Raw 16-bit mono PCM audio bytes at the pipeline sample rate.

        Yields:
            Frame: None (transcriptions are pushed via the background task).
        """
        if self.sample_rate:
            self._audio_duration_sec += len(audio) / (self.sample_rate * 2)

        if self.sample_rate and self.sample_rate != GEMINI_LIVE_INPUT_SAMPLE_RATE:
            audio = await self._resampler.resample(
                audio, self.sample_rate, GEMINI_LIVE_INPUT_SAMPLE_RATE
            )

        await self.start_ttfb_metrics()
        if self._audio_queue is not None:
            await self._audio_queue.put(audio)
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Drive metrics and VAD-based finalization.

        On ``UserStartedSpeakingFrame`` we start metrics and cancel any pending
        finalize (the caller resumed). On ``UserStoppedSpeakingFrame`` we schedule
        a finalize after a short grace window to catch trailing transcription.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            await self._cancel_pending_final()
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._schedule_final()

    async def _schedule_final(self):
        """Schedule a grace-delayed finalize after the caller stops speaking."""
        await self._cancel_pending_final()
        self._final_task = self.create_task(self._final_after_grace())

    async def _cancel_pending_final(self):
        """Cancel a pending grace-delayed finalize, if any."""
        if self._final_task:
            await self.cancel_task(self._final_task)
            self._final_task = None

    async def _final_after_grace(self):
        """Wait the grace window for trailing transcription, then flush the final."""
        await asyncio.sleep(self._final_grace_s)
        self.reset_watchdog()
        await self._flush_final()
        self._final_task = None
