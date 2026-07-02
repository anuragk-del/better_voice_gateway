"""Voicemail detection using OpenAI LLM.

This module provides voicemail detection capabilities by analyzing transcriptions
using OpenAI's language model to determine if the incoming audio is a voicemail greeting.
"""

import asyncio
import json
from typing import Optional
from dataclasses import dataclass

from loguru import logger

from unleashx.frames.frames import (
    Frame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSAudioRawFrame,
    EndTaskFrame,
)
from unleashx.processors.frame_processor import FrameDirection, FrameProcessor
from unleashx.services.llm_service import LLMService


@dataclass
class VoicemailDetectionConfig:
    """Configuration for voicemail detection.

    Parameters:
        enabled: Whether voicemail detection is enabled. Defaults to False.
        message: Custom message to send when voicemail is detected. 
                 Defaults to "I am ending the call as it is going to the voicemail."
        check_interval_seconds: How often to check for voicemail (in seconds).
            Defaults to 3.0 seconds.
        min_text_length: Minimum accumulated text length before checking.
            Defaults to 20 characters.
        detection_threshold: Confidence threshold for voicemail detection (0.0-1.0).
            Defaults to 0.7.
        max_accumulation_time: Maximum time to accumulate text before checking.
            Defaults to 5.0 seconds.
        api_timeout_seconds: Timeout for voicemail detection API calls (in seconds).
            Defaults to 5.0 seconds to prevent hanging.
    """

    enabled: bool = False
    message: str = "I am ending the call as it is going to the voicemail."
    check_interval_seconds: float = 3.0
    min_text_length: int = 20
    detection_threshold: float = 0.7
    max_accumulation_time: float = 5.0
    api_timeout_seconds: float = 5.0


class VoicemailDetectorProcessor(FrameProcessor):
    """Processor that detects voicemail greetings from transcriptions.

    Monitors TranscriptionFrame instances, accumulates text, and uses OpenAI LLM
    to determine if the incoming audio is a voicemail greeting.
    """

    def __init__(
        self,
        *,
        llm: LLMService,
        config: Optional[VoicemailDetectionConfig] = None,
        **kwargs,
    ):
        """Initialize the voicemail detector processor.

        Args:
            llm: The LLM service to use for voicemail detection.
            config: Configuration for voicemail detection behavior.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._llm = llm
        self._config = config or VoicemailDetectionConfig()
        self._accumulated_text = ""
        self._accumulation_start_time: Optional[float] = None
        self._is_voicemail_detected = False
        self._check_task: Optional[asyncio.Task] = None
        self._check_count = 0  # Track number of checks performed (max 2)
        self._max_checks = 2  # Only check first 2 user inputs
        self._should_stop_checking = False  # Flag to stop checking after 2 false results
        self._api_call_lock = asyncio.Lock()  # Prevent concurrent API calls
        self._active_check_tasks: set[asyncio.Task] = set()  # Track active check tasks for cleanup
        self._event_fired = False  # Flag to prevent duplicate event firing
        self._event_lock = asyncio.Lock()  # Lock for event firing to prevent race conditions
        
        # Strong voicemail phrases: if transcript contains any of these, treat as voicemail
        # even when the LLM returns false. Includes English and Hindi (and other languages
        # as needed). When STT is Hindi, transcription can be in Hindi (e.g. बीइंग फॉरवर्डेड टू वॉइस).
        # NOTE: phrases like "after the tone" / "after the beep" / "at the tone" /
        # "at the beep" are deliberately NOT in this list because call-screening bots
        # (Google Screen Call, Pixel Call Screen, "I'm an assistant taking calls for X")
        # also use them — those are NOT voicemail. Such ambiguous transcripts go to the
        # LLM check instead, which knows to distinguish screening from voicemail.
        self._strong_voicemail_phrases = (
            # English
            "voicemail",
            "voice mail",
            "voice-mail",
            "voice mail.",
            "recording you may hang up",
            "you may hang up",
            "leave a message",
            "leave your message",
            "being forwarded to voice",
            "forwarded to voicemail",
            # Hindi (Devanagari) – STT Hindi can produce Hindi transcriptions
            "वॉइस",
            "वॉइस मेल",
            "फॉरवर्डेड टू वॉइस",
            "बीइंग फॉरवर्डेड टू वॉइस",
        )

        # Register event handler
        self._register_event_handler("on_voicemail_detected")
        
        # Log initialization details
        logger.info(
            f"📞 VoicemailDetectorProcessor initialized: enabled={self._config.enabled}, "
            f"min_text_length={self._config.min_text_length}, "
            f"threshold={self._config.detection_threshold}, "
            f"max_checks={self._max_checks}, "
            f"LLM_type={type(self._llm).__name__}, "
            f"has_client={hasattr(self._llm, '_client')}"
        )
        self._voicemail_detection_prompt = """You are a voicemail detection system. Your task is to analyze a call transcription and determine whether it is a voicemail greeting.

LANGUAGE: The transcription can be in ANY language (e.g. English, Hindi, Spanish, or any other). Voicemail phrases may appear in any language or script (e.g. "leave a message", "बीइंग फॉरवर्डेड टू वॉइस", "forwarded to voicemail"). Detect voicemail based on meaning and intent, not on the language of the text. Your answer must work for all languages.

================================================================================
CRITICAL DISTINCTION — VOICEMAIL vs CALL-SCREENING BOT
================================================================================

VOICEMAIL: the caller is being asked to LEAVE A MESSAGE. The recipient is NOT going to be connected during this call. Examples:
- "Hi, you've reached Sarah. I can't take your call. Please leave a message after the tone and I'll get back to you."
- "The person you are calling is not available. Please leave a message."
- "This is Anchit's voicemail. Leave a message and I'll call you back."

CALL-SCREENING BOT (NOT voicemail!): the caller is being asked to identify themselves so the message/identity can be PASSED TO A HUMAN who will then decide to pick up. Examples:
- "Hi, [name] is using a service to screen calls. Please record your name and reason." → screening, NOT voicemail
- "I'm an assistant taking calls for [name]. Who is calling and what is this regarding?" → screening, NOT voicemail
- "This is Google. The person you're calling is using Call Screen. After the tone, say your name and reason for calling." → screening, NOT voicemail
- "You record your name and reason." (terse screening prompt) → screening, NOT voicemail
- "Wait while I connect the human / let them know" → screening, NOT voicemail
- "Truecaller assistant — what is your name?" → screening, NOT voicemail

THE KEY DIFFERENCE:
- VOICEMAIL = "leave me a message, I'll get back to you LATER" (no live human is going to come on)
- SCREENING = "tell me who you are and why, I'll CONNECT YOU TO A HUMAN now" (a live human is expected to pick up)

If the message implies a HUMAN will be CONNECTED, TRANSFERRED, or NOTIFIED on this same call → it is SCREENING, NOT voicemail. Even if it uses phrases like "after the tone" or "record your name", it is screening (NOT voicemail) when there is any indication of an upcoming human connection.

If the message implies the caller should leave a one-way message and the recipient will respond LATER (or not at all on this call) → it is VOICEMAIL.

When in doubt and the transcript only says "record your name and reason" / "after the tone" with no mention of "connecting", "transferring", "leave a message", or "get back to you" — prefer SCREENING (return is_voicemail=false), because real voicemail almost always uses the explicit phrase "leave a message" / "leave your name and number".

================================================================================

A voicemail greeting typically has MOST of the following characteristics:
- It is automated or pre-recorded
- The speaker is NOT interacting or responding dynamically
- It asks the caller to LEAVE A MESSAGE (this is the strongest signal)
- It mentions voicemail, mailbox, or an answering service
- It includes phrases (in ANY language) such as:
  - "leave a message", "leave your name and number", "we will get back to you"
  - "cannot take your call", "unavailable to answer", "not able to answer"
  - "call has been forwarded", "forwarded to voicemail", "has been forwarded"
  - "you may hang up", "recording you may hang up"
  - In Hindi/other languages: e.g. "वॉइस", "फॉरवर्डेड टू वॉइस", or any same-meaning phrases

A voicemail greeting typically DOES NOT:
- Ask the caller to stay on the line
- Say "please hold", "I'll connect you", "wait while I connect" (those are IVR / screening, NOT voicemail)
- Sound like a live agent or IVR routing menu
- Include conversational back-and-forth
- Promise to TRANSFER or NOTIFY a human now

IMPORTANT DISTINCTIONS:
- "Please stay on the line", "please hold", "connecting your call" → NOT voicemail (IVR / screening)
- "I'll connect you to [name]", "wait while I connect", "let me notify them" → NOT voicemail (screening)
- "Please record your name and reason" with no "leave a message" → SCREENING, NOT voicemail
- "The person you are calling is not available" followed by "leave a message" → IS voicemail
- "Call has been forwarded" or "forwarded to voice/voicemail" → IS voicemail
- A short automated prompt that ONLY asks for caller identity without mentioning "message" or "get back to you" → likely SCREENING, NOT voicemail

Analyze the transcription carefully and respond with ONLY a JSON object in this exact format:

{{
  "is_voicemail": true or false,
  "confidence": 0.0 to 1.0
}}

Transcription to analyze:
{transcription}

JSON response:
"""

    async def _check_for_voicemail(self, text: str) -> bool:
        """Check if the accumulated text indicates a voicemail greeting.

        This method is designed to be non-blocking and safe for concurrent calls.
        It uses timeouts and proper error handling to ensure it doesn't affect call quality.

        Args:
            text: The accumulated transcription text to analyze.

        Returns:
            True if voicemail is detected, False otherwise.
        """
        # Check if we've already exceeded max checks
        if self._check_count >= self._max_checks:
            logger.info(f"📞 Voicemail check skipped: already completed {self._check_count} checks (maximum: {self._max_checks})")
            self._should_stop_checking = True
            return False

        # Early keyword match: allow detection even for short transcripts.
        # Covers English ("Voicemail.") and other languages (e.g. Hindi "बीइंग फॉरवर्डेड टू वॉइस").
        text_stripped = (text or "").strip()
        text_lower = text_stripped.lower()
        if text_stripped:
            for phrase in self._strong_voicemail_phrases:
                # Match in lower for English; for scripts without case (e.g. Devanagari), phrase is unchanged by lower
                if phrase in text_lower or phrase in text_stripped:
                    logger.info(
                        f"📞 Voicemail keyword match (early): transcript contains '{phrase}' "
                        f"({len(text_stripped)} chars) -> treating as voicemail"
                    )
                    return True

        if not text_stripped or len(text_stripped) < self._config.min_text_length:
            logger.debug(
                f"📞 Voicemail check skipped: text length {len(text_stripped) if text_stripped else 0} "
                f"< {self._config.min_text_length} (min required: {self._config.min_text_length})"
            )
            return False

        # Ensure text is not empty after stripping
        text = text_stripped
        if not text:
            logger.debug("📞 Voicemail check skipped: text is empty after stripping")
            return False

        # Use lock to prevent concurrent API calls from the same detector instance
        # This ensures we don't make multiple simultaneous API calls for the same call
        async with self._api_call_lock:
            # Double-check after acquiring lock (another task might have incremented)
            if self._check_count >= self._max_checks:
                return False

            # Increment check count before making the API call (only count actual API calls)
            self._check_count += 1
            logger.info(f"📞 Performing voicemail check #{self._check_count} of {self._max_checks}")

            try:
                # Check if LLM service has OpenAI client access
                # This works for OpenAILLMService and services that inherit from BaseOpenAILLMService
                if hasattr(self._llm, "_client"):
                    client = self._llm._client
                    model = getattr(self._llm, "model_name", "gpt-4o-mini")
                    logger.debug(f"📞 Using LLM model '{model}' for voicemail detection")
                else:
                    logger.error(
                        f"❌ Voicemail detection requires an OpenAI-compatible LLM service. "
                        f"Current LLM service ({type(self._llm).__name__}) does not have OpenAI client access. "
                        f"Voicemail detection will not work."
                    )
                    # Stop checking after this error to avoid repeated failures
                    self._should_stop_checking = True
                    return False

                # Prepare the prompt
                prompt = self._voicemail_detection_prompt.format(transcription=text)

                # Make API call to OpenAI with timeout to prevent hanging
                # This ensures the call doesn't block indefinitely and affect call quality
                logger.info(f"📞 Checking for voicemail (check #{self._check_count} of {self._max_checks})")
                logger.info(f"📞 Transcript to check ({len(text)} chars): '{text}'")
                # Token-limit parameter differs by model: newer OpenAI models (gpt-5.x,
                # o-series) require `max_completion_tokens` and reject `max_tokens`, while
                # older models / some OpenAI-compatible backends only accept `max_tokens`.
                # Try the modern param first and fall back to the legacy one so voicemail
                # detection works across all models instead of erroring out on a 400.
                request_kwargs = dict(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a voicemail detection system. The transcription may be in any language (English, Hindi, or any other). Detect voicemail based on meaning and intent. Always respond with valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,  # Low temperature for consistent classification
                )
                response = None
                token_param_error = None
                for token_param in ("max_completion_tokens", "max_tokens"):
                    try:
                        response = await asyncio.wait_for(
                            client.chat.completions.create(**request_kwargs, **{token_param: 200}),
                            timeout=self._config.api_timeout_seconds
                        )
                        break
                    except asyncio.TimeoutError:
                        logger.warning(f"⚠️ Voicemail detection API call timed out after {self._config.api_timeout_seconds}s - continuing call normally")
                        # On timeout, stop checking to avoid repeated timeouts
                        if self._check_count >= self._max_checks:
                            self._should_stop_checking = True
                        return False
                    except Exception as e:
                        msg = str(e).lower()
                        # Retry with the legacy param only on a param-compatibility error.
                        if "max_tokens" in msg or "max_completion_tokens" in msg or "unsupported" in msg:
                            token_param_error = e
                            continue
                        raise

                if response is None:
                    logger.warning(
                        f"⚠️ Voicemail detection skipped: token-limit param incompatible "
                        f"with model '{model}': {token_param_error}"
                    )
                    if self._check_count >= self._max_checks:
                        self._should_stop_checking = True
                    return False

                # Parse the response (content can be None on models that return empty output)
                response_text = (response.choices[0].message.content or "").strip()
                logger.debug(f"📞 Voicemail detection LLM response: {response_text[:200]}")

                # Try to extract JSON from response
                # Sometimes the model returns text before/after JSON
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                    try:
                        result = json.loads(json_text)
                        
                        is_voicemail = result.get("is_voicemail", False)
                        confidence = result.get("confidence", 0.0)

                        # Keyword fallback: strong voicemail phrases override false LLM result (any language)
                        text_lower = text.lower().strip()
                        for phrase in self._strong_voicemail_phrases:
                            if phrase in text_lower or phrase in text.strip():
                                if not is_voicemail or confidence < self._config.detection_threshold:
                                    logger.info(
                                        f"📞 Voicemail keyword override: transcript contains '{phrase}' -> treating as voicemail"
                                    )
                                is_voicemail = True
                                confidence = max(confidence, 0.9)
                                break

                        # Log full transcript and result for verification
                        logger.info(
                            f"📞 Voicemail detection result: is_voicemail={is_voicemail}, "
                            f"confidence={confidence:.2f}"
                        )
                        logger.info(
                            f"📞 Full transcript checked:\n"
                            f"   '{text}'\n"
                            f"   Result: {'✅ VOICEMAIL DETECTED' if (is_voicemail and confidence >= self._config.detection_threshold) else '❌ Not voicemail'}"
                        )

                        # Check if confidence meets threshold
                        if is_voicemail and confidence >= self._config.detection_threshold:
                            logger.info(f"📞 ✅ VOICEMAIL DETECTED on check #{self._check_count} - stopping further checks")
                            return True
                        else:
                            # False result - check if we should stop after 2 checks
                            if self._check_count >= self._max_checks:
                                logger.info(
                                    f"📞 Voicemail check #{self._check_count} returned false. "
                                    f"Reached maximum of {self._max_checks} checks - stopping voicemail detection."
                                )
                                self._should_stop_checking = True
                                # Cancel periodic check task
                                if self._check_task and not self._check_task.done():
                                    self._check_task.cancel()
                    except json.JSONDecodeError as json_err:
                        logger.error(f"❌ Failed to parse JSON from voicemail detection response: {json_err}")
                        logger.error(f"📄 Full response text: {response_text}")
                        logger.error(f"📄 Extracted JSON text: {json_text}")
                        # On error, also check if we should stop
                        if self._check_count >= self._max_checks:
                            self._should_stop_checking = True
                else:
                    logger.warning(f"⚠️ Could not find JSON in voicemail detection response: {response_text[:200]}")
                    # On error, also check if we should stop
                    if self._check_count >= self._max_checks:
                        self._should_stop_checking = True

            except json.JSONDecodeError as e:
                logger.error(f"❌ Failed to parse JSON from voicemail detection (outer catch): {e}")
                # On error, also check if we should stop
                if self._check_count >= self._max_checks:
                    self._should_stop_checking = True
            except Exception as e:
                # Isolate errors - log but don't let them affect the call
                logger.error(f"⚠️ Error checking for voicemail (isolated, call continues): {e}")
                logger.error(f"📄 Error type: {type(e).__name__}")
                import traceback
                logger.debug(f"📄 Traceback: {traceback.format_exc()}")
                # On error, also check if we should stop
                if self._check_count >= self._max_checks:
                    self._should_stop_checking = True

        return False

    async def _periodic_check(self):
        """Periodically check accumulated text for voicemail."""
        import time

        while not self._is_voicemail_detected and not self._should_stop_checking:
            try:
                await asyncio.sleep(self._config.check_interval_seconds)
                
                if self._is_voicemail_detected or self._should_stop_checking:
                    break

                # Check if we have enough text or enough time has passed
                current_time = time.time()
                should_check = False

                if len(self._accumulated_text) >= self._config.min_text_length:
                    should_check = True
                elif (
                    self._accumulation_start_time
                    and (current_time - self._accumulation_start_time) >= self._config.max_accumulation_time
                ):
                    should_check = True

                if (should_check and self._accumulated_text 
                    and not self._should_stop_checking 
                    and self._check_count < self._max_checks):
                    # Capture text to check to avoid race conditions
                    text_to_check = self._accumulated_text
                    is_voicemail = await self._check_for_voicemail(text_to_check)
                    if is_voicemail:
                        # Use lock to ensure only one event is fired, even if multiple checks detect voicemail
                        async with self._event_lock:
                            if self._event_fired:
                                logger.debug("📞 Voicemail event already fired, skipping duplicate")
                                break
                            
                            self._is_voicemail_detected = True
                            self._event_fired = True
                            logger.info("📞 Voicemail detected!")
                            
                            # Fire event only once
                            await self._call_event_handler("on_voicemail_detected")
                        break
                    elif self._should_stop_checking:
                        # Stop checking after 2 false results
                        logger.info("📞 Stopping periodic voicemail checks after 2 false results")
                        break
                    else:
                        # Reset accumulated text after check to prepare for next distinct input
                        # Use lock to prevent race conditions with new frames arriving
                        async with self._api_call_lock:
                            # Only reset if no new text has been accumulated since the check started
                            if len(self._accumulated_text) <= len(text_to_check):
                                self._accumulated_text = ""
                                self._accumulation_start_time = None
                                logger.debug(f"📞 Reset accumulated text after false voicemail check (periodic)")
                            else:
                                logger.debug(f"📞 Keeping accumulated text ({len(self._accumulated_text)} chars) - new frames arrived during periodic check")
                elif self._check_count >= self._max_checks:
                    # Reached max checks, stop periodic checking
                    logger.info(f"📞 Reached max checks ({self._max_checks}), stopping periodic voicemail checks")
                    self._should_stop_checking = True
                    break

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in periodic voicemail check: {e}")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and monitor for voicemail.

        This method is designed to be non-blocking. Voicemail checks run in
        background tasks to avoid blocking the frame processing pipeline.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # If voicemail was detected, stop processing transcriptions but still pass other frames
            if self._is_voicemail_detected:
                # Don't process or pass transcription frames after voicemail is detected
                return

            # If we've stopped checking (after 2 checks), skip voicemail detection logic
            # but still pass frames through so bot can continue responding
            if not self._should_stop_checking:
                import time

                # Accumulate transcription text
                self._accumulated_text += " " + frame.text.strip()
                self._accumulated_text = self._accumulated_text.strip()

                # Start accumulation timer if not started
                if self._accumulation_start_time is None:
                    self._accumulation_start_time = time.time()
                    # Start periodic check task only if we haven't exceeded max checks
                    if (self._check_task is None or self._check_task.done()) and not self._should_stop_checking:
                        self._check_task = self.create_task(self._periodic_check())

                # Check immediately if we have enough text and haven't exceeded max checks
                # Run check in background task to avoid blocking frame processing
                if (len(self._accumulated_text) >= self._config.min_text_length 
                    and not self._should_stop_checking 
                    and self._check_count < self._max_checks):
                    # Capture current accumulated text snapshot to avoid race conditions
                    # This ensures we check a consistent snapshot even if new frames arrive
                    text_to_check = self._accumulated_text
                    # Create background task for voicemail check to avoid blocking
                    check_task = self.create_task(self._check_for_voicemail_async(text_to_check))
                    self._active_check_tasks.add(check_task)
                    # Clean up completed tasks
                    check_task.add_done_callback(lambda t: self._active_check_tasks.discard(t))

        # Pass all frames through (non-blocking)
        await self.push_frame(frame, direction)

    async def _check_for_voicemail_async(self, text: str):
        """Async wrapper for voicemail check that handles detection result.

        This runs in a background task to avoid blocking frame processing.

        Args:
            text: The accumulated transcription text to analyze.
        """
        try:
            is_voicemail = await self._check_for_voicemail(text)
            if is_voicemail:
                # Use lock to ensure only one event is fired, even if multiple checks detect voicemail
                async with self._event_lock:
                    if self._event_fired:
                        logger.debug("📞 Voicemail event already fired, skipping duplicate")
                        return
                    
                    self._is_voicemail_detected = True
                    self._event_fired = True
                    logger.info("📞 Voicemail detected!")
                    
                    # Cancel periodic check
                    if self._check_task and not self._check_task.done():
                        self._check_task.cancel()
                    
                    # Fire event only once
                    await self._call_event_handler("on_voicemail_detected")
            else:
                # Reset accumulated text after check to prepare for next distinct input
                # Use lock to prevent race conditions with new frames arriving
                async with self._api_call_lock:
                    # Only reset if no new text has been accumulated since the check started
                    # This prevents losing text from frames that arrived during the check
                    if len(self._accumulated_text) <= len(text):
                        self._accumulated_text = ""
                        self._accumulation_start_time = None
                        logger.debug(f"📞 Reset accumulated text after false voicemail check")
                    else:
                        logger.debug(f"📞 Keeping accumulated text ({len(self._accumulated_text)} chars) - new frames arrived during check")
        except Exception as e:
            # Isolate errors - don't let voicemail detection errors affect call quality
            logger.error(f"⚠️ Error in async voicemail check (isolated, call continues): {e}")

    async def cleanup(self):
        """Clean up resources and cancel all active tasks."""
        await super().cleanup()
        
        # Cancel periodic check task
        if self._check_task and not self._check_task.done():
            self._check_task.cancel()
            try:
                await self._check_task
            except asyncio.CancelledError:
                pass
        
        # Cancel all active check tasks to prevent resource leaks
        if self._active_check_tasks:
            logger.debug(f"📞 Cleaning up {len(self._active_check_tasks)} active voicemail check tasks")
            for task in list(self._active_check_tasks):
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
            self._active_check_tasks.clear()


class VoicemailGateProcessor(FrameProcessor):
    """Processor that gates TTS output when voicemail is detected.

    Blocks TTS frames from passing through when voicemail has been detected.
    """

    def __init__(self, *, detector_processor: VoicemailDetectorProcessor, **kwargs):
        """Initialize the voicemail gate processor.

        Args:
            detector_processor: The VoicemailDetectorProcessor instance to monitor.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._detector_processor = detector_processor
        self._is_voicemail_detected = False

        # Register event handler on the detector processor
        @detector_processor.event_handler("on_voicemail_detected")
        async def on_voicemail_detected(processor):
            self._is_voicemail_detected = True
            logger.info("📞 Voicemail gate activated - blocking TTS output")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and block TTS when voicemail is detected.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        await super().process_frame(frame, direction)

        # Block TTS frames when voicemail is detected
        if self._is_voicemail_detected and isinstance(frame, (TTSSpeakFrame, TTSAudioRawFrame)):
            logger.debug(f"Blocking TTS frame: {frame.__class__.__name__} (voicemail detected)")
            return

        # Pass all other frames through
        await self.push_frame(frame, direction)


class VoicemailDetector:
    """Main voicemail detector class that provides detector and gate processors.

    This class wraps the VoicemailDetectorProcessor and VoicemailGateProcessor
    to provide a convenient interface for pipeline integration.
    """

    def __init__(
        self,
        *,
        llm: LLMService,
        config: Optional[VoicemailDetectionConfig] = None,
        call_logger=None,
        transport=None,
        call_id: Optional[str] = None,
    ):
        """Initialize the voicemail detector.

        Args:
            llm: The LLM service to use for voicemail detection.
            config: Configuration for voicemail detection behavior.
            call_logger: Optional call logger instance to mark voicemail detection.
            transport: Optional transport instance for sending messages and hanging up.
            call_id: Optional call ID for hangup operations.
        """
        self._llm = llm
        self._config = config or VoicemailDetectionConfig()
        self._call_logger = call_logger
        self._transport = transport
        self._call_id = call_id
        self._handling_voicemail = False  # Flag to prevent duplicate handling
        self._handling_lock = asyncio.Lock()  # Lock for handling voicemail detection
        
        # Only create processors if voicemail detection is enabled
        if self._config.enabled:
            self._detector_processor = VoicemailDetectorProcessor(
                llm=llm, config=config
            )
            self._gate_processor = VoicemailGateProcessor(detector_processor=self._detector_processor)
            
            # Register built-in event handler if enabled
            @self._detector_processor.event_handler("on_voicemail_detected")
            async def handle_voicemail(processor):
                """Handle voicemail detection event."""
                # Use lock to ensure only one handler runs at a time
                async with self._handling_lock:
                    if self._handling_voicemail:
                        logger.debug("📞 Voicemail handling already in progress, skipping duplicate")
                        return
                    self._handling_voicemail = True
                
                try:
                    await self._handle_voicemail_detection(processor)
                except Exception as e:
                    logger.error(f"❌ Error in voicemail handler (isolated): {e}")
                    # Reset flag on error so call can continue
                    async with self._handling_lock:
                        self._handling_voicemail = False
        else:
            self._detector_processor = None
            self._gate_processor = None

    async def _handle_voicemail_detection(self, processor):
        """Handle voicemail detection - send message and hangup.
        
        This method runs in a background task to avoid blocking the pipeline.
        All operations are wrapped in try-except to ensure errors don't affect call quality.
        """
        try:
            logger.info("📞 Voicemail detected - marking in call logger and sending message")
            
            # Mark voicemail as detected in call logger
            if self._call_logger:
                try:
                    self._call_logger.mark_voicemail_detected()
                    logger.info("📞 Voicemail detection marked in call logger")
                except Exception as e:
                    logger.warning(f"⚠️ Error marking voicemail in call logger (continuing): {e}")
            
            # Wait 5 seconds before sending voicemail message
            logger.info("📞 Waiting 5 seconds before sending voicemail message...")
            await asyncio.sleep(5.0)
        
            # Get voicemail message from config or use default
            voicemail_message = self._config.message
            logger.info(f"📞 Sending voicemail message: {voicemail_message}")
            
            # Get the gate processor and temporarily disable it
            gate_processor = self._gate_processor
            original_gate_state = gate_processor._is_voicemail_detected
            
            try:
                # Temporarily disable the gate so our message can pass through
                gate_processor._is_voicemail_detected = False
                logger.debug("📞 Temporarily disabled voicemail gate to allow message")
                
                # Send the message through the normal pipeline (it will pass the gate now)
                await processor.push_frame(TTSSpeakFrame(text=voicemail_message))
                logger.info("📞 Voicemail message sent to TTS")
                
                # Estimate TTS duration: ~150 words per minute, add buffer for safety
                estimated_duration = max(3.0, len(voicemail_message.split()) / 2.5)  # ~2.5 words per second
                estimated_duration += 1.0  # Add 1 second buffer for TTS processing and audio playback
                
                logger.info(f"📞 Waiting ~{estimated_duration:.1f}s for TTS to complete (estimated from message length)")
                await asyncio.sleep(estimated_duration)
                
                # Now wait for bot to actually finish speaking (check audio queue)
                logger.info("📞 Checking if bot finished speaking...")
                try:
                    from agents.utils.hangup_call import wait_for_bot_to_finish_speaking
                    # Wait for bot to finish speaking (with shorter timeout since we already waited)
                    bot_finished = await wait_for_bot_to_finish_speaking(
                        transport=self._transport,
                        timeout=5.0,  # Shorter timeout since we already waited
                        confirmation_silence=0.5,  # 0.5 second of silence to confirm done
                        telephony_playback_buffer=1.0  # 1 second buffer for telephony playback
                    )
                    if bot_finished:
                        logger.info("📞 Bot finished speaking voicemail message")
                    else:
                        logger.warning("⚠️ Timeout waiting for bot to finish, proceeding anyway")
                except Exception as e:
                    logger.warning(f"⚠️ Error waiting for bot to finish: {e}, proceeding anyway")
                
                # Re-enable the gate AFTER the message has been fully sent and processed
                try:
                    gate_processor._is_voicemail_detected = original_gate_state
                    logger.debug("📞 Re-enabled voicemail gate after message completed")
                except Exception as e:
                    logger.warning(f"⚠️ Error re-enabling gate: {e}")
            except Exception as e:
                logger.error(f"❌ Error sending voicemail message: {e}")
                import traceback
                logger.error(traceback.format_exc())
                # Make sure gate is re-enabled even on error
                try:
                    gate_processor._is_voicemail_detected = original_gate_state
                    logger.debug("📞 Re-enabled voicemail gate after error")
                except:
                    pass
            
            # Wait 1 second after message is complete (reduced from 5 to avoid blocking)
            logger.info("📞 Waiting 1 second before hanging up...")
            await asyncio.sleep(1.0)
            
            # Hang up the call
            logger.info("📞 Hanging up call after voicemail detection")
            try:
                from agents.utils.hangup_call import hangup_call
                # Use wait_for_bot=False since we already waited
                result = await hangup_call(call_id=self._call_id, transport=self._transport, wait_for_bot=False)
                if result.get("success"):
                    logger.info("📞 Call hung up successfully after voicemail detection")
                else:
                    logger.warning(f"⚠️ Hangup result: {result}")
            except Exception as e:
                logger.error(f"❌ Error hanging up call after voicemail detection: {e}")
                import traceback
                logger.error(traceback.format_exc())
            
            # End the task
            try:
                await processor.push_frame(EndTaskFrame(), FrameDirection.UPSTREAM)
            except Exception as e:
                logger.warning(f"⚠️ Error sending EndTaskFrame: {e}")
        except Exception as e:
            # Final error isolation - ensure voicemail detection errors never crash the call
            logger.error(f"❌ Critical error in voicemail detection handler (isolated, call continues): {e}")
            import traceback
            logger.error(traceback.format_exc())

    def detector(self) -> Optional[VoicemailDetectorProcessor]:
        """Get the detector processor for pipeline integration.

        Returns:
            The VoicemailDetectorProcessor instance, or None if voicemail detection is disabled.
        """
        return self._detector_processor

    def gate(self) -> Optional[VoicemailGateProcessor]:
        """Get the gate processor for pipeline integration.

        Returns:
            The VoicemailGateProcessor instance, or None if voicemail detection is disabled.
        """
        return self._gate_processor

    def event_handler(self, event_name: str):
        """Register an event handler on the detector processor.

        Args:
            event_name: The name of the event to handle.

        Returns:
            Decorator function for the event handler.
        """
        if self._detector_processor:
            return self._detector_processor.event_handler(event_name)
        else:
            # Return a no-op decorator if detector is not enabled
            def noop_decorator(func):
                return func
            return noop_decorator

