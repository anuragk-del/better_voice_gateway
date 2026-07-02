"""Speech-to-text (STT) muting control module.

This module provides functionality to control STT muting based on different strategies,
such as during function calls, bot speech, or custom conditions. It helps manage when
the STT service should be active or inactive during a conversation.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable, Optional
import asyncio

from loguru import logger

from unleashx.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    StartInterruptionFrame,
    StopInterruptionFrame,
    STTMuteFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from unleashx.processors.frame_processor import FrameDirection, FrameProcessor


class STTMuteStrategy(Enum):
    """Strategies determining when STT should be muted.

    Each strategy defines different conditions under which speech-to-text
    processing should be temporarily disabled to prevent unwanted audio
    processing during specific conversation states.

    Parameters:
        FIRST_SPEECH: Mute STT until the first bot speech is detected.
        MUTE_UNTIL_FIRST_BOT_COMPLETE: Mute STT until the first bot completes speaking,
        regardless of whether it is the first speech.
        FUNCTION_CALL: Mute STT during function calls to prevent interruptions.
        ALWAYS: Always mute STT when the bot is speaking.
        CUSTOM: Use a custom callback to determine muting logic dynamically.
    """

    FIRST_SPEECH = "first_speech"
    MUTE_UNTIL_FIRST_BOT_COMPLETE = "mute_until_first_bot_complete"
    FUNCTION_CALL = "function_call"
    ALWAYS = "always"
    CUSTOM = "custom"


@dataclass
class STTMuteConfig:
    """Configuration for STT muting behavior.

    Defines which muting strategies to apply and provides optional custom
    callback for advanced muting logic. Multiple strategies can be combined
    to create sophisticated muting behavior.

    Parameters:
        strategies: Set of muting strategies to apply simultaneously.
        should_mute_callback: Optional callback for custom muting logic.
            Only required when using STTMuteStrategy.CUSTOM. Called with
            the STTMuteFilter instance to determine muting state.
        audio_queue_status_callback: Optional callback to check audio queue status.
            Should return a tuple (is_empty: bool, remaining_time: float) where
            is_empty indicates if queue is empty and remaining_time is estimated
            seconds until all audio is sent. Used for accurate unmute timing.

    Note:
        MUTE_UNTIL_FIRST_BOT_COMPLETE and FIRST_SPEECH strategies should not be used together
        as they handle the first bot speech differently.
    """

    strategies: set[STTMuteStrategy]
    should_mute_callback: Optional[Callable[["STTMuteFilter"], Awaitable[bool]]] = None
    audio_queue_status_callback: Optional[Callable[[], tuple[bool, float]]] = None
    blocked_transcription_callback: Optional[Callable[[str], None]] = None

    def __post_init__(self):
        """Validate configuration after initialization.

        Raises:
            ValueError: If incompatible strategies are used together.
        """
        if (
            STTMuteStrategy.MUTE_UNTIL_FIRST_BOT_COMPLETE in self.strategies
            and STTMuteStrategy.FIRST_SPEECH in self.strategies
        ):
            raise ValueError(
                "MUTE_UNTIL_FIRST_BOT_COMPLETE and FIRST_SPEECH strategies should not be used together"
            )


class STTMuteFilter(FrameProcessor):
    """A processor that handles STT muting and interruption control.

    This processor combines STT muting and interruption control as a coordinated
    feature. When STT is muted, interruptions are automatically disabled by
    suppressing VAD-related frames and transcription frames. This prevents unwanted 
    speech detection and transcriptions from reaching the main pipeline (LLM) during 
    bot speech, function calls, or other specified conditions.
    
    IMPORTANT: This filter should be placed AFTER the STT service in the pipeline.
    When muted, this filter:
    1. Does NOT mute the STT service itself - STT continues generating transcriptions
    2. Blocks TranscriptionFrames from reaching components AFTER this filter (like LLM)
    3. Allows components BEFORE this filter (like voicemail detector) to receive all transcriptions
    
    This design ensures features like voicemail detection can analyze all audio, even
    when the LLM is not receiving transcriptions.
    """

    def __init__(self, *, config: STTMuteConfig, **kwargs):
        """Initialize the STT mute filter.

        Args:
            config: Configuration specifying muting strategies and behavior.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._config = config
        self._first_speech_handled = False
        self._bot_is_speaking = False
        self._bot_has_started_speaking = False  # Track if bot has ever started speaking
        self._function_call_in_progress = False
        # Timeout task for checking if bot resumes after stopping (to handle pauses mid-message)
        self._unmute_timeout_task: Optional[asyncio.Task] = None
        self._unmute_timeout_seconds = 0.5  # Wait 1 second after bot stops to see if it resumes (fallback)
        # Buffer time to wait after TTS completes before unmuting (accounts for telephony playback delay)
        self._telephony_playback_buffer_seconds = 0.5  # Wait 0.5 seconds for telephony to finish playing sent audio (default for long messages)
        # Track audio duration during first message to calculate dynamic buffer
        self._first_message_audio_duration = 0.0  # Total audio duration in seconds
        self._first_message_sample_rate = 16000  # Default sample rate (will be updated from first audio frame)
        # Initialize mute state based on strategy - if MUTE_UNTIL_FIRST_BOT_COMPLETE is active,
        # start muted to block transcriptions from reaching LLM until first message completes
        # Note: STT itself continues generating transcriptions for voicemail detection
        should_start_muted = STTMuteStrategy.MUTE_UNTIL_FIRST_BOT_COMPLETE in self._config.strategies
        self._is_muted = should_start_muted
        if should_start_muted:
            logger.debug("STTMuteFilter initialized as MUTED (will block transcriptions from LLM, but STT continues for voicemail detection)")
    
    def set_audio_queue_status_callback(self, callback: Optional[Callable[[], tuple[bool, float]]]):
        """Set the audio queue status callback dynamically.
        
        This allows setting the callback after transport is initialized.
        
        Args:
            callback: Function that returns (is_empty: bool, remaining_time: float)
        """
        self._config.audio_queue_status_callback = callback

    @property
    def is_muted(self) -> bool:
        """Check if STT is currently muted.

        Returns:
            True if STT is currently muted and audio frames are being suppressed.
        """
        return self._is_muted

    async def _handle_mute_state(self, should_mute: bool):
        """Handle STT muting and interruption control state changes."""
        if should_mute != self.is_muted:
            logger.info(f"STTMuteFilter {'MUTING' if should_mute else 'UNMUTING'} transcription flow to LLM (strategy: {self._config.strategies})")
            self._is_muted = should_mute
            # Only send mute frame UPSTREAM (to components after this filter in the pipeline)
            # Do NOT send DOWNSTREAM to STT - we want STT to keep generating transcriptions
            # for features like voicemail detection that sit between STT and this filter
            await self.push_frame(STTMuteFrame(mute=should_mute), FrameDirection.UPSTREAM)
            # NOTE: Removed DOWNSTREAM frame - STT should continue generating transcriptions
            # even when this filter is blocking them from reaching the LLM

    def _calculate_dynamic_buffer(self, audio_duration: float) -> float:
        """Calculate dynamic buffer time based on audio duration and queue status.
        
        Uses shorter buffers for short messages to reduce unmute delay,
        while maintaining adequate buffer for longer messages. Also accounts
        for audio still in queue.
        
        Args:
            audio_duration: Total audio duration in seconds
            
        Returns:
            Buffer time in seconds
        """
        # First, check if we have queue status callback to get accurate remaining time
        queue_remaining_time = 0.0
        queue_is_empty = True
        if self._config.audio_queue_status_callback:
            try:
                queue_is_empty, queue_remaining_time = self._config.audio_queue_status_callback()
                logger.debug(f"STTMuteFilter: Queue status - empty: {queue_is_empty}, remaining: {queue_remaining_time:.3f}s")
            except Exception as e:
                logger.debug(f"STTMuteFilter: Error checking queue status: {e}")
        
        # If queue is not empty, we need to wait for it to clear
        if not queue_is_empty and queue_remaining_time > 0:
            # Add a small safety buffer (0.1s) on top of queue time
            calculated_buffer = queue_remaining_time + 0.1
            logger.debug(f"STTMuteFilter: Using queue-based buffer: {calculated_buffer:.3f}s (queue: {queue_remaining_time:.3f}s + 0.1s safety)")
            return calculated_buffer
        
        # If queue is empty or we don't have queue status, use duration-based buffer
        if audio_duration <= 0:
            # No audio tracked, use minimal buffer
            return 0.2
        
        if audio_duration < 1.0:
            # Short message (< 1 second): use very minimal buffer (0.1-0.2 seconds)
            # This ensures quick unmute for short greetings
            return 0.1 + (audio_duration * 0.1)  # 0.1 to 0.2 seconds
        elif audio_duration < 3.0:
            # Medium message (1-3 seconds): use proportional buffer (0.3-0.8 seconds)
            return 0.3 + ((audio_duration - 1.0) * 0.25)  # 0.3 to 0.8 seconds
        else:
            # Long message (> 3 seconds): use full buffer (1.0-1.5 seconds)
            # Cap at 1.5 seconds to avoid excessive delay
            return min(1.5, 1.0 + (audio_duration * 0.1))
    
    async def _should_mute(self) -> bool:
        """Determine if STT should be muted based on current state and strategies."""
        for strategy in self._config.strategies:
            match strategy:
                case STTMuteStrategy.FUNCTION_CALL:
                    if self._function_call_in_progress:
                        return True

                case STTMuteStrategy.ALWAYS:
                    if self._bot_is_speaking:
                        return True

                case STTMuteStrategy.FIRST_SPEECH:
                    if self._bot_is_speaking and not self._first_speech_handled:
                        self._first_speech_handled = True
                        return True

                case STTMuteStrategy.MUTE_UNTIL_FIRST_BOT_COMPLETE:
                    if not self._first_speech_handled:
                        return True

                case STTMuteStrategy.CUSTOM:
                    if self._bot_is_speaking and self._config.should_mute_callback:
                        should_mute = await self._config.should_mute_callback(self)
                        if should_mute:
                            return True

        return False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and manage muting state.

        Monitors conversation state through frame types and applies muting
        strategies accordingly. Suppresses VAD-related frames when muted
        while allowing other frames to pass through.

        Args:
            frame: The incoming frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Determine if we need to change mute state based on frame type
        should_mute = None

        # Process frames to determine mute state
        if isinstance(frame, StartFrame):
            should_mute = await self._should_mute()
            # NOTE: We do NOT send STTMuteFrame DOWNSTREAM to STT service even if we start muted
            # STT should always generate transcriptions for voicemail detection
            # This filter just blocks transcriptions from reaching the LLM
            # However, we DO send STTMuteFrame UPSTREAM to notify observers of the initial mute state
            if self._is_muted and should_mute:
                logger.info("STTMuteFilter: Starting in muted state (will block transcriptions from reaching LLM, but STT continues generating for voicemail detection)")
                # Send STTMuteFrame UPSTREAM to notify observers of initial mute state
                # This ensures observers (like InterruptionRecoveryObserver) know STT is muted from the start
                await self.push_frame(STTMuteFrame(mute=True), FrameDirection.UPSTREAM)
        elif isinstance(frame, FunctionCallInProgressFrame):
            self._function_call_in_progress = True
            should_mute = await self._should_mute()
        elif isinstance(frame, FunctionCallResultFrame):
            self._function_call_in_progress = False
            should_mute = await self._should_mute()
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_is_speaking = True
            # Track that bot has started speaking (for first message detection)
            if not self._bot_has_started_speaking:
                self._bot_has_started_speaking = True
                # Reset audio duration tracking for first message
                self._first_message_audio_duration = 0.0
                logger.debug("STTMuteFilter: Bot started speaking (first time) - resetting audio duration tracking")
            # Cancel any pending unmute timeout - bot is speaking again, so first message not complete yet
            if self._unmute_timeout_task and not self._unmute_timeout_task.done():
                self._unmute_timeout_task.cancel()
                self._unmute_timeout_task = None
                logger.debug("STTMuteFilter: Bot resumed speaking - cancelled unmute timeout")
            should_mute = await self._should_mute()
        elif isinstance(frame, TTSAudioRawFrame):
            # Track audio duration during first message to calculate dynamic buffer
            if not self._first_speech_handled and self._bot_has_started_speaking:
                # Calculate duration from this audio frame
                if frame.sample_rate > 0:
                    self._first_message_sample_rate = frame.sample_rate
                    # Duration = num_frames / sample_rate
                    frame_duration = frame.num_frames / frame.sample_rate
                    self._first_message_audio_duration += frame_duration
                    logger.debug(f"STTMuteFilter: Tracked {frame_duration:.3f}s of audio (total: {self._first_message_audio_duration:.3f}s)")
        elif isinstance(frame, TTSStoppedFrame):
            # TTSStoppedFrame is the most reliable signal that TTS has completely finished
            # This is better than BotStoppedSpeakingFrame which can fire during brief pauses
            if not self._first_speech_handled and self._bot_has_started_speaking:
                # Cancel any pending timeout - TTSStoppedFrame is definitive
                if self._unmute_timeout_task and not self._unmute_timeout_task.done():
                    self._unmute_timeout_task.cancel()
                    self._unmute_timeout_task = None
                
                # Calculate dynamic buffer based on actual audio duration and queue status
                # This ensures short messages unmute quickly while long messages have adequate buffer
                dynamic_buffer = self._calculate_dynamic_buffer(self._first_message_audio_duration)
                logger.info(
                    f"STTMuteFilter: TTS stopped - audio duration: {self._first_message_audio_duration:.3f}s, "
                    f"using dynamic buffer: {dynamic_buffer:.3f}s"
                )
                
                # Schedule unmute - poll queue status if callback is available for accurate timing
                async def _unmute_after_playback_buffer():
                    try:
                        # If we have queue status callback, poll until queue is empty
                        if self._config.audio_queue_status_callback:
                            poll_interval = 0.05  # Check every 50ms
                            max_wait = dynamic_buffer + 1.0  # Add 1s safety margin
                            waited = 0.0
                            # Rate-limit the "still waiting" DEBUG line: the
                            # poll runs every 50 ms during a multi-second
                            # queue drain → 20+ identical lines per call.
                            # Emit at most once per second.
                            _last_wait_log = -1.0

                            while waited < max_wait:
                                try:
                                    queue_is_empty, queue_remaining = self._config.audio_queue_status_callback()
                                    if queue_is_empty:
                                        # Queue is empty, unmute immediately (no buffer wait)
                                        logger.debug(f"STTMuteFilter: Queue is empty, unmuting immediately")
                                        break
                                    else:
                                        # Queue still has audio, wait a bit and check again
                                        wait_time = min(poll_interval, queue_remaining + 0.05)
                                        await asyncio.sleep(wait_time)
                                        waited += wait_time
                                        if waited - _last_wait_log >= 1.0:
                                            logger.debug(f"STTMuteFilter: Queue has {queue_remaining:.3f}s remaining, waiting...")
                                            _last_wait_log = waited
                                except Exception as e:
                                    logger.debug(f"STTMuteFilter: Error polling queue status: {e}")
                                    # Fallback: unmute immediately if we can't check queue
                                    break
                        else:
                            # No queue callback, use minimal buffer as fallback
                            await asyncio.sleep(min(0.2, dynamic_buffer))
                        
                        # Unmute now that queue is empty or fallback completed
                        if not self._first_speech_handled:
                            self._first_speech_handled = True
                            # Reset blocked frame counter when unmuting
                            if hasattr(self, '_blocked_transcription_count'):
                                logger.info(f"✅ STTMuteFilter: Unmuting STT after {self._blocked_transcription_count} blocked transcription frames")
                                self._blocked_transcription_count = 0
                            should_mute = await self._should_mute()
                            if should_mute != self.is_muted:
                                await self._handle_mute_state(should_mute)
                    except asyncio.CancelledError:
                        # Bot resumed speaking, cancel unmute
                        pass
                    finally:
                        self._unmute_timeout_task = None
                
                self._unmute_timeout_task = self.create_task(_unmute_after_playback_buffer())
                # Don't change mute state here - wait for telephony playback buffer to complete
                # Keep current mute state (still muted) until buffer finishes
                should_mute = None  # No state change until buffer completes
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_is_speaking = False
            # BotStoppedSpeakingFrame can fire during brief pauses, so we use it as a fallback
            # with a timeout. TTSStoppedFrame is preferred but may not always be available.
            # Only mark first speech as complete if:
            # 1. Bot has started speaking at least once
            # 2. Bot is now stopped (not speaking)
            # 3. We haven't already marked it as complete
            # Use a timeout to ensure bot doesn't resume (handles pauses mid-message)
            if not self._first_speech_handled and self._bot_has_started_speaking:
                # Cancel any existing timeout task
                if self._unmute_timeout_task and not self._unmute_timeout_task.done():
                    self._unmute_timeout_task.cancel()
                
                # Schedule a timeout - if bot doesn't resume within timeout, unmute
                # This is a fallback in case TTSStoppedFrame isn't available
                # Also add dynamic telephony playback buffer to ensure audio finishes playing
                async def _check_and_unmute():
                    try:
                        # First wait to see if bot resumes (handles pauses mid-message)
                        await asyncio.sleep(self._unmute_timeout_seconds)
                        # If we reach here, bot hasn't resumed - first message is complete
                        # Calculate dynamic buffer based on tracked audio duration
                        dynamic_buffer = self._calculate_dynamic_buffer(self._first_message_audio_duration)
                        logger.info(
                            f"STTMuteFilter: Bot stopped (fallback) - audio duration: {self._first_message_audio_duration:.3f}s, "
                            f"using dynamic buffer: {dynamic_buffer:.3f}s"
                        )
                        
                        # Wait for queue to clear (same logic as TTSStoppedFrame)
                        if not self._first_speech_handled:
                            # If we have queue status callback, poll until queue is empty
                            if self._config.audio_queue_status_callback:
                                poll_interval = 0.05  # Check every 50ms
                                max_wait = dynamic_buffer + 1.0  # Add 1s safety margin
                                waited = 0.0
                                # Rate-limit the "still waiting" DEBUG line as
                                # in the primary path above: one per second
                                # instead of one per 50 ms poll tick.
                                _last_wait_log = -1.0

                                while waited < max_wait:
                                    try:
                                        queue_is_empty, queue_remaining = self._config.audio_queue_status_callback()
                                        if queue_is_empty:
                                            # Queue is empty, unmute immediately (no buffer wait)
                                            logger.debug(f"STTMuteFilter: Queue is empty (fallback), unmuting immediately")
                                            break
                                        else:
                                            # Queue still has audio, wait a bit and check again
                                            wait_time = min(poll_interval, queue_remaining + 0.05)
                                            await asyncio.sleep(wait_time)
                                            waited += wait_time
                                            if waited - _last_wait_log >= 1.0:
                                                logger.debug(f"STTMuteFilter: Queue has {queue_remaining:.3f}s remaining (fallback), waiting...")
                                                _last_wait_log = waited
                                    except Exception as e:
                                        logger.debug(f"STTMuteFilter: Error polling queue status (fallback): {e}")
                                        # Fallback: unmute immediately if we can't check queue
                                        break
                            else:
                                # No queue callback, use minimal buffer as fallback
                                await asyncio.sleep(min(0.2, dynamic_buffer))
                            
                            # Now unmute
                            if not self._first_speech_handled:
                                self._first_speech_handled = True
                                # Reset blocked frame counter when unmuting
                                if hasattr(self, '_blocked_transcription_count'):
                                    logger.info(f"✅ STTMuteFilter: Unmuting STT after {self._blocked_transcription_count} blocked transcription frames (fallback)")
                                    self._blocked_transcription_count = 0
                                should_mute = await self._should_mute()
                                if should_mute != self.is_muted:
                                    await self._handle_mute_state(should_mute)
                    except asyncio.CancelledError:
                        # Bot resumed speaking or TTSStoppedFrame received, timeout cancelled
                        pass
                    finally:
                        self._unmute_timeout_task = None
                
                self._unmute_timeout_task = self.create_task(_check_and_unmute())
                logger.debug(f"STTMuteFilter: Bot stopped speaking - waiting {self._unmute_timeout_seconds}s to see if it resumes (fallback, TTSStoppedFrame preferred)")
            should_mute = await self._should_mute()

        # Then push the original frame
        if isinstance(
            frame,
            (
                StartInterruptionFrame,
                StopInterruptionFrame,
                UserStartedSpeakingFrame,
                UserStoppedSpeakingFrame,
                InterimTranscriptionFrame,
                TranscriptionFrame,
            ),
        ):
            # Only pass VAD-related and transcription frames when not muted
            # Note: InputAudioRawFrame is NOT blocked here since STT is now before this filter
            # This allows STT to always generate transcriptions for voicemail detection
            if not self.is_muted:
                await self.push_frame(frame, direction)
            else:
                # Track blocked frames for debugging
                if isinstance(frame, TranscriptionFrame):
                    if self._config.blocked_transcription_callback and frame.text:
                        try:
                            self._config.blocked_transcription_callback(frame.text)
                        except Exception as callback_err:
                            logger.debug(f"STTMuteFilter: blocked_transcription_callback failed: {callback_err}")
                    if not hasattr(self, '_blocked_transcription_count'):
                        self._blocked_transcription_count = 0
                    self._blocked_transcription_count += 1
                    
                    if self._blocked_transcription_count <= 5:
                        logger.info(
                            f"🚫 TranscriptionFrame BLOCKED #{self._blocked_transcription_count} - STT muted (text not sent to LLM, but voicemail detector received it). "
                            f"Text: '{frame.text[:50]}...'. "
                            f"First speech handled: {self._first_speech_handled}, "
                            f"Bot speaking: {self._bot_is_speaking}"
                        )
                    elif self._blocked_transcription_count == 6:
                        logger.info(
                            f"🚫 TranscriptionFrame BLOCKED #{self._blocked_transcription_count}+ - STT still muted. "
                            f"Switching to debug level logging. "
                            f"First speech handled: {self._first_speech_handled}, "
                            f"Bot speaking: {self._bot_is_speaking}"
                        )
                    else:
                        logger.debug(
                            f"🚫 TranscriptionFrame BLOCKED #{self._blocked_transcription_count} - STT muted. "
                            f"Text: '{frame.text[:30]}...', First speech handled: {self._first_speech_handled}"
                        )
                else:
                    logger.debug(f"{frame.__class__.__name__} suppressed - STT currently muted (waiting for first bot message to complete)")
        else:
            # Pass all other frames through (including InputAudioRawFrame since STT is now before this filter)
            await self.push_frame(frame, direction)

        # Finally handle mute state change if needed
        if should_mute is not None and should_mute != self.is_muted:
            await self._handle_mute_state(should_mute)

    async def cleanup(self):
        """Clean up resources and cancel pending timeout tasks."""
        await super().cleanup()
        if self._unmute_timeout_task and not self._unmute_timeout_task.done():
            await self.cancel_task(self._unmute_timeout_task)
            self._unmute_timeout_task = None
