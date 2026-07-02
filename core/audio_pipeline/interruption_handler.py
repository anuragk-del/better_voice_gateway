"""Common interruption handling for telephony providers using audio pipeline.

This module provides reusable interruption observer, bot speaking state monitor,
and transcription block filter that work with any audio pipeline implementation.
"""

import asyncio
import time
from typing import Optional, Callable, Set
from loguru import logger

from core.audio_pipeline.pipeline import AudioPipeline
from unleashx.observers.base_observer import BaseObserver, FramePushed
from unleashx.processors.frame_processor import FrameProcessor, FrameDirection
from unleashx.frames.frames import (
    Frame,
    TranscriptionFrame,
    SystemFrame,
    EndFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    StartInterruptionFrame,
    StopInterruptionFrame,
    STTMuteFrame,
)


class TranscriptionBlockFilter(FrameProcessor):
    """Filter to block TranscriptionFrame from reaching LLM when strategies don't allow interruption.
    
    This filter is provider-agnostic and works with any audio pipeline.
    """
    
    def __init__(self, blocked_ids_set: Set[int], **kwargs):
        """Initialize the filter with reference to blocked frame IDs set.
        
        Args:
            blocked_ids_set: Set of frame IDs that should be blocked
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(**kwargs)
        self._blocked_ids = blocked_ids_set
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and block TranscriptionFrame if marked to be blocked."""
        await super().process_frame(frame, direction)
        
        # CRITICAL: Always allow system and end frames through first
        if isinstance(frame, (SystemFrame, EndFrame)):
            await self.push_frame(frame, direction)
            return
        
        # Block TranscriptionFrame if it's marked to be blocked
        if isinstance(frame, TranscriptionFrame):
            if frame.id in self._blocked_ids:
                logger.debug(f"🚫 [Filter] Blocking TranscriptionFrame {frame.id}: '{frame.text[:30] if frame.text else ''}...'")
                self._blocked_ids.discard(frame.id)  # Remove after blocking to prevent memory leaks
                return  # Don't push this frame - it won't reach aggregator/LLM
            
            # Clean up blocked_ids set periodically to prevent memory leaks
            if len(self._blocked_ids) > 100:
                self._blocked_ids.clear()
                logger.debug("🧹 [Filter] Cleared blocked_transcription_frame_ids set (memory management)")
        
        # Pass all other frames through normally
        await self.push_frame(frame, direction)


class BotSpeakingState:
    """Shared state for bot speaking detection across observer and monitor."""
    
    def __init__(self):
        self.bot_speaking_based_on_queue = False
        self.bot_speaking_start_time = 0.0


class AudioPipelineInterruptionObserver(BaseObserver):
    """Observer to intercept TranscriptionFrame and evaluate interruption strategies for audio pipeline.
    
    This observer is provider-agnostic and works with any audio pipeline implementation.
    """
    
    def __init__(
        self,
        audio_pipeline: AudioPipeline,
        transport,
        bot_speaking_state: BotSpeakingState,
        provider_name: str = "Telephony",
        **kwargs
    ):
        """Initialize the observer.
        
        Args:
            audio_pipeline: The audio pipeline instance to monitor
            transport: The transport instance (for accessing interruption strategies)
            bot_speaking_state: Shared state object for bot speaking detection
            provider_name: Name of the provider (for logging, e.g., "SAN", "Asterisk")
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(**kwargs)
        self.audio_pipeline = audio_pipeline
        self.transport = transport
        self.bot_speaking_state = bot_speaking_state
        self.provider_name = provider_name
        
        # State tracking
        self.latest_user_transcription = ""
        self.pending_interruption = False
        self.processed_frame_ids: Set[int] = set()
        self.blocked_transcription_frame_ids: Set[int] = set()
        self._stt_is_muted = False  # Track STT mute state to prevent interruptions during mute
        # Track last-logged mute state to avoid emitting a fresh INFO line every
        # time the same STTMuteFrame is observed. Multiple observer instances
        # exist per call and the same frame can flow through several of them,
        # so without this we get ~5 identical mute lines per mute change.
        self._last_logged_stt_mute = None
        # Prevent interruption thrashing from delayed/duplicate STT frames immediately
        # after an interruption is already applied.
        self._last_interruption_at = 0.0
        self._interruption_cooldown_secs = 0.8

        logger.info(f"🎯 [Observer] {provider_name}InterruptionObserver instance created")
    
    async def on_push_frame(self, data: FramePushed):
        """Handle frame push events to intercept transcriptions and evaluate strategies."""
        frame = data.frame
        
        # Track STT mute state to prevent interruptions during mute (e.g., initial bot message)
        if isinstance(frame, STTMuteFrame):
            self._stt_is_muted = frame.mute
            # When STT is muted, clear any pending interruptions to prevent stale interruptions
            # This ensures terminal messages can complete without interruption
            if frame.mute and self.pending_interruption:
                logger.info("🔇 [Observer] STT muted - clearing pending interruption flag")
                self.pending_interruption = False
            # Only log on an actual transition for this observer instance.
            if self._last_logged_stt_mute != frame.mute:
                logger.info(
                    f"🔇 [Observer] STT mute state changed: "
                    f"{'MUTED' if frame.mute else 'UNMUTED'} (mute={frame.mute})"
                )
                self._last_logged_stt_mute = frame.mute
            return
        
        # Skip if we've already processed this frame (avoid duplicate processing)
        if isinstance(frame, TranscriptionFrame) and frame.id in self.processed_frame_ids:
            logger.debug(f"🎯 [Observer] Skipping duplicate TranscriptionFrame: {frame.id}")
            return
        
        # Mark TranscriptionFrame as processed
        if isinstance(frame, TranscriptionFrame):
            self.processed_frame_ids.add(frame.id)
            # Limit set size to prevent memory issues
            if len(self.processed_frame_ids) > 100:
                self.processed_frame_ids.clear()
                logger.debug("🧹 [Observer] Cleared processed_frame_ids set (memory management)")
        
        # Handle UserStartedSpeakingFrame - mark as pending if bot is speaking
        if isinstance(frame, UserStartedSpeakingFrame):
            # Always clear transcription when user starts speaking (new utterance)
            if self.latest_user_transcription:
                logger.debug(f"📝 [Observer] User started speaking - clearing old transcription '{self.latest_user_transcription}' for new utterance")
                self.latest_user_transcription = ""
            # Clear processed frames for new utterance
            self.processed_frame_ids.clear()
            
            # CRITICAL: Don't mark interruption as pending if STT is muted
            # This prevents interruptions during terminal node messages where STT is muted
            # Even though VAD detects user speech, we should block interruptions to ensure terminal messages complete
            if self._stt_is_muted:
                logger.debug("🔇 [Observer] User started speaking but STT is muted - NOT marking interruption as pending (terminal message in progress)")
                return
            
            if self.bot_speaking_state.bot_speaking_based_on_queue:
                logger.debug("🎯 [Observer] User started speaking while bot is speaking - marking as pending")
                self.pending_interruption = True
        
        # Handle TranscriptionFrame - accumulate and evaluate strategies
        if isinstance(frame, TranscriptionFrame):
            # Only process final transcriptions
            if frame.text:
                transcription_text = frame.text.strip()
                
                # CRITICAL: Skip interruption evaluation if STT is muted (e.g., during terminal node messages)
                # When muted, transcriptions are only for voicemail detection, not for conversation
                # This prevents interruptions during terminal messages even if delayed transcriptions arrive
                if self._stt_is_muted:
                    logger.info(f"🔇 [Observer] Transcription received while STT muted - BLOCKING interruption: '{transcription_text[:50]}...' (terminal message in progress)")
                    return
                
                # If bot is speaking, accumulate transcriptions for interruption evaluation
                if self.pending_interruption or self.bot_speaking_state.bot_speaking_based_on_queue:
                    # Use only the current transcription
                    self.latest_user_transcription = transcription_text
                    # Log mute state for debugging
                    logger.debug(f"📝 [Observer] Evaluating transcription: '{self.latest_user_transcription[:50]}...' (bot_speaking={self.bot_speaking_state.bot_speaking_based_on_queue}, stt_muted={self._stt_is_muted})")
                    
                    # Double-check STT mute state before evaluation (defensive programming)
                    if self._stt_is_muted:
                        logger.info(f"🔇 [Observer] STT is muted - BLOCKING transcription evaluation: '{transcription_text[:50]}...'")
                        return
                    
                    # Evaluate strategies immediately when we have transcription
                    strategies_allowed = await self._evaluate_and_handle_interruption()

                    # If strategies don't allow interruption, block this frame from reaching LLM
                    if not strategies_allowed:
                        self.blocked_transcription_frame_ids.add(frame.id)
                        logger.debug(f"🚫 [Observer] Marked TranscriptionFrame {frame.id} for blocking: '{transcription_text[:30]}...'")

                    # Clear transcription after evaluation
                    self.latest_user_transcription = ""
                else:
                    # Bot is not speaking - let transcription pass through to LLM normally
                    logger.debug(f"📝 [Observer] Transcription received while bot not speaking (normal user input): '{transcription_text[:50]}...' - allowing through to LLM")
        
        # Handle UserStoppedSpeakingFrame - clear pending flag and reset state
        if isinstance(frame, UserStoppedSpeakingFrame):
            if self.latest_user_transcription:
                logger.debug(f"📝 [Observer] User stopped speaking, clearing stored interrupted transcription: '{self.latest_user_transcription}'")
                self.latest_user_transcription = ""
            self.pending_interruption = False
            # Clear processed frames when user stops speaking
            self.processed_frame_ids.clear()
    
    async def _evaluate_and_handle_interruption(self) -> bool:
        """Evaluate interruption strategies and stop audio if allowed.
        
        Returns:
            bool: True if strategies allow interruption, False otherwise
        """
        # CRITICAL: Never interrupt when STT is muted (e.g., during terminal node messages)
        # This is an extra safety check to ensure terminal messages complete
        if self._stt_is_muted:
            logger.debug("🔇 [Observer] STT is muted - blocking interruption evaluation (terminal message in progress)")
            return False
        
        if not self.latest_user_transcription:
            logger.debug("🎯 [Observer] No transcription available for evaluation")
            return False
        
        is_queue_empty = self.audio_pipeline.is_audio_queue_empty()
        remaining_time = self.audio_pipeline.get_remaining_queue_time()
        current_time = time.monotonic()
        
        MIN_SPEAKING_DURATION = 0.8
        speaking_duration = current_time - self.bot_speaking_state.bot_speaking_start_time if self.bot_speaking_state.bot_speaking_start_time > 0 else 0
        interruption_cooldown_elapsed = (current_time - self._last_interruption_at) >= self._interruption_cooldown_secs
        
        # Evaluate interruption strategies
        strategies_allow_interruption = False
        interruption_strategies = getattr(self.transport, '_interruption_strategies', None)
        
        if interruption_strategies:
            try:
                from unleashx.audio.interruptions.base_interruption_strategy import BaseInterruptionStrategy
                
                strategy_results = []
                
                for strategy in interruption_strategies:
                    if isinstance(strategy, BaseInterruptionStrategy):
                        # Reset and evaluate strategy
                        await strategy.reset()
                        await strategy.append_text(self.latest_user_transcription)
                        result = await strategy.should_interrupt()
                        strategy_results.append(result)
                    else:
                        logger.warning(f"⚠️ [Observer] Strategy {strategy.__class__.__name__} is not a BaseInterruptionStrategy instance")
                
                # Combine results using any() - if ANY strategy allows, we allow
                strategies_allow_interruption = any(strategy_results) if strategy_results else False
                
                # Log only the final result
                logger.info(f"🎯 [Observer] Strategy evaluation: {strategies_allow_interruption} | text='{self.latest_user_transcription[:50]}...' | results={strategy_results}")
                
            except Exception as e:
                logger.error(f"⚠️ [Observer] Error evaluating interruption strategies: {e}")
                import traceback
                logger.error(f"⚠️ [Observer] Traceback: {traceback.format_exc()}")
                strategies_allow_interruption = False
        else:
            logger.warning("⚠️ [Observer] No interruption strategies found on transport, allowing interruption by default")
            strategies_allow_interruption = True
        
        # Check if we should stop audio
        if (self.bot_speaking_state.bot_speaking_based_on_queue and 
            not is_queue_empty and 
            remaining_time > 0 and
            speaking_duration >= MIN_SPEAKING_DURATION and
            interruption_cooldown_elapsed and
            strategies_allow_interruption):
            logger.info(f"🛑 [Observer] Interruption ALLOWED - stopping audio (queue: {remaining_time:.2f}s, speaking: {speaking_duration:.2f}s)")
            self.audio_pipeline.stop_sending_audio()
            self._last_interruption_at = current_time
            # We just force-stopped the pipeline queue. Reset speaking state immediately
            # so delayed STT frames in the next few hundred milliseconds cannot repeatedly
            # re-trigger interruption and keep killing fresh TTS contexts.
            self.bot_speaking_state.bot_speaking_based_on_queue = False
            self.bot_speaking_state.bot_speaking_start_time = 0.0

            # Also propagate StartInterruptionFrame so output transports flush buffered audio
            # Without this, telephony may keep playing already-buffered chunks even though
            # the pipeline queue was stopped above.
            try:
                from unleashx.frames.frames import StartInterruptionFrame
                input_transport = self.transport.input()
                await input_transport.push_frame(StartInterruptionFrame())
                # Upstream as well so observers/listeners get the event
                await input_transport.push_frame(StartInterruptionFrame(), FrameDirection.UPSTREAM)
            except Exception as push_err:
                logger.error(f"❌ [Observer] Failed to propagate StartInterruptionFrame: {push_err}")

            self.pending_interruption = False
            return True  # Strategies allow interruption
        else:
            skip_reasons = []
            if not self.bot_speaking_state.bot_speaking_based_on_queue:
                skip_reasons.append("bot stopped generating")
            if is_queue_empty:
                skip_reasons.append("queue empty")
            if remaining_time <= 0:
                skip_reasons.append(f"no remaining audio ({remaining_time:.2f}s)")
            if speaking_duration < MIN_SPEAKING_DURATION:
                skip_reasons.append(f"too soon ({speaking_duration:.2f}s < {MIN_SPEAKING_DURATION}s)")
            if not interruption_cooldown_elapsed:
                cooldown_left = self._interruption_cooldown_secs - (current_time - self._last_interruption_at)
                skip_reasons.append(f"cooldown active ({max(cooldown_left, 0.0):.2f}s)")
            if not strategies_allow_interruption:
                skip_reasons.append(f"strategies blocked (text: '{self.latest_user_transcription}')")
            
            logger.debug(f"⏭️ [Observer] Interruption skipped: {'; '.join(skip_reasons)}")
            
            # Return False to indicate strategies don't allow interruption
            return False


async def _bot_speaking_state_monitor_coro(
    audio_pipeline: AudioPipeline,
    transport,
    bot_speaking_state: BotSpeakingState,
    provider_name: str = "Telephony",
) -> None:
    """The actual long-running monitor loop, with no internal task wrap.

    Wrap this in exactly one ``asyncio.create_task`` at the call site so
    the resulting task can be cancelled cleanly.  See the comment in
    ``setup_interruption_handling`` for why this was split out.
    """
    from unleashx.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
    from unleashx.processors.frame_processor import FrameDirection

    async def monitor_bot_speaking_state():
        """Monitor audio pipeline queue to determine bot speaking state."""
        
        # Increased timeout to handle brief gaps between audio chunks
        BOT_STOP_TIMEOUT = 0.6  # Increased from 0.35s to handle gaps between chunk batches
        consecutive_empty_checks = 0  # Track consecutive empty checks to prevent false stops
        MIN_CONSECUTIVE_EMPTY = 3  # Require 3 consecutive empty checks (300ms) before considering stop
        
        while True:
            try:
                await asyncio.sleep(0.1)  # Check every 100ms
                
                is_queue_empty = audio_pipeline.is_audio_queue_empty()
                current_time = time.monotonic()
                
                if not is_queue_empty:
                    # Queue has audio - bot is speaking
                    consecutive_empty_checks = 0  # Reset empty check counter
                    if not bot_speaking_state.bot_speaking_based_on_queue:
                        # Bot just started speaking
                        bot_speaking_state.bot_speaking_based_on_queue = True
                        bot_speaking_state.bot_speaking_start_time = current_time  # Track start time for minimum duration
                        logger.debug(f"🎙️ Bot started speaking ({provider_name} queue has audio)")
                        
                        # Send BotStartedSpeakingFrame upstream and downstream (mark as from pipeline
                        # so UserIdleProcessor can prefer these over BaseOutputTransport's frames)
                        upstream_frame = BotStartedSpeakingFrame(from_audio_pipeline=True)
                        downstream_frame = BotStartedSpeakingFrame(from_audio_pipeline=True)
                        # Push to input transport first (bypasses output transport's process_frame)
                        # Input transport will propagate frames through the pipeline correctly
                        input_transport = transport.input()
                        await input_transport.push_frame(downstream_frame)
                        await input_transport.push_frame(upstream_frame, FrameDirection.UPSTREAM)
                else:
                    # Queue is empty - check if we should mark bot as stopped
                    if bot_speaking_state.bot_speaking_based_on_queue:
                        consecutive_empty_checks += 1
                        
                        # Only consider stopping if queue has been empty for multiple consecutive checks
                        if consecutive_empty_checks >= MIN_CONSECUTIVE_EMPTY:
                            time_since_last_audio = current_time - bot_speaking_state.bot_speaking_start_time
                            remaining_time = audio_pipeline.get_remaining_queue_time()
                            
                            # Only mark as stopped if conditions are met
                            if remaining_time <= 0.05 and time_since_last_audio >= BOT_STOP_TIMEOUT:
                                # Bot has stopped speaking
                                bot_speaking_state.bot_speaking_based_on_queue = False
                                bot_speaking_state.bot_speaking_start_time = 0.0  # Reset for next cycle
                                consecutive_empty_checks = 0
                                logger.debug(f"🎙️ Bot stopped speaking ({provider_name} queue empty for sufficient time)")
                                
                                # Send BotStoppedSpeakingFrame upstream and downstream (mark as from pipeline
                                # so UserIdleProcessor only starts idle timer after real playback ends)
                                upstream_frame = BotStoppedSpeakingFrame(from_audio_pipeline=True)
                                downstream_frame = BotStoppedSpeakingFrame(from_audio_pipeline=True)
                                # Push to input transport first (bypasses output transport's process_frame)
                                # Input transport will propagate frames through the pipeline correctly
                                input_transport = transport.input()
                                await input_transport.push_frame(downstream_frame)
                                await input_transport.push_frame(upstream_frame, FrameDirection.UPSTREAM)
                    else:
                        # Queue empty but we never had audio - bot was never speaking
                        consecutive_empty_checks = 0
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"❌ Error monitoring bot speaking state: {e}")
                await asyncio.sleep(0.5)  # Wait before retrying
    
    # Start the monitor task
    logger.info(f"🎙️ Started {provider_name} queue-based bot speaking state monitor")
    await monitor_bot_speaking_state()


async def create_bot_speaking_state_monitor(
    audio_pipeline: AudioPipeline,
    transport,
    bot_speaking_state: BotSpeakingState,
    provider_name: str = "Telephony",
) -> asyncio.Task:
    """Legacy compat wrapper: returns the actual cancellable monitor task.

    Earlier this function created an inner task and returned it, but
    callers wrapped this coroutine itself in ``asyncio.create_task`` —
    which produced an outer task that completed immediately and an
    inner task that leaked.  Modern callers should use
    ``_bot_speaking_state_monitor_coro`` directly with a single
    ``asyncio.create_task`` (see ``setup_interruption_handling``).
    """
    return asyncio.create_task(
        _bot_speaking_state_monitor_coro(audio_pipeline, transport, bot_speaking_state, provider_name)
    )


def setup_interruption_handling(
    audio_pipeline: AudioPipeline,
    transport,
    provider_name: str = "Telephony"
) -> tuple[AudioPipelineInterruptionObserver, TranscriptionBlockFilter, asyncio.Task]:
    """Setup common interruption handling for audio pipeline.
    
    This function creates and configures:
    1. Interruption observer (evaluates strategies and stops audio)
    2. Transcription block filter (blocks transcriptions that don't meet requirements)
    3. Bot speaking state monitor task (tracks when bot is speaking)
    
    Args:
        audio_pipeline: The audio pipeline instance to monitor
        transport: The transport instance (for accessing strategies and pushing frames)
        provider_name: Name of the provider (for logging, e.g., "SAN", "Asterisk")
        
    Returns:
        tuple: (observer, filter, monitor_task)
            - observer: The interruption observer instance
            - filter: The transcription block filter instance
            - monitor_task: The bot speaking state monitor task (should be cancelled on cleanup)
    """
    # Create shared state for bot speaking detection
    bot_speaking_state = BotSpeakingState()
    
    # Create interruption observer
    observer = AudioPipelineInterruptionObserver(
        audio_pipeline=audio_pipeline,
        transport=transport,
        bot_speaking_state=bot_speaking_state,
        provider_name=provider_name
    )
    
    # Create transcription block filter (uses observer's blocked_ids set)
    filter_instance = TranscriptionBlockFilter(observer.blocked_transcription_frame_ids)

    # Build the bare monitor coroutine and wrap it in ONE task.
    #
    # ``create_bot_speaking_state_monitor`` is the legacy entry point that
    # is itself ``async def`` AND internally calls
    # ``asyncio.create_task(monitor_bot_speaking_state())`` — that meant
    # ``asyncio.create_task(create_bot_speaking_state_monitor(...))``
    # produced TWO tasks: the outer (which completes the moment it
    # returns the inner) and the inner (the actual long-running monitor).
    # Cleanup cancelled the outer, leaking the inner forever — observed
    # at 553 zombie ``monitor_bot_speaking_state`` tasks each holding
    # refs to ``audio_pipeline`` / ``transport`` / frame queues
    # (812k retained ``InputAudioRawFrame`` in production).
    #
    # ``_bot_speaking_state_monitor_coro`` is the same loop body without
    # the inner task wrap, so a single ``asyncio.create_task`` here gives
    # us exactly one task that the cleanup path can actually cancel.
    monitor_task = asyncio.create_task(
        _bot_speaking_state_monitor_coro(audio_pipeline, transport, bot_speaking_state, provider_name)
    )

    logger.info(f"✅ {provider_name} interruption handling setup complete")

    return observer, filter_instance, monitor_task

