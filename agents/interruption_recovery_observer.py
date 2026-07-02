import asyncio
import os
import random
import time
from collections import deque
from typing import Optional, Union, List

from loguru import logger

from unleashx.frames.frames import (
    StartInterruptionFrame,
    StopInterruptionFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    STTMuteFrame,
    EndFrame,
    CancelFrame,
)
from unleashx.observers.base_observer import BaseObserver, FramePushed
from unleashx.processors.frame_processor import FrameDirection


class InterruptionRecoveryObserver(BaseObserver):
    """Observer that handles recovery after interruptions when STT fails to understand.
    
    If the bot is interrupted and doesn't speak for 2.5 seconds after the interruption ends,
    and no valid transcription was received, it sends a recovery message.
    """
    
    def __init__(self, task, timeout_seconds: Optional[float] = None, recovery_message: Union[str, List[str]] = [
        "माफ़ करें, मैं आपकी बात ठीक से समझ नहीं पाई. Please दोबारा repeat करेंगे?",
        "Sorry, मैं properly सुन नहीं पाई. थोड़ा तेज़ बोल सकते हैं?",
        "मुझे खेद है, लेकिन मैं आपकी बात को पूरी तरह से समझ नहीं पाई।",
        "लगता है कुछ मिस हो गया है, Please एक बार फिर repeat करेंगे?"
    ]):
        """Initialize the interruption recovery observer.
        
        Args:
            task: The PipelineTask instance to queue frames to
            timeout_seconds: Time to wait after interruption before sending recovery message. 
                           If None, reads from INTERRUPTION_RECOVERY_TIMEOUT_SECONDS env var (default: 3.0)
            recovery_message: Message(s) to send when recovery is needed. Can be a single string or a list of strings for randomization.
        """
        super().__init__()
        self._task = task
        # Get timeout from parameter, env variable, or default to 3.0 seconds
        if timeout_seconds is None:
            self._timeout_seconds = float(os.getenv("INTERRUPTION_RECOVERY_TIMEOUT_SECONDS", "3"))
        else:
            self._timeout_seconds = timeout_seconds
        # Store as list for randomization
        if isinstance(recovery_message, str):
            self._recovery_messages = [recovery_message]
        else:
            self._recovery_messages = recovery_message
        
        # State tracking
        self._interruption_active = False
        self._interruption_end_time: Optional[float] = None
        self._recovery_timer_task: Optional[asyncio.Task] = None
        self._bot_spoke_after_interruption = False
        self._transcription_received_after_interruption = False
        self._stt_is_muted = False  # Track STT mute state
        self._bot_has_ever_spoken = False  # Track if bot has ever started speaking (prevents recovery before first message)
        self._bot_is_currently_speaking = False  # Track current bot speaking state
        self._bot_was_speaking_when_interrupted = False  # Track if bot was speaking when interruption started
        
        # Frame deduplication tracking
        self._processed_frames: set = set()
        self._frame_history: deque = deque(maxlen=100)  # Keep last 100 frame IDs for memory management
        
    async def on_push_frame(self, data: FramePushed):
        """Process frames to track interruptions and trigger recovery if needed.
        
        Args:
            data: Frame push event containing the frame and direction information.
        """
        # Only process downstream frames
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        
        frame = data.frame
        
        # Skip already processed frames to avoid duplicate processing
        # Frames can be seen multiple times as they flow through the pipeline
        if frame.id in self._processed_frames:
            return
        
        # Track this frame as processed
        self._processed_frames.add(frame.id)
        self._frame_history.append(frame.id)
        
        # Manage memory by keeping only recent frame IDs
        if len(self._processed_frames) > len(self._frame_history):
            self._processed_frames = set(self._frame_history)
        
        current_time = time.time()
        
        # Track interruption start
        if isinstance(frame, StartInterruptionFrame):
            self._interruption_active = True
            self._interruption_end_time = None
            self._bot_spoke_after_interruption = False
            self._transcription_received_after_interruption = False
            # Track if bot was speaking when interruption started
            # Recovery should only work when user's turn (bot was silent)
            self._bot_was_speaking_when_interrupted = self._bot_is_currently_speaking
            
            # Cancel any existing recovery timer
            if self._recovery_timer_task and not self._recovery_timer_task.done():
                self._recovery_timer_task.cancel()
                self._recovery_timer_task = None
            
            logger.debug(f"🔄 Interruption started - bot was speaking: {self._bot_was_speaking_when_interrupted}")
        
        # Track interruption end - start recovery timer (only if STT is not muted and bot was NOT speaking)
        elif isinstance(frame, StopInterruptionFrame):
            self._interruption_active = False
            self._interruption_end_time = current_time
            self._bot_spoke_after_interruption = False
            self._transcription_received_after_interruption = False
            
            # Cancel any existing recovery timer
            if self._recovery_timer_task and not self._recovery_timer_task.done():
                self._recovery_timer_task.cancel()
                self._recovery_timer_task = None
            
            # Only start recovery timer if:
            # 1. STT is not muted
            # 2. Bot was NOT speaking when interruption started (recovery only for user's turn)
            # Recovery should not trigger when bot was speaking - empty interruptions during bot speech should be ignored
            if not self._stt_is_muted and not self._bot_was_speaking_when_interrupted:
                # Start new recovery timer
                self._recovery_timer_task = asyncio.create_task(
                    self._check_and_recover()
                )
                logger.debug(f"🔄 Interruption ended - starting {self._timeout_seconds}s recovery timer (bot was silent)")
            else:
                if self._stt_is_muted:
                    logger.debug("🔄 Interruption ended but STT is muted - skipping recovery timer (no transcription will be received)")
                else:
                    logger.debug("🔄 Interruption ended but bot was speaking - skipping recovery timer (recovery only for user's turn)")
        
        # Track if bot starts speaking after interruption
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_has_ever_spoken = True  # Track that bot has started speaking at least once
            self._bot_is_currently_speaking = True  # Track that bot is currently speaking
            if self._interruption_end_time is not None:
                self._bot_spoke_after_interruption = True
                # Cancel recovery timer since bot is speaking
                if self._recovery_timer_task and not self._recovery_timer_task.done():
                    self._recovery_timer_task.cancel()
                    self._recovery_timer_task = None
                logger.debug("🔄 Bot started speaking after interruption - cancelling recovery timer")
        
        # Track if bot finishes speaking
        # Recovery should not restart when bot finishes speaking - it should only work when user's turn
        # (i.e., when bot was silent when interruption started)
        elif isinstance(frame, (BotStoppedSpeakingFrame, TTSStoppedFrame)):
            self._bot_is_currently_speaking = False  # Track that bot is no longer speaking
            # Don't restart recovery timer - recovery only works when user's turn (bot was silent when interrupted)
        
        # Track STT mute state
        elif isinstance(frame, STTMuteFrame):
            self._stt_is_muted = frame.mute
            if frame.mute:
                # STT was muted - cancel any active recovery timer since no transcription will come
                if self._recovery_timer_task and not self._recovery_timer_task.done():
                    self._recovery_timer_task.cancel()
                    self._recovery_timer_task = None
                    logger.debug("🔄 STT muted - cancelling recovery timer (no transcription will be received)")
            else:
                logger.debug("🔄 STT unmuted - recovery timer can now start if interruption occurs")
        
        # Track if transcription was received after interruption
        elif isinstance(frame, TranscriptionFrame):
            if self._interruption_end_time is not None:
                # Check if transcription has meaningful content
                transcript_text = getattr(frame, 'text', '') or ''
                if transcript_text.strip():
                    self._transcription_received_after_interruption = True
                    # Cancel recovery timer since we got a valid transcript
                    if self._recovery_timer_task and not self._recovery_timer_task.done():
                        self._recovery_timer_task.cancel()
                        self._recovery_timer_task = None
                    logger.debug(f"🔄 Valid transcription received after interruption: '{transcript_text[:50]}...' - cancelling recovery timer")
        
        # Clean up on pipeline end
        elif isinstance(frame, (EndFrame, CancelFrame)):
            if self._recovery_timer_task and not self._recovery_timer_task.done():
                self._recovery_timer_task.cancel()
                self._recovery_timer_task = None
    
    async def _check_and_recover(self):
        """Wait for timeout and check if recovery message is needed."""
        try:
            # Wait for the timeout period
            await asyncio.sleep(self._timeout_seconds)
            
            # Check if we still need to send recovery message
            # Conditions:
            # 1. Interruption has ended (we're in recovery mode)
            # 2. Bot hasn't started speaking after the interruption
            # 3. No valid transcription was received
            # 4. Bot has spoken at least once (prevents recovery before first message)
            if (self._interruption_end_time is not None and 
                not self._bot_spoke_after_interruption and 
                not self._transcription_received_after_interruption and
                self._bot_has_ever_spoken):
                
                # Log detailed diagnostic information
                time_since_interruption = time.time() - self._interruption_end_time if self._interruption_end_time else 0
                logger.warning(
                    f"🔄 Recovery triggered: Bot hasn't spoken for {self._timeout_seconds}s after interruption "
                    f"and no valid transcription received. "
                    f"Time since interruption end: {time_since_interruption:.2f}s, "
                    f"STT muted: {self._stt_is_muted}, "
                    f"Interruption active: {self._interruption_active}. "
                    f"This may indicate Deepgram connection issues or audio not reaching STT. "
                    f"Sending recovery message."
                )
                
                # Randomly select a recovery message from the list
                selected_message = random.choice(self._recovery_messages)
                
                # Send recovery message
                try:
                    await self._task.queue_frame(TTSSpeakFrame(text=selected_message))
                    logger.info(f"✅ Recovery message sent: '{selected_message}'")
                except Exception as e:
                    logger.error(f"❌ Error sending recovery message: {e}")
            else:
                # Log why recovery was not needed (for debugging)
                logger.debug(
                    f"🔄 Recovery check: Interruption end time: {self._interruption_end_time is not None}, "
                    f"Bot spoke: {self._bot_spoke_after_interruption}, "
                    f"Transcription received: {self._transcription_received_after_interruption}, "
                    f"STT muted: {self._stt_is_muted}"
                )
            
            # Reset state after recovery check
            self._interruption_end_time = None
            self._bot_spoke_after_interruption = False
            self._transcription_received_after_interruption = False
            
        except asyncio.CancelledError:
            logger.debug("🔄 Recovery timer cancelled")
        except Exception as e:
            logger.error(f"❌ Error in recovery timer: {e}")