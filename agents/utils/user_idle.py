import asyncio
from typing import Any, Callable, Optional

from loguru import logger

from unleashx.frames.frames import TTSSpeakFrame, EndFrame
from agents.utils.hangup_call import wait_for_bot_to_finish_speaking


def _resolve_idle_timeout(ideal_case: dict) -> float:
    """Resolve the configured silence timeout, adding the buffer we require."""
    raw_timeout = (ideal_case or {}).get("silence_timeout", 15.0)
    try:
        base_timeout = float(raw_timeout)
    except (TypeError, ValueError):
        logger.warning(f"Invalid silence_timeout value '{raw_timeout}', defaulting to 15.0s")
        base_timeout = 15.0
    return base_timeout + 3.0


def make_idle_handler(
    config: dict,
    llm: Any,
    transport: Any,
    call_logger: Optional[Any] = None,
) -> Callable[[Any], Any]:
    """Create a user idle handler function for the UserIdleProcessor.
    
    This function creates a callback that handles user idle timeouts with retry logic.
    It sends configured messages directly without using LLM generation.
    
    Args:
        config: Configuration dictionary containing ideal_case settings
        llm: LLM service instance (not used for message generation)
        transport: Transport instance for sending frames
        call_logger: Optional call logger for transcript tracking
        
    Returns:
        Callable function that can be used as UserIdleProcessor callback
    """
    # Get ideal_case configuration
    ideal_case = config.get("ideal_case", {})
    idle_message = ideal_case.get("ideal_message", "Are you there?")
    idle_end_message = ideal_case.get("ideal_end_message", "I did not hear any response in a long time. I will end the call now.")
    async def _handle_user_idle(user_idle: Any, retry_count: int) -> bool:
        """Handle user idle timeout with retry logic.
        
        Args:
            user_idle: The UserIdleProcessor instance
            retry_count: Current retry attempt (1-based)
            
        Returns:
            bool: True to continue monitoring, False to stop
        """
        try:
            # Get task from transport to ensure proper frame queuing
            task = getattr(transport, '_task', None) if transport else None
            
            if retry_count == 1:
                # First retry - send ideal_message directly
                logger.info(f"⏰ User idle timeout (retry {retry_count}): Sending ideal message")
                if task:
                    await task.queue_frame(TTSSpeakFrame(idle_message))
                else:
                    await user_idle.push_frame(TTSSpeakFrame(idle_message))
                
                # Add to transcript if call logger is available
                if call_logger:
                    try:
                        call_logger.add_transcript("assistant", idle_message)
                        logger.info(f"📝 Added ideal message to transcript: {idle_message}")
                    except Exception as e:
                        logger.warning(f"Failed to add ideal message to transcript: {e}")
                
                return True 

            elif retry_count == 2:
                # Second retry - send ideal_end_message and end call
                logger.info(f"⏰ User idle timeout (retry {retry_count}): Sending ideal end message")
                if task:
                    await task.queue_frame(TTSSpeakFrame(idle_end_message))
                else:
                    await user_idle.push_frame(TTSSpeakFrame(idle_end_message))
                
                # Add to transcript if call logger is available
                if call_logger:
                    try:
                        call_logger.add_transcript("assistant", idle_end_message)
                        logger.info(f"📝 Added ideal end message to transcript: {idle_end_message}")
                    except Exception as e:
                        logger.warning(f"Failed to add ideal end message to transcript: {e}")
                
                # Wait for bot to finish speaking the end message before ending the call
                if transport:
                    logger.info("🔄 Waiting for bot to finish speaking end message before ending call...")
                    await wait_for_bot_to_finish_speaking(transport, timeout=30.0, confirmation_silence=0.5)
                else:
                    # Fallback: estimate speaking time if transport is not available
                    logger.warning("⚠️ Transport not available, using estimated wait time")
                    est_secs = max(2.0, len(idle_end_message) / 10.0)
                    await asyncio.sleep(est_secs + 0.5)
                
                # Mark user idle end in call_logger (agent ended the call due to user idle)
                if call_logger:
                    try:
                        call_logger.mark_user_idle_end()
                        logger.info(f"📞 Marked user idle end for call")
                    except Exception as e:
                        logger.warning(f"Failed to mark user idle end in call_logger: {e}")
                
                # End the call gracefully after bot finishes speaking
                # Use task.queue_frame() to ensure EndFrame is properly queued and processed
                if task:
                    logger.info("🛑 Sending EndFrame through task queue to end call")
                    await task.queue_frame(EndFrame())
                else:
                    logger.warning("⚠️ Task not available, using processor push_frame as fallback")
                    await user_idle.push_frame(EndFrame())
                logger.info(f"⏰ User idle timeout (retry {retry_count}): Call ended due to inactivity")
                return False

            else:
                # Should not reach here, but handle gracefully
                logger.info(f"⏰ Idle retry {retry_count}: stopping monitoring")
                return False
                
        except Exception as e:
            logger.error(f"❌ Error handling user idle (retry {retry_count}): {e}")
            return False

    return _handle_user_idle


def create_user_idle_processor(config: dict, llm: Any, transport: Any, call_logger: Optional[Any] = None):
    """Create a UserIdleProcessor instance with proper configuration.
    
    This is a convenience function that creates a UserIdleProcessor with the
    appropriate idle handler callback using ideal_case configuration.
    
    Args:
        config: Configuration dictionary containing ideal_case settings
        llm: LLM service instance (not used for message generation)
        transport: Transport instance for sending frames
        call_logger: Optional call logger for transcript tracking
        
    Returns:
        UserIdleProcessor instance ready to be added to pipeline
    """
    from unleashx.processors.user_idle_processor import UserIdleProcessor
    
    # Get timeout from ideal_case configuration
    ideal_case = config.get("ideal_case", {})
    idle_timeout_seconds = _resolve_idle_timeout(ideal_case)
    
    # For telephony (Asterisk/SAN), only use bot speaking frames from the core
    # audio pipeline so idle starts after real playback ends, not when
    # BaseOutputTransport emits bot stopped early.
    prefer_pipeline_bot_frames = bool(
        getattr(transport, "_audio_pipeline", None)
        or getattr(transport, "_san_audio_handler", None)
    )
    
    idle_handler = make_idle_handler(config, llm, transport, call_logger)
    
    user_idle = UserIdleProcessor(
        callback=idle_handler,
        timeout=idle_timeout_seconds,
        prefer_pipeline_bot_frames=prefer_pipeline_bot_frames,
    )
    
    logger.info(
        f"⏰ User idle processor created with {idle_timeout_seconds}s timeout"
        f"{', prefer_pipeline_bot_frames=True' if prefer_pipeline_bot_frames else ''}"
    )
    return user_idle