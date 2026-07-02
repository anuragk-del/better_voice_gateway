"""
Langfuse Observer for unleashx - Direct SDK Integration (No OTLP).

This observer tracks LLM, STT, and TTS operations and sends them to Langfuse
using the Langfuse Python SDK. Works with self-hosted Langfuse instances
that don't have OTLP enabled.

Environment Variables:
    LANGFUSE_PUBLIC_KEY: Your Langfuse public key
    LANGFUSE_SECRET_KEY: Your Langfuse secret key
    LANGFUSE_HOST: Your Langfuse instance URL (e.g., https://your-langfuse.com)
"""

import os
from typing import Optional, Dict, Any
from loguru import logger

from unleashx.frames.frames import (
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    LLMMessagesFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    MetricsFrame,
)
from unleashx.metrics.metrics import LLMUsageMetricsData, TTSUsageMetricsData
from unleashx.observers.base_observer import BaseObserver, FramePushed
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.llm_service import LLMService
from unleashx.services.stt_service import STTService
from unleashx.services.tts_service import TTSService

try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


class LangfuseObserver(BaseObserver):
    """Observer that tracks pipeline events and sends them to Langfuse.
    
    Tracks:
    - LLM interactions (prompts, responses, function calls)
    - STT transcriptions
    - TTS generations
    - Conversation turns
    - Latency metrics
    
    Usage:
        observer = LangfuseObserver(
            conversation_id="call_123",
            session_id="session_456"
        )
        
        task = PipelineTask(
            pipeline,
            observers=[observer]
        )
    """
    
    def __init__(
        self,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Initialize Langfuse observer.
        
        Args:
            conversation_id: Unique ID for this conversation (e.g., call_id)
            session_id: Session ID for grouping conversations
            user_id: User identifier
            metadata: Additional metadata to attach to traces
        """
        super().__init__()
        
        self.conversation_id = conversation_id
        self.session_id = session_id
        self.user_id = user_id
        self.metadata = metadata or {}
        
        # Initialize Langfuse client
        self.langfuse: Optional[Langfuse] = None
        self.trace = None
        self.current_generation = None
        self.llm_messages = []
        self.llm_response_text = []
        self.llm_model = "unknown"
        self.llm_usage = {}
        self.current_tts_text = []
        
        if not LANGFUSE_AVAILABLE:
            logger.warning("⚠️ Langfuse SDK not installed. Run: pip install langfuse")
            return
        
        # Get Langfuse configuration from environment
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        
        if not public_key or not secret_key:
            logger.warning("⚠️ Langfuse credentials not found (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY)")
            return
        
        try:
            # Initialize Langfuse client
            self.langfuse = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )
            
            # Create main trace for this conversation
            self.trace = self.langfuse.trace(
                id=self.conversation_id,
                name=f"conversation_{self.conversation_id}",
                session_id=self.session_id,
                user_id=self.user_id,
                metadata=self.metadata,
            )
            
            logger.info(f"✅ Langfuse observer initialized for conversation: {self.conversation_id}")
            logger.info(f"📊 Langfuse host: {host}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Langfuse: {e}")
            self.langfuse = None
    
    async def on_push_frame(self, data: FramePushed):
        """Handle frame push events and track them in Langfuse."""
        if not self.langfuse or not self.trace:
            return
        
        src = data.source
        dst = data.destination
        frame = data.frame
        timestamp = data.timestamp
        
        try:
            # Track LLM events (including metrics)
            if isinstance(src, LLMService) or isinstance(dst, LLMService) or isinstance(frame, MetricsFrame):
                await self._handle_llm_frame(src, dst, frame, timestamp)
            
            # Track STT events
            if isinstance(src, STTService):
                await self._handle_stt_frame(src, frame, timestamp)
            
            # Track TTS events
            if isinstance(src, TTSService) or isinstance(dst, TTSService):
                await self._handle_tts_frame(src, dst, frame, timestamp)
                
        except Exception as e:
            logger.error(f"❌ Langfuse observer error: {e}")
    
    async def _handle_llm_frame(self, src, dst, frame, timestamp):
        """Handle LLM-related frames."""
        
        # LLM input: messages/context (capture when going TO LLM service)
        # Following OTEL pattern from service_decorators.py lines 384-406
        if isinstance(frame, LLMMessagesFrame) and isinstance(dst, LLMService):
            logger.info(f"📊 Langfuse: ⚡ LLMMessagesFrame detected going TO {dst.__class__.__name__}")
            
            # Format messages properly for Langfuse (same as OTEL does)
            self.llm_messages = []
            
            # Extract messages from the frame (same as OTEL traced_llm)
            try:
                # LLMMessagesFrame has a messages property (List[dict])
                messages = frame.messages
                logger.info(f"📊 Langfuse: Frame has {len(messages) if messages else 0} messages")
                
                if messages:
                    for msg in messages:
                        if isinstance(msg, dict):
                            # Already a dict, use as-is
                            self.llm_messages.append(msg)
                        else:
                            # Try to convert to dict (handle object messages)
                            try:
                                msg_dict = {
                                    "role": getattr(msg, "role", "unknown"),
                                    "content": getattr(msg, "content", str(msg))
                                }
                                self.llm_messages.append(msg_dict)
                            except Exception as e:
                                logger.warning(f"📊 Langfuse: Could not format message: {type(msg)} - {e}")
                                
            except Exception as e:
                logger.error(f"📊 Langfuse: Error extracting messages from frame: {e}")
            
            logger.info(f"📊 Langfuse: ✅ Captured {len(self.llm_messages)} LLM input messages from frame")
            
            # Log first and last messages for debugging (like OTEL does)
            if self.llm_messages:
                first_msg = self.llm_messages[0]
                logger.info(f"📊 Langfuse: First msg - {first_msg.get('role')}: {str(first_msg.get('content'))[:100]}...")
                if len(self.llm_messages) > 1:
                    last_msg = self.llm_messages[-1]
                    logger.info(f"📊 Langfuse: Last msg - {last_msg.get('role')}: {str(last_msg.get('content'))[:100]}...")
        
        # LLM response start (when LLM starts generating)
        # Following OTEL pattern from service_decorators.py lines 321-406
        elif isinstance(frame, LLMFullResponseStartFrame) and isinstance(src, LLMService):
            # Get model from src (same as OTEL: getattr(self, "model_name", "unknown"))
            if hasattr(src, 'model_name'):
                self.llm_model = src.model_name
            elif hasattr(src, 'model'):
                self.llm_model = src.model
            else:
                self.llm_model = "unknown"
            
            # If we don't have messages from LLMMessagesFrame, try to get from LLM service context
            # This is the CRITICAL fallback that OTEL uses! (lines 384-406)
            if not self.llm_messages:
                logger.warning(f"📊 Langfuse: No messages from LLMMessagesFrame, trying context fallback...")
                logger.warning(f"📊 Langfuse: LLM service type: {src.__class__.__name__}")
                logger.warning(f"📊 Langfuse: Has _context: {hasattr(src, '_context')}")
                
                if hasattr(src, '_context'):
                    try:
                        # Try different methods to get messages (same as OTEL traced_llm)
                        context = src._context
                        messages = None
                        
                        logger.info(f"📊 Langfuse: Context type: {type(context).__name__}")
                        logger.info(f"📊 Langfuse: Context attributes: {[attr for attr in dir(context) if not attr.startswith('_')]}")
                        
                        # Check if it's a Google service (different method)
                        is_google_service = "google" in src.__class__.__name__.lower()
                        
                        if is_google_service:
                            if hasattr(context, "get_messages_for_logging"):
                                messages = context.get_messages_for_logging()
                                logger.info(f"📊 Langfuse: Got {len(messages) if messages else 0} messages via get_messages_for_logging (Google)")
                        else:
                            # For OpenAI and other services - try all methods
                            if hasattr(context, "get_messages"):
                                messages = context.get_messages()
                                logger.info(f"📊 Langfuse: Got {len(messages) if messages else 0} messages via get_messages()")
                            elif hasattr(context, "messages"):
                                messages = context.messages
                                logger.info(f"📊 Langfuse: Got {len(messages) if messages else 0} messages via .messages property")
                            elif hasattr(context, "get_messages_for_logging"):
                                messages = context.get_messages_for_logging()
                                logger.info(f"📊 Langfuse: Got {len(messages) if messages else 0} messages via get_messages_for_logging()")
                        
                        # Format the messages
                        if messages:
                            self.llm_messages = []
                            for msg in messages:
                                if isinstance(msg, dict):
                                    self.llm_messages.append(msg)
                                else:
                                    try:
                                        self.llm_messages.append({
                                            "role": getattr(msg, "role", "unknown"),
                                            "content": getattr(msg, "content", str(msg))
                                        })
                                    except:
                                        pass
                            
                            logger.info(f"📊 Langfuse: ✅ Retrieved {len(self.llm_messages)} messages from LLM service context")
                            # Log the messages for debugging
                            for i, msg in enumerate(self.llm_messages):
                                logger.debug(f"📊 Langfuse: Message {i}: {msg.get('role')} - {str(msg.get('content'))[:100]}...")
                        else:
                            logger.error(f"📊 Langfuse: Context methods returned None or empty!")
                    except Exception as e:
                        logger.error(f"📊 Langfuse: Error getting messages from LLM context: {e}")
                        import traceback
                        logger.error(f"📊 Langfuse: Traceback: {traceback.format_exc()}")
                else:
                    logger.error(f"📊 Langfuse: LLM service does NOT have _context attribute!")
            
            # Start new generation span with input messages (same as OTEL)
            self.current_generation = self.trace.generation(
                name="llm_completion",
                model=self.llm_model,
                input=self.llm_messages if self.llm_messages else [{"role": "system", "content": "No input captured"}],
                metadata={
                    "service": src.name if hasattr(src, 'name') else str(src),
                    "timestamp": timestamp / 1_000_000_000,
                    "stream": True,  # All our LLM services use streaming
                }
            )
            self.llm_response_text = []
            self.llm_usage = {}
            logger.info(f"📊 Langfuse: Started LLM generation (model={self.llm_model}, input_messages={len(self.llm_messages)})")
        
        # LLM text chunks (streaming output FROM LLM)
        # Following OTEL pattern from service_decorators.py lines 344-358 (captured via push_frame override)
        elif isinstance(frame, LLMTextFrame) and isinstance(src, LLMService):
            # Only capture if we have an active generation
            if self.current_generation:
                self.llm_response_text.append(frame.text)
            else:
                logger.debug(f"📊 Langfuse: LLM text but no active generation: {frame.text[:30]}...")
        
        # LLM usage metrics (tokens and cost) from MetricsFrame
        # Following OTEL pattern from service_decorators.py lines 360-376 and 74-94
        elif isinstance(frame, MetricsFrame):
            # Check if this metrics frame contains LLM usage data
            for metric_data in frame.data:
                if isinstance(metric_data, LLMUsageMetricsData):
                    # Extract token usage (same format as OTEL _add_token_usage_to_span)
                    token_usage = metric_data.value
                    self.llm_usage = {
                        "input": token_usage.prompt_tokens,
                        "output": token_usage.completion_tokens,
                        "total": token_usage.total_tokens,
                        "unit": "TOKENS"
                    }
                    
                    # Update model if available in metrics
                    if metric_data.model:
                        self.llm_model = metric_data.model
                    
                    logger.info(f"📊 Langfuse: Token usage - input={token_usage.prompt_tokens}, output={token_usage.completion_tokens}, total={token_usage.total_tokens}")
        
        # Function calls
        elif isinstance(frame, FunctionCallInProgressFrame):
            # Track function call as a span
            self.trace.span(
                name=f"function_{frame.function_name}",
                input={"arguments": frame.arguments},
                metadata={
                    "function_name": frame.function_name,
                    "tool_call_id": frame.tool_call_id,
                    "timestamp": timestamp / 1_000_000_000,
                }
            )
            logger.debug(f"📊 Langfuse: Tracked function call: {frame.function_name}")
        
        # Function results
        elif isinstance(frame, FunctionCallResultFrame):
            # Track function result as a span
            self.trace.span(
                name=f"function_result_{frame.function_name}",
                output={"result": frame.result},
                metadata={
                    "function_name": frame.function_name,
                    "tool_call_id": frame.tool_call_id,
                    "timestamp": timestamp / 1_000_000_000,
                }
            )
            logger.debug(f"📊 Langfuse: Tracked function result: {frame.function_name}")
        
        # LLM response end (when LLM completes)
        # Following OTEL pattern from service_decorators.py lines 467-473
        elif isinstance(frame, LLMFullResponseEndFrame) and isinstance(src, LLMService):
            if self.current_generation:
                # Complete the generation with full response and usage
                full_response = "".join(self.llm_response_text)
                
                # Build end kwargs (same as OTEL adds "output" attribute)
                generation_kwargs = {
                    "output": full_response if full_response else "<no output captured>",
                    "metadata": {
                        "end_timestamp": timestamp / 1_000_000_000,
                        "output_length": len(full_response),
                    }
                }
                
                # Add usage if available (critical for token tracking!)
                if self.llm_usage:
                    generation_kwargs["usage"] = self.llm_usage
                    logger.info(f"📊 Langfuse: LLM complete - output_length={len(full_response)}, tokens={self.llm_usage}")
                else:
                    logger.warning(f"📊 Langfuse: LLM complete but NO token usage captured!")
                    logger.warning(f"📊 Langfuse: Check that enable_usage_metrics=True in PipelineParams")
                
                # End the generation
                self.current_generation.end(**generation_kwargs)
                
                # Reset for next generation
                self.current_generation = None
                self.llm_messages = []
                self.llm_response_text = []
                self.llm_usage = {}
            else:
                logger.warning(f"📊 Langfuse: LLM response ended but no generation was started!")
    
    async def _handle_stt_frame(self, src, frame, timestamp):
        """Handle STT (Speech-to-Text) frames."""
        if isinstance(frame, TranscriptionFrame):
            # Track STT as a span
            self.trace.span(
                name="stt_transcription",
                input={"audio_length": len(getattr(frame, 'audio', []))},
                output={"text": frame.text},
                metadata={
                    "service": src.name if hasattr(src, 'name') else str(src),
                    "timestamp": timestamp / 1_000_000_000,
                    "language": getattr(frame, 'language', 'unknown'),
                }
            )
            logger.debug(f"📊 Langfuse: Tracked STT: {frame.text}")
    
    async def _handle_tts_frame(self, src, dst, frame, timestamp):
        """Handle TTS (Text-to-Speech) frames - following OTEL pattern."""
        
        # Capture TTS input text (LLMTextFrame going TO TTS service)
        # Following OTEL pattern from service_decorators.py lines 123-156 (text parameter)
        if isinstance(dst, TTSService) and isinstance(frame, LLMTextFrame):
            self.current_tts_text.append(frame.text)
        
        # Track TTS generation when it completes (TTSStoppedFrame from TTS)
        # Use TTSStoppedFrame instead of TTSStartedFrame to ensure we have all the text
        elif isinstance(src, TTSService) and isinstance(frame, TTSStoppedFrame):
            # Accumulate all captured text
            tts_input = "".join(self.current_tts_text) if self.current_tts_text else ""
            
            # Only track if we have text
            if tts_input:
                # Get voice/model info (same as OTEL)
                tts_voice = getattr(src, '_voice_id', getattr(src, 'voice', 'unknown'))
                tts_model = getattr(src, 'model_name', getattr(src, 'model', 'unknown'))
                
                self.trace.generation(
                    name="tts_synthesis",
                    model=f"{tts_model}/{tts_voice}",
                    input=tts_input,
                    output="<audio>",  # Audio data placeholder
                    metadata={
                        "service": src.name if hasattr(src, 'name') else str(src),
                        "timestamp": timestamp / 1_000_000_000,
                        "character_count": len(tts_input),
                        "voice_id": tts_voice,
                    }
                )
                logger.info(f"📊 Langfuse: Tracked TTS synthesis (voice={tts_voice}, chars={len(tts_input)})")
                
                # Reset for next TTS
                self.current_tts_text = []
            else:
                logger.debug(f"📊 Langfuse: TTS stopped but no text to track")
    
    async def cleanup(self):
        """Cleanup and flush Langfuse data."""
        if self.langfuse:
            try:
                # Flush all pending events
                self.langfuse.flush()
                logger.info(f"✅ Langfuse data flushed for conversation: {self.conversation_id}")
            except Exception as e:
                logger.error(f"❌ Error flushing Langfuse data: {e}")
