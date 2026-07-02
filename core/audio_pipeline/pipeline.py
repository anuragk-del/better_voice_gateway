"""Common audio pipeline implementation for telephony providers."""

import asyncio
import base64
import json
import time
from abc import ABC, abstractmethod
from typing import Optional, Callable, Any, Dict
from dataclasses import dataclass
from loguru import logger

from unleashx.audio.utils import create_stream_resampler
from unleashx.audio.resamplers.base_audio_resampler import BaseAudioResampler


@dataclass
class AudioPipelineConfig:
    """Configuration for audio pipeline.
    
    Attributes:
        chunk_duration_ms: Duration of each audio chunk in milliseconds (default: 20ms)
        send_interval_ms: Interval between sending chunks in milliseconds (default: 20ms, should match chunk_duration_ms)
        queue_maxsize: Maximum size of the audio queue (default: 20000 chunks)
        sample_rate: Audio sample rate in Hz (default: 16000)
        bytes_per_sample: Bytes per audio sample (default: 2 for PCM16)
        chunk_size: Size of each chunk in bytes (calculated from above)
    """
    chunk_duration_ms: int = 20
    send_interval_ms: int = 20  # Should match chunk_duration_ms for smooth playback
    # Keep bounded to avoid excessive per-call memory growth under load.
    queue_maxsize: int = 10000
    sample_rate: int = 16000
    bytes_per_sample: int = 2
    # Disabled by default for telephony paths. Aggressive send timeouts can
    # drop chunks under transient websocket backpressure and sound like "breaking".
    send_timeout_sec: float = 0.0
    producer_yield_every_chunks: int = 50
    
    @property
    def chunk_size(self) -> int:
        """Calculate chunk size in bytes from configuration."""
        return int(self.sample_rate * self.chunk_duration_ms / 1000 * self.bytes_per_sample)


class AudioChunkFormatter(ABC):
    """Abstract base class for provider-specific audio chunk formatting."""

    # Subclasses whose format_chunk() is a cheap no-op (e.g. raw passthrough)
    # should set this to True so the pipeline can skip the thread offload.
    is_passthrough: bool = False

    @abstractmethod
    def format_chunk(self, audio_chunk: bytes, call_id: str, **kwargs) -> Any:
        """Format an audio chunk for transmission.
        
        Args:
            audio_chunk: Raw PCM audio bytes
            call_id: Call identifier
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Formatted chunk ready for transmission (bytes, str, or dict)
        """
        pass
    
    @abstractmethod
    def send_chunk(self, formatted_chunk: Any, send_callback: Callable) -> None:
        """Send a formatted chunk using the provided callback.
        
        Args:
            formatted_chunk: The formatted chunk from format_chunk()
            send_callback: Async function to send the chunk
        """
        pass


class SANChunkFormatter(AudioChunkFormatter):
    """Formatter for SAN telephony provider (JSON with base64 audio)."""
    
    def format_chunk(self, audio_chunk: bytes, call_id: str, **kwargs) -> str:
        """Format audio chunk as SAN JSON payload with base64 encoding."""
        audio_b64 = base64.b64encode(audio_chunk).decode('utf-8')
        payload = {
            "event": "reverse-media",
            "callid": call_id,
            "payload": audio_b64
        }
        # Pre-serialize JSON for efficiency
        return json.dumps(payload)
    
    async def send_chunk(self, formatted_chunk: str, send_callback: Callable) -> None:
        """Send SAN chunk as JSON text."""
        await send_callback(formatted_chunk)


class AsteriskChunkFormatter(AudioChunkFormatter):
    """Formatter for Asterisk AudioSocket (raw PCM bytes)."""

    # Identity transform — no point paying for a thread hop per TTS frame.
    is_passthrough = True

    def format_chunk(self, audio_chunk: bytes, call_id: str, **kwargs) -> bytes:
        """Format audio chunk as raw PCM bytes for Asterisk."""
        return audio_chunk
    
    async def send_chunk(self, formatted_chunk: bytes, send_callback: Callable) -> None:
        """Send Asterisk chunk as raw bytes."""
        await send_callback(formatted_chunk)


class AudioPipeline:
    """Common audio pipeline for telephony providers.
    
    This class handles:
    - Audio chunking and buffering
    - Queue management (pending + main queue)
    - Background sender task with precise timing
    - Provider-specific formatting via AudioChunkFormatter
    - Interruption handling
    - Sample rate conversion (resampling)
    
    Optimized for concurrent calls: Each call gets its own isolated instance
    with independent resampler, queue, and timing state.
    
    Usage:
        # Create formatter for your provider
        formatter = SANChunkFormatter()
        
        # Create pipeline
        pipeline = AudioPipeline(
            call_id="call_123",
            formatter=formatter,
            send_callback=websocket.send_text,
            config=AudioPipelineConfig()
        )
        
        # Start pipeline
        await pipeline.start()
        
        # Send audio
        await pipeline.send_audio(audio_bytes, sample_rate=16000)
        
        # Stop pipeline
        await pipeline.stop()
    """
    
    def __init__(
        self,
        call_id: str,
        formatter: AudioChunkFormatter,
        send_callback: Callable,
        config: Optional[AudioPipelineConfig] = None,
        connection_checker: Optional[Callable[[], bool]] = None,
    ):
        """Initialize audio pipeline.
        
        Args:
            call_id: Unique call identifier
            formatter: Provider-specific chunk formatter
            send_callback: Async function to send formatted chunks
            config: Pipeline configuration (uses defaults if None)
            connection_checker: Optional function to check if connection is alive
        """
        self.call_id = call_id
        self.formatter = formatter
        self.send_callback = send_callback
        self.config = config or AudioPipelineConfig()
        self.connection_checker = connection_checker
        
        # Queue management - single queue for simplicity and lower latency
        # Each call has its own isolated queue (no shared state)
        self._audio_queue = asyncio.Queue(maxsize=self.config.queue_maxsize)
        
        # State management
        self._stop_sending = False
        self._audio_task: Optional[asyncio.Task] = None
        self.chunk_counter = 0
        
        # Audio resampler for sample rate conversion (lazy initialization)
        # Each call gets its own resampler instance for thread-safety
        self._resampler: Optional[BaseAudioResampler] = None
        
        # Timing - use precise interval matching chunk duration
        # Calculate send interval from chunk duration for exact timing
        self.send_interval_sec = self.config.chunk_duration_ms / 1000.0
        # Override with explicit send_interval_ms if provided and different
        if self.config.send_interval_ms != self.config.chunk_duration_ms:
            self.send_interval_sec = self.config.send_interval_ms / 1000.0
    
    async def start(self):
        """Start the background audio sender task."""
        # Always restart if task is done or doesn't exist
        # This handles the case where stop_sending_audio() caused the task loop to exit
        if self._audio_task is None or self._audio_task.done():
            self._audio_task = asyncio.create_task(self._audio_sender_task())
            logger.debug(f"🎵 Started audio pipeline sender task for call {self.call_id}")
        # If task exists and is running, it should continue (flag was reset in send_audio)
        # No need to restart a running task
    
    async def stop(self):
        """Stop the audio pipeline and clean up."""
        self._stop_sending = True
        
        # Cancel sender task
        if self._audio_task and not self._audio_task.done():
            try:
                self._audio_task.cancel()
                await self._audio_task
            except asyncio.CancelledError:
                pass
        
        # Clear queue - keep draining until QueueEmpty is raised
        # Don't use empty() check as it's unreliable in concurrent environments
        while True:
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        
        # Clean up resampler if initialized
        self._resampler = None
        
        logger.info(f"🎵 Audio pipeline stopped for call {self.call_id}")
    
    def reset_sending_flag(self):
        """Reset the sending flag for new audio."""
        was_stopped = self._stop_sending
        self._stop_sending = False
        # If we were stopped and the task is done, we need to restart it
        # This handles the case where the sender task exited its loop due to _stop_sending=True
        if was_stopped and (self._audio_task is None or self._audio_task.done()):
            # Task will be restarted by start() call in send_audio()
            # But we log here for debugging
            logger.debug(f"🔄 Reset sending flag for call {self.call_id} - sender task needs restart")
    
    def stop_sending_audio(self):
        """Stop sending audio immediately (called on interruption)."""
        # Reduced logging verbosity for concurrent calls
        if self.chunk_counter % 100 == 0:  # Only log every 100th interruption
            logger.info(f"🛑 Stopping audio pipeline for call {self.call_id}")
        self._stop_sending = True
        
        # Clear queue - keep draining until QueueEmpty is raised
        # Don't use empty() check as it's unreliable in concurrent environments
        queue_discarded = 0
        while True:
            try:
                self._audio_queue.get_nowait()
                queue_discarded += 1
            except asyncio.QueueEmpty:
                break
        
        if queue_discarded > 0 and self.chunk_counter % 100 == 0:
            logger.info(f"🛑 Discarded {queue_discarded} chunks from pipeline for call {self.call_id}")
    
    async def send_audio(self, audio_data: bytes, sample_rate: int = 16000):
        """Send audio data through the pipeline.
        
        Optimized for concurrent calls: Non-blocking chunk preparation and efficient queue management.
        
        Args:
            audio_data: Raw audio bytes (PCM format)
            sample_rate: Sample rate of the audio (will be converted to config sample_rate if different)
        """
        try:
            # Check connection if checker provided
            if self.connection_checker and not self.connection_checker():
                logger.warning(f"⚠️ Connection not available for call {self.call_id}, skipping audio transmission")
                return
            
            # Reset sending flag for new audio (must be done before start())
            was_stopped = self._stop_sending
            self.reset_sending_flag()
            
            # Start sender task if not running (will restart if task exited due to stop_sending_audio)
            await self.start()
            
            # Log if we're resuming after being stopped (helps debug silent bot issues)
            if was_stopped:
                task_status = "done" if (self._audio_task and self._audio_task.done()) else "running"
                logger.debug(f"🔄 Resumed audio pipeline for call {self.call_id} after interruption (task: {task_status})")
            
            # Convert audio to target sample rate if needed (async resampling)
            pcm_data = await self._convert_audio(audio_data, sample_rate)
            
            if len(pcm_data) == 0:
                logger.error(f"❌ Empty audio data after conversion for call {self.call_id}!")
                return
            
            # Chunk the audio and add directly to queue
            chunk_size = self.config.chunk_size

            # Step 1: slice + pad raw PCM chunks. Cheap pure-Python slicing,
            # safe to do inline on the event loop.
            raw_chunks = []
            for i in range(0, len(pcm_data), chunk_size):
                chunk = pcm_data[i:i + chunk_size]
                if len(chunk) < chunk_size:
                    chunk = chunk + b'\x00' * (chunk_size - len(chunk))
                raw_chunks.append(chunk)

            if not raw_chunks or self._stop_sending:
                return

            # Step 2: format all chunks. The SAN formatter does base64+json
            # per chunk, which is CPU work that — on a single event loop with
            # many concurrent calls — adds up to audible scheduling jitter on
            # other calls' audio output. For SAN we hop to a worker thread.
            # Passthrough formatters (e.g. Asterisk raw PCM) format inline:
            # the thread hop would add default-pool contention with no benefit.
            formatter = self.formatter
            call_id = self.call_id
            def _format_all(chunks):
                return [formatter.format_chunk(c, call_id) for c in chunks]
            if getattr(formatter, "is_passthrough", False):
                formatted_chunks = _format_all(raw_chunks)
            else:
                formatted_chunks = await asyncio.to_thread(_format_all, raw_chunks)

            # Step 3: enqueue formatted chunks. Same blocking-put + periodic
            # yield + stop-flag semantics as the previous implementation.
            chunks_added = 0
            for formatted_chunk in formatted_chunks:
                if self._stop_sending:
                    break
                try:
                    await self._audio_queue.put(formatted_chunk)
                    chunks_added += 1
                    # Yield periodically so large enqueue bursts don't starve the event loop.
                    if (
                        self.config.producer_yield_every_chunks > 0
                        and chunks_added % self.config.producer_yield_every_chunks == 0
                    ):
                        await asyncio.sleep(0)
                except Exception as put_error:
                    # Only log if it's not a stop_sending scenario
                    if not self._stop_sending:
                        logger.warning(
                            f"⚠️ Error adding chunk to queue for call {self.call_id}: {put_error}"
                        )
                    # Break the loop if we're stopping
                    if self._stop_sending:
                        break
            
            # Log chunk addition only occasionally to reduce log spam under load
            if chunks_added > 0 and self.chunk_counter % 500 == 0:
                logger.debug(f"📊 Added {chunks_added} chunks to queue for call {self.call_id} (total: {self.chunk_counter})")
        
        except Exception as e:
            logger.error(f"❌ Error preparing audio for pipeline (call {self.call_id}): {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
    
    async def _convert_audio(self, audio_data: bytes, sample_rate: int) -> bytes:
        """Convert audio to target sample rate and format.
        
        Performs async resampling if sample rates don't match.
        Each call has its own resampler instance for thread-safety.
        
        Args:
            audio_data: Raw audio bytes
            sample_rate: Current sample rate
            
        Returns:
            Converted audio bytes at target sample rate
        """
        # If already at target sample rate, return as-is (fast path)
        if sample_rate == self.config.sample_rate:
            return audio_data
        
        # Initialize resampler if needed (lazy initialization for efficiency)
        if self._resampler is None:
            self._resampler = create_stream_resampler()
            logger.debug(f"🎵 Initialized audio resampler for call {self.call_id}")
        
        # Perform resampling
        try:
            resampled = await self._resampler.resample(
                audio_data, sample_rate, self.config.sample_rate
            )
            # Log resampling only occasionally to reduce log spam
            if self.chunk_counter % 100 == 0:
                logger.info(
                    f"🎵 Resampled audio for call {self.call_id}: {sample_rate}Hz -> {self.config.sample_rate}Hz "
                    f"({len(audio_data)} -> {len(resampled)} bytes)"
                )
            return resampled
        except Exception as e:
            logger.error(
                f"❌ Error resampling audio for call {self.call_id} "
                f"from {sample_rate}Hz to {self.config.sample_rate}Hz: {e}"
            )
            import traceback
            logger.error(traceback.format_exc())
            # Return original audio on error to prevent complete failure
            return audio_data
    
    async def _audio_sender_task(self):
        """Background task that processes audio chunks from the queue.
        
        Uses precise timing similar to transport's _write_audio_sleep() for smooth playback.
        Optimized for concurrent calls with efficient timing and error handling.
        """
        try:
            # Reduced logging verbosity for concurrent calls
            if self.chunk_counter == 0:
                logger.debug(
                    f"🎵 Audio pipeline sender timing for call {self.call_id}: "
                    f"{self.config.chunk_duration_ms}ms chunks @ {self.send_interval_sec*1000:.1f}ms intervals"
                )
            
            # Initialize timing - similar to transport's approach
            next_send_time = 0
            consecutive_errors = 0
            max_consecutive_errors = 10
            
            while not self._stop_sending:
                try:
                    # Get next chunk from queue (with short timeout to check stop flag)
                    try:
                        chunk_data = await asyncio.wait_for(
                            self._audio_queue.get(),
                            timeout=0.01  # Short timeout to check stop flag frequently
                        )
                    except asyncio.TimeoutError:
                        # No chunk available, continue loop to check stop flag
                        continue
                    
                    # Check stop flag
                    if self._stop_sending:
                        break
                    
                    # Check connection if checker provided
                    if self.connection_checker and not self.connection_checker():
                        logger.warning(f"⚠️ Connection lost for call {self.call_id} during audio transmission")
                        break
                    
                    # Precise timing control - similar to transport's _write_audio_sleep()
                    # This ensures smooth, consistent audio playback even under load
                    current_time = time.monotonic()
                    
                    if next_send_time == 0:
                        # First chunk - send immediately and set next send time
                        next_send_time = current_time + self.send_interval_sec
                    else:
                        # Calculate wait time to maintain precise interval
                        sleep_duration = max(0, next_send_time - current_time)
                        if sleep_duration > 0:
                            # Use asyncio.sleep for precise timing (more efficient under load)
                            await asyncio.sleep(sleep_duration)
                            current_time = time.monotonic()
                        
                        # Update next send time - maintain precise interval
                        if sleep_duration == 0:
                            # We're behind schedule, catch up gradually (don't skip chunks)
                            # This prevents audio breaking under load
                            next_send_time = current_time + self.send_interval_sec
                        else:
                            # We're on schedule, advance by interval
                            next_send_time += self.send_interval_sec
                    
                    # Final check before sending
                    if self._stop_sending:
                        break
                    
                    # Send chunk using formatter
                    try:
                        if self.config.send_timeout_sec > 0:
                            await asyncio.wait_for(
                                self.formatter.send_chunk(chunk_data, self.send_callback),
                                timeout=self.config.send_timeout_sec,
                            )
                        else:
                            await self.formatter.send_chunk(chunk_data, self.send_callback)
                        self.chunk_counter += 1
                        consecutive_errors = 0  # Reset error counter on success
                    except asyncio.TimeoutError:
                        # Timeout is treated as transient backpressure. Do not
                        # count toward consecutive hard errors, otherwise sender
                        # may stop and create audible gaps.
                        logger.debug(
                            f"⏱️ Audio send timeout for call {self.call_id}; keeping sender alive"
                        )
                        continue
                    except Exception as send_error:
                        consecutive_errors += 1
                        error_msg = str(send_error).lower()
                        
                        # Handle connection errors gracefully
                        if "close message has been sent" in error_msg or "connection closed" in error_msg:
                            logger.info(f"📞 Call {self.call_id} ended - connection closed gracefully")
                            break
                        
                        # Log errors but don't spam logs under load
                        if consecutive_errors <= 3 or consecutive_errors % 10 == 0:
                            logger.error(
                                f"❌ Failed to send audio chunk for call {self.call_id} "
                                f"(error {consecutive_errors}/{max_consecutive_errors}): {send_error}"
                            )
                        
                        # Break if too many consecutive errors (prevents infinite loops)
                        if consecutive_errors >= max_consecutive_errors:
                            logger.error(
                                f"❌ Too many consecutive errors ({consecutive_errors}) for call {self.call_id}, "
                                "stopping audio sender task"
                            )
                            break
                        
                        # Small delay before retrying to avoid tight error loops
                        await asyncio.sleep(0.001)
                
                except Exception as e:
                    consecutive_errors += 1
                    if consecutive_errors <= 3 or consecutive_errors % 10 == 0:
                        logger.error(
                            f"❌ Error in audio sender task loop for call {self.call_id} "
                            f"(error {consecutive_errors}/{max_consecutive_errors}): {e}"
                        )
                    
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error(
                            f"❌ Too many consecutive errors ({consecutive_errors}) for call {self.call_id}, "
                            "stopping audio sender task"
                        )
                        break
                    
                    await asyncio.sleep(0.01)
        
        except Exception as e:
            logger.error(f"❌ Error in audio sender task for call {self.call_id}: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
        finally:
            logger.info(f"🎵 Audio pipeline sender task stopped for call {self.call_id} (sent {self.chunk_counter} chunks)")
    
    def is_audio_queue_empty(self) -> bool:
        """Check if all audio has been sent (queue is empty).
        
        Thread-safe for concurrent calls - each call has its own queue.
        
        Returns:
            True if queue is empty, False otherwise.
        """
        try:
            return self._audio_queue.empty()
        except Exception:
            return True
    
    def get_remaining_queue_time(self) -> float:
        """Calculate remaining time for audio in queue to be sent.
        
        Thread-safe for concurrent calls - each call has its own queue.
        
        Returns:
            Estimated time in seconds for all queued audio to be sent.
            Returns 0.0 if queue is empty or cannot be calculated.
        """
        try:
            queue_size = self._audio_queue.qsize()
            remaining_time = queue_size * self.send_interval_sec
            return remaining_time
        except Exception as e:
            logger.debug(f"⚠️ Error calculating remaining queue time for call {self.call_id}: {e}")
            return 0.0
