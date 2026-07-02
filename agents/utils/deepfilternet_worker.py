"""DeepFilterNet worker-based architecture for processing multiple calls efficiently.

This module implements a worker pool architecture where dedicated workers handle
multiple calls (default 20 calls per worker) to reduce resource contention and
improve GPU/CPU utilization. Each worker processes audio frames asynchronously
using queues.

Latency considerations:
- Queue depth: ~2-3 frames (~40-60ms) for smooth processing
- DeepFilterNet inference: 10-50ms per frame (depends on hardware)
- Total added latency: ~50-100ms per audio frame
- This is acceptable for real-time voice calls as it's below perceptible threshold
"""

from __future__ import annotations

import asyncio
import importlib
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional, Dict, Any
from uuid import uuid4

import numpy as np
from loguru import logger

# Try to import DeepFilterNet components
try:
    from unleashx.audio.filters.deepfilternet_filter import (
        DeepFilterNetProcessor,
        DeepFilterNetPool,
    )
    DEEPFILTERNET_AVAILABLE = True
except ImportError:
    DEEPFILTERNET_AVAILABLE = False
    DeepFilterNetProcessor = None  # type: ignore
    DeepFilterNetPool = None  # type: ignore

from unleashx.audio.filters.base_audio_filter import BaseAudioFilter
from unleashx.frames.frames import (
    FilterControlFrame,
    FilterEnableFrame,
    FilterUpdateSettingsFrame,
)


@dataclass
class AudioFrame:
    """Represents an audio frame to be processed."""

    call_id: str
    audio: bytes
    sample_rate: int
    future: asyncio.Future[bytes]
    timestamp: float


class DeepFilterNetWorker:
    """A worker that processes DeepFilterNet audio for multiple calls.

    Each worker maintains a queue of audio frames from multiple calls and
    processes them sequentially using a single DeepFilterNet processor.
    This reduces model loading overhead and improves resource utilization.

    Attributes:
        worker_id: Unique identifier for this worker
        max_calls: Maximum number of calls this worker can handle
        processor: The DeepFilterNet processor instance
        queue: Queue for incoming audio frames
        active_calls: Set of call IDs currently assigned to this worker
        running: Whether the worker is running
        _task: Background task for processing audio
    """

    def __init__(
        self,
        worker_id: str,
        processor: DeepFilterNetProcessor,
        max_calls: int = 20,
        queue_size: int = 100,
    ):
        """Initialize the worker.

        Args:
            worker_id: Unique identifier for this worker
            processor: DeepFilterNet processor instance
            max_calls: Maximum number of calls this worker can handle
            queue_size: Maximum queue size for audio frames
        """
        self.worker_id = worker_id
        self.processor = processor
        self.max_calls = max_calls
        self.queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=queue_size)
        self.active_calls: set[str] = set()
        self.running = False
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._call_mix: Dict[str, float] = {}  # Track mix per call
        self._call_filtering: Dict[str, bool] = {}  # Track filtering state per call

    async def start(self):
        """Start the worker's background processing task."""
        if self.running:
            return

        self.running = True
        self._task = asyncio.create_task(self._process_loop())
        logger.info(f"🎧 DeepFilterNet worker {self.worker_id} started")

    async def stop(self):
        """Stop the worker and clean up."""
        self.running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        # Cancel all pending futures
        while not self.queue.empty():
            try:
                frame = self.queue.get_nowait()
                if not frame.future.done():
                    frame.future.cancel()
            except asyncio.QueueEmpty:
                break

        logger.info(f"🎧 DeepFilterNet worker {self.worker_id} stopped")

    async def add_call(self, call_id: str, mix: float = 1.0) -> bool:
        """Add a call to this worker.

        Args:
            call_id: Unique call identifier
            mix: Wet/dry mix ratio for this call

        Returns:
            True if call was added, False if worker is full
        """
        async with self._lock:
            if len(self.active_calls) >= self.max_calls:
                return False

            self.active_calls.add(call_id)
            self._call_mix[call_id] = mix
            self._call_filtering[call_id] = True
            logger.debug(
                f"🎧 Call {call_id} added to worker {self.worker_id} "
                f"({len(self.active_calls)}/{self.max_calls} calls)"
            )
            return True

    async def remove_call(self, call_id: str):
        """Remove a call from this worker.

        Args:
            call_id: Unique call identifier
        """
        async with self._lock:
            self.active_calls.discard(call_id)
            self._call_mix.pop(call_id, None)
            self._call_filtering.pop(call_id, None)
            logger.debug(
                f"🎧 Call {call_id} removed from worker {self.worker_id} "
                f"({len(self.active_calls)}/{self.max_calls} calls)"
            )

    def update_call_settings(self, call_id: str, settings: dict):
        """Update settings for a specific call.

        Args:
            call_id: Unique call identifier
            settings: Dictionary with settings (mix, filtering enabled, etc.)
        
        Note: Dict updates in Python are atomic for single key-value pairs,
        so this is safe even without explicit locking.
        """
        if "mix" in settings:
            try:
                mix = float(settings["mix"])
                self._call_mix[call_id] = float(np.clip(mix, 0.0, 1.0))
            except (TypeError, ValueError):
                pass

        if "enabled" in settings:
            self._call_filtering[call_id] = bool(settings["enabled"])

    async def process_audio(
        self, call_id: str, audio: bytes, sample_rate: int
    ) -> bytes:
        """Queue audio for processing and return enhanced audio.

        Args:
            call_id: Unique call identifier
            audio: Raw audio bytes (int16 PCM)
            sample_rate: Sample rate of the audio

        Returns:
            Enhanced audio bytes
        """
        # Check if call is active (with lock to avoid race condition)
        async with self._lock:
            if call_id not in self.active_calls:
                # If call not in this worker, return original audio
                return audio

        # Create future for the result
        future: asyncio.Future[bytes] = asyncio.Future()
        frame = AudioFrame(
            call_id=call_id,
            audio=audio,
            sample_rate=sample_rate,
            future=future,
            timestamp=asyncio.get_event_loop().time(),
        )

        # Try to queue the frame (non-blocking with timeout)
        try:
            self.queue.put_nowait(frame)
        except asyncio.QueueFull:
            # Queue full - return original audio to avoid blocking
            logger.warning(
                f"🎧 Worker {self.worker_id} queue full for call {call_id}, "
                "returning original audio"
            )
            future.cancel()
            return audio

        # Wait for processing to complete
        try:
            return await asyncio.wait_for(future, timeout=0.5)
        except asyncio.TimeoutError:
            logger.warning(
                f"🎧 Processing timeout for call {call_id} in worker {self.worker_id}"
            )
            future.cancel()
            return audio
        except Exception as e:
            logger.error(f"🎧 Error processing audio for call {call_id}: {e}")
            return audio

    async def _process_loop(self):
        """Main processing loop for the worker."""
        while self.running:
            try:
                # Wait for a frame with timeout to allow checking self.running
                try:
                    frame = await asyncio.wait_for(self.queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue

                # Process the frame
                try:
                    enhanced = await self._process_frame(frame)
                    if not frame.future.done():
                        frame.future.set_result(enhanced)
                except Exception as e:
                    logger.error(
                        f"🎧 Error processing frame for call {frame.call_id}: {e}"
                    )
                    if not frame.future.done():
                        # Return original audio on error
                        frame.future.set_result(frame.audio)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"🎧 Unexpected error in worker {self.worker_id}: {e}")

    async def _process_frame(self, frame: AudioFrame) -> bytes:
        """Process a single audio frame.

        Args:
            frame: Audio frame to process

        Returns:
            Enhanced audio bytes
        """
        call_id = frame.call_id
        audio = frame.audio

        if not audio:
            return audio

        # Get settings with lock to avoid race conditions
        async with self._lock:
            # Check if call still active (may have been removed)
            if call_id not in self.active_calls:
                return audio
            # Get settings atomically
            filtering_enabled = self._call_filtering.get(call_id, True)
            mix = self._call_mix.get(call_id, 1.0)

        # Check if filtering is enabled for this call
        if not filtering_enabled:
            return audio

        # Convert to numpy array
        data = np.frombuffer(audio, dtype=np.int16)
        if data.size == 0:
            return audio

        # Convert to float32
        pcm_float = np.asarray(data, dtype=np.float32) / 32768.0

        # Enhance using DeepFilterNet
        enhanced = await self.processor.enhance(pcm_float, frame.sample_rate)

        # Ensure shapes match
        if enhanced.shape != pcm_float.shape:
            enhanced = np.resize(enhanced, pcm_float.shape)

        # Apply mix
        mixed = (mix * enhanced) + ((1.0 - mix) * pcm_float)
        mixed = np.clip(mixed, -1.0, 1.0)

        # Convert back to int16
        output = np.asarray(mixed * 32767.0, dtype=np.int16)
        return output.tobytes()

    def get_stats(self) -> dict:
        """Get statistics about this worker.

        Returns:
            Dictionary with worker statistics
        """
        return {
            "worker_id": self.worker_id,
            "active_calls": len(self.active_calls),
            "max_calls": self.max_calls,
            "queue_size": self.queue.qsize(),
            "queue_maxsize": self.queue.maxsize,
        }


class DeepFilterNetWorkerPool:
    """Pool of workers that distribute calls across multiple DeepFilterNet workers.

    This pool manages a fixed number of workers and distributes incoming calls
    across them using a round-robin or least-loaded strategy.
    """

    def __init__(
        self,
        num_workers: int = 3,
        calls_per_worker: int = 20,
        model_name: str = "DeepFilterNet2",
        queue_size: int = 100,
    ):
        """Initialize the worker pool.

        Args:
            num_workers: Number of worker instances to create
            calls_per_worker: Maximum calls per worker
            model_name: DeepFilterNet model name
            queue_size: Queue size per worker
        """
        if not DEEPFILTERNET_AVAILABLE:
            raise ModuleNotFoundError(
                "DeepFilterNet is not available. Install it with "
                "`pip install deepfilternet torch` to enable noise reduction."
            )

        self.num_workers = num_workers
        self.calls_per_worker = calls_per_worker
        self.model_name = model_name
        self.queue_size = queue_size

        # Create a simple pool for processors (we'll create one per worker)
        # Note: We use a single pool to share processor initialization, but we don't
        # release processors back since each worker owns its processor for lifetime
        self._processor_pool: Optional[DeepFilterNetPool] = None
        if DeepFilterNetPool:
            # Create pool with size matching num_workers to pre-allocate processors
            self._processor_pool = DeepFilterNetPool(
                max_size=num_workers, model_name=model_name
            )

        # Create workers
        self.workers: list[DeepFilterNetWorker] = []
        self._call_to_worker: dict[str, DeepFilterNetWorker] = {}
        self._worker_index = 0  # For round-robin assignment
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self):
        """Initialize all workers and start them."""
        if self._initialized:
            return

        logger.info(
            f"🎧 Initializing DeepFilterNet worker pool: {self.num_workers} workers, "
            f"{self.calls_per_worker} calls per worker"
        )

        # Acquire processors for each worker
        for i in range(self.num_workers):
            worker_id = f"worker-{i+1}"
            try:
                if self._processor_pool:
                    processor = await self._processor_pool.acquire(
                        model_name=self.model_name
                    )
                else:
                    # Fallback: create processor directly
                    processor = DeepFilterNetProcessor(model_name=self.model_name)

                worker = DeepFilterNetWorker(
                    worker_id=worker_id,
                    processor=processor,
                    max_calls=self.calls_per_worker,
                    queue_size=self.queue_size,
                )
                await worker.start()
                self.workers.append(worker)
            except Exception as e:
                logger.error(f"🎧 Failed to create worker {worker_id}: {e}")
                # Continue with remaining workers

        if not self.workers:
            raise RuntimeError("Failed to create any DeepFilterNet workers")

        self._initialized = True
        logger.info(f"🎧 Worker pool initialized with {len(self.workers)} workers")

    async def shutdown(self):
        """Shutdown all workers and release processors."""
        async with self._lock:
            # Stop all workers
            for worker in self.workers:
                await worker.stop()
                # Release processor back to pool
                if self._processor_pool and worker.processor:
                    await self._processor_pool.release(worker.processor)

            self.workers.clear()
            self._call_to_worker.clear()
            self._initialized = False
            logger.info("🎧 Worker pool shut down")

    async def assign_call(self, call_id: str, mix: float = 1.0) -> bool:
        """Assign a call to a worker.

        Args:
            call_id: Unique call identifier
            mix: Wet/dry mix ratio for this call

        Returns:
            True if call was assigned, False if all workers are full
        """
        await self.initialize()

        async with self._lock:
            # Check if call already assigned
            if call_id in self._call_to_worker:
                return True

            # Try to assign to a worker (round-robin with fallback to least loaded)
            assigned = False

            # First try round-robin
            for _ in range(len(self.workers)):
                worker = self.workers[self._worker_index]
                self._worker_index = (self._worker_index + 1) % len(self.workers)

                if await worker.add_call(call_id, mix):
                    self._call_to_worker[call_id] = worker
                    assigned = True
                    logger.debug(
                        f"🎧 Assigned call {call_id} to worker {worker.worker_id}"
                    )
                    break

            # If round-robin failed, try least-loaded worker
            if not assigned:
                least_loaded = min(self.workers, key=lambda w: len(w.active_calls))
                if len(least_loaded.active_calls) < least_loaded.max_calls:
                    if await least_loaded.add_call(call_id, mix):
                        self._call_to_worker[call_id] = least_loaded
                        assigned = True
                        logger.debug(
                            f"🎧 Assigned call {call_id} to least-loaded worker "
                            f"{least_loaded.worker_id}"
                        )

            return assigned

    async def remove_call(self, call_id: str):
        """Remove a call from its assigned worker.

        Args:
            call_id: Unique call identifier
        """
        async with self._lock:
            worker = self._call_to_worker.pop(call_id, None)
            if worker:
                await worker.remove_call(call_id)

    async def process_audio(
        self, call_id: str, audio: bytes, sample_rate: int
    ) -> bytes:
        """Process audio for a call.

        Args:
            call_id: Unique call identifier
            audio: Raw audio bytes
            sample_rate: Sample rate of the audio

        Returns:
            Enhanced audio bytes
        """
        async with self._lock:
            worker = self._call_to_worker.get(call_id)
            if not worker:
                # Call not assigned yet - return original audio
                return audio

        # Process audio (outside lock to avoid blocking)
        return await worker.process_audio(call_id, audio, sample_rate)

    def update_call_settings(self, call_id: str, settings: dict):
        """Update settings for a specific call.

        Args:
            call_id: Unique call identifier
            settings: Dictionary with settings
        """
        # Get worker reference (dict.get is atomic in Python)
        # Small race window is acceptable - worst case settings update is missed
        worker = self._call_to_worker.get(call_id)
        if worker:
            worker.update_call_settings(call_id, settings)

    def get_stats(self) -> dict:
        """Get statistics about the worker pool.

        Returns:
            Dictionary with pool statistics
        """
        worker_stats = [w.get_stats() for w in self.workers]
        total_calls = sum(len(w.active_calls) for w in self.workers)
        total_queue_size = sum(w.queue.qsize() for w in self.workers)

        return {
            "num_workers": len(self.workers),
            "total_calls": total_calls,
            "total_queue_size": total_queue_size,
            "workers": worker_stats,
        }


class DeepFilterNetWorkerFilter(BaseAudioFilter):
    """Audio filter that routes audio to DeepFilterNet workers.

    This filter wraps the worker pool and provides the BaseAudioFilter interface
    expected by the transport. Each filter instance is associated with a single
    call and routes audio to the appropriate worker.
    """

    def __init__(
        self,
        *,
        worker_pool: DeepFilterNetWorkerPool,
        call_id: str,
        mix: float = 1.0,
    ):
        """Initialize the filter.

        Args:
            worker_pool: Shared worker pool instance
            call_id: Unique call identifier
            mix: Wet/dry mix ratio
        """
        self._worker_pool = worker_pool
        self._call_id = call_id
        self._mix = float(np.clip(mix, 0.0, 1.0))
        self._sample_rate = 0
        self._filtering = True
        self._assigned = False

    async def start(self, sample_rate: int) -> None:
        """Prepare the filter for use."""
        self._sample_rate = sample_rate
        # Assign call to a worker
        self._assigned = await self._worker_pool.assign_call(self._call_id, self._mix)
        if not self._assigned:
            logger.warning(
                f"🎧 Failed to assign call {self._call_id} to a worker; "
                "filtering will be bypassed"
            )

    async def stop(self) -> None:
        """Release resources when the filter stops."""
        await self._worker_pool.remove_call(self._call_id)

    async def process_frame(self, frame: FilterControlFrame) -> None:
        """Handle control frames for runtime configuration."""
        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable
            self._worker_pool.update_call_settings(
                self._call_id, {"enabled": frame.enable}
            )
        elif isinstance(frame, FilterUpdateSettingsFrame):
            settings = frame.settings or {}
            if "mix" in settings:
                try:
                    mix = float(settings["mix"])
                    self._mix = float(np.clip(mix, 0.0, 1.0))
                    self._worker_pool.update_call_settings(
                        self._call_id, {"mix": self._mix}
                    )
                    logger.info(
                        f"🎧 DeepFilterNet mix updated to {self._mix:.2f} for call {self._call_id}"
                    )
                except (TypeError, ValueError):
                    logger.warning(
                        f"🎧 Ignoring invalid DeepFilterNet mix value: {settings['mix']}"
                    )

    async def filter(self, audio: bytes) -> bytes:
        """Apply DeepFilterNet noise reduction via worker pool."""
        if not self._filtering or not audio or not self._assigned:
            return audio

        return await self._worker_pool.process_audio(
            self._call_id, audio, self._sample_rate or 16000
        )

