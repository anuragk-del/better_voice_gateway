"""DeepFilterNet audio filter for unleashx.

This module integrates the DeepFilterNet real-time noise suppression model as an
optional audio input filter. It provides pooling utilities so multiple calls can
reuse loaded models without reinitialising weights for every connection.
"""

from __future__ import annotations

import importlib
import warnings

import asyncio
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
from loguru import logger

from unleashx.audio.filters.base_audio_filter import BaseAudioFilter
from unleashx.frames.frames import (
    FilterControlFrame,
    FilterEnableFrame,
    FilterUpdateSettingsFrame,
)

Enhancer = None  # type: ignore[assignment]
init_df = None  # type: ignore[assignment]
df_enhance = None  # type: ignore[assignment]
resample_audio = None  # type: ignore[assignment]
ModelParams = None  # type: ignore[assignment]
_DEEPFILTERNET_IMPORT_ERROR: Optional[Exception] = None

try:
    enhance_module = importlib.import_module("df.enhance")
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
    _DEEPFILTERNET_IMPORT_ERROR = exc
else:  # pragma: no cover - executed when dependency is available
    # Older DeepFilterNet versions exposed an Enhancer class; newer use helper functions.
    Enhancer = getattr(enhance_module, "Enhancer", None)
    init_df = getattr(enhance_module, "init_df", None)
    df_enhance = getattr(enhance_module, "enhance", None)
    resample_audio = getattr(enhance_module, "resample", None)
    ModelParams = getattr(enhance_module, "ModelParams", None)
    DEFAULT_MODEL = getattr(enhance_module, "DEFAULT_MODEL", "DeepFilterNet2")
    warnings.filterwarnings(
        "ignore",
        message='"sinc_interpolation" resampling method name is being deprecated',
        category=UserWarning,
        module="df.io",
    )

if Enhancer is None and init_df is None:
    _DEEPFILTERNET_IMPORT_ERROR = ModuleNotFoundError("DeepFilterNet modules not found.")


def _restore_loguru_logger():
    """Restore Loguru configuration after DeepFilterNet alters it."""

    log_level = os.getenv("LOGURU_LEVEL", "DEBUG").upper()
    log_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}"

    try:
        logger.remove()
    except ValueError:
        pass

    logger.add(sys.stderr, level=log_level, format=log_format, colorize=False, enqueue=False)


class DeepFilterNetProcessor:
    """Wrapper around the DeepFilterNet enhancer with async execution helpers."""

    def __init__(self, model_name: str = "DeepFilterNet2") -> None:
        if init_df is None or df_enhance is None or resample_audio is None or ModelParams is None:
            raise ModuleNotFoundError(
                "In order to use the DeepFilterNet filter, install the optional "
                "dependencies with `pip install deepfilternet torch`. "
                "If you are using Docker, rebuild the image after updating requirements."
            ) from _DEEPFILTERNET_IMPORT_ERROR

        self._model_name = model_name or DEFAULT_MODEL
        try:
            model, df_state, _ = init_df(
                model_base_dir=self._model_name,
                log_level="WARNING",
                log_file=None,
                config_allow_defaults=True,
            )
        except Exception as exc:  # pragma: no cover - defensive logging
            raise RuntimeError(f"Failed to load DeepFilterNet model '{self._model_name}': {exc}") from exc

        _restore_loguru_logger()

        self._model = model
        self._df_state = df_state
        self._lock = asyncio.Lock()
        self._df_sample_rate = ModelParams().sr
        self._device = next(self._model.parameters()).device

    @property
    def model_name(self) -> str:
        """Return the name of the underlying DeepFilterNet model."""

        return self._model_name

    async def enhance(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Run DeepFilterNet inference inside the default executor.

        Args:
            audio: 1-D float32 numpy array with values in [-1.0, 1.0].
            sample_rate: Sample rate of the provided audio.

        Returns:
            Enhanced audio as a float32 numpy array.
        """

        if audio.size == 0:
            return audio

        tensor = torch.from_numpy(audio).to(dtype=torch.float32)
        tensor = tensor.unsqueeze(0)  # [1, T]
        needs_resample = sample_rate != self._df_sample_rate

        if needs_resample:
            tensor = resample_audio(tensor, sample_rate, self._df_sample_rate)

        tensor = tensor.to(self._device)

        async with self._lock:
            loop = asyncio.get_running_loop()
            enhanced = await loop.run_in_executor(
                None,
                self._run_enhance,
                tensor,
            )

        if needs_resample:
            enhanced = resample_audio(enhanced, self._df_sample_rate, sample_rate)

        enhanced = enhanced.to("cpu").squeeze(0).numpy()

        return np.asarray(enhanced, dtype=np.float32)

    def _run_enhance(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.to(self._device)
        enhanced = df_enhance(self._model, self._df_state, tensor, pad=True)
        return enhanced

    def reset(self) -> None:
        """Reset model state if DeepFilterNet exposes a reset method."""

        # No explicit reset required; df.enhance resets internal state per call.
        pass


class DeepFilterNetPool:
    """Async-safe pool of DeepFilterNetProcessor instances."""

    def __init__(self, *, max_size: Optional[int] = 4, model_name: str = "DeepFilterNet2") -> None:
        if Enhancer is None and init_df is None:
            raise ModuleNotFoundError(
                "DeepFilterNet is not available. Install it with "
                "`pip install deepfilternet torch` to enable noise reduction."
            ) from _DEEPFILTERNET_IMPORT_ERROR

        if max_size is not None and max_size < 0:
            raise ValueError("DeepFilterNetPool max_size must be >= 0, None, or unlimited sentinel")
        self._enabled = max_size != 0
        self._max_size = None if not self._enabled else max_size
        self._default_model = model_name
        self._pool: Dict[str, List[DeepFilterNetProcessor]] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, model_name: Optional[str] = None) -> DeepFilterNetProcessor:
        """Acquire a processor instance, creating one if needed."""

        selected_model = model_name or self._default_model
        if self._enabled:
            async with self._lock:
                bucket = self._pool.setdefault(selected_model, [])
                if bucket:
                    processor = bucket.pop()
                    logger.debug(
                        f"🎧 Reusing DeepFilterNet processor (model={selected_model}) from pool"
                    )
                    return processor

        logger.info(
            f"🎧 Creating DeepFilterNet processor for model '{selected_model}'"
        )
        return DeepFilterNetProcessor(model_name=selected_model)

    async def release(self, processor: Optional[DeepFilterNetProcessor]) -> None:
        """Return a processor to the pool, resetting its state."""

        if not processor:
            return

        if not self._enabled:
            return

        processor.reset()
        model_name = processor.model_name

        async with self._lock:
            bucket = self._pool.setdefault(model_name, [])
            if not self._enabled:
                return
            if self._max_size is None or len(bucket) < self._max_size:
                bucket.append(processor)
                logger.debug(
                    f"🎧 Returned DeepFilterNet processor (model={model_name}) to pool"
                )
            else:
                logger.debug(
                    f"🎧 DeepFilterNet pool full for model={model_name}; discarding processor"
                )

    async def ensure_minimum(self, *, count: int, model_name: Optional[str] = None) -> int:
        """Ensure at least `count` processors are cached for the requested model."""

        if not self._enabled:
            return 0

        if self._max_size is None:
            # Unlimited pools fill on demand; skip warm-up.
            return 0

        if count <= 0:
            return 0

        selected_model = model_name or self._default_model

        async with self._lock:
            bucket = self._pool.setdefault(selected_model, [])
            available = len(bucket)
            deficit = max(0, min(count, self._max_size) - available)

        if deficit == 0:
            return 0

        created: List[DeepFilterNetProcessor] = []
        for _ in range(deficit):
            processor = DeepFilterNetProcessor(model_name=selected_model)
            processor.reset()
            created.append(processor)

        appended = 0
        async with self._lock:
            bucket = self._pool.setdefault(selected_model, [])
            for processor in created:
                if self._max_size is None or len(bucket) < self._max_size:
                    bucket.append(processor)
                    appended += 1
                else:
                    break

        logger.info(
            f"🎧 Warmed DeepFilterNet pool with {appended} processor(s) "
            f"(model={selected_model}); available={len(self._pool.get(selected_model, []))}/{self._max_size}"
        )
        return appended

    def available(self, model_name: Optional[str] = None) -> int:
        """Return the number of cached processors for the requested model."""

        if not self._enabled:
            return 0
        selected_model = model_name or self._default_model
        return len(self._pool.get(selected_model, []))


class DeepFilterNetFilter(BaseAudioFilter):
    """Audio filter integrating DeepFilterNet noise suppression."""

    def __init__(
        self,
        *,
        pool: DeepFilterNetPool,
        mix: float = 1.0,
        model: Optional[str] = None,
    ) -> None:
        """Initialise the filter.

        Args:
            pool: Shared DeepFilterNetPool instance.
            mix: Wet/dry mix ratio between denoised and original audio (0-1).
            model: Optional model name override when acquiring processors.
        """

        self._pool = pool
        self._mix = float(np.clip(mix, 0.0, 1.0))
        self._model = model

        self._processor: Optional[DeepFilterNetProcessor] = None
        self._sample_rate = 0
        self._filtering = True
        self._warned_sample_rate = False
        self._processor_lock = asyncio.Lock()

    async def start(self, sample_rate: int) -> None:
        """Prepare the filter for use."""

        self._sample_rate = sample_rate
        self._warned_sample_rate = False
        async with self._processor_lock:
            self._processor = await self._pool.acquire(self._model)

    async def stop(self) -> None:
        """Release resources when the filter stops."""

        async with self._processor_lock:
            await self._pool.release(self._processor)
            self._processor = None

    async def process_frame(self, frame: FilterControlFrame) -> None:
        """Handle control frames for runtime configuration."""

        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable
        elif isinstance(frame, FilterUpdateSettingsFrame):
            settings = frame.settings or {}
            if "mix" in settings:
                try:
                    mix = float(settings["mix"])
                    self._mix = float(np.clip(mix, 0.0, 1.0))
                    logger.info(f"🎧 DeepFilterNet mix updated to {self._mix:.2f}")
                except (TypeError, ValueError):
                    logger.warning(
                        f"🎧 Ignoring invalid DeepFilterNet mix value: {settings['mix']}"
                    )

            if "model" in settings and settings["model"]:
                model_name = str(settings["model"])
                if model_name != self._model:
                    self._model = model_name
                    logger.info(f"🎧 Switching DeepFilterNet model to '{model_name}'")
                    await self._swap_processor( model_name)

    async def filter(self, audio: bytes) -> bytes:
        """Apply DeepFilterNet noise reduction."""

        if not self._filtering or not audio:
            return audio

        processor = self._processor
        if processor is None:
            logger.debug("🎧 DeepFilterNet processor not ready; bypassing audio")
            return audio

        data = np.frombuffer(audio, dtype=np.int16)
        if data.size == 0:
            return audio

        if self._sample_rate and self._sample_rate != 16000 and not self._warned_sample_rate:
            logger.warning(
                f"🎧 DeepFilterNet expects 16 kHz audio; received {self._sample_rate} Hz. "
                "Results may be degraded."
            )
            self._warned_sample_rate = True

        pcm_float = np.asarray(data, dtype=np.float32) / 32768.0
        sample_rate = self._sample_rate or 16000
        enhanced = await processor.enhance(pcm_float, sample_rate)

        if enhanced.shape != pcm_float.shape:
            enhanced = np.resize(enhanced, pcm_float.shape)

        mixed = (self._mix * enhanced) + ((1.0 - self._mix) * pcm_float)
        mixed = np.clip(mixed, -1.0, 1.0)

        output = np.asarray(mixed * 32767.0, dtype=np.int16)
        return output.tobytes()

    async def _swap_processor(self, model_name: str) -> None:
        """Swap the underlying DeepFilterNet processor for a different model."""

        async with self._processor_lock:
            await self._pool.release(self._processor)
            self._processor = await self._pool.acquire(model_name)


