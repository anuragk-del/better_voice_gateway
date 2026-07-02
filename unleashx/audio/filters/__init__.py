"""Audio filter implementations exposed for convenience."""

from __future__ import annotations

import logging

from .deepfilternet_filter import DeepFilterNetFilter, DeepFilterNetPool

logger = logging.getLogger(__name__)

__all__ = [
    "DeepFilterNetFilter",
    "DeepFilterNetPool",
]

try:
    from .koala_filter import KoalaFilter
except Exception as exc:  # pragma: no cover - optional dependency
    logger.debug("KoalaFilter unavailable: {}", exc)
    KoalaFilter = None  # type: ignore[assignment]
else:
    __all__.append("KoalaFilter")

try:
    from .krisp_filter import KrispFilter
except Exception as exc:  # pragma: no cover - optional dependency
    logger.debug("KrispFilter unavailable: {}", exc)
    KrispFilter = None  # type: ignore[assignment]
else:
    __all__.append("KrispFilter")

try:
    from .noisereduce_filter import NoisereduceFilter
except Exception as exc:  # pragma: no cover - optional dependency
    logger.debug("NoisereduceFilter unavailable: {}", exc)
    NoisereduceFilter = None  # type: ignore[assignment]
else:
    __all__.append("NoisereduceFilter")


