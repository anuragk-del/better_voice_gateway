"""Common audio pipeline for telephony providers (SAN, Asterisk, Ozonetel).

This module provides a unified audio queue and transmission system that can be
used by different telephony providers with provider-specific formatting.
"""

from core.audio_pipeline.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    AudioChunkFormatter,
    SANChunkFormatter,
    AsteriskChunkFormatter,
)
from core.audio_pipeline.interruption_handler import (
    setup_interruption_handling,
    AudioPipelineInterruptionObserver,
    TranscriptionBlockFilter,
    BotSpeakingState,
    create_bot_speaking_state_monitor,
)

__all__ = [
    "AudioPipeline",
    "AudioPipelineConfig",
    "AudioChunkFormatter",
    "SANChunkFormatter",
    "AsteriskChunkFormatter",
    "setup_interruption_handling",
    "AudioPipelineInterruptionObserver",
    "TranscriptionBlockFilter",
    "BotSpeakingState",
    "create_bot_speaking_state_monitor",
]

