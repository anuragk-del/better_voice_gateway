

"""Interruption strategy that never triggers a *local* interruption.

Used for speech-to-speech LLM services (e.g. Gemini Live) that perform their
own real-time, server-side barge-in detection. The model detects the user
interrupting in ~tens of milliseconds and signals it explicitly; the service
then stops the telephony audio directly. The local, transcription-driven
interruption paths must be neutralized, because the model's transcription lags
its audio by ~1-3s:

- If they fire, they fire *late* — either cutting the model's fresh reply (the
  reply that was generated in response to the barge-in) or arriving so late the
  bot has already finished talking over the user.

This strategy always returns False so the AudioPipelineInterruptionObserver and
the user aggregator never fire a (lagged) interruption. The real, timely
barge-in is driven by the speech-to-speech service's own ``interrupted`` signal,
which stops the telephony audio queue immediately.
"""

from unleashx.audio.interruptions.base_interruption_strategy import BaseInterruptionStrategy


class NeverInterruptStrategy(BaseInterruptionStrategy):
    """Interruption strategy that never allows a local (transcription-driven) interruption."""

    async def append_text(self, text: str):
        """Ignore appended text; this strategy never interrupts."""
        pass

    async def should_interrupt(self) -> bool:
        """Always return False — never interrupt locally.

        Returns:
            False, always.
        """
        return False

    async def reset(self):
        """Nothing to reset."""
        pass
