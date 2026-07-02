"""Interruption strategy that filters out common filler words and phrases.

This strategy prevents the assistant from being interrupted when the user
utters short filler responses (e.g. "uh", "okay") while the bot is speaking.
"""

from __future__ import annotations

import string
from typing import Iterable, Optional, Set

from unleashx.audio.interruptions.base_interruption_strategy import BaseInterruptionStrategy


class FillerWordFilterStrategy(BaseInterruptionStrategy):
    """Interruption strategy that ignores filler words and phrases."""

    _DEFAULT_FILLER_PHRASES = {
        "ok",
        "ok..",
        "alright",
        "got it",
        "hmm",
        "i see",
        "mhm",
        "okay",
        "uh",
        "uhh",
        "um",
        "yeah",
        "thik",
        "thik hai",
        "thik thik",
        "haan theek",
        "acha haan",
        "acha hmm",
        "ohh",
        "arre haan",
        "हाँ",
        "हम्म",
        "अच्छा",
        "ठीक है",
        "अच्छा अच्छा",
        "हम्म ठीक है",
        "ठीक है",
    }

    def __init__(self, filler_phrases: Optional[Iterable[str]] = None):
        super().__init__()
        self._filler_phrases: Set[str] = {
            " ".join(phrase.lower().split())
            for phrase in (filler_phrases or self._DEFAULT_FILLER_PHRASES)
        }
        self._accumulated_text = ""
        self._punctuation_table = str.maketrans("", "", string.punctuation.replace("'", ""))

    async def append_text(self, text: str):
        """Append recognized text to the accumulated buffer."""
        if not text:
            return

        normalized = text.lower().translate(self._punctuation_table)
        normalized = " ".join(normalized.split())

        if not normalized:
            return

        if self._accumulated_text:
            self._accumulated_text += " "

        self._accumulated_text += normalized

    async def should_interrupt(self) -> bool:
        """Return True when the user utterance is not only filler content."""
        normalized = " ".join(self._accumulated_text.split())

        if not normalized:
            return False

        if normalized in self._filler_phrases:
            return False

        return True

    async def reset(self):
        """Clear accumulated state between interruption checks."""
        self._accumulated_text = ""

