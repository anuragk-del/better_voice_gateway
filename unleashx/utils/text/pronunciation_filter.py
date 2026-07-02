

"""Text filter for applying custom word pronunciations before TTS.

This module provides a text filter that replaces configured words/phrases with a
phonetic re-spelling (alias) so any TTS provider pronounces names, places and
brand terms correctly. Matching is whole-word and case-insensitive.
"""

import re
from typing import Any, Dict, Mapping, Optional

from unleashx.utils.text.base_text_filter import BaseTextFilter


class PronunciationFilter(BaseTextFilter):
    """Text filter that re-spells configured words with custom pronunciations.

    Takes a simple ``{word: spoken_form}`` map and substitutes each occurrence in
    the text before it reaches the TTS service. Works for every TTS provider
    since the substitution happens on the text itself.

    Example:
        pronunciation = {"Bengaluru": "Ben-gah-loo-roo"}
        Input: "Calling about your Bengaluru visit"
        TTS output: "Calling about your Ben-gah-loo-roo visit"
    """

    def __init__(self, pronunciation: Optional[Dict[str, str]] = None, **kwargs):
        """Initialize the pronunciation filter.

        Args:
            pronunciation: Map of word/phrase to its phonetic re-spelling.
            **kwargs: Additional keyword arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._interrupted = False
        self._pattern: Optional[re.Pattern] = None
        self._lookup: Dict[str, str] = {}
        self._set_pronunciation(pronunciation or {})

    def _set_pronunciation(self, pronunciation: Dict[str, str]):
        # Keep only non-empty key/value pairs.
        cleaned = {
            str(k).strip(): str(v).strip()
            for k, v in pronunciation.items()
            if str(k).strip() and str(v).strip()
        }
        if not cleaned:
            self._pattern = None
            self._lookup = {}
            return

        # Case-insensitive lookup keyed on lowercased word.
        self._lookup = {k.lower(): v for k, v in cleaned.items()}
        # Longest keys first so multi-word phrases match before single words.
        keys = sorted(cleaned.keys(), key=len, reverse=True)
        alternation = "|".join(re.escape(k) for k in keys)
        self._pattern = re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE)

    async def update_settings(self, settings: Mapping[str, Any]):
        """Update the filter's configuration settings.

        Args:
            settings: Dictionary of setting names to values. Supports the
                ``pronunciation`` key with a ``{word: spoken_form}`` map.
        """
        if "pronunciation" in settings:
            self._set_pronunciation(settings["pronunciation"] or {})

    async def filter(self, text: str) -> str:
        """Replace configured words with their custom pronunciations.

        Args:
            text: The input text to be filtered.

        Returns:
            The text with configured words re-spelled.
        """
        if not self._pattern:
            return text

        def _replace(match: re.Match) -> str:
            return self._lookup.get(match.group(0).lower(), match.group(0))

        return self._pattern.sub(_replace, text)

    async def handle_interruption(self):
        """Handle interruption events in the processing pipeline."""
        self._interrupted = True

    async def reset_interruption(self):
        """Reset the filter state after an interruption has been handled."""
        self._interrupted = False
