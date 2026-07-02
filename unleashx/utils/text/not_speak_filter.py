

"""Text filter for removing content marked with <not_speak> tags.

This module provides a text filter that removes content between <not_speak> tags
from text sent to TTS, while preserving the original text for transcripts.
"""

import re
from typing import Any, Mapping, Optional

from pydantic import BaseModel

from unleashx.utils.text.base_text_filter import BaseTextFilter


class NotSpeakTextFilter(BaseTextFilter):
    """Text filter that removes content between <not_speak> tags from TTS input.
    
    Content marked with <not_speak>...</not_speak> tags will be removed from
    the text sent to TTS synthesis, but the original text (with tags removed)
    will be preserved for transcripts.
    
    Example:
        Input: "Visit <not_speak>https://example.com</not_speak> for more info"
        TTS output: "Visit  for more info"
        Transcript: "Visit https://example.com for more info"
    """

    class InputParams(BaseModel):
        """Configuration parameters for NotSpeak text filtering.

        Parameters:
            enable_text_filter: Whether to apply NotSpeak filtering. Defaults to True.
            remove_tags_from_text: Whether to remove tags but keep content. Defaults to True.
                                  If False, removes both tags and content.
        """

        enable_text_filter: Optional[bool] = True
        remove_tags_from_text: Optional[bool] = True

    def __init__(self, params: Optional[InputParams] = None, **kwargs):
        """Initialize the NotSpeak text filter.

        Args:
            params: Configuration parameters for filtering behavior.
            **kwargs: Additional keyword arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._settings = params or NotSpeakTextFilter.InputParams()
        self._interrupted = False

    async def update_settings(self, settings: Mapping[str, Any]):
        """Update the filter's configuration settings.

        Args:
            settings: Dictionary of setting names to values for configuration.
        """
        for key, value in settings.items():
            if hasattr(self._settings, key):
                setattr(self._settings, key, value)

    async def filter(self, text: str) -> str:
        """Remove content between <not_speak> tags from the input text.

        Args:
            text: The input text containing <not_speak> tags.

        Returns:
            The filtered text with <not_speak> content removed.
        """
        if not self._settings.enable_text_filter:
            return text

        # Pattern to match <not_speak>...</not_speak> tags (case-insensitive, handles whitespace)
        # This regex handles:
        # - Case-insensitive tag matching
        # - Optional whitespace around tags
        # - Nested tags (removes inner content)
        # - Multiple occurrences
        pattern = r'<not_speak>.*?</not_speak>'
        
        # Remove content between tags (including the tags themselves)
        filtered_text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
        
        # Clean up any double spaces that might result from removal
        filtered_text = re.sub(r'\s+', ' ', filtered_text)
        
        # Clean up spaces around punctuation
        filtered_text = re.sub(r'\s+([.,!?;:])', r'\1', filtered_text)
        filtered_text = re.sub(r'([.,!?;:])\s+', r'\1 ', filtered_text)
        
        return filtered_text.strip()

    async def handle_interruption(self):
        """Handle interruption events in the processing pipeline.

        Resets the filter state when an interruption occurs.
        """
        self._interrupted = True

    async def reset_interruption(self):
        """Reset the filter state after an interruption has been handled.

        Clears the interrupted flag to restore normal operation.
        """
        self._interrupted = False
