"""Grok text-to-speech service."""

from .tts import GrokTTSService

__all__ = ["GrokTTSService"]
import sys

from unleashx.services import DeprecatedModuleProxy

from .stt import *

sys.modules[__name__] = DeprecatedModuleProxy(globals(), "grok", "grok.stt")
