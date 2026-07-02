"""Shared helpers for Sarvam integrations."""

from typing import Dict


SARVAM_API_BASE_URL = "https://api.sarvam.ai/v1"


def sdk_headers() -> Dict[str, str]:
    """Return default headers for Sarvam requests."""
    return {"User-Agent": "voice-gateway-sarvam/1.0"}
