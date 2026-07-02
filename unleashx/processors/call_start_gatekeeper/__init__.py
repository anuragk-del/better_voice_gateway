"""Call-start gatekeeper: detect and handle IVR / screening bots before
the real conversation begins.

The feature ships as two cooperating frame processors that share a
single ``GatekeeperProcessor`` state:

- ``CallStartRouter`` sits before the LLM and uses fast phrase
  matching on the latest user message to choose the right system
  prompt (screening / IVR / agent) — no classifier LLM round-trip.
- ``GatekeeperProcessor`` sits after the LLM and intercepts control
  tags (``<screen_call>completed</screen_call>``, ``<ivr>...``) to
  drive the state machine.
"""

from unleashx.processors.call_start_gatekeeper.gatekeeper import (
    CallStartRouter,
    GatekeeperProcessor,
)
from unleashx.processors.call_start_gatekeeper.modes import (
    GatekeeperMode,
    IVRStatus,
    ScreenCallStatus,
)

__all__ = [
    "CallStartRouter",
    "GatekeeperProcessor",
    "GatekeeperMode",
    "IVRStatus",
    "ScreenCallStatus",
]
