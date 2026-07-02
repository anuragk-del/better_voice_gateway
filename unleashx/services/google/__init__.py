#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import sys

from unleashx.services import DeprecatedModuleProxy

from .frames import *
from .gemini_live_stt import *
from .gemini_tts import *
from .llm import *
from .llm_openai import *
from .llm_vertex import *
from .rtvi import *
from .stt import *
from .tts import *

sys.modules[__name__] = DeprecatedModuleProxy(
    globals(),
    "google",
    "google.[frames,gemini_live_stt,gemini_tts,llm,llm_openai,llm_vertex,rtvi,stt,tts]",
)
