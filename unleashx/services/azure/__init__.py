
import sys

from unleashx.services import DeprecatedModuleProxy

from .llm import *
from .stt import *
from .tts import *

sys.modules[__name__] = DeprecatedModuleProxy(globals(), "azure", "azure.[llm,stt,tts]")
