

import sys

from unleashx.services import DeprecatedModuleProxy

from .stt import *

sys.modules[__name__] = DeprecatedModuleProxy(globals(), "deepgram", "deepgram.[stt]")
