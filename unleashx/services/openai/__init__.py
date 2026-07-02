

import sys

from unleashx.services import DeprecatedModuleProxy

from .llm import *


sys.modules[__name__] = DeprecatedModuleProxy(globals(), "openai", "openai.[llm]")
