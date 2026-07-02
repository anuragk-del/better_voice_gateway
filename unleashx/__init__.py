

import sys
from importlib.metadata import version

from loguru import logger

try:
    __version__ = version("unleashx-ai")
except Exception:
    __version__ = "0.0.0-dev"

logger.info(f" unleashx {__version__} (Python {sys.version}) ")
