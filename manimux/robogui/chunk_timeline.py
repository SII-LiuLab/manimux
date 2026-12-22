"""Keep the original module path bound to the same implementation."""

import sys

from .panels import action_chunks

sys.modules[__name__] = action_chunks
