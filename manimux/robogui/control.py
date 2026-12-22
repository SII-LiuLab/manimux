"""Keep the original module path bound to the same implementation."""

import sys

from .controls import runtime

sys.modules[__name__] = runtime
