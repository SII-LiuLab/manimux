"""Keep the original module path bound to the same implementation."""

import sys

from .experiment import recordings

sys.modules[__name__] = recordings
