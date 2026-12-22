"""Use SGLang in the policy process, with the policy's own installed runtime."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.entrypoints.engine import Engine


@contextmanager
def open_engine(**settings: Any) -> Iterator[Engine]:
    """Own one native engine for the server lifetime, shared by its sessions."""
    from sglang import Engine

    with Engine(**settings) as engine:
        yield engine
