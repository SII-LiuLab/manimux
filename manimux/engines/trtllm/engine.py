"""Open TensorRT-LLM in the policy environment without importing MPI at CLI startup."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tensorrt_llm import LLM


@contextmanager
def open_engine(**settings: Any) -> Iterator[LLM]:
    """Yield the native LLM and let its context manager shut down workers."""
    from tensorrt_llm import LLM

    with LLM(**settings) as engine:
        yield engine
