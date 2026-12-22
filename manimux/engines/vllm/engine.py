"""Open a native vLLM engine inside the policy's async application."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm import AsyncLLMEngine


@contextmanager
def open_engine(**settings: Any) -> Iterator[AsyncLLMEngine]:
    """Accept native AsyncEngineArgs fields and yield the streaming Python API."""
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**settings))
    try:
        yield engine
    finally:
        engine.shutdown()
