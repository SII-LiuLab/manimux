"""Select the service provider before interpreting its backend options."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from manimux.configuration import read_yaml

if TYPE_CHECKING:
    from manimux.engines import Engine


def load_engine(path: Path) -> Engine:
    from manimux.engines import SGLangServer, TensorRTLLMEngine, VLLMEngine

    recipe = read_yaml(path)
    if not isinstance(recipe, dict):
        raise ValueError(f"Expected a mapping in engine recipe {path}")
    provider = recipe.get("provider")
    backends: dict[str, type[Engine]]
    if provider is None:
        backends = {"vllm": VLLMEngine, "sglang": SGLangServer, "trtllm": TensorRTLLMEngine}
    elif provider == "ora":
        from manimux.policies.ora.server import OraSGLangServer, OraTensorRTLLMServer

        backends = {"sglang": OraSGLangServer, "trtllm": OraTensorRTLLMServer}
    else:
        raise ValueError(f"Unknown provider in engine recipe {path}: {provider}")
    backend = recipe.get("backend")
    if not isinstance(backend, str) or backend not in backends:
        raise ValueError(f"Unsupported backend in engine recipe {path}. Choose {sorted(backends)}")
    try:
        return backends[backend].model_validate(recipe)
    except ValidationError as exc:
        raise ValueError(f"Invalid engine recipe {path}: {exc}") from exc
