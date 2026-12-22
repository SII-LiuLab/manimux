"""Official SGLang OpenAI-compatible model server."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..base import OpenAIEngine


class SGLangServer(OpenAIEngine):
    backend: Literal["sglang"]
    dtype: Literal["bfloat16", "float16", "auto"] = "auto"
    mem_fraction_static: float | None = Field(default=None, gt=0, le=1)

    def entrypoint(self, python: Path) -> list[str]:
        cli = python.with_name("sglang")
        if not cli.is_file():
            raise ValueError(f"Missing SGLang CLI: {cli}")
        return [str(cli), "serve"]

    def arguments(self, weights: Path) -> list[str]:
        args = [
            "--model-path",
            str(weights),
            "--served-model-name",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--tp-size",
            str(self.tensor_parallel_size),
            "--dtype",
            self.dtype,
        ]
        if self.max_model_len:
            args.extend(["--context-length", str(self.max_model_len)])
        if self.max_num_seqs:
            args.extend(["--max-running-requests", str(self.max_num_seqs)])
        if self.mem_fraction_static is not None:
            args.extend(["--mem-fraction-static", str(self.mem_fraction_static)])
        return args
