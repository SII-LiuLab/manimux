"""The official vLLM OpenAI server, with optional chat and multimodal settings."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt

from ..base import OpenAIEngine


class VLLMEngine(OpenAIEngine):
    backend: Literal["vllm"]
    dtype: Literal["bfloat16", "float16", "auto"] = "auto"
    max_num_batched_tokens: PositiveInt | None = None
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    max_images: PositiveInt | None = None
    max_new_tokens: PositiveInt | None = None
    tool_call_parser: str | None = Field(default=None, min_length=1)
    reasoning_parser: str | None = Field(default=None, min_length=1)
    enable_thinking: bool | None = None
    enforce_eager: bool = False
    flashinfer_sampler: bool | None = None
    skip_mm_profiling: bool = False
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)

    def entrypoint(self, python: Path) -> list[str]:
        return ["-m", "vllm.entrypoints.cli.main", "serve"]

    def configure(self, python: Path, env: dict[str, str]) -> None:
        env["VLLM_NO_USAGE_STATS"] = "1"
        if self.flashinfer_sampler is not None:
            env["VLLM_USE_FLASHINFER_SAMPLER"] = str(int(self.flashinfer_sampler))

    def arguments(self, weights: Path) -> list[str]:
        args = [
            str(weights),
            "--served-model-name",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--dtype",
            self.dtype,
        ]
        for flag, value in (
            ("--max-model-len", self.max_model_len),
            ("--max-num-seqs", self.max_num_seqs),
            ("--max-num-batched-tokens", self.max_num_batched_tokens),
            ("--gpu-memory-utilization", self.gpu_memory_utilization),
            ("--reasoning-parser", self.reasoning_parser),
        ):
            if value is not None:
                args.extend([flag, str(value)])
        if self.max_images:
            args.extend(["--limit-mm-per-prompt", json.dumps({"image": self.max_images})])
        if self.skip_mm_profiling:
            args.append("--skip-mm-profiling")
        if self.tool_call_parser:
            args.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_call_parser])
        if self.enable_thinking is not None:
            args.extend(
                [
                    "--default-chat-template-kwargs",
                    json.dumps({"enable_thinking": self.enable_thinking}),
                ]
            )
        generation = self.model_dump(
            include={"temperature", "top_p", "max_new_tokens"}, exclude_none=True
        )
        if generation:
            args.extend(
                [
                    "--generation-config",
                    "vllm",
                    "--override-generation-config",
                    json.dumps(generation),
                ]
            )
        if self.enforce_eager:
            args.append("--enforce-eager")
        return args
