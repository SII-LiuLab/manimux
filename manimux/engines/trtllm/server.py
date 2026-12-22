"""Official TensorRT-LLM OpenAI-compatible model server."""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..base import OpenAIEngine


class TensorRTLLMEngine(OpenAIEngine):
    backend: Literal["trtllm"]
    kv_cache_free_gpu_memory_fraction: float | None = Field(default=None, gt=0, le=1)

    def entrypoint(self, python: Path) -> list[str]:
        cli = python.with_name("trtllm-serve")
        if not cli.is_file():
            raise ValueError(f"Missing TensorRT-LLM CLI: {cli}")
        return [str(cli), "serve"]

    def configure(self, python: Path, env: dict[str, str]) -> None:
        # The openmpi wheel installs shared libraries in the environment's lib/.
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(python.parents[1] / "lib"), env.get("LD_LIBRARY_PATH")))
        )
        env.update(
            OMPI_MCA_ess_singleton_isolated="1",
            OMPI_MCA_oob_tcp_if_include="lo",
            OMPI_MCA_btl_tcp_if_include="lo",
            PMIX_MCA_ptl_tcp_if_include="lo",
        )

    def arguments(self, weights: Path) -> list[str]:
        args = [
            str(weights),
            "--served_model_name",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--tp_size",
            str(self.tensor_parallel_size),
        ]
        if self.max_model_len:
            args.extend(["--max_seq_len", str(self.max_model_len)])
        if self.max_num_seqs:
            args.extend(["--max_batch_size", str(self.max_num_seqs)])
        if self.kv_cache_free_gpu_memory_fraction is not None:
            args.extend(
                ["--kv_cache_free_gpu_memory_fraction", str(self.kv_cache_free_gpu_memory_fraction)]
            )
        return args
