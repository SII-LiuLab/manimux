"""Shared checks and process isolation for Ora's native launchers."""

from __future__ import annotations

import hashlib
import os
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import PositiveInt, model_validator

from manimux.engines.base import Engine, Port, isolated_env
from manimux.station import load_local

ROOT = Path(__file__).resolve().parents[3]


def verify_weights(models: Path, *, drafter: bool) -> None:
    manifest = ROOT / "scripts/setup/ora-bf16.sha256"
    for line in manifest.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, name = line.split()
        if not drafter and name.startswith("dflash2/"):
            continue
        with (models / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Ora BF16 SHA-256 mismatch in {models / name}")


class OraServer(Engine, ABC):
    provider: Literal["ora"]
    protocol: ClassVar[str] = "ora-stream"
    model: Literal["ora-bf16"]
    drafter: bool = False

    @property
    def base_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    @abstractmethod
    def command(self, ora: Path, models: Path, gpu: str, env: dict[str, str]) -> list[str]:
        """Build the upstream foreground command without invoking it."""

    @abstractmethod
    def probe(self, cmd: list[str]) -> list[str]:
        """Return a non-serving command for the offline check."""

    def run(self, local: Path, *, check: bool) -> int:
        ora = ROOT / "third_party/Ora"
        paths = load_local(local)["paths"]
        models = paths.get("ora_models", ora / ".cache/models")
        python = ora / "envs" / self.backend / ".venv/bin/python"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Missing {python}. Run scripts/setup/ora.sh {self.backend}")
        gpu = "0" if check else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        if not gpu.isascii() or not gpu.isdecimal():
            raise ValueError("Select one GPU index with CUDA_VISIBLE_DEVICES")
        env = isolated_env(python, check=check)
        env["MODELS_DIR"] = str(models)
        cmd = self.command(ora, models, gpu, env)
        if not Path(cmd[0]).is_file() or not os.access(cmd[0], os.X_OK):
            raise ValueError(
                f"Missing executable {cmd[0]}. Run scripts/setup/ora.sh {self.backend}"
            )
        mode = "--offline-check" if check else "--check"
        result = subprocess.run(
            [ROOT / "scripts/setup/ora.sh", mode, self.backend], env=env, check=False
        )
        if result.returncode:
            return result.returncode
        verify_weights(models, drafter=self.drafter)
        print(f"{self.backend} {self.model} {self.base_url} {models / 'policy'}", flush=True)
        if check:
            result = subprocess.run(
                self.probe(cmd), env=env, stdout=subprocess.DEVNULL, check=False
            )
            if not result.returncode:
                print("Offline OK. GPU execution and service readiness are untested.")
            return result.returncode
        os.execve(cmd[0], cmd, env)


class OraSGLangServer(OraServer):
    backend: Literal["sglang"]
    # SGLang requires a converted drafter. Never pass raw DFlash2 weights.
    drafter: Literal[False] = False
    yam_port: Port | None = None
    max_clients: PositiveInt = 1
    vision_graph: bool = False
    attention_backend: Literal["fa3", "flashinfer"] = "fa3"

    @model_validator(mode="after")
    def distinct_ports(self) -> Self:
        if self.port == self.yam_port:
            raise ValueError("YAM HTTP and WebSocket ports must differ")
        return self

    def command(self, ora: Path, models: Path, gpu: str, env: dict[str, str]) -> list[str]:
        venv = ora / "envs/sglang/.venv/bin"
        env.update(
            ONE_MODEL_ROOT=str(ora),
            MANIMUX_ROOT=str(ROOT),
            YAM_DEPS=str(venv.parent / "manimux-ora/deps"),
            SGLANG_PYTHON=str(venv / "python"),
            SGLANG_VENV_BIN=str(venv),
            OMNI_ATTENTION_BACKEND=self.attention_backend,
            OMNI_VISION_GRAPH=str(int(self.vision_graph)),
        )
        if self.vision_graph:
            env["OMNI_VISION_ATTENTION"] = "fa3"
        else:
            env.pop("OMNI_VISION_ATTENTION", None)
        return [
            str(venv.parent / "manimux-ora/run.sh"),
            str(models / "policy"),
            gpu,
            str(self.port),
            "--max-clients",
            str(self.max_clients),
            "--prefill-graph",
            "breakable",
            "--engine-json",
            '{"enable_mixed_chunk":true}',
            *(["--yam-ports", str(self.yam_port)] if self.yam_port else []),
        ]

    def probe(self, cmd: list[str]) -> list[str]:
        # run.sh creates a rendezvous file and a shared library even for --help.
        return ["bash", "-n", cmd[0]]


class OraTensorRTLLMServer(OraServer):
    backend: Literal["trtllm"]

    def command(self, ora: Path, models: Path, gpu: str, env: dict[str, str]) -> list[str]:
        env.update(
            ONE_MODEL_ROOT=str(ora),
            TRT_PYTHON=str(ora / "envs/trtllm/.venv/bin/python"),
            PLAYGROUND_ENV=os.devnull,
            TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1",
        )
        return [
            str(ora / "scripts/export/serve_trt.sh"),
            "--gpu",
            gpu,
            "--port",
            str(self.port),
            "--preset",
            "real",
            "--precision",
            "bf16",
            "--checkpoint",
            str(models / "policy"),
            "--drafter",
            str(models / "dflash2") if self.drafter else "none",
        ]

    def probe(self, cmd: list[str]) -> list[str]:
        return [*cmd, "--print"]
