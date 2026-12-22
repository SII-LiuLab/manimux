"""Run official model servers in their station environments."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

Port = Annotated[int, Field(ge=1, le=65535)]


def isolated_env(python: Path, *, check: bool) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "CONDA_PREFIX"):
        env.pop(key, None)
    env.update(
        PATH=f"{python.parent}{os.pathsep}{env.get('PATH', '')}",
        CUDA_VISIBLE_DEVICES="" if check else env.get("CUDA_VISIBLE_DEVICES", "0"),
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        DO_NOT_TRACK="1",
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    return env


class Engine(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    protocol: ClassVar[str]
    backend: str
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    port: Port

    @property
    @abstractmethod
    def base_url(self) -> str: ...

    @abstractmethod
    def run(self, local: Path, *, check: bool) -> int: ...


def _artifact(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Expected a relative path inside {root}: {name}")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty checkpoint file: {path}")
    return path


class OpenAIEngine(Engine):
    """Common local Hugging Face checkpoint and loopback API settings."""

    protocol: ClassVar[str] = "openai-chat"
    checkpoint: str = Field(min_length=1)
    architecture: str | None = Field(default=None, min_length=1)
    tensor_parallel_size: PositiveInt = 1
    max_model_len: PositiveInt | None = None
    max_num_seqs: PositiveInt | None = None
    # Optional pins for existing single-file recipes.
    weight_bytes: PositiveInt | None = None
    weight_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def weights(self, root: Path, *, check: bool) -> Path:
        directory = (root / self.checkpoint).resolve()
        if Path(self.checkpoint).is_absolute() or not directory.is_relative_to(root):
            raise ValueError("checkpoint must be relative to paths.checkpoints")
        config = json.loads(_artifact(directory, "config.json").read_text())
        if self.architecture and self.architecture not in config.get("architectures", []):
            raise ValueError(f"Expected {self.architecture} in {directory}/config.json")
        index = "model.safetensors.index.json"
        if (directory / index).exists():
            if self.weight_bytes or self.weight_sha256:
                raise ValueError("Single-file pins cannot verify a sharded checkpoint")
            shards = json.loads(_artifact(directory, index).read_text()).get("weight_map")
            if (
                not isinstance(shards, dict)
                or not shards
                or not all(
                    isinstance(v, str) and v.endswith(".safetensors") for v in shards.values()
                )
            ):
                raise ValueError(f"Invalid weight_map in {directory / index}")
            for name in set(shards.values()):
                _artifact(directory, name)
        else:
            weight = _artifact(directory, "model.safetensors")
            if self.weight_bytes and weight.stat().st_size != self.weight_bytes:
                raise ValueError(f"Unexpected weight size in {weight}")
            if check and self.weight_sha256:
                with weight.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != self.weight_sha256:
                        raise ValueError(f"Weight SHA-256 mismatch in {weight}")
        return directory

    @abstractmethod
    def arguments(self, weights: Path) -> list[str]: ...

    @abstractmethod
    def entrypoint(self, python: Path) -> list[str]: ...

    def configure(self, python: Path, env: dict[str, str]) -> None:
        """Set backend-specific variables in the child environment only."""

    def run(self, local: Path, *, check: bool) -> int:
        from manimux.station import load_local

        paths = load_local(local)["paths"]
        key = f"{self.backend}_env"
        if not {key, "checkpoints"} <= paths.keys():
            raise ValueError(f"engine requires paths.{key} and paths.checkpoints in --local")
        python = paths[key] / "bin/python"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Missing executable {python}")
        command = [str(python), "-IB", *self.entrypoint(python)]
        weights = self.weights(paths["checkpoints"], check=check)
        env = isolated_env(python, check=check)
        if not check:
            if "CUDA_VISIBLE_DEVICES" not in os.environ:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(self.tensor_parallel_size)))
            devices = {item.strip() for item in env["CUDA_VISIBLE_DEVICES"].split(",")}
            if "" in devices or "-1" in devices or len(devices) < self.tensor_parallel_size:
                raise ValueError("CUDA_VISIBLE_DEVICES has fewer GPUs than tensor_parallel_size")
        self.configure(python, env)
        print(f"{self.backend} {self.model} {self.base_url} {weights}", flush=True)
        if check:
            return subprocess.run(
                [*command, "--help"], env=env, stdout=subprocess.DEVNULL, check=False
            ).returncode
        os.execve(python, [*command, *self.arguments(weights)], env)
