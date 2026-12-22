"""Manual, foreground Fast-RUA services. Never started by Prepare or the GUI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import yaml

from manimux.servers.engine import load_engine

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "third_party/Fast-RUA"
PYTHON = UPSTREAM / ".venv/bin/python"
SAM_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"


def profile(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    for key in (
        "engine",
        "engine_local",
        "sam3_python",
        "sam3_checkpoint",
        "motion",
        "calibration",
    ):
        # Preserve venv symlinks.
        data[key] = Path(os.path.abspath(path.parent / data[key]))
    if type(data["allow_motion"]) is not bool:
        raise ValueError("allow_motion must be a boolean")
    # Upstream eval_franka_real.sh sets real-robot sampling at the gateway.
    # local_gateway.py overwrites the server defaults on every request.
    for key, default in (("temperature", 0.35), ("top_p", 0.9)):
        value = data.setdefault(key, default)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if data["temperature"] < 0 or not 0 < data["top_p"] <= 1:
        raise ValueError("Expected temperature >= 0 and 0 < top_p <= 1")
    engine = load_engine(data["engine"])
    if engine.backend != "vllm" or not engine.tool_call_parser or (engine.max_images or 0) < 6:
        raise ValueError("Fast-RUA needs a vLLM tool parser and at least six image slots")
    data.update(
        model=engine.model,
        endpoint=engine.base_url,
        port=engine.port,
        gateway="http://127.0.0.1:48710/v1",
        sam="http://127.0.0.1:18300",
    )
    return data


def healthy(p):
    local = build_opener(ProxyHandler({}))

    def get(url):
        with local.open(url, timeout=2) as response:
            return json.load(response)

    gateway = get(p["gateway"])
    if (
        not get(p["sam"] + "/health").get("ok")
        or gateway.get("model") != p["model"]
        or not gateway.get("ready")
        or gateway.get("upstream") != p["endpoint"] + "/chat/completions"
        or p["model"] not in {r["id"] for r in get(p["endpoint"] + "/models")["data"]}
    ):
        raise RuntimeError("Fast-RUA service identity or health mismatch")


def services(p, check):
    model = [
        sys.executable,
        "-m",
        "manimux",
        "engine",
        "--config",
        p["engine"],
        "--local",
        p["engine_local"],
        "--check" if check else "--serve",
    ]
    sampler = [p["sam3_python"], "-B", UPSTREAM / "harness/services/sam3_server.py"]
    gateway = [PYTHON, "-B", UPSTREAM / "serving/local_gateway.py"]
    if check:
        with p["sam3_checkpoint"].open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SAM_SHA:
                raise ValueError("Unexpected SAM3 checkpoint SHA-256")
        for cmd in [
            sampler + ["--help"],
            gateway + ["--help"],
            [p["sam3_python"], "-B", "-c", "from sam3.model_builder import build_sam3_image_model"],
        ]:
            subprocess.run(
                cmd,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                stdout=subprocess.DEVNULL,
                check=True,
            )
        subprocess.run(model, cwd=ROOT, check=True)
        return
    for port in (p["port"], 48710, 18300):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    records = ROOT / "data/fast_rua/gateway" / str(time.time_ns())
    commands = [
        model,
        sampler + ["--checkpoint", p["sam3_checkpoint"], "--port", "18300"],
        gateway
        + [
            "--model",
            p["model"],
            "--upstream",
            p["endpoint"] + "/chat/completions",
            "--records-dir",
            records,
            "--port",
            "48710",
            "--temperature",
            str(p["temperature"]),
            "--top-p",
            str(p["top_p"]),
        ],
    ]
    children = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        # Reserve the vLLM KV cache before SAM3 warm-up changes the free-memory estimate.
        for command in commands:
            child = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
            children.append(child)
            if command is model:
                wait_ready(
                    children,
                    lambda: (
                        build_opener(ProxyHandler({}))
                        .open(p["endpoint"] + "/models", timeout=2)
                        .close()
                    ),
                )
        wait_ready(children, lambda: healthy(p))
        print(f"Fast-RUA ready. Provider records in {records}", flush=True)
        while all(c.poll() is None for c in children):
            time.sleep(1)
        raise RuntimeError("Fast-RUA service exited")
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for child in reversed(children):
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, sig)
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue


def wait_ready(children, probe):
    deadline = time.monotonic() + 600
    while all(c.poll() is None for c in children):
        try:
            probe()
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Fast-RUA service startup timed out") from None
            time.sleep(1)
    raise RuntimeError("Fast-RUA service failed to start")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    services(profile(args.config), args.check)
