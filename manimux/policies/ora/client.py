"""One dedicated Ora YAM bridge per robot. Never retry state-changing turns."""

from __future__ import annotations

import http.client
import json
import math
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

from manimux.policies.base import PolicyCompletion
from manimux.policies.capabilities import PolicyCapabilities
from manimux.policies.ora import codec
from manimux.types import InferenceRequest


class OraPolicy:
    def __init__(self, config: dict[str, Any]) -> None:
        options = config["options"]
        if set(options) - {"server", "request_timeout_s", "response_log_dir"}:
            raise ValueError("Unknown Ora bridge options")
        url = urlsplit(options["server"])
        if (
            url.scheme != "http"
            or not url.hostname
            or url.port is None
            or url.username is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Ora requires an HTTP bridge URL with an explicit port")
        self.host, self.port = url.hostname, url.port
        self.timeout = float(options["request_timeout_s"])
        if not math.isfinite(self.timeout) or not 0 < self.timeout < config["timeout_s"]:
            raise ValueError("Ora request_timeout_s must be positive and below policy.timeout_s")
        self.cameras = codec.camera_map(config)
        self.session: str | None = None
        self.health: dict[str, Any] = {}
        self.done = False

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            connection.request(
                "GET" if body is None else "POST", path, body, {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            data = response.read(65537)
            if response.status != 200:
                raise RuntimeError(f"Ora {path} returned HTTP {response.status}: {data[:240]!r}")
            if len(data) > 65536:
                raise ValueError(f"Ora {path} response too large")
            reply = json.loads(data)
            if not isinstance(reply, dict) or "error" in reply:
                raise ValueError(f"Unexpected Ora {path} response")
            return reply
        finally:
            connection.close()

    def reset(self, session_id: str) -> None:
        self.session = None
        for path, body in (("/health", None), ("/reset", {})):
            status = self._request(path, body)
            if (
                status.get("status") != "ok"
                or status.get("control_hz") != codec.HZ
                or status.get("horizon") != codec.STEPS
                or status.get("playback_speed") != 1.0
            ):
                raise ValueError("Ora requires a healthy 5-row YAM bridge at 30 Hz")
        self.health = status
        self.session = session_id
        self.instruction: str | None = None
        self.last_seq: int | None = None
        self.done = False

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            required_robot_group_dims=codec.GROUPS.copy(),
            required_lookahead_steps=codec.OFFSET,
            backend_metadata={"server": "ora_yam", "model": dict(self.health)},
        )

    def infer(self, request: InferenceRequest) -> dict[str, Any] | PolicyCompletion:
        if self.session is None or request.session_id != self.session:
            raise ValueError("Reset the Ora session before inference")
        # Warmup sends -(seq + 1). Start resets the session before positive IDs.
        seq = request.request_seq
        if self.last_seq is not None and (
            (seq < 0) != (self.last_seq < 0) or abs(seq) <= abs(self.last_seq)
        ):
            raise ValueError("Stale Ora request or missing reset after warmup")
        if self.instruction not in (None, request.instruction):
            raise ValueError("Reset Ora before changing the task instruction")
        if self.done:
            return PolicyCompletion()
        payload = codec.encode(request, self.cameras)
        self.last_seq = request.request_seq
        self.instruction = request.instruction
        try:
            result = codec.decode(self._request("/act", payload), request.request_seq)
        except Exception:
            # The server might have consumed the turn even if the response was lost.
            self.session = None
            raise
        self.done = isinstance(result, PolicyCompletion)
        return result

    def close(self) -> None:
        if self.session is not None and self.instruction is not None:
            # The dedicated bridge closes its episode on an instruction-free reset.
            with suppress(OSError, http.client.HTTPException, ValueError, RuntimeError):
                self._request("/reset", {})
        self.session = None
        self.health = {}


def build_model(config: dict[str, Any]) -> OraPolicy:
    return OraPolicy(config)
