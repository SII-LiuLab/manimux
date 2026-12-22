"""Authenticated, single-inflight WALL API WebSocket client."""

import os
import time
from collections.abc import Mapping
from contextlib import suppress
from urllib.parse import urlsplit

import numpy as np

from manimux.policies.capabilities import PolicyCapabilities, metadata_mismatches
from manimux.policies.response_log import capture_response
from manimux.policies.wall.codec import SEMANTICS, WallCodec


class WallPolicyModel:
    def __init__(self, config):
        self.config = config
        options = config["options"]
        allowed = {
            "server",
            "embodiment",
            "api_key_env",
            "request_timeout_s",
            "jpeg_quality",
            "use_history",
            "response_log_dir",
        }
        if set(options) - allowed:
            raise ValueError(f"Unsupported WALL options: {sorted(set(options) - allowed)}")
        self.url = options["server"]
        endpoint = urlsplit(self.url)
        if endpoint.scheme not in {"ws", "wss"} or not endpoint.hostname:
            raise ValueError("WALL server must be a WebSocket URL")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("WALL credentials belong only in the Authorization header")
        if endpoint.scheme != "wss" and endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("WALL requires TLS except for loopback validation servers")
        self.key_env = options.get("api_key_env", "WALLX_API_KEY")
        if not isinstance(self.key_env, str) or not self.key_env.isidentifier():
            raise ValueError("WALL api_key_env must name an environment variable")
        self.timeout = float(options.get("request_timeout_s", config["timeout_s"]))
        self.startup_timeout = float(config["startup_timeout_s"])
        if (
            not np.isfinite([self.timeout, self.startup_timeout]).all()
            or min(self.timeout, self.startup_timeout) <= 0
        ):
            raise ValueError("WALL timeouts must be finite and positive")
        self.codec = WallCodec(config)
        self.connection = None
        self.session_id = None
        self._metadata = {}
        self._key = ""
        self._instruction = None
        self._last_seq = -1

    def _unpack(self, raw):
        import msgpack
        import msgpack_numpy

        if not isinstance(raw, bytes):
            raise ValueError("WALL expected a binary MessagePack frame")

        def numeric_numpy(value):
            # msgpack-numpy permits pickled object arrays. The API needs only
            # numeric buffers; reject objects/records before invoking its hook.
            if b"nd" in value:
                if value.get(b"kind", b"") not in (b"", ""):
                    raise ValueError("WALL MessagePack requires plain numeric arrays")
                dtype = np.dtype(value[b"type"])
                if dtype.kind not in "biuf":
                    raise ValueError(f"WALL unsupported MessagePack dtype: {dtype}")
            if b"complex" in value:
                raise ValueError("WALL complex MessagePack values are unsupported")
            return msgpack_numpy.decode(value)

        # Local decoder hooks, never msgpack_numpy.patch() global monkey-patching.
        return msgpack.unpackb(raw, object_hook=numeric_numpy, raw=False)

    def reset(self, session_id):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("WALL reset requires a non-empty session ID")
        self.close()
        key = os.environ.get(self.key_env)
        if not key:
            raise ValueError(
                f"Set {self.key_env} in the runtime environment; never put keys in YAML"
            )
        try:
            import msgpack  # noqa: F401
            import msgpack_numpy  # noqa: F401
            from websockets.sync.client import connect
        except ImportError:
            raise RuntimeError("Install WALL transport with pip install -e '.[wall]'") from None
        deadline = time.monotonic() + self.startup_timeout
        try:
            self.connection = connect(
                self.url,
                additional_headers={"Authorization": f"Bearer {key}"},
                open_timeout=self.startup_timeout,
                close_timeout=2,
                max_size=16 * 1024 * 1024,
                compression=None,
            )
            hello = self._unpack(
                self.connection.recv(timeout=max(0.001, deadline - time.monotonic()))
            )
            if not isinstance(hello, Mapping):
                raise ValueError("WALL handshake must be a metadata mapping")
            if "error" in hello:
                raise ValueError(f"WALL handshake error: {hello['error']}")
            if "model" in hello:
                if hello["model"] != "wall-x":
                    raise ValueError("WALL handshake.model must be wall-x")
                identity_source = "provider_model_field"
            else:
                # The live endpoint (2026-12-08) sends x2robot capability
                # metadata without a model name. Require its YAM contract;
                # an arbitrary mapping is not a compatible handshake.
                history = hello.get("cb_history")
                embodiments = (
                    history.get("public_embodiments") if isinstance(history, Mapping) else None
                )
                if (
                    hello.get("env") != "x2robot"
                    or not isinstance(embodiments, Mapping)
                    or embodiments.get("yam") != "desktop_yam/gripper"
                    or hello.get("action_horizon") != 32
                    or hello.get("valid_rows") != 31
                    or hello.get("row_dt_s") != 0.0337
                ):
                    raise ValueError("WALL handshake lacks the public YAM capability contract")
                identity_source = "configured_endpoint_and_yam_contract"
            for field, expected in (
                ("action_horizon", 32),
                ("valid_rows", 31),
                ("row_dt_s", 0.0337),
                ("action_dt", 0.0337),
            ):
                if field in hello and hello[field] != expected:
                    raise ValueError(
                        f"WALL handshake.{field}: expected {expected}, got {hello[field]}"
                    )
            self._metadata = {
                "server": "wall_api",
                "model": {"name": "wall-x", "action_semantics": SEMANTICS},
                "identity_source": identity_source,
                "provider_metadata": dict(hello),
            }
            expected = self.config.get("expected_backend")
            if expected and (errors := metadata_mismatches(expected, self._metadata)):
                raise ValueError(f"WALL backend identity mismatch: {errors}")
        except Exception as exc:
            self.close()
            raise RuntimeError(
                f"WALL startup failed: {str(exc).replace(key, '[REDACTED]')}"
            ) from None
        self._key = key
        self.session_id = session_id

    def infer(self, request):
        if self.connection is None or request.session_id != self.session_id:
            raise ValueError("WALL request does not belong to the active session")
        if type(request.request_seq) is not int or request.request_seq <= self._last_seq:
            raise ValueError("WALL request_seq must increase within a session")
        payload = self.codec.encode(request)
        if self._instruction is not None and request.instruction != self._instruction:
            # Public API has no reset RPC. A fresh socket clears server history.
            self.reset(request.session_id)
        key = self._key
        start = time.monotonic()
        try:
            import msgpack

            self.connection.send(msgpack.packb(payload, use_bin_type=True))
            wire = self.connection.recv(timeout=self.timeout)
            # Record even undecodable/error responses before examining their content.
            capture_response(
                wire.replace(key.encode(), b"[REDACTED]")
                if isinstance(wire, bytes)
                else wire.replace(key, "[REDACTED]"),
                stage="provider_wire",
                metadata={
                    "session_id": request.session_id,
                    "request_seq": request.request_seq,
                    "observation_time_ns": request.observation_time_ns,
                },
            )
            raw = self._unpack(wire)
            capture_response(raw, stage="provider")
            result = self.codec.decode(raw)
        except Exception as exc:
            # No wire request IDs: after any failed exchange, drop the socket so
            # a late reply can never be assigned to a subsequent observation.
            self.close()
            raise RuntimeError(
                f"WALL inference failed: {str(exc).replace(key, '[REDACTED]')}"
            ) from None
        self._last_seq = request.request_seq
        self._instruction = request.instruction
        result["sampling_stats"]["wall_api"]["rtt_ms"] = (time.monotonic() - start) * 1000
        return result

    def capabilities(self):
        return PolicyCapabilities(
            sampling_modes=frozenset({"default"}),
            multi_inflight=False,
            backend_metadata=dict(self._metadata),
        )

    def close(self):
        connection, self.connection = self.connection, None
        self.session_id = None
        self._metadata = {}
        self._instruction = None
        self._last_seq = -1
        self._key = ""
        if connection is not None:
            # State is already invalidated. Teardown must not mask the
            # original protocol error or expose an unredacted transport error.
            with suppress(Exception):
                connection.close()


def build_model(config):
    return WallPolicyModel(config)
