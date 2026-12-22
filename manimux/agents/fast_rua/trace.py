"""Read-only RoboGUI observations of the upstream Python kernel."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

import numpy as np
from rua_harness.robot import results as R
from rua_harness.vision import overlay

_LOG = logging.getLogger(__name__)


def _notify(folder, kind, tag, text):
    with (folder / "tools.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(dict(kind=kind, tag=tag, text=text)) + "\n")


class TracedGateway:
    """Observe each successful reply before the Harness interprets any calls."""

    def __init__(self, gateway, folder: Path, epoch: int):
        self.gateway = gateway
        self.folder = folder
        self.epoch = epoch
        self.turn = 0

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def ask(self, *args, **kwargs):
        reply = self.gateway.ask(*args, **kwargs)
        self.turn += 1
        try:
            record = dict(turn=self.turn, content=reply.text, tool_calls=reply.calls)
            with (self.folder / "model-output.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            _notify(self.folder, "model", f"{self.epoch}/{self.turn}", "reply")
        except (OSError, TypeError, ValueError):
            _LOG.warning("Could not publish model output", exc_info=True)
        return reply


class CellTrace:
    """Keep large artifacts next to the episode. Only short notices enter dispatch."""

    def __init__(self, folder: Path, epoch: int, turn: int, cell: int, code: str):
        self.folder = folder
        self.tag = f"{epoch}/{cell}"
        self.path = folder / f"harness-{cell}.json"
        self.data = dict(turn=turn, cell=cell, code=code, calls=[], images=[])
        self.publish()

    def publish(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.path)
            _notify(self.folder, "harness", self.tag, "python")
        except OSError:
            _LOG.warning("Could not publish Harness step", exc_info=True)

    def image(self, caption, jpeg):
        self.data["images"].append(
            dict(caption=caption, jpeg=base64.b64encode(jpeg).decode("ascii"))
        )

    def call(self, host, name, args, kwargs):
        tool = "robot." + name
        item = {"tool": tool}
        self.data["calls"].append(item)
        # Show an explicit target even if permission is denied. Leave relative
        # motion and frame conversion to the actual motion implementation.
        if name == "goto" and kwargs.get("by") is None:
            xyz = args[1] if len(args) > 1 else kwargs.get("xyz")
            try:
                point = np.asarray(getattr(xyz, "xyz", xyz), dtype=float)
                if point.shape == (3,) and np.isfinite(point).all():
                    item["target"] = point.tolist()
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            _notify(self.folder, "tool", self.tag, tool)
        except OSError:
            _LOG.warning("Could not publish tool name", exc_info=True)
        try:
            value = host.dispatch(name, args, kwargs)
        except Exception as exc:
            item["error"] = str(exc)
            raise
        try:
            item["result"] = f"RGB {value.shape}" if isinstance(value, np.ndarray) else str(value)
        except (TypeError, ValueError, AttributeError):
            # A partial measurement can still have a center and valid masks.
            item["result"] = type(value).__name__
        try:
            if isinstance(value, R.Move):
                item["target"] = [float(x) for x in value.target]
            elif isinstance(value, R.Thing) and value.center_xyz is not None:
                item["center"] = [float(x) for x in value.center_xyz]
            elif isinstance(value, R.Spot):
                item["point"] = [float(x) for x in value.xyz]
            if name in ("find", "measure"):
                # Draw on the same snapshot as the call, never inject a look into model history.
                masks = list(value.masks.values()) if isinstance(value, R.Thing) else list(value)
                for cam in dict.fromkeys(m.cam for m in masks):
                    outlines = host._outlines(masks, cam)
                    rgb, _ = overlay.render(host.snap.images[cam], cam=cam, outlines=outlines)
                    self.image(f"SAM3 · {cam} · {tool}", overlay.jpeg(rgb, 85))
        except Exception:
            _LOG.warning("Could not format %s for RoboGUI", tool, exc_info=True)
        return value
