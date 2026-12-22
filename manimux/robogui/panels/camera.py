"""Camera previews selected from policy input metadata, with explicit manual overrides."""

from __future__ import annotations

import base64
import html
import io
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PANEL_SLOTS = ("top", "left", "right")


def _camera_status_row(name: str, source: str, status: str, kind: str, detail: str) -> str:
    source_html = (
        f'<span class="mm-camera-source" title="{html.escape(source)}">'
        f'{html.escape(source)}</span>'
    ) if source and source.casefold() != name.casefold() else ""
    return (
        '<div class="mm-camera-row"><div class="mm-camera-route">'
        f'<span class="mm-camera-name" title="{html.escape(name)}">{html.escape(name)}</span>'
        f'{source_html}</div>'
        f'<span class="mm-camera-badge mm-camera-{kind}" title="{html.escape(detail)}">'
        f'{html.escape(status)}</span></div>'
    )


def _camera_style(slots: tuple[str, ...]) -> str:
    style = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
    if slots != PANEL_SLOTS:
        # The original sibling selectors assume three image handles. Remove
        # unused selectors so they cannot position the following timeline as an image.
        for count in range(3, len(slots), -1):
            selector = "div:has(> .manimux-camera-anchor)" + " + div" * count
            style = style.replace(selector, f".manimux-unused-camera-{count}")
        rules = []
        if "top" not in slots:
            rules.append(
                ":root { --manimux-camera-top-height: 0px; "
                "--manimux-camera-height: clamp(104px, 7.3125vw + 9px, 149px); }"
            )
        if not slots:
            rules.append(".manimux-camera-panel { display: none; }")
        for index, slot in enumerate(slots):
            selector = "div:has(> .manimux-camera-anchor)" + " + div" * (index + 1)
            if slot == "top" or len(slots) == 1:
                geometry = (
                    "left:10px;top:10px;width:var(--manimux-camera-inner);"
                    "height:var(--manimux-camera-top-height);aspect-ratio:16/9;"
                )
                if len(slots) == 1:
                    rules.append(
                        ":root { --manimux-camera-top-height: "
                        "clamp(157.5px, calc(14.625vw - 11.25px), 247.5px); "
                        "--manimux-camera-height: "
                        "calc(var(--manimux-camera-top-height) + 20px); }"
                    )
            else:
                left = (
                    "10px" if slot == "left" else "calc(18px + var(--manimux-camera-small-width))"
                )
                top = "calc(18px + var(--manimux-camera-top-height))" if "top" in slots else "10px"
                geometry = (
                    f"left:{left};top:{top};width:var(--manimux-camera-small-width);"
                    "height:auto;aspect-ratio:16/9;"
                )
            rules.append(f"{selector} {{{geometry}}}")
        if "top" not in slots:
            rules.append(".manimux-camera-label-left,.manimux-camera-label-right {top:10px;}")
        style += "@media (min-width: 901px) {" + "".join(rules) + "}"
    return style


def _camera_panel_html(
    labels: Mapping[str, tuple[str, str]] | None = None, slots: tuple[str, ...] = PANEL_SLOTS,
    *, include_style: bool = True,
) -> str:
    """Place stable Viser image handles in the scrollable left overlay."""

    labels = (
        labels
        if labels is not None
        else {
            slot: ({"left": "left side", "right": "right side"}.get(slot, slot), "")
            for slot in slots
        }
    )
    labels = {slot: labels.get(slot, (slot, "")) for slot in slots}
    style = f"<style>{_camera_style(slots)}</style>" if include_style else ""
    style += (
        '<div class="manimux-left-overlay-root"></div>'
        '<div class="manimux-camera-anchor"></div>'
        '<section class="manimux-camera-panel"></section>'
    )
    return style + "".join(
        f'<span class="manimux-camera-label manimux-camera-label-{slot}" '
        f'title="{html.escape(name)}"><strong>{html.escape(name)}</strong></span>'
        for slot, (name, _source) in labels.items()
    )


class CameraPanel:
    """Keep model names as labels; GUI handle IDs never depend on a model namespace.

    Recognized camera sources use fixed top/left/right preview positions. Further
    inputs remain visible in a separate native GUI folder. Image handles persist
    across frames and model switches; only labels change when routing changes.
    """

    def __init__(
        self,
        gui: Any,
        config: dict,
        normalize: Callable[[str], str],
        on_main_image: Callable[[np.ndarray | None], None],
        *,
        defer_diagnostics: bool = False,
    ) -> None:
        self._gui = gui
        self._config = config
        self._normalize = normalize
        self._on_main_image = on_main_image
        self._policy_map: dict[str, str] = {}
        self._temporal_views: list[tuple[str, str]] = []
        self._invalid_map = False
        cameras = config.get("cameras", [])
        self._slots = tuple(
            slot for slot in PANEL_SLOTS if any(c.get("slot", c["source"]) == slot for c in cameras)
        )
        self._configured = [
            next((c["label"], c["source"]) for c in cameras if c.get("slot", c["source"]) == slot)
            for slot in self._slots
        ]
        self._configured += [
            (c["label"], c["source"])
            for c in cameras
            if c.get("slot", c["source"]) not in PANEL_SLOTS
        ]
        self._views: list[tuple[str, str] | None] = list(self._configured)
        self._received: set[int] = set()
        self._frame_times: dict[int, float] = {}
        self._frame_keys: dict[int, object] = {}
        self._frozen = False
        self._sources: dict[int, str] = {}
        self._placeholder = np.zeros((90, 160, 3), dtype=np.uint8)
        self.style = _camera_style(self._slots)
        self.display_container = gui.add_folder("")
        with self.display_container:
            self.panel = gui.add_html("")
            self.images = [self._add_image() for _ in self._slots]
        self.diagnostics_folder = None
        self.details = None
        self.extra_folder = None
        if not defer_diagnostics:
            self.add_diagnostics()
        self._render()

    def add_diagnostics(self, *, expand_by_default: bool = True) -> None:
        """Add routing diagnostics at the caller-selected point in the GUI."""

        if self.diagnostics_folder is not None:
            return
        self.diagnostics_folder = self._gui.add_folder(
            "Images", expand_by_default=expand_by_default
        )
        with self.diagnostics_folder:
            self.details = self._gui.add_html("")
            self.extra_folder = self._gui.add_folder("Additional input cameras", visible=False)
            with self.extra_folder:
                while len(self.images) < len(self._views):
                    self.images.append(self._add_image())
            self.extra_folder.visible = len(self._views) > len(self._slots)
        self._render()

    def _add_image(self) -> Any:
        return self._gui.add_image(self._placeholder, label=None, format="jpeg", jpeg_quality=70)

    def _clear_image(self, index: int) -> None:
        self.images[index].image = self._placeholder
        self._received.discard(index)
        self._frame_times.pop(index, None)
        self._frame_keys.pop(index, None)
        if self._slots and self._slots[0] == "top" and index == 0:
            self._on_main_image(None)

    def freeze_images(self) -> None:
        """Keep the last task image as evidence, never label it as live."""
        self._frozen = True
        self._render()

    def refresh_freshness(self) -> None:
        self._render()

    def _image_status(self, index: int) -> tuple[str, str]:
        if index not in self._received:
            return "Waiting", "waiting"
        if self._frozen:
            return "Frozen · task ended", "muted"
        age = max(0.0, time.monotonic() - self._frame_times.get(index, 0.0))
        if age > 1.0:
            return f"Stale · {age:.0f}s since new frame", "waiting"
        return "Live", "live"

    @property
    def main_status(self) -> str:
        return self._image_status(0)[0]

    def clear_images(self) -> None:
        for index in range(len(self.images)):
            self._clear_image(index)
        self._render()

    def _policy_views(self, policy_map: Mapping[str, str]) -> list[tuple[str, str] | None]:
        views: list[tuple[str, str] | None] = [None] * len(self._slots)
        unassigned = []
        extra = []
        for name, source in policy_map.items():
            slot = self._normalize(source)
            if slot in self._slots:
                index = self._slots.index(slot)
                if views[index] is None:
                    views[index] = (name, source)
                else:
                    extra.append((name, source))
            elif source.endswith("_prev"):
                # Temporal model inputs reuse a physical camera; report their
                # routing without manufacturing duplicate black previews.
                continue
            else:
                unassigned.append((name, source))
        # Preserve config order for sources without a known spatial role, after
        # reserving positions for all recognized cameras.
        for view in unassigned:
            if None in views:
                views[views.index(None)] = view
            else:
                extra.append(view)
        return views + extra

    def set_policy_map(self, raw: object, *, reset: bool = False) -> None:
        valid = isinstance(raw, Mapping) and all(
            isinstance(key, str)
            and bool(key.strip())
            and isinstance(value, str)
            and bool(value.strip())
            for key, value in raw.items()
        )
        policy_map = dict(raw) if valid else {}
        invalid = raw is not None and not valid
        if (
            not reset
            and list(policy_map.items()) == list(self._policy_map.items())
            and invalid == self._invalid_map
        ):
            return
        self._policy_map = policy_map
        self._temporal_views = [
            (name, source) for name, source in policy_map.items() if source.endswith("_prev")
        ]
        self._invalid_map = invalid
        self._views = (
            self._policy_views(policy_map)
            if self._config.get("camera_mode", "policy") == "policy" and policy_map
            else list(self._configured)
        )
        if self.extra_folder is not None:
            with self.extra_folder:
                while len(self.images) < len(self._views):
                    self.images.append(self._add_image())
            self.extra_folder.visible = len(self._views) > len(self._slots)
        self._sources.clear()
        for index, handle in enumerate(self.images):
            handle.visible = index < len(self._views)
            self._clear_image(index)
        self._render()

    def update_images(self, payloads: Mapping[str, str],
                      metadata: Mapping[str, dict] | None = None) -> None:
        # Normal state heartbeats omit images between camera updates.
        if not payloads:
            return
        follow_policy = self._config.get("camera_mode", "policy") == "policy" and bool(
            self._policy_map
        )
        resolved = {}
        if not follow_policy:
            for _name, source in self._configured:
                if source in payloads:
                    resolved[source] = source
                else:
                    role = self._normalize(source)
                    selected = next((key for key in payloads if self._normalize(key) == role), None)
                    if selected is not None:
                        resolved[source] = selected
        for index, view in enumerate(self._views):
            if view is None:
                continue
            if index >= len(self.images):
                # Deferred diagnostics allocate extra preview handles later.
                continue
            name, source = view
            selected = source if follow_policy else resolved.get(source, source)
            self._sources[index] = selected
            if selected not in payloads:
                if index in self._received:
                    self._clear_image(index)
                continue
            image = np.array(
                Image.open(io.BytesIO(base64.b64decode(payloads[selected]))).convert("RGB"),
                copy=True,
            )
            self.images[index].image = image
            self._received.add(index)
            self._frozen = False
            info = (metadata or {}).get(selected, {})
            key = (info.get("sequence"), info.get("timestamp_ns"))
            if key == (None, None) or key != self._frame_keys.get(index):
                self._frame_times[index] = time.monotonic()
                self._frame_keys[index] = key
            if self._slots and self._slots[0] == "top" and index == 0:
                self._on_main_image(image)
        self._render()

    def _render(self) -> None:
        labels = {
            self._slots[index]: (
                (self._configured[index][0] if self._slots[index] != "top" else view[0])
                + " · " + self._image_status(index)[0],
                self._sources.get(index, view[1]),
            )
            for index, view in enumerate(self._views[: len(self._slots)])
            if view is not None
        }
        panel_html = _camera_panel_html(labels, self._slots, include_style=False)
        if self.panel.content != panel_html:
            self.panel.content = panel_html
        if self._config.get("camera_mode", "policy") == "manual":
            title = "Manual preview · Model inputs unchanged"
        elif self._policy_map:
            title = "Model input cameras"
        elif self._invalid_map:
            title = "Default preview · Invalid model input mapping"
        else:
            title = "Default preview · Waiting for model input configuration"
        if self._frozen and self._received:
            title += " · Last recorded frames"
        rows = []
        for index, view in enumerate(self._views):
            if view is None:
                rows.append(
                    _camera_status_row(
                        self._slots[index], "—", "Unassigned", "muted", "Not configured"
                    )
                )
                continue
            name, source = view
            source = self._sources.get(index, source)
            status, kind = self._image_status(index)
            rows.append(
                _camera_status_row(
                    name, source, status, kind, status,
                )
            )
            if len(self._slots) <= index < len(self.images):
                self.images[index].label = f"{name} ← {source} · {status}"
        rows.extend(
            _camera_status_row(
                name, source, "Temporal", "temporal", "Temporal input · Shared physical camera"
            )
            for name, source in self._temporal_views
        )
        details = (
            '<section class="mm-camera-status" aria-label="Camera status">'
            f'<div class="mm-camera-caption">{html.escape(title)}</div>{"".join(rows)}'
        )
        if self._config.get("camera_mode", "policy") == "manual":
            inputs = "; ".join(
                f"{html.escape(name)} ← {html.escape(source)}"
                for name, source in self._policy_map.items()
            )
            details += (
                '<p class="mm-camera-note">Model inputs: '
                f'{inputs or "Waiting for configuration"}</p>'
            )
        details += "</section>"
        if self.details is not None and self.details.content != details:
            self.details.content = details
