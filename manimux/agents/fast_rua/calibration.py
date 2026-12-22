"""Frame conventions for the dual YAM station. All translations are in metres."""

from __future__ import annotations

import numpy as np

ARMS = ("left", "right")
VIEWS = ("head", "left_wrist", "right_wrist")
# linear_4310.xml grasp_site: +Z approaches the work, fingers slide along Y.
# Rua's dual-arm pose uses +X for approach, +Y for the finger line.
TCP_FROM_TOOL = np.eye(4)
TCP_FROM_TOOL[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]


def transform(value, name):
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(a[:3, :3]), 1)
    ):
        raise ValueError(f"{name} must be a finite rigid 4x4 transform")
    return a


def validate(cal, serials, *, motion):
    if not cal:
        if motion:
            raise ValueError("Fast-RUA motion requires measured YAM calibration")
        return
    if motion and cal.get("verified") is not True:
        raise ValueError("Validate reprojection and table height before enabling motion")
    if type(cal["table_z"]) not in (float, int) or not np.isfinite(cal["table_z"]):
        raise ValueError("table_z must be finite")
    for axis in ("table_x", "table_y"):
        bounds = np.asarray(cal[axis], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError(f"{axis} must contain increasing bounds in metres")
    for arm in ARMS:
        transform(cal["world_from_base"][arm], arm)
    if (
        np.linalg.norm(
            np.array(cal["world_from_base"]["left"])[:3, 3]
            - np.array(cal["world_from_base"]["right"])[:3, 3]
        )
        < 1e-3
    ):
        raise ValueError("YAM bases cannot be coincident")
    for name in VIEWS:
        cam = cal["cameras"][name]
        if str(cam["serial"]) != serials[name]:
            raise ValueError(f"{name} serial does not match this station")
        k = np.asarray(cam["K"], dtype=float)
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or cam["size"] != [640, 480]
            or not (0 <= k[0, 2] < 640 and 0 <= k[1, 2] < 480)
        ):
            raise ValueError(f"{name} requires rectified 640x480 RGB intrinsics")
        transform(cam["world_from_camera" if name == "head" else "tcp_from_camera"], name)


def tool_in_world(base, tcp):
    return np.asarray(base) @ tcp @ TCP_FROM_TOOL


def target_in_base(base, tool):
    return np.linalg.inv(base) @ tool @ TCP_FROM_TOOL.T
