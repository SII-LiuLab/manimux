"""Shared robot geometry for the live dashboard and offline action replay."""

from typing import Any

import numpy as np

from .robot_view import RobotView


def build_scene(server: Any, robot: RobotView, *, replay: bool) -> dict[str, Any]:
    scene, view = server.scene, robot.scene_view
    scene.set_up_direction("+z")
    server.initial_camera.position = view.camera_position
    server.initial_camera.look_at = view.camera_look_at
    server.initial_camera.up = (0.0, 0.0, 1.0)
    grid = {} if replay else {"cell_size": 0.1, "section_size": 0.5}
    scene.add_grid("/floor", width=view.grid_size[0], height=view.grid_size[1],
                   position=view.grid_position, **grid)
    if not replay:
        server.initial_camera.fov = np.deg2rad(55.0)
        scene.add_frame("/world", axes_length=0.15, axes_radius=0.006)
    for box in robot.scene_boxes:
        scene.add_box(f"/environment/{box.name}", color=box.color,
                      dimensions=box.dimensions, position=box.position)
    for mesh in robot.static_meshes:
        root = f"/environment/{mesh.name}"
        scene.add_frame(root, show_axes=False, position=mesh.position, wxyz=mesh.orientation)
        try:
            from viser.extras import ViserUrdf

            ViserUrdf(server, mesh.urdf_path, root_node_name=root)
        except Exception as exc:  # Optional scene context for live trajectories.
            if replay:
                raise
            print(f"[robogui] {mesh.name} mesh unavailable ({exc})")

    handles = {}
    for group in robot.groups:
        if replay and group.urdf_path is None:
            raise ValueError(f"Action replay requires URDF geometry for {group.name}")
        root = f"/actions/{group.name}" if replay else f"/robot/{group.name}"
        scene.add_frame(root, show_axes=False, position=group.base_position,
                        wxyz=group.base_orientation)
        if not replay:
            scene.add_frame(f"{root}/current_ee", axes_length=0.08, axes_radius=0.004)
        if group.urdf_path is None:
            continue
        try:
            from viser.extras import ViserUrdf

            handle = ViserUrdf(server, group.urdf_path, root_node_name=root)
            handle.update_cfg(robot.initial_configuration(group.name))
            handles[group.name] = handle
        except Exception as exc:  # The live view can still show trajectories without a URDF.
            if replay:
                raise
            print(f"[robogui] {group.label} URDF unavailable ({exc}); "
                  "trajectory rendering remains enabled")
    return handles
