#!/usr/bin/env python3
"""Render the ManiMux flagship README hero teaser and collapsible model catalog.

Run from the repository root:
    MUJOCO_GL=egl envs/yam/.venv/bin/python scripts/media/render-readme-teaser.py

Outputs:
  - assets/manimux-teaser.png  (flagship flat editorial showcase with open 3D robot lineup)
  - assets/manimux-models.png  (collapsible 65+ model & serving catalog card)

Aesthetic ("一实百虚" — Flat Editorial Modernism + Real 3D Hardware):
  - Zero pseudo-3D card shadows, zero glossy gradients, zero nested box-in-box clutter, zero dots.
  - 85% flat architectural layout defined by whitespace, crisp 1px hairlines, and bold typography.
  - Visual depth is reserved strictly for the real 3D robot renders and live RoboGUI screen,
    anchored by one flat matte deep-pine ManiMux Core band.
  - Cohesive Shuimu Forest (水木森林) palette; original assets/manimux-logo.png untouched.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TEASER_OUT = ROOT / "assets/manimux-teaser.png"
MODELS_OUT = ROOT / "assets/manimux-models.png"
LOGO_PATH = ROOT / "assets/manimux-logo.png"
ROBOGUI_SHOT = ROOT / "website/assets/execution-poster.jpg"
FONT_SANS = ROOT / "website/assets/Manrope.ttf"
FONT_MONO = ROOT / "website/assets/JetBrainsMono-Regular.ttf"

W, H = 1480, 868
SCALE = 2

# Flat Editorial Shuimu Forest (水木森林) Palette
INK = "#0C1F1A"  # Deep pine-black primary text
INK_2 = "#4A615A"  # Muted sage-slate secondary text
INK_3 = "#738982"  # Quiet metadata slate

BG = "#FFFFFF"  # Pure gallery white
ZONE_BG = "#F8FAF9"  # Whisper-light matte architectural zone
ZONE_WOOD_BG = "#FAF9F6"  # Whisper-light warm birch zone
HAIRLINE = "#DCE5E1"  # Crisp 1px structural border
DIVIDER = "#E7EEEC"  # Subtle interior hairline divider
WOOD_HAIRLINE = "#E5DFD5"
WOOD_DIVIDER = "#EDE8E0"

PINE = "#145341"  # Forest pine
TEAL = "#1B6366"  # Clear water teal
CEDAR = "#7D5632"  # Warm cedar wood
JADE = "#249675"  # Restrained jade accent

CORE_BG = "#0D241E"  # Flat matte deep pine-obsidian core
CORE_INNER = "#122E27"  # Flat recessed dark pine telemetry strip
CORE_LINE = "#234B40"  # Flat 1px dark pine divider

CONN = "#9EB8AF"  # 1.6px architectural flow line

_FONTS: dict[tuple[str, int, int], ImageFont.FreeTypeFont] = {}


def s(val: float) -> int:
    return int(round(val * SCALE))


def font_sans(size: float, weight: int = 600) -> ImageFont.FreeTypeFont:
    px = s(size)
    key = ("sans", px, weight)
    if key not in _FONTS:
        f = ImageFont.truetype(str(FONT_SANS), px)
        f.set_variation_by_axes([weight])
        _FONTS[key] = f
    return _FONTS[key]


def font_mono(size: float) -> ImageFont.FreeTypeFont:
    px = s(size)
    key = ("mono", px, 400)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(str(FONT_MONO), px)
    return _FONTS[key]


def draw_clean_rrect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: float,
    fill: str | tuple[int, int, int, int] | None = None,
    outline: str | tuple[int, int, int, int] | None = None,
    width: float = 1.0,
) -> None:
    """Artifact-free flat rounded rectangle."""
    x0, y0, x1, y1 = [s(v) for v in box]
    r = s(radius)
    bw = max(1, s(width)) if outline and width > 0 else 0
    if outline and bw > 0:
        if fill is not None:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=outline)
            ix0, iy0, ix1, iy1 = x0 + bw, y0 + bw, x1 - bw, y1 - bw
            if ix1 > ix0 and iy1 > iy0:
                draw.rounded_rectangle((ix0, iy0, ix1, iy1), radius=max(1, r - bw), fill=fill)
        else:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=r, outline=outline, width=bw)
    elif fill is not None:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill)


def draw_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
    align: str = "left",
) -> tuple[float, float]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    sx, sy = s(x), s(y)
    if align == "center":
        sx -= tw // 2
    elif align == "right":
        sx -= tw
    draw.text((sx - bbox[0], sy - bbox[1]), text, font=font, fill=fill)
    return tw / SCALE, th / SCALE


def draw_zone_header(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    accent: str,
    title: str,
    right_meta: str,
    divider: str,
) -> None:
    """Flat editorial zone header — pure typography + 1px rule, zero pill boxes."""
    x0, y0, x1, _ = box
    draw_text(draw, x0 + 20.0, y0 + 14.0, title, font_sans(12.2, 800), accent)
    draw_text(draw, x1 - 20.0, y0 + 15.0, right_meta, font_mono(10.0), INK_3, align="right")
    draw.line((s(x0 + 20), s(y0 + 38), s(x1 - 20), s(y0 + 38)), fill=divider, width=s(1.0))


def draw_arch_connector(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p3: tuple[float, float],
    color: str = CONN,
) -> None:
    """Clean 1.6px architectural cubic-Bezier flow line with minimalist chevron."""
    x0, y0 = p0
    x3, y3 = p3
    ym = 0.5 * (y0 + y3)
    p1, p2 = (x0, ym), (x3, ym)
    pts = []
    steps = 38
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        bx = mt**3 * x0 + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * x3
        by = mt**3 * y0 + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * y3
        pts.append((s(bx), s(by)))
    draw.line(pts, fill=color, width=s(1.6), joint="curve")
    cw, ch = 3.8, 4.2
    draw.line(
        [(s(x3 - cw), s(y3 - ch - 0.8)), (s(x3), s(y3 - 0.8)), (s(x3 + cw), s(y3 - ch - 0.8))],
        fill=color,
        width=s(1.6),
        joint="curve",
    )


def render_3d_robot_fleet() -> dict[str, Image.Image]:
    """Render studio-lit 3D cutouts of ManiMux's real URDF robots via MuJoCo EGL."""
    try:
        import cv2
        import mujoco
        import trimesh
        import yourdfpy
        from scipy.spatial.transform import Rotation

        from manimux.robogui.robot_view import load_robogui_config, load_robot_view
    except Exception as exc:
        print(f"Warning: 3D robot render unavailable ({exc}); skipping cutouts.")
        return {}

    def render_one(
        preset: str,
        azimuth: float | None,
        elevation: float,
        dist_scale: float,
        q_override: dict[str, list[float]] | None = None,
        include_stand: bool = False,
    ) -> Image.Image:
        cfg = load_robogui_config(robot=preset)
        rv = load_robot_view(cfg)
        items: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]] = []

        def add_urdf(
            urdf_path: Path,
            q: np.ndarray | None,
            pos: tuple[float, float, float],
            quat_wxyz: tuple[float, float, float, float],
        ) -> None:
            u = yourdfpy.URDF.load(str(urdf_path))
            if q is not None and len(u.actuated_joint_names) > 0:
                u.update_cfg(q[: len(u.actuated_joint_names)])
            sc = u.scene
            t_base = np.eye(4)
            t_base[:3, :3] = Rotation.from_quat(
                [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
            ).as_matrix()
            t_base[:3, 3] = pos

            for node_name in sc.graph.nodes_geometry:
                t_node, geom_name = sc.graph[node_name]
                geom = sc.geometry[geom_name]
                if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                    continue
                verts = trimesh.transformations.transform_points(
                    geom.vertices.copy(), t_base @ t_node
                )
                faces = geom.faces.copy()
                rgba = (0.78, 0.82, 0.84, 1.0)
                vis = geom.visual
                try:
                    if hasattr(vis, "kind") and vis.kind in ("face", "vertex"):
                        c = np.asarray(
                            vis.face_colors if vis.kind == "face" else vis.vertex_colors,
                            dtype=np.float32,
                        )
                        if c.ndim == 2 and len(c) > 0:
                            mc = np.median(c, axis=0) / 255.0
                            rgba = (float(mc[0]), float(mc[1]), float(mc[2]), 1.0)
                    elif hasattr(vis, "material") and vis.material is not None:
                        for attr in ("baseColorFactor", "main_color", "diffuse"):
                            val = getattr(vis.material, attr, None)
                            if val is not None:
                                bc = np.asarray(val, dtype=np.float32)
                                if bc.max() > 1.05:
                                    bc = bc / 255.0
                                rgba = (float(bc[0]), float(bc[1]), float(bc[2]), 1.0)
                                break
                except Exception:
                    pass
                r, g, b, a = rgba
                if r > 0.88 and g > 0.88 and b > 0.88:
                    r, g, b = 0.86, 0.88, 0.89
                items.append((verts, faces, (r, g, b, a)))

        for sm in rv.static_meshes:
            if sm.urdf_path.is_file():
                add_urdf(sm.urdf_path, None, sm.position, sm.orientation)

        if include_stand:
            for sb in rv.scene_boxes:
                if "table" in sb.name:
                    continue
                bm = trimesh.creation.box(extents=sb.dimensions)
                bm.apply_translation(sb.position)
                items.append((bm.vertices, bm.faces, (0.26, 0.33, 0.34, 1.0)))

        for grp in rv.groups:
            if grp.urdf_path and grp.urdf_path.is_file():
                if q_override and grp.name in q_override:
                    q = np.asarray(q_override[grp.name], dtype=np.float64)
                else:
                    q = rv.initial_configuration(grp.name)
                add_urdf(grp.urdf_path, q, grp.base_position, grp.base_orientation)

        cp = np.asarray(rv.scene_view.camera_position, dtype=np.float64)
        la = np.asarray(rv.scene_view.camera_look_at, dtype=np.float64)
        lv = la - cp
        default_az = math.degrees(math.atan2(lv[1], lv[0]))

        all_v = np.concatenate([v for v, _, _ in items], axis=0)
        vmin, vmax = all_v.min(axis=0), all_v.max(axis=0)
        center = 0.5 * (vmin + vmax)
        span = float(np.linalg.norm(vmax - vmin))

        rw, rh = 620, 560
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth = rw
        spec.visual.global_.offheight = rh
        spec.visual.quality.offsamples = 8
        spec.visual.headlight.ambient = [0.30, 0.32, 0.32]
        spec.visual.headlight.diffuse = [0.34, 0.35, 0.35]
        spec.visual.headlight.specular = [0.18, 0.20, 0.20]

        for ldir, ldiff, lspec in [
            ([-0.45, 0.55, -0.70], [0.68, 0.68, 0.67], [0.32, 0.34, 0.34]),
            ([0.65, -0.45, -0.45], [0.24, 0.34, 0.32], [0.16, 0.22, 0.20]),
            ([0.0, 0.2, 0.85], [0.18, 0.20, 0.20], [0.05, 0.05, 0.05]),
        ]:
            lt = spec.worldbody.add_light()
            lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            lt.dir = ldir
            lt.diffuse = ldiff
            lt.specular = lspec
            lt.castshadow = False

        grouped: dict[tuple[int, int, int], tuple[list[np.ndarray], list[np.ndarray], int]] = {}
        for v, f, rgba in items:
            key = (int(round(rgba[0] * 50)), int(round(rgba[1] * 50)), int(round(rgba[2] * 50)))
            if key not in grouped:
                grouped[key] = ([], [], 0)
            vl, fl, off = grouped[key]
            vl.append(v)
            fl.append(f + off)
            grouped[key] = (vl, fl, off + len(v))

        for idx, (key, (vl, fl, _)) in enumerate(grouped.items()):
            v_arr = np.concatenate(vl, axis=0)
            f_arr = np.concatenate(fl, axis=0)
            if len(v_arr) < 4 or len(f_arr) < 1:
                continue
            mname = f"m_{idx}"
            mesh = spec.add_mesh()
            mesh.name = mname
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            mesh.uservert = v_arr.astype(np.float32).ravel()
            mesh.userface = f_arr.astype(np.int32).ravel()

            mat = spec.add_material()
            mat.name = f"mat_{idx}"
            mat.rgba = [key[0] / 50.0, key[1] / 50.0, key[2] / 50.0, 1.0]
            mat.specular = 0.34
            mat.shininess = 0.45

            geom = spec.worldbody.add_geom()
            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = mname
            geom.material = mat.name
            geom.contype = 0
            geom.conaffinity = 0

        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = center
        cam.distance = span * dist_scale
        cam.azimuth = default_az if azimuth is None else azimuth
        cam.elevation = elevation

        renderer = mujoco.Renderer(model, height=rh, width=rw)
        try:
            renderer.update_scene(data, camera=cam)
            rgb_black = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=cam)
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()
        finally:
            renderer.close()

        mask = (seg[..., 0] >= 0).astype(np.float32)
        alpha = cv2.GaussianBlur(mask, (3, 3), 0.55)
        rgba_out = np.zeros((rh, rw, 4), dtype=np.uint8)
        safe_a = np.maximum(alpha[..., None], 0.18)
        rgb_clean = np.where(
            alpha[..., None] < 0.96, np.clip(rgb_black / safe_a, 0, 255), rgb_black
        )
        rgba_out[..., :3] = rgb_clean.astype(np.uint8)
        rgba_out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

        ys, xs = np.where(rgba_out[..., 3] > 10)
        if len(xs) > 0:
            rgba_out = rgba_out[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

        cut_im = Image.fromarray(rgba_out)
        rgb_enh = ImageEnhance.Sharpness(cut_im.convert("RGB")).enhance(1.10)
        r_ch, g_ch, b_ch = rgb_enh.split()
        return Image.merge("RGBA", (r_ch, g_ch, b_ch, cut_im.getchannel("A")))

    configs = [
        ("yam", None, -25.0, 1.18, None, False),
        ("franka_fr3_robotiq", 138.0, -18.0, 1.20, None, False),
        ("flexiv_omnigripper", None, -18.0, 1.12, None, True),
        (
            "aloha",
            128.0,
            -22.0,
            1.14,
            {
                "left_arm": [0.06, 0.82, 0.42, -0.30, 0.0, 0.0, 0.04, 0.04],
                "right_arm": [-0.06, 0.82, 0.42, -0.30, 0.0, 0.0, 0.04, 0.04],
            },
            False,
        ),
        ("piper", 132.0, -23.0, 1.18, None, False),
    ]
    out: dict[str, Image.Image] = {}
    for preset, az, el, ds, qo, st in configs:
        out[preset] = render_one(preset, az, el, ds, qo, st)
    return out


def load_sanitized_robogui_shot(target_w: int, target_h: int) -> Image.Image | None:
    """Frame & sharpen the live RoboGUI capture and sanitize any local episode path string."""
    if not ROBOGUI_SHOT.is_file():
        return None
    raw = Image.open(ROBOGUI_SHOT).convert("RGBA")
    rd = ImageDraw.Draw(raw)
    rd.rounded_rectangle((1086, 301, 1173, 319), radius=2, fill=(242, 243, 245, 255))
    f_ep = ImageFont.truetype(str(FONT_SANS), 8)
    rd.text((1090, 305), "rollouts/yam_rtc_05", font=f_ep, fill=(85, 95, 105, 255))

    cropped = raw.crop((0, 2, 1176, 514))
    scale = max(target_w / cropped.width, target_h / cropped.height)
    nw, nh = int(round(cropped.width * scale)), int(round(cropped.height * scale))
    rs = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (nw - target_w) // 2
    rs = rs.crop((ox, 0, ox + target_w, target_h))
    rs = ImageEnhance.Sharpness(rs).enhance(1.14)

    mask = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, target_w - 1, target_h - 1), radius=s(7), fill=255
    )
    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    out.paste(rs, (0, 0), mask)
    return out


def render_teaser() -> Image.Image:
    # Pure flat gallery-white canvas (ZERO shadows, ZERO bevels, ZERO dots)
    canvas = Image.new("RGBA", (s(W), s(H)), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # =========================================================================
    # 1. TOP EDITORIAL HEADER BAR (Open borderless Apple/Stripe-style metrics)
    # =========================================================================
    hx = 28.0
    if LOGO_PATH.is_file():
        logo = Image.open(LOGO_PATH).convert("RGBA")
        lh = s(44)
        lw = int(round(logo.width * (lh / logo.height)))
        logo_rs = logo.resize((lw, lh), Image.Resampling.LANCZOS)
        canvas.alpha_composite(logo_rs, (s(hx), s(19)))
        draw = ImageDraw.Draw(canvas)
        hx += lw / SCALE + 18
        draw.line((s(hx), s(23), s(hx), s(59)), fill=HAIRLINE, width=s(1.4))
        hx += 18

    draw_text(
        draw,
        hx,
        19.5,
        "Universal Real-Robot Inference & Experiment Framework",
        font_sans(21.0, 800),
        INK,
    )
    draw_text(
        draw,
        hx,
        47.5,
        "Connect Any VLA, World-Action Model, Agent, Engine or Cloud API to Physical Robots",
        font_sans(12.2, 550),
        INK_2,
    )

    # Open borderless typographic metrics on the right (1px hairlines, zero boxes)
    metrics = [
        ("65+", "Models & APIs", PINE),
        ("12+", "Real-Time Modes", TEAL),
        ("8+", "Robot Stations", CEDAR),
    ]
    mx_r = W - 28.0
    for idx_m, (m_num, m_lbl, m_col) in enumerate(reversed(metrics)):
        col_w = 104.0
        mx0 = mx_r - col_w
        draw_text(draw, mx0 + col_w / 2.0, 17.5, m_num, font_sans(21.0, 800), m_col, align="center")
        draw_text(draw, mx0 + col_w / 2.0, 46.5, m_lbl, font_sans(11.0, 650), INK_2, align="center")
        if idx_m < len(metrics) - 1:
            draw.line((s(mx0 - 8.0), s(22), s(mx0 - 8.0), s(60)), fill=DIVIDER, width=s(1.0))
        mx_r = mx0 - 16.0

    # =========================================================================
    # 2. TIER 1: THREE FLAT ARCHITECTURAL ZONES (Open Hairline Tables — ZERO Nested Boxes!)
    # =========================================================================
    t1_y0, t1_y1 = 84.0, 326.0

    # -------------------------------------------------------------------------
    # Zone 1A: SERVING ENGINES & BACKENDS (Open 2x3 Hairline Grid, Zero Inner Card Boxes)
    # -------------------------------------------------------------------------
    c1a = (24.0, t1_y0, 444.0, t1_y1)
    draw_clean_rrect(draw, c1a, radius=14, fill=ZONE_BG, outline=HAIRLINE, width=1.0)
    draw_zone_header(
        draw, c1a, accent=TEAL, title="SERVING ENGINES", right_meta="6 RUNTIMES", divider=DIVIDER
    )

    engines = [
        ("XPolicyLab", "60+ Isolated Policies"),
        ("vLLM", "Speculative & Agents"),
        ("SGLang", "DFlash2 · BF16 / FP8"),
        ("TensorRT-LLM", "FP8 / NVFP4 Accel"),
        ("StarVLA", "FAST · OFT · GR00T · PI"),
        ("LeRobot", "Worker & Dataset v3"),
    ]
    grid_y0 = c1a[1] + 44.0
    row_h_1a = (c1a[3] - 10.0 - grid_y0) / 3.0
    mid_x_1a = 0.5 * (c1a[0] + c1a[2])
    draw.line(
        (s(mid_x_1a), s(grid_y0 + 6), s(mid_x_1a), s(c1a[3] - 14)),
        fill=DIVIDER,
        width=s(1.0),
    )
    for r_div in (1, 2):
        dy = grid_y0 + r_div * row_h_1a
        draw.line((s(c1a[0] + 20), s(dy), s(c1a[2] - 20), s(dy)), fill=DIVIDER, width=s(1.0))

    for idx, (ename, etag) in enumerate(engines):
        col, row = idx % 2, idx // 2
        cell_x0 = c1a[0] + 22.0 if col == 0 else mid_x_1a + 18.0
        cell_cy = grid_y0 + (row + 0.5) * row_h_1a
        draw_text(draw, cell_x0, cell_cy - 17.5, ename, font_sans(15.5, 800), INK)
        draw_text(draw, cell_x0, cell_cy + 4.0, etag, font_sans(10.8, 550), INK_2)

    # -------------------------------------------------------------------------
    # Zone 1B: LATEST VLA, WORLD-ACTION & EMBODIED AGENTS (Open Editorial Columns + Flat Catalog)
    # -------------------------------------------------------------------------
    c1b = (460.0, t1_y0, 1084.0, t1_y1)
    draw_clean_rrect(draw, c1b, radius=14, fill=ZONE_BG, outline=HAIRLINE, width=1.0)
    draw_zone_header(
        draw,
        c1b,
        accent=PINE,
        title="MODELS & EMBODIED AGENTS",
        right_meta="65+ ZOO",
        divider=DIVIDER,
    )

    # Upper half of 1B: 4 Open Typographic Spotlight Columns separated by subtle hairlines
    spotlights = [
        ("Fast-RUA", "vLLM Real-Time Agent"),
        ("Ora (9B)", "1M Omni · SGLang / TRT"),
        ("RPent", "3D Tools + VLA Agent"),
        ("π0.5 / π0-FAST", "OpenPI · JAX & PyTorch"),
    ]
    col_w_1b = (c1b[2] - c1b[0] - 40.0) / 4.0
    spot_y0 = c1b[1] + 48.0
    for i, (sname, stag) in enumerate(spotlights):
        sx0 = c1b[0] + 20.0 + i * col_w_1b
        if i > 0:
            draw.line(
                (s(sx0), s(spot_y0 + 4), s(sx0), s(spot_y0 + 58)),
                fill=DIVIDER,
                width=s(1.0),
            )
        pad_l = 16.0 if i > 0 else 0.0
        draw_text(draw, sx0 + pad_l, spot_y0 + 6.0, sname, font_sans(15.8, 800), INK)
        draw_text(draw, sx0 + pad_l, spot_y0 + 34.5, stag, font_sans(10.8, 550), INK_2)

    # Crisp horizontal rule dividing Spotlights from the Open Model Matrix
    rule_y = c1b[1] + 122.0
    draw.line((s(c1b[0] + 20), s(rule_y), s(c1b[2] - 20), s(rule_y)), fill=DIVIDER, width=s(1.0))

    # Lower half of 1B: 3 open editorial model rows (zero pill boxes)
    cat_rows = [
        (
            "VLA",
            PINE,
            "MolmoAct2   ·   GR00T N1.7   ·   Xiaomi XR-1   ·   LingBot-VLA2   ·   SmolVLA",
        ),
        ("WAM", TEAL, "OpenWAM   ·   FastWAM   ·   InternW0-Delta   ·   GigaWorld   ·   Cosmos3"),
        (
            "MORE",
            INK_3,
            "QwenFast (StarVLA)   ·   Mem-0   ·   DP / ACT / RDT   ·   +50 Isolated Models",
        ),
    ]
    for r_i, (clbl, ccol, citems) in enumerate(cat_rows):
        ry = rule_y + 13.0 + r_i * 35.5
        if r_i > 0:
            draw.line(
                (s(c1b[0] + 20), s(ry - 6.5), s(c1b[2] - 20), s(ry - 6.5)),
                fill="#EEF3F1",
                width=s(1.0),
            )
        draw_text(draw, c1b[0] + 20.0, ry + 2.0, clbl, font_mono(10.0), ccol)
        draw_text(draw, c1b[0] + 84.0, ry, citems, font_sans(13.2, 700), INK if r_i < 2 else INK_2)

    # -------------------------------------------------------------------------
    # Zone 1C: ZERO-GPU CLOUD VLA APIs (Open 4-Row Editorial List, Zero Inner Card Boxes)
    # -------------------------------------------------------------------------
    c1c = (1100.0, t1_y0, 1456.0, t1_y1)
    draw_clean_rrect(draw, c1c, radius=14, fill=ZONE_WOOD_BG, outline=WOOD_HAIRLINE, width=1.0)
    draw_zone_header(
        draw, c1c, accent=CEDAR, title="CLOUD VLA APIs", right_meta="ZERO GPU", divider=WOOD_DIVIDER
    )

    apis = [
        ("Dream-1 API", "Hosted Multimodal VLA", "HTTPS"),
        ("WALL-OSS / WALL-X", "Cloud World-Action API", "REST"),
        ("Poke-Aurora API", "Hosted Policy Service", "HTTPS"),
        ("Codex & Claude", "Cloud Embodied Planners", "AGENT"),
    ]
    api_y0 = c1c[1] + 43.0
    row_h_1c = (c1c[3] - 10.0 - api_y0) / 4.0
    for idx, (aname, atag, proto) in enumerate(apis):
        if idx > 0:
            dy = api_y0 + idx * row_h_1c
            draw.line(
                (s(c1c[0] + 20), s(dy), s(c1c[2] - 20), s(dy)),
                fill=WOOD_DIVIDER,
                width=s(1.0),
            )
        cy = api_y0 + (idx + 0.5) * row_h_1c
        draw_text(draw, c1c[0] + 22.0, cy - 16.0, aname, font_sans(14.8, 800), INK)
        draw_text(draw, c1c[0] + 22.0, cy + 4.0, atag, font_sans(10.6, 550), INK_2)
        draw_text(draw, c1c[2] - 20.0, cy - 6.5, proto, font_mono(9.5), CEDAR, align="right")

    # =========================================================================
    # 3. ARCHITECTURAL FLOW LINES (1.6px Precision Connectors)
    # =========================================================================
    hub_y0, hub_y1 = 362.0, 598.0
    bot_y0 = 636.0

    draw_arch_connector(draw, (234.0, t1_y1), (530.0, hub_y0))
    draw_arch_connector(draw, (772.0, t1_y1), (740.0, hub_y0))
    draw_arch_connector(draw, (1278.0, t1_y1), (950.0, hub_y0))

    col_w_bot = (W - 48.0) / 6.0
    bot_centers = [24.0 + (i + 0.5) * col_w_bot for i in range(6)]
    hub_ports = [460.0 + i * 112.0 for i in range(6)]
    for hp, bc in zip(hub_ports, bot_centers, strict=True):
        draw_arch_connector(draw, (hp, hub_y1), (bc, bot_y0))

    # =========================================================================
    # 4. TIER 2: THE SINGLE CONTRAST ANCHOR — FLAT MATTE DEEP-PINE CORE (y = 362 .. 598)
    # =========================================================================
    hub_box = (36.0, hub_y0, W - 36.0, hub_y1)
    draw_clean_rrect(draw, hub_box, radius=16, fill=CORE_BG)

    lx = hub_box[0] + 28.0
    viz_right = 864.0
    draw_text(draw, lx, 380.0, "MANIMUX CORE", font_mono(10.5), "#5EC8A5")
    draw_text(
        draw,
        lx + 108.0,
        375.5,
        "Real-Time Inference & Smooth Execution  ·  12+ Modes",
        font_sans(18.5, 800),
        "#FFFFFF",
    )
    draw_text(
        draw,
        lx,
        405.5,
        "Switch async scheduling, conditioned continuation & adaptive horizons in 1 line of YAML",
        font_sans(12.0, 520),
        "#97B9AE",
    )
    draw_text(draw, viz_right, 406.5, "30 – 500 Hz", font_mono(10.5), "#5EC8A5", align="right")

    # Flat Recessed Action-Chunk Continuity Strip (y = 432 .. 502)
    viz_box = (lx, 432.0, viz_right, 502.0)
    draw_clean_rrect(draw, viz_box, radius=9, fill=CORE_INNER, outline=CORE_LINE, width=1.0)

    bx0 = lx + 86.0
    step_w = 16.8
    draw_text(draw, lx + 14.0, 444.5, "Chunk #k", font_mono(10.0), "#97B9AE")
    draw_text(draw, lx + 14.0, 473.5, "Chunk #k+1", font_mono(10.0), "#CDE6DD")

    for seg_i in range(17):
        sx0 = bx0 + seg_i * step_w
        if seg_i < 10:
            sfill = "#28A37F"
        elif seg_i < 13:
            sfill = "#D49B4B"
        else:
            sfill = "#193B32"
        draw_clean_rrect(draw, (sx0, 445.0, sx0 + 13.8, 459.0), radius=2.2, fill=sfill)

    sync_x = bx0 + 10 * step_w - 1.5
    draw.line((s(sync_x), s(440.0), s(sync_x), s(494.0)), fill="#D49B4B", width=s(1.2))

    bx1 = bx0 + 10 * step_w
    for seg_i in range(15):
        sx0 = bx1 + seg_i * step_w
        sfill = "#D49B4B" if seg_i < 3 else "#38B29B"
        draw_clean_rrect(draw, (sx0, 474.0, sx0 + 13.8, 488.0), radius=2.2, fill=sfill)

    sep_x = bx1 + 15 * step_w + 14.0
    draw.line((s(sep_x), s(441.0), s(sep_x), s(493.0)), fill=CORE_LINE, width=s(1.0))
    wx0, wx1 = sep_x + 14.0, viz_right - 14.0
    draw_text(
        draw,
        (wx0 + wx1) / 2.0,
        439.0,
        "Zero-Stall Handoff",
        font_sans(10.5, 750),
        "#E5F2ED",
        align="center",
    )

    stalled_pts, smooth_pts = [], []
    for wi in range(45):
        u = wi / 44.0
        wx = wx0 + u * (wx1 - wx0)
        wy = 466.0 - 6.2 * math.sin(u * 2.1 * math.pi)
        jump = 6.0 if 0.36 < u < 0.56 else 0.0
        stalled_pts.append((s(wx), s(wy + jump)))
        smooth_pts.append((s(wx), s(wy)))
    draw.line(stalled_pts, fill="#33574C", width=s(1.3))
    draw.line(smooth_pts, fill="#3CC099", width=s(2.2))

    leg_items = [("#28A37F", "Exec"), ("#D49B4B", "Latency"), ("#38B29B", "RTC")]
    lx_cur = wx0 + 12.0
    for lcol, ltxt in leg_items:
        draw_clean_rrect(draw, (lx_cur, 485.5, lx_cur + 6.5, 492.0), radius=1.4, fill=lcol)
        tw_l, _ = draw_text(draw, lx_cur + 9.5, 483.0, ltxt, font_sans(9.3, 650), "#97B9AE")
        lx_cur += 9.5 + tw_l + 11.0

    # Open 3-Column Editorial Algorithm Matrix (ZERO button boxes — pure typographic hierarchy!)
    algo_cols = [
        ("CONTINUATION", "RTC  ·  Retimed RTC  ·  Train-Time RTC", "PAINT (Flow)  ·  VLASH"),
        ("ADAPTIVE HORIZON", "AutoHorizon (Self-Attn)", "ChunkTrust AHS  ·  AAC"),
        (
            "SCHEDULING & IK",
            "Async (Refill / Progress)  ·  BID  ·  ACT",
            "Sigmoid Handoff  ·  Chunk / Step IK",
        ),
    ]
    ac_w = (viz_right - lx) / 3.0
    ay0 = 516.0
    for c_i, (chead, cline1, cline2) in enumerate(algo_cols):
        cx0 = lx + c_i * ac_w
        if c_i > 0:
            draw.line((s(cx0), s(ay0 + 2), s(cx0), s(580.0)), fill=CORE_LINE, width=s(1.0))
        px_l = cx0 + (16.0 if c_i > 0 else 0.0)
        draw_text(draw, px_l, ay0, chead, font_mono(9.6), "#5EC8A5")
        draw_text(draw, px_l, ay0 + 21.0, cline1, font_sans(12.2, 750), "#F2F8F5")
        draw_text(draw, px_l, ay0 + 43.0, cline2, font_sans(11.8, 600), "#B3D1C7")

    # Right Half of Core: Clean Live RoboGUI Screen (Real 2D UI Window, minimal 1px frame)
    gx0, gy0, gx1, gy1 = 888.0, 376.0, W - 56.0, 584.0
    draw_clean_rrect(
        draw, (gx0, gy0, gx1, gy1), radius=10, fill=CORE_INNER, outline=CORE_LINE, width=1.0
    )
    draw_text(draw, gx0 + 12.0, gy0 + 6.5, "RoboGUI", font_sans(11.5, 800), "#F2F8F5")
    draw_text(draw, gx0 + 70.0, gy0 + 7.5, "manimux up / --demo", font_mono(9.2), "#97B9AE")
    draw_text(draw, gx1 - 12.0, gy0 + 7.5, "LIVE 30Hz", font_mono(9.0), "#5EC8A5", align="right")

    shot_w, shot_h = s(gx1 - gx0 - 10.0), s(gy1 - gy0 - 32.0)
    shot = load_sanitized_robogui_shot(shot_w, shot_h)
    if shot is not None:
        canvas.alpha_composite(shot, (s(gx0 + 5.0), s(gy0 + 27.0)))
        draw = ImageDraw.Draw(canvas)

    # =========================================================================
    # 5. TIER 3: OPEN APPLE-STYLE 3D ROBOT LINEUP (ZERO Card Boxes Around Robots!)
    #    The 3D robots stand free in open white gallery space separated only by
    #    subtle 1px vertical hairlines — creating true 2D-vs-3D visual contrast!
    # =========================================================================
    robots_3d = render_3d_robot_fleet()
    stations = [
        ("yam", "YAM", "Single & Bimanual · 2×6-DoF"),
        ("franka_fr3_robotiq", "Franka FR3", "7-DoF FCI + Robotiq 2F-85"),
        ("flexiv_omnigripper", "Flexiv Rizon 4s", "Dual 7-DoF RDK + OmniGripper"),
        ("aloha", "ALOHA / AgileX", "Bimanual Follower · 2×6-DoF"),
        ("piper", "PiPER & ARX X5", "Compact CAN Dual-Arm"),
        ("more", "More Stations & I/O", "8+ Embodiments & Tactile"),
    ]

    shelf_y0, shelf_y1 = bot_y0 + 4.0, 850.0
    for idx, (preset, rtitle, rsub) in enumerate(stations):
        rx0 = 24.0 + idx * col_w_bot
        rx1 = rx0 + col_w_bot
        rcx = 0.5 * (rx0 + rx1)

        # Subtle vertical editorial hairline between open gallery bays
        if idx > 0:
            draw.line(
                (s(rx0), s(shelf_y0 + 14.0), s(rx0), s(shelf_y1 - 8.0)),
                fill=DIVIDER,
                width=s(1.0),
            )

        if preset != "more" and preset in robots_3d:
            # Grounded subtle floor contact ellipse directly on pure white canvas
            draw.ellipse(
                (s(rcx - 56.0), s(shelf_y0 + 140.0), s(rcx + 56.0), s(shelf_y0 + 151.0)),
                fill="#EFF4F2",
            )
            cut = robots_3d[preset].copy()
            max_cw, max_ch = s(col_w_bot - 26.0), s(146.0)
            cut.thumbnail((max_cw, max_ch), Image.Resampling.LANCZOS)
            px = s(rx0) + (s(col_w_bot) - cut.width) // 2
            py = s(shelf_y0 + 6.0) + (max_ch - cut.height) // 2
            canvas.alpha_composite(cut, (px, py))
            draw = ImageDraw.Draw(canvas)
        else:
            # Clean open borderless hardware list in the 6th bay
            hw_items = [
                ("Tianji Dual-Arm", "TacCap"),
                ("RealMan RM65-6FB", "6-DoF"),
                ("TacCap Visuotactile", "Tactile"),
                ("RealSense & Orbbec", "RGB-D"),
            ]
            for h_i, (h_name, h_tag) in enumerate(hw_items):
                hy = shelf_y0 + 16.0 + h_i * 33.5
                if h_i > 0:
                    draw.line(
                        (s(rx0 + 18.0), s(hy - 6.0), s(rx1 - 14.0), s(hy - 6.0)),
                        fill=DIVIDER,
                        width=s(1.0),
                    )
                draw_text(draw, rx0 + 18.0, hy, h_name, font_sans(12.2, 750), INK)
                draw_text(draw, rx1 - 14.0, hy + 1.5, h_tag, font_mono(9.0), CEDAR, align="right")

        # Open typographic label underneath each 3D robot
        draw_text(
            draw,
            rcx,
            shelf_y1 - 42.0,
            rtitle,
            font_sans(15.2, 800),
            CEDAR if preset == "more" else INK,
            align="center",
        )
        draw_text(
            draw,
            rcx,
            shelf_y1 - 20.5,
            rsub,
            font_sans(11.0, 550),
            INK_2,
            align="center",
        )

    out_w = 2600
    out_h = int(round(out_w * H / W))
    return canvas.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)


def draw_dotless_pill_flow(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    max_w: float,
    items: list[tuple[str, str]],
    styles: dict[str, tuple[str, str, str]],
    font: ImageFont.FreeTypeFont,
    gap_x: float = 6,
    gap_y: float = 5.5,
    pad_x: float = 8.5,
    pad_y: float = 3.6,
    radius: float = 5.5,
) -> None:
    cx, cy = x0, y0
    cap_bbox = draw.textbbox((0, 0), "Ag0", font=font)
    cap_h = cap_bbox[3] - cap_bbox[1]
    row_h = cap_h / SCALE + pad_y * 2
    for label, sk in items:
        bg, fg, bdr = styles[sk]
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = (bbox[2] - bbox[0]) / SCALE
        pw = tw + pad_x * 2
        if cx > x0 and (cx - x0 + pw) > max_w:
            cx = x0
            cy += row_h + gap_y
        draw_clean_rrect(
            draw, (cx, cy, cx + pw, cy + row_h), radius=radius, fill=bg, outline=bdr, width=1.0
        )
        draw.text((s(cx + pad_x) - bbox[0], s(cy + pad_y) - cap_bbox[1]), label, font=font, fill=fg)
        cx += pw + gap_x


def render_models_catalog() -> Image.Image:
    """Flat neutral editorial catalog card for the collapsible 20+ model drawer."""
    cw, ch = 1520, 344
    canvas = Image.new("RGBA", (s(cw), s(ch)), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    obs_ink = "#12161D"
    charcoal = "#2A323D"
    graphite = "#5B6472"
    card_bg = "#F8F9FB"
    border = "#E2E6ED"
    draw_clean_rrect(
        draw, (4, 4, cw - 4, ch - 4), radius=14, fill=card_bg, outline=border, width=1.0
    )

    draw_text(
        draw,
        28,
        20,
        "ManiMux Integrated Catalog — 20+ Policies, Agents, Serving Engines & Cloud APIs",
        font_sans(17, 800),
        obs_ink,
    )
    draw_text(
        draw,
        cw - 28,
        24,
        "Isolated Environments · Zero Robot-SDK Coupling",
        font_mono(10),
        graphite,
        align="right",
    )

    styles = {
        "primary": ("#141921", "#FFFFFF", "#141921"),
        "forest": ("#F2F4F8", obs_ink, "#D5DCE6"),
        "water": ("#F2F4F8", charcoal, "#D5DCE6"),
        "wood": ("#F7F8FA", charcoal, "#DCE1EA"),
        "mist": ("#FFFFFF", graphite, border),
    }

    groups = [
        (
            (26, 58, 504, 206),
            "Omni-Action, Agents & Cloud APIs",
            obs_ink,
            [
                ("Ora (9B · SGLang / TRT-LLM)", "primary"),
                ("Fast-RUA (vLLM)", "primary"),
                ("RPent (Codex / Claude / API)", "primary"),
                ("Dream-1 API", "wood"),
                ("WALL-OSS API", "wood"),
                ("Poke-Aurora API", "wood"),
                ("PRM-as-a-Judge (vLLM)", "water"),
            ],
        ),
        (
            (518, 58, 1002, 206),
            "World-Action (WAM) Models",
            obs_ink,
            [
                ("OpenWAM (+TrainRTC / LEGATO)", "forest"),
                ("FastWAM", "forest"),
                ("InternW0-Delta", "forest"),
                ("Cosmos3 (Offline Runbook)", "mist"),
            ],
        ),
        (
            (1016, 58, 1494, 206),
            "Serving Engines & Accelerators",
            obs_ink,
            [
                ("XPolicyLab (MessagePack/WS)", "primary"),
                ("vLLM (Speculative / OpenAI API)", "primary"),
                ("SGLang (DFlash2 / BF16·FP8·NVFP4)", "primary"),
                ("TensorRT-LLM", "primary"),
                ("StarVLA (QwenFast / OFT / GR00T / PI)", "water"),
                ("LeRobot Worker (SmolVLA + Dataset v3)", "wood"),
            ],
        ),
        (
            (26, 220, 1494, 324),
            "Integrated VLA, Diffusion & Imitation Recipes (XPolicyLab / StarVLA / LeRobot)",
            obs_ink,
            [
                ("π0.5 (JAX / PyTorch / DROID / Flexiv / Tianji)", "forest"),
                ("π0-FAST", "forest"),
                ("π0.5 (+TrainRTC / LEGATO / VLASH)", "forest"),
                ("MolmoAct2 (CUDA Graph)", "forest"),
                ("Xiaomi XR-1", "forest"),
                ("LingBot-VLA2", "forest"),
                ("GR00T N1.7", "forest"),
                ("SmolVLA", "forest"),
                ("QwenFast / QwenOFT / QwenGR00T / QwenPI", "water"),
                ("ABC-DiT", "mist"),
                ("Diffusion Policy (DP)", "mist"),
                ("UMI-DP", "mist"),
                ("SAPolicy", "mist"),
                ("Isaac-0.5 (Offline Runbook)", "mist"),
                ("+ Extensible to Upstream XPolicyLab Zoo via Shared RPC", "mist"),
            ],
        ),
    ]

    for box, title, acc, pills in groups:
        draw_clean_rrect(draw, box, radius=12, fill=BG, outline=border, width=1.0)
        draw_text(draw, box[0] + 14, box[1] + 11, title, font_sans(14, 800), acc)
        draw_dotless_pill_flow(
            draw,
            box[0] + 14,
            box[1] + 38,
            (box[2] - box[0]) - 28,
            pills,
            styles,
            font_sans(10, 650),
        )

    out_w, out_h = 2280, int(round(2280 * ch / cw))
    return canvas.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)


def main() -> None:
    import sys

    MODELS_OUT.parent.mkdir(parents=True, exist_ok=True)
    if "--legacy-teaser" in sys.argv:
        teaser = render_teaser()
        teaser.save(TEASER_OUT, format="PNG", optimize=True)
        print(
            f"Wrote {TEASER_OUT} ({teaser.width}x{teaser.height},"
            f" {TEASER_OUT.stat().st_size / 1024:.1f} KB)"
        )

    models = render_models_catalog()
    models.save(MODELS_OUT, format="PNG", optimize=True)
    print(
        f"Wrote {MODELS_OUT} ({models.width}x{models.height},"
        f" {MODELS_OUT.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
