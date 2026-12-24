// Scripted poses and a small software renderer for the browser tutorial.
// All YAM geometry is local. See NOTICES.txt for attribution.
const { sin, cos, min, max, abs, PI } = Math;
export const clip = (v, low, high) => max(low, min(v, high));
const smooth = (t) => ((t = clip(t, 0, 1)), t * t * (3 - 2 * t));

export function travel(side, t) {
  return smooth((t - (side === 1 ? 0.05 : 0)) / 0.9);
}
export function aperture(side, t) {
  const u = travel(side, t);
  return smooth((u - 0.375) / 0.084) * (1 - smooth((u - 0.59) / 0.09));
}

// Each little-endian link starts at a four-byte boundary. Three int32 values
// describe its parent and element counts. The next 15 float32 values encode a
// row-major 3x4 origin transform and joint axis. Two packed arrays follow:
// signed xyz (65,000 units per metre) and unsigned triangle indices.
function decodeModel(buffer) {
  const meshes = [];
  let offset = 0;
  while (offset < buffer.byteLength) {
    const [parent, xyz, indices] = new Int32Array(buffer, offset, 3);
    offset += 12;
    const origin = new Float32Array(buffer, offset, 12);
    const axis = new Float32Array(buffer, offset + 48, 3);
    offset += 60;
    const points = Float32Array.from(new Int16Array(buffer, offset, xyz), (n) => n / 65000);
    offset += xyz * 2;
    const tri = new Uint16Array(buffer, offset, indices);
    offset += indices * 2;
    offset = Math.ceil(offset / 4) * 4;
    meshes.push({ parent, origin, axis, points, tri, out: new Float32Array(xyz) });
  }
  if (meshes.length !== 9 || offset !== buffer.byteLength) throw new Error("Invalid YAM geometry");
  return meshes;
}
export function createScene(buffer, { canvas, root, el, streams, panel }) {
  const meshes = decodeModel(buffer);
  const ctx = canvas.getContext("2d");
  const studio = { azimuth: 1, pitch: 0.46, range: 2.3, trailFrom: 0 };
  const multiply = (a, b) => {
    const result = [];
    for (let i = 0; i < 12; i += 4)
      for (let j = 0; j < 4; j++)
        result.push(a[i] * b[j] + a[i + 1] * b[4 + j] + a[i + 2] * b[8 + j] + (j === 3 ? a[i + 3] : 0));
    return result;
  };
  function joint([x, y, z], a, slide) {
    if (slide) return [1, 0, 0, x * a, 0, 1, 0, y * a, 0, 0, 1, z * a];
    const c = cos(a),
      s = sin(a),
      d = 1 - c;
    return [
      c + x * x * d,
      x * y * d - z * s,
      x * z * d + y * s,
      0,
      y * x * d + z * s,
      c + y * y * d,
      y * z * d - x * s,
      0,
      z * x * d - y * s,
      z * y * d + x * s,
      c + z * z * d,
      0,
    ];
  }
  let W = 0,
    H = 0,
    dpr = 1,
    K,
    project,
    layer,
    depth,
    rgba,
    pixels;
  const surface = document.createElement("canvas"),
    pen = surface.getContext("2d");
  function sizeScene() {
    const r = canvas.getBoundingClientRect();
    dpr = min(2, max(1.5, devicePixelRatio || 1), Math.sqrt(3700000 / (r.width * r.height)));
    W = canvas.width = surface.width = max(1, Math.round(r.width * dpr));
    H = canvas.height = surface.height = max(1, Math.round(r.height * dpr));
    depth = new Float32Array(W * H);
    layer = pen.createImageData(W, H);
    rgba = layer.data;
    pixels = new Uint32Array(rgba.buffer);
  }
  function polygon(points, fill, stroke, width = 1) {
    ctx.beginPath();
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (fill) {
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width * dpr;
      ctx.stroke();
    }
  }
  function shade(x, y, w, h, alpha) {
    const [u, v] = project(x, y, 0);
    ctx.save();
    ctx.translate(u, v);
    ctx.scale(w * K, h * K);
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
    g.addColorStop(0, "rgba(17,36,63," + alpha + ")");
    g.addColorStop(1, "rgba(28,39,58,0)");
    ctx.fillStyle = g;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
  }
  // Draw articulated geometry in a small depth buffer so the exercise also works without WebGL.
  function drawMesh(mesh, m, albedo) {
    const { points: pts, out: v, tri } = mesh;
    for (let i = 0; i < pts.length; i += 3) {
      const x = pts[i],
        y = pts[i + 1],
        z = pts[i + 2];
      v[i] = m[0] * x + m[1] * y + m[2] * z + m[3];
      v[i + 1] = m[4] * x + m[5] * y + m[6] * z + m[7];
      v[i + 2] = m[8] * x + m[9] * y + m[10] * z + m[11];
      const s = dist / (dist - v[i + 2]);
      v[i] = midX + s * v[i];
      v[i + 1] = midY + s * v[i + 1];
    }
    for (let i = 0; i < tri.length; i += 3) {
      const a = tri[i] * 3,
        b = tri[i + 1] * 3,
        c = tri[i + 2] * 3;
      const x = v[a],
        y = v[a + 1],
        z = v[a + 2];
      const dx = v[b] - x,
        dy = v[b + 1] - y,
        dz = v[b + 2] - z;
      const ex = v[c] - x,
        ey = v[c + 1] - y,
        ez = v[c + 2] - z;
      const det = dx * ey - dy * ex;
      if (det > -0.012) continue;
      const xl = max(0, Math.ceil(min(x, v[b], v[c]))),
        xr = min(W - 1, Math.floor(max(x, v[b], v[c])));
      const yt = max(0, Math.ceil(min(y, v[b + 1], v[c + 1]))),
        yb = min(H - 1, Math.floor(max(y, v[b + 1], v[c + 1])));
      if (xl > xr || yt > yb) continue;
      let nx = dz * ey - dy * ez,
        ny = dx * ez - dz * ex,
        nz = -det;
      const inv = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= inv;
      ny *= inv;
      nz *= inv;
      const key = max(0, -0.39 * nx - 0.76 * ny + 0.51 * nz);
      const lit = 0.67 + 0.29 * key + 0.1 * (1 - ny) + 0.11 * max(0, nx);
      const gleam = 43 * Math.pow(max(0, -0.23 * nx - 0.44 * ny + 0.867 * nz), 24) + 17 * Math.pow(1 - nz, 3);
      const color =
        0xff000000 |
        (min(255, albedo[0] * lit + gleam) | 0) |
        (min(255, albedo[1] * lit + gleam) << 8) |
        (min(255, albedo[2] * lit + gleam) << 16);
      for (let py = yt; py <= yb; py++) {
        let u = (xl - x) * ey - (py - y) * ex,
          w = (py - y) * dx - (xl - x) * dy;
        let k = py * W + xl;
        for (let px = xl; px <= xr; px++, k++, u += ey, w -= dy) {
          if (u > 0.00003 || w > 0.00003 || u + w < det - 0.00003) continue;
          const value = z + (dz * u + ez * w) / det;
          if (value > depth[k]) {
            depth[k] = value;
            pixels[k] = color;
          }
        }
      }
    }
  }

  const palette = [
    [169, 132, 193],
    [199, 160, 143],
    [111, 203, 226],
    [198, 199, 149],
    [213, 208, 199],
    [220, 188, 211],
    [153, 196, 108],
    [190, 213, 232],
    [190, 213, 232],
  ];
  function poses(side, t, far) {
    const q0 = side < 0 ? [0, 0.8, 1.25, -0.35, 0.1, -0.2] : [0, 0.75, 1.2, -0.25, -0.1, 0.2];
    const q1 = [-0.21 * side, 1.35, 1.72, -0.93, 0.03 * side, 0.13 * side];
    const q2 = far
      ? [-0.33563 * side, 2.04723, 2.04079, -1.38567, 0.00837 * side, 0]
      : [-0.44912 * side, 1.69671, 1.5802, -1.27563, -0.00904 * side, 0];
    const q3 = far
      ? [-0.33563 * side, 2.06242, 1.53397, -0.86366, 0.00837 * side, 0]
      : [-0.44912 * side, 1.76536, 1.12618, -0.75296, -0.00904 * side, 0];
    const u = travel(side, t);
    const v = min(1, min(u, 1 - u) / 0.407);
    const keys = [q0, q1, q2, q3],
      a = min(2, Math.floor(v * 3)),
      s = 3 * v - a;
    const tangent = (j, i) => {
      if (j === 0 || j === 3) return 0;
      const before = keys[j][i] - keys[j - 1][i],
        after = keys[j + 1][i] - keys[j][i];
      return before * after > 0 ? (2 * before * after) / (before + after) : 0;
    };
    const angles = keys[a].map(
      (q, i) =>
        q + smooth(s) * (keys[a + 1][i] - q) + s * (s - 1) * ((s - 1) * tangent(a, i) + s * tangent(a + 1, i)),
    );
    const init = side < 0 ? -0.032865 : -0.01878;
    const jaws = init + (-0.039 - init) * smooth(v / 0.69) + 0.034 * aperture(side, t);
    const q = [0, ...angles, jaws, jaws],
      chain = [];
    meshes.forEach(({ parent, origin, axis }, i) => {
      if (parent < 0) chain.push([1, 0, 0, 0, 0, 1, 0, side * 0.32, 0, 0, 1, 0]);
      else chain.push(multiply(multiply(chain[parent], origin), joint(axis, q[i], i >= 7)));
    });
    return chain;
  }
  function tcp(chain) {
    const m = chain[6];
    return [m[3] - 0.146 * m[2], m[7] - 0.146 * m[6], m[11] - 0.146 * m[10]];
  }
  let midX, midY, dist, viewSpace;
  const worldCorner = (p, z) => project(p[0], p[1], z);
  function ring(x, y, z, r, color, stroke = 0) {
    const pts = Array.from({ length: 61 }, (_, i) =>
      project(x + cos((PI * i) / 30) * r, y + sin((PI * i) / 30) * r, z),
    );
    polygon(pts, stroke ? null : color, stroke ? color : null, stroke);
  }
  function trail(arm, side, t, far) {
    if (!el("overlays").hidden) {
      const past = el("trail").checked,
        future = el("pred").checked;
      if (past || future) {
        const line = (start, end, color) => {
          const pts = [];
          for (let i = 0; i <= 45; i++)
            pts.push(project(...tcp(poses(side, start + ((end - start) * i) / 45, far))));
          polygon(pts, null, color, 1.8);
        };
        if (past && t > studio.trailFrom) line(studio.trailFrom, t, side < 0 ? "#1b93e8" : "#0ca982");
        if (future) line(t, min(1, t + 0.105), "#ef902b");
      }
      if (el("frames").checked) {
        const p = tcp(arm),
          m = arm[6];
        ["#ed444a", "#13be5e", "#6565f3"].forEach((c, i) => {
          polygon([project(...p), project(...p.map((v, j) => v + 0.085 * m[4 * j + i]))], null, c, 2);
        });
      }
    }
  }
  function workshop(arms, t, far, phase) {
    if (el("grid").checked) {
      for (let k = -10; k <= 10; k++) {
        const x = k * 0.1,
          col = k % 5 === 0 ? "#c7c7c8" : "#e8e8e8";
        polygon([project(-1, x, -0.04), project(1, x, -0.04)], null, col, k % 5 === 0 ? 1.23 : 1.03);
        polygon([project(x, -1, -0.04), project(x, 1, -0.04)], null, col, k % 5 === 0 ? 1.23 : 1.03);
      }
    }
    const plane = [
      [-0.012, -0.352],
      [0.712, -0.352],
      [0.712, 0.352],
      [-0.012, 0.352],
    ];
    const lo = plane.map((p) => worldCorner(p, -0.03)),
      hi = plane.map((p) => worldCorner(p, 0));
    ctx.save();
    ctx.shadowBlur = 12 * dpr;
    ctx.shadowColor = "#5a5a7033";
    ctx.shadowOffsetY = 9 * dpr;
    polygon(lo, "#c7c8d0");
    ctx.restore();
    for (let i = 0; i < 4; i++) {
      let j = (i + 1) % 4;
      polygon([lo[i], lo[j], hi[j], hi[i]], i % 2 ? "#d8d8e0" : "#c1c2ca");
    }
    polygon(hi, "#f3f3f5", "#dcdce0", 0.72);
    polygon([project(0, 0, 0), project(0, 0, 0.115)], null, "#615eeb", 3.3);
    for (const [side, arm] of arms) {
      const p = tcp(arm),
        x = far ? 0.405 : 0.315,
        y = side * 0.17;
      shade(-0.07, side * 0.32, 0.24, 0.059, 0.085);
      shade(0.009, side * 0.32, 0.115, 0.053, 0.18);
      shade(p[0], p[1], 0.105 + p[2] * 0.16, 0.043 + p[2] * 0.08, 0.06 + 0.15 * (1 - smooth(p[2] / 0.26)));
      if (phase !== "setup") {
        const hit = travel(side, t) >= 0.4;
        const c = hit ? "#0caa7b" : "#208aeb";
        ring(x, y, 0.001, 0.063, c + "22");
        ring(x, y, 0.001, 0.061, c, 1.55);
        ring(x, y, 0.001, 0.03, c, 1.16);
        ring(x, y, 0.001, 0.012, c);
        if (hit && travel(side, t) < 0.62) {
          ring(x, y, 0.001, 0.064 + (0.055 * (travel(side, t) - 0.4)) / 0.22, "#17b58170", 1);
        }
      }
      trail(arm, side, t, far);
    }
  }
  function draw(t, phase, notice, layout) {
    if (!W || !H) return;
    const far = layout === "far";
    const arms = [
      [-1, poses(-1, t, far)],
      [1, poses(1, t, far)],
    ];
    const ca = cos(studio.azimuth),
      sa = sin(studio.azimuth),
      cp = cos(studio.pitch),
      sp = sin(studio.pitch);
    const desktop = root.clientWidth >= 640;
    const start = streams.offsetWidth ? streams.offsetLeft + streams.offsetWidth : 0;
    const end = desktop ? panel.offsetLeft : root.clientWidth;
    const gap = end - start;
    K = desktop ? min(gap * 0.985, 433) * dpr : min(W * 0.749, H * 0.942);
    midX = (start + gap * (desktop ? 0.616 : 0.51)) * dpr;
    const evalmode = phase === "evaluation";
    // Keep the targets clear of the guide when the sidebar switches sections.
    const height = H / dpr;
    const anchor =
      phase === "setup"
        ? notice === "firstScore"
          ? min(563, height * 0.69)
          : min(400, height * 0.45)
        : evalmode
          ? min(213, height * 0.29)
          : min(phase === "running" ? 548 : 518, height * 0.69);
    midY = desktop ? dpr * min(anchor, (H / dpr) * 0.722) : H * 0.452;
    if (desktop && evalmode) K = min(K, 326 * dpr);
    if (desktop && phase === "setup" && notice === "skipped") midY = 370 * dpr;
    dist = K * studio.range;
    const x0 = 0.215,
      z0 = 0.238;
    viewSpace = [
      K * sa,
      K * ca,
      0,
      -K * sa * x0,
      K * sp * ca,
      -K * sp * sa,
      -K * cp,
      K * (z0 * cp - x0 * ca * sp),
      K * cp * ca,
      -K * cp * sa,
      K * sp,
      -K * (x0 * ca * cp + z0 * sp),
    ];
    project = (x, y, z) => {
      const m = viewSpace;
      const scale = dist / (dist - (m[8] * x + m[9] * y + m[10] * z + m[11]));
      return [midX + scale * (x * m[0] + y * m[1] + m[3]), midY + scale * (x * m[4] + y * m[5] + z * m[6] + m[7])];
    };
    depth.fill(-1e8);
    pixels.fill(0);
    ctx.clearRect(0, 0, W, H);
    workshop(arms, t, far, phase);
    for (const [, chain] of arms)
      for (let i = 0; i < meshes.length; i++) drawMesh(meshes[i], multiply(viewSpace, chain[i]), palette[i]);
    pen.putImageData(layer, 0, 0);
    ctx.drawImage(surface, 0, 0);
  }

  function resize() {
    const bounds = canvas.getBoundingClientRect();
    if (Math.round(bounds.width * dpr) !== W || Math.round(bounds.height * dpr) !== H) sizeScene();
  }
  return { studio, draw, resize };
}
