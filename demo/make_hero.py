#!/usr/bin/env python3
"""Render the start-screen animation: a goliath (gantry) crane over a ship
in a dry dock, holding a hull block, on a round platform in the dark; the
camera circles it once (the model turns right to left), like a 3D model
showcase. Smooth shading, rendered at 4/3 size and downsampled.

Pure NumPy + PIL, no GPU: the crane is built from boxes, beams and
cylinders, sampled as dense surface points and splatted with a depth
buffer; the ground is ray-cast per pixel; then a 4-level dither.

    make_hero.py            -> demo/assets/hero/frame_000.png ... (loop)
    make_hero.py --still    -> one frame, demo/assets/hero/still.png

Frames are a seamless loop (FRAMES at FPS). The demo window plays them
and falls back to still.png (or plain black) when they are missing.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parent / "assets" / "hero"
W, H = 1440, 960          # render size; saved at OUT_SIZE (anti-aliasing)
OUT_SIZE = (1080, 720)
FPS, FRAMES = 15, 270     # one turn in 18 s
PLATFORM_R = 78.0         # ground disc, fading out to black
FOV = 38.0
INK = np.array([242, 240, 234], float)
GREEN = np.array([118, 185, 0], float)
BG = np.array([0, 0, 0], float)
LEVELS = 6
# material colours (albedo, linear 0..1)
YELLOW = (1.0, 0.66, 0.10)      # crane structure
WHITE = (0.92, 0.93, 0.95)      # machinery house, walkways
STEEL = (0.55, 0.58, 0.62)      # rails, ladders, bogies
DARK = (0.22, 0.23, 0.26)
HULL_RED = (0.72, 0.14, 0.10)   # anti-fouling below the waterline
HULL_GREY = (0.46, 0.52, 0.62)  # topsides
BLOCK = (0.40, 0.52, 0.62)      # yard blocks
VEST = (1.0, 0.42, 0.04)
CONCRETE = (0.85, 0.82, 0.76)
LINE = (0.30, 0.75, 0.0)        # crane-front line on the ground
SKY_TOP = np.array([0.004, 0.008, 0.03])
SKY_LOW = np.array([0.10, 0.06, 0.10])   # dusk glow at the horizon
LIGHT = np.array([-0.62, 0.48, 0.62])
LIGHT /= np.linalg.norm(LIGHT)
rng = np.random.default_rng(7)

# crane geometry (m): x along the girder (span), y along the rails, z up
SPAN = 64.0               # leg centre to centre
LEG_H = 46.0              # top of legs
GIRDER_Z = 48.5           # girder centre height
GIRDER_L = 96.0
GIRDER_Y = 5.0            # the two box girders at y = +-GIRDER_Y
FRONT_Y = 21.0            # green crane-front line on the ground


# ---- point sampling -------------------------------------------------------
class Parts:
    def __init__(self):
        self.p, self.n, self.a, self.g = [], [], [], []
        self.color = WHITE          # set before adding a part

    def add(self, p, n, albedo, green=False, color=None):
        """albedo: brightness factor (scalar or per point) on self.color,
        or per-point colours (N, 3) via color."""
        self.p.append(p)
        self.n.append(n)
        if color is None:
            a = np.asarray(albedo, np.float32).reshape(-1, 1)
            color = np.broadcast_to(a * np.asarray(self.color, np.float32),
                                    (len(p), 3))
        self.a.append(np.asarray(color, np.float32))
        self.g.append(np.full(len(p), green, bool))

    def arrays(self):
        return (np.concatenate(self.p), np.concatenate(self.n),
                np.concatenate(self.a), np.concatenate(self.g))


DENSITY = [1.0]           # points per m^2 scale, set from the camera


def _count(area):
    k = area * DENSITY[0]
    return int(k) + (rng.random() < k - int(k))


def prism(parts, p0, p1, w, d, albedo, up=(0, 0, 1), ends=True,
          green=False):
    """Rectangular beam from p0 to p1, cross-section w x d."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    L = np.linalg.norm(axis)
    u = axis / L
    up = np.asarray(up, float)
    if abs(np.dot(up, u)) > 0.95:
        up = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    v = np.cross(up, u)
    v /= np.linalg.norm(v)
    t = np.cross(u, v)
    faces = [(v, w / 2, t, d), (-v, w / 2, t, d), (t, d / 2, v, w),
             (-t, d / 2, v, w)]
    for nrm, off, side, extent in faces:
        n = _count(L * extent)
        if n == 0:
            continue
        a = rng.random(n)[:, None] * L
        b = (rng.random(n)[:, None] - 0.5) * extent
        pts = p0 + u * a + nrm * off + side * b
        parts.add(pts, np.broadcast_to(nrm, pts.shape).copy(), albedo, green)
    if ends:
        for base, nrm in ((p0, -u), (p1, u)):
            n = _count(w * d)
            if n == 0:
                continue
            pts = base + v * ((rng.random(n)[:, None] - 0.5) * w) \
                + t * ((rng.random(n)[:, None] - 0.5) * d)
            parts.add(pts, np.broadcast_to(nrm, pts.shape).copy(), albedo,
                      green)


def box(parts, center, size, albedo, green=False):
    c, s = np.asarray(center, float), np.asarray(size, float)
    prism(parts, c - [s[0] / 2, 0, 0], c + [s[0] / 2, 0, 0], s[1], s[2],
          albedo, green=green)


def cylinder(parts, p0, p1, r, albedo, min_pts=2.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    L = np.linalg.norm(axis)
    u = axis / L
    v = np.cross([0, 0, 1.0], u) if abs(u[2]) < 0.9 else np.cross([1.0, 0, 0], u)
    v /= np.linalg.norm(v)
    t = np.cross(u, v)
    n = max(_count(2 * math.pi * r * L), int(L * min_pts))
    a = rng.random(n)[:, None] * L
    th = rng.random(n)[:, None] * 2 * math.pi
    nrm = v * np.cos(th) + t * np.sin(th)
    parts.add(p0 + u * a + nrm * r, nrm, albedo)


def railing(parts, p0, p1, h=1.1, post=2.0, albedo=0.9):
    """Walkway rail: top and mid rail plus posts (thin lines)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for z in (h, h / 2):
        cylinder(parts, p0 + [0, 0, z], p1 + [0, 0, z], 0.04, albedo, 6)
    L = np.linalg.norm(p1 - p0)
    for k in range(int(L / post) + 1):
        q = p0 + (p1 - p0) * (k * post / L)
        cylinder(parts, q, q + [0, 0, h], 0.04, albedo, 6)


# ---- the scene --------------------------------------------------------------
def static_crane(parts):
    hx = SPAN / 2
    parts.color = YELLOW
    # box girders with stiffener ribs and walkways
    for gy in (-GIRDER_Y, GIRDER_Y):
        parts.color = YELLOW
        prism(parts, (-GIRDER_L / 2, gy, GIRDER_Z), (GIRDER_L / 2, gy, GIRDER_Z),
              3.2, 5.0, 1.0)
        for x in np.arange(-GIRDER_L / 2 + 2, GIRDER_L / 2, 4.0):
            side = gy + np.sign(gy) * 1.65
            prism(parts, (x, side, GIRDER_Z - 2.4), (x, side, GIRDER_Z + 2.4),
                  0.25, 0.25, 0.55, ends=False)
        walk = gy + np.sign(gy) * 2.6
        parts.color = WHITE
        prism(parts, (-GIRDER_L / 2, walk, GIRDER_Z - 2.5),
              (GIRDER_L / 2, walk, GIRDER_Z - 2.5), 1.4, 0.15, 0.7)
        railing(parts, (-GIRDER_L / 2, walk + np.sign(gy) * 0.7, GIRDER_Z - 2.5),
                (GIRDER_L / 2, walk + np.sign(gy) * 0.7, GIRDER_Z - 2.5))
        parts.color = STEEL       # trolley rails on top
        prism(parts, (-GIRDER_L / 2, gy, GIRDER_Z + 2.6),
              (GIRDER_L / 2, gy, GIRDER_Z + 2.6), 0.4, 0.3, 1.0, ends=False)
    parts.color = YELLOW      # end ties between the girders
    for x in (-GIRDER_L / 2 + 1, GIRDER_L / 2 - 1):
        prism(parts, (x, -GIRDER_Y, GIRDER_Z), (x, GIRDER_Y, GIRDER_Z), 2.0, 4.0,
              0.9)
    # legs: rigid leg (x = -hx) as an A-frame, flexible leg (x = +hx) thinner
    for x, wl in ((-hx, 3.4), (hx, 2.4)):
        top = LEG_H - 1.0
        for sy in (-1, 1):
            base = np.array([x, sy * 14.0, 2.8])
            head = np.array([x, sy * (GIRDER_Y - 0.5), top])
            prism(parts, base, head, wl, wl * 1.25, 0.96, up=(1, 0, 0))
        # cross braces (portal) between the two columns
        for z in (12.0, 26.0, 38.0):
            f = (z - 2.8) / (top - 2.8)
            yy = 14.0 + (GIRDER_Y - 0.5 - 14.0) * f
            prism(parts, (x, -yy, z), (x, yy, z), 1.1, 1.4, 0.8)
        # leg head: a cross beam carrying the girders
        prism(parts, (x, -GIRDER_Y - 2.5, top + 1.2),
              (x, GIRDER_Y + 2.5, top + 1.2), 3.2, 2.6, 0.95)
        # sill beam and bogies on the rail
        prism(parts, (x, -17.0, 2.2), (x, 17.0, 2.2), 2.6, 2.4, 0.9)
        parts.color = DARK
        for by in (-15.5, -11.0, 11.0, 15.5):
            box(parts, (x, by, 0.9), (2.0, 3.6, 1.6), 0.6)
            for wy in (-1.0, 1.0):
                cylinder(parts, (x - 1.05, by + wy, 0.5),
                         (x + 1.05, by + wy, 0.5), 0.5, 0.45)
        parts.color = YELLOW
    parts.color = STEEL       # stair tower beside the rigid leg
    sx, sy = -hx - 4.5, -16.0
    for z in np.arange(0, LEG_H - 2, 3.0):
        prism(parts, (sx - 1.5, sy - 1.5, z), (sx + 1.5, sy - 1.5, z), 0.1, 0.12,
              0.7, ends=False)
        prism(parts, (sx - 1.5, sy + 1.5, z), (sx + 1.5, sy + 1.5, z), 0.1, 0.12,
              0.7, ends=False)
        prism(parts, (sx - 1.5, sy - 1.5, z), (sx + 1.5, sy + 1.5, z + 3.0),
              0.08, 0.08, 0.6, ends=False)
    for cx in (-1.5, 1.5):
        for cy in (-1.5, 1.5):
            cylinder(parts, (sx + cx, sy + cy, 0), (sx + cx, sy + cy, LEG_H - 2),
                     0.12, 0.75, 4)
    # rails on the ground (light strips)
    for x in (-hx, hx):
        for off in (-0.7, 0.7):
            prism(parts, (x + off, -120, 0.08), (x + off, 60, 0.08), 0.18, 0.16,
                  0.85, ends=False)


def ship(parts):
    """Hull under construction along y, open at the top, on keel blocks."""
    half_w, depth, z0 = 13.0, 13.0, 1.4
    y0, y1 = -46.0, 8.0
    L = y1 - y0
    p = 7.0
    # cross-section points spread evenly along the outline (arc length)
    tt = np.linspace(math.pi, 2 * math.pi, 4001)
    cc, ss = np.cos(tt), np.sin(tt)
    ox = half_w * np.sign(cc) * np.abs(cc) ** (2 / p)
    oz = depth * np.sign(ss) * np.abs(ss) ** (2 / p)
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ox), np.diff(oz)))])
    n = _count(L * arc[-1] * 2.5)
    th = np.interp(rng.uniform(0, arc[-1], n), arc, tt)
    yy = rng.uniform(y0, y1, n)
    c, s = np.cos(th), np.sin(th)
    x = half_w * np.sign(c) * np.abs(c) ** (2 / p)
    z = z0 + depth + depth * np.sign(s) * np.abs(s) ** (2 / p)
    nx = np.sign(c) * np.abs(c) ** (1 - 2 / p) / half_w
    nz = np.sign(s) * np.abs(s) ** (1 - 2 / p) / depth
    nrm = np.stack([nx, np.zeros(n), nz], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    # weld seams: a faint darker band every 12 m (block joints)
    seam = np.where(np.abs(((yy - y0) % 12.0) - 6.0) > 5.85, 0.6, 1.0)
    col = np.where((z < z0 + 6.0)[:, None], HULL_RED, HULL_GREY) \
        * seam[:, None]
    parts.add(np.stack([x, yy, z], 1), nrm, 1.0, color=col)
    parts.color = HULL_GREY
    # end bulkheads: even points inside the cross-section
    for ye, ny in ((y1, 1.0), (y0, -1.0)):
        m = _count(4 * half_w * depth * 4.0)
        x = rng.uniform(-half_w, half_w, m)
        u = rng.uniform(-1, 0, m)
        keep = np.abs(x / half_w) ** p + np.abs(u) ** p <= 1
        x, z = x[keep], z0 + depth + depth * u[keep]
        parts.add(np.stack([x, np.full(len(x), ye), z], 1),
                  np.tile([0, ny, 0], (len(x), 1)), 0.42)
    # frames (ribs) visible inside the open end and deck edge
    parts.color = WHITE
    for xx in (-half_w + 0.3, half_w - 0.3):
        prism(parts, (xx, y0, z0 + depth - 0.2),
              (xx, y1, z0 + depth - 0.2), 0.6, 0.4, 0.9, ends=False)
    parts.color = DARK
    for y in np.arange(y0 + 6, y1, 6.0):
        for kb in (-6.0, 0.0, 6.0):
            box(parts, (kb, y, 0.7), (1.6, 1.6, 1.4), 0.45)


def yard(parts):
    """Blocks waiting on the ground, a forklift-ish cart and a worker near
    the front line."""
    parts.color = BLOCK
    for (x, y, sx, sy, sz) in ((-52, -22, 12, 9, 7), (-50, -40, 10, 10, 9),
                                (50, 26, 14, 10, 6), (48, 44, 9, 8, 8)):
        box(parts, (x, y, sz / 2), (sx, sy, sz), 0.55)
        for k in np.linspace(-sx / 2 + 1, sx / 2 - 1, 5):
            prism(parts, (x + k, y - sy / 2 - 0.05, 0.3),
                  (x + k, y - sy / 2 - 0.05, sz - 0.3), 0.15, 0.15, 0.3,
                  ends=False)


def worker(parts, x, y):
    parts.color = DARK
    cylinder(parts, (x - 0.12, y, 0), (x - 0.12, y, 0.9), 0.11, 0.9, 30)
    cylinder(parts, (x + 0.12, y, 0), (x + 0.12, y, 0.9), 0.11, 0.9, 30)
    parts.color = VEST
    box(parts, (x, y, 1.25), (0.5, 0.3, 0.7), 1.0)
    parts.color = WHITE
    cylinder(parts, (x, y, 1.62), (x, y, 1.85), 0.13, 1.0, 30)


def trolley(parts, tx):
    """Upper trolley with its machinery house, on top of the girders."""
    z = GIRDER_Z + 2.9
    parts.color = YELLOW
    box(parts, (tx, 0, z + 1.4), (11.0, 14.0, 2.8), 0.95)
    parts.color = WHITE
    box(parts, (tx - 1.5, 0, z + 4.6), (7.0, 9.0, 3.6), 1.0)
    for k in np.linspace(-3.0, 1.5, 6):
        prism(parts, (tx + k - 1.5, -4.55, z + 3.2), (tx + k - 1.5, -4.55, z + 6.2),
              0.12, 0.12, 0.5, ends=False)
    railing(parts, (tx - 5.5, -7.0, z + 2.8), (tx + 5.5, -7.0, z + 2.8), 1.0, 1.4)
    parts.color = DARK
    for wx in (-4.5, 4.5):
        for gy in (-GIRDER_Y, GIRDER_Y):
            cylinder(parts, (tx + wx, gy - 0.6, z + 0.2),
                     (tx + wx, gy + 0.6, z + 0.2), 0.45, 0.5)


def load(parts, tx, hook_z, swing):
    """Ropes, hook beam and a hull block, lowered from the trolley."""
    top = GIRDER_Z + 2.0
    lx, ly = tx + swing, 0.0
    parts.color = STEEL
    for dx in (-2.2, 2.2):
        for dy in (-1.2, 1.2):
            cylinder(parts, (tx + dx, ly + dy, top),
                     (lx + dx * 0.6, ly + dy * 0.6, hook_z + 2.0), 0.07, 0.9, 10)
    prism(parts, (lx - 9.0, ly, hook_z + 1.2), (lx + 9.0, ly, hook_z + 1.2),
          1.2, 1.4, 0.9)                      # spreader beam
    parts.color = YELLOW
    for dx in (-8.0, 8.0):
        for dy in (-5.0, 5.0):
            cylinder(parts, (lx + dx, ly, hook_z + 0.6),
                     (lx + dx, ly + dy, hook_z - 3.0), 0.05, 0.8, 10)
    bz = hook_z - 3.0
    parts.color = HULL_GREY
    # the block: a hull section (curved bottom, open top), 20 x 10 x 7
    hw, d, p = 9.0, 7.0, 6.0
    n = _count(10 * 2 * (hw + d))
    th = rng.uniform(math.pi, 2 * math.pi, n)
    yy = rng.uniform(-5, 5, n)
    c, s = np.cos(th), np.sin(th)
    x = lx + hw * np.sign(c) * np.abs(c) ** (2 / p)
    z = bz + d * np.sign(s) * np.abs(s) ** (2 / p)
    nx = np.sign(c) * np.abs(c) ** (1 - 2 / p) / hw
    nz = np.sign(s) * np.abs(s) ** (1 - 2 / p) / d
    nrm = np.stack([nx, np.zeros(n), nz], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    parts.add(np.stack([x, yy + ly, z], 1), nrm, 0.78)
    for face in (-5.0, 5.0):
        n = _count(2 * hw * d * 3.0)
        th = rng.uniform(math.pi, 2 * math.pi, n)
        r = np.sqrt(rng.random(n))
        c, s = np.cos(th), np.sin(th)
        x = lx + r * hw * np.sign(c) * np.abs(c) ** (2 / p)
        z = bz + r * d * np.sign(s) * np.abs(s) ** (2 / p)
        parts.add(np.stack([x, np.full(n, ly + face), z], 1),
                  np.tile([0, np.sign(face), 0], (n, 1)), 0.5)
    for k in np.linspace(-4, 4, 5):           # internal frames
        prism(parts, (lx - hw + 0.4, ly + k, bz - 0.2),
              (lx + hw - 0.4, ly + k, bz - 0.2), 0.2, 0.3, 0.95, ends=False)


# ---- camera & raster --------------------------------------------------------
def camera(t):
    """Seamless loop over t in [0, 1)."""
    # camera goes round clockwise seen from above: the model turns from
    # right to left on screen
    yaw = math.radians(-34) - 2 * math.pi * t
    dist = 172.0
    eye = np.array([math.sin(yaw) * dist, math.cos(yaw) * dist, 30.0])
    target = np.array([0.0, -4.0, 20.0])
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    focal = (H / 2) / math.tan(math.radians(FOV) / 2)
    return eye, f, r, u, focal


def project(P, cam):
    eye, f, r, u, focal = cam
    d = P - eye
    z = d @ f
    x = d @ r
    y = d @ u
    ok = z > 1.0
    sx = W / 2 + focal * x / np.where(ok, z, 1)
    sy = H / 2 - focal * y / np.where(ok, z, 1)
    return sx, sy, z, ok


def ground(cam, t):
    eye, f, r, u, focal = cam
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dirs = (f[None, None] + r[None, None] * ((jj - W / 2) / focal)[..., None]
            - u[None, None] * ((ii - H / 2) / focal)[..., None])
    hit = dirs[..., 2] < -1e-4
    s = np.where(hit, -eye[2] / np.where(hit, dirs[..., 2], -1), np.inf)
    gx = eye[0] + dirs[..., 0] * s
    gy = eye[1] + dirs[..., 1] * s
    depth = np.where(hit, s, np.inf)       # along f: dirs have f-component 1
    # concrete with 10 m joints, darker dock floor under the ship
    tone = np.full((H, W), 0.20)
    joint = (np.abs((gx + 5) % 10 - 5) > 4.93) | (np.abs((gy + 5) % 10 - 5) > 4.93)
    tone = np.where(joint, 0.09, tone)
    dock = (np.abs(gx) < 18) & (gy < 8)
    tone = np.where(dock, 0.11, tone)
    tone *= 0.62 + 0.38 * LIGHT[2]
    rr = np.sqrt(gx ** 2 + gy ** 2)
    tone *= np.clip((PLATFORM_R - rr) / 30.0, 0, 1) ** 1.5
    green = (np.abs(gy - FRONT_Y) < 0.9) & (np.abs(gx) < SPAN / 2 + 8) \
        & (((gx + 200) % 4.0) < 2.6)
    rgb = tone[..., None] * np.array(CONCRETE)
    rgb = np.where(green[..., None], np.array(LINE), rgb)
    el = dirs[..., 2] / np.linalg.norm(dirs, axis=-1)
    return depth, rgb, green, el


def render(t, base, still=False):
    cam = camera(t)
    eye = cam[0]
    P, N, A, G = base

    gdepth, gtone, ggreen, gel = ground(cam, t)
    sx, sy, z, ok = project(P, cam)
    ix, iy = sx.astype(np.int64), sy.astype(np.int64)
    ok &= (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix, iy, z, P, N, A, G = ix[ok], iy[ok], z[ok], P[ok], N[ok], A[ok], G[ok]
    idx = iy * W + ix
    order = np.argsort(z, kind="stable")
    uniq, first = np.unique(idx[order], return_index=True)
    win = order[first]
    view = P[win] - eye
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    nrm = N[win]
    flip = np.sum(nrm * view, 1) > 0      # light the face we see
    nrm = np.where(flip[:, None], -nrm, nrm)
    ndl = np.clip(nrm @ LIGHT, 0, None)
    half = LIGHT - view
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    spec = np.clip(np.sum(nrm * half, 1), 0, None) ** 24
    lum = A[win] * (0.10 + 0.95 * ndl)[:, None] \
        + (0.25 * spec * (ndl > 0))[:, None]

    depth = gdepth.ravel().copy()
    tone = gtone.reshape(-1, 3).copy()
    green = ggreen.ravel().copy()
    front = z[win] < depth[uniq]
    sel = uniq[front]
    depth[sel] = z[win][front]
    tone[sel] = lum[front]
    green[sel] = G[win][front]

    # crane shadow on the ground: project points along the light to z = 0
    cast = P[::3]
    sp = cast - LIGHT[None] * (cast[:, 2] / LIGHT[2])[:, None]
    ssx, ssy, sz, sok = project(sp, cam)
    jx, jy = ssx.astype(np.int64), ssy.astype(np.int64)
    sok &= (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H) & (cast[:, 2] > 0.3)
    sidx = jy[sok] * W + jx[sok]
    gd = gdepth.ravel()
    on_ground = np.abs(depth[sidx] - gd[sidx]) < 1e-6
    shadow = np.zeros(W * H, bool)
    shadow[sidx[on_ground]] = True
    sh = shadow.reshape(H, W)
    sh = sh | np.roll(sh, 1, 0) | np.roll(sh, 1, 1)   # close 1 px gaps
    tone = np.where((sh.ravel() & np.isfinite(gd) & (depth == gd))[:, None],
                    tone * 0.35, tone)

    # fill single-pixel holes in surfaces with the nearer neighbour
    D = depth.reshape(H, W)
    T = tone.reshape(H, W, 3)
    Gm = green.reshape(H, W)
    for ax in (0, 1):
        for s in (1, -1):
            nd = np.roll(D, s, ax)
            od = np.roll(D, -s, ax)
            hole = (nd < D * 0.97) & (od < D * 0.97)
            T = np.where(hole[..., None], np.roll(T, s, ax), T)
            Gm = np.where(hole, np.roll(Gm, s, ax), Gm)
            D = np.where(hole, nd, D)

    # black background
    T = np.where(np.isfinite(D)[..., None], T, 0.0)
    return T, Gm


def finish(T, Gm):
    """Tone map, then downsample to OUT_SIZE (smooth edges)."""
    L = 1.0 - np.exp(-np.clip(T, 0, None) * 3.0)
    L = np.clip(L, 0, 1) ** 0.9
    img = Image.fromarray((L * 255).astype(np.uint8))
    img = img.filter(ImageFilter.MedianFilter(3))   # stray-point speckle
    return img.resize(OUT_SIZE, Image.LANCZOS)


NOISE = rng.random((H, W))
STARS = rng.random((H, W))


def build_static():
    eye = camera(0)[0]
    focal = (H / 2) / math.tan(math.radians(FOV) / 2)
    dist = np.linalg.norm(eye - np.array([0, 0, 25.0]))
    DENSITY[0] = 4.0 / (dist / focal) ** 2       # ~4 points per pixel
    parts = Parts()
    static_crane(parts)
    ship(parts)
    yard(parts)
    trolley(parts, -6.0)
    load(parts, -6.0, 27.0, 0.0)
    worker(parts, -8.0, FRONT_Y + 6.0)
    worker(parts, -6.9, FRONT_Y + 7.4)
    return parts.arrays()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--frames", type=int, default=FRAMES)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = build_static()
    print(f"static points: {len(base[0]):,} ({time.time() - t0:.1f} s)")
    if args.still:
        T, Gm = render(0.0, base)
        finish(T, Gm).save(OUT / "still.jpg", quality=88)
        print(OUT / "still.jpg", f"{time.time() - t0:.1f} s")
        return
    for old in OUT.glob("frame_*"):
        old.unlink()
    for k in range(args.frames):
        T, Gm = render(k / args.frames, base)
        img = finish(T, Gm)
        img.save(OUT / f"frame_{k:03d}.jpg", quality=88)
        if k == 0:
            img.save(OUT / "still.jpg", quality=88)
        print(f"\rframe {k + 1}/{args.frames}", end="", file=sys.stderr)
    print(f"\n{args.frames} frames in {time.time() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
