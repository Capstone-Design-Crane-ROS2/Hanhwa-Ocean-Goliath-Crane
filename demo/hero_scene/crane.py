"""Shipyard goliath (gantry) crane, 900 t class, as triangle meshes.

build() -> list[Part]  (see CONTRACT.md; dimensions from layout.py)

Twin box main girders with stiffener ribs and tapered overhangs, a rigid
leg (tapered box columns, tie and A-brace) at RIGID_LEG_X and a flexible
leg (slender columns, pinned heads) at FLEX_LEG_X, sill beams on wheel
bogie groups, rails, an upper trolley with a machinery house, hoist drums
and two hook blocks, a lower trolley, an operator cabin, walkways,
handrails, a stair tower, ladders, lamps, aviation lights, a festoon
cable system and a cable reel.  No lettering or logos.
"""
import math
import time

import numpy as np

from . import layout as L
from .geom import (Group, Part, _BOX_FACES, _quads, beam, box, extrude,
                   flatten, frame, lattice, merge, railing, tube)

# ---- main dimensions -------------------------------------------------------
GB, GT = L.GIRDER_BOTTOM_Z, L.GIRDER_TOP_Z
HG = GT - GB
XE = L.GIRDER_LENGTH / 2           # girder end |x|
XR, XF = L.RIGID_LEG_X, L.FLEX_LEG_X
GW = 4.5                           # width (y) of each box girder
YI = 7.5                           # inner faces: rope gap |y| < YI
YC = YI + GW / 2                   # girder centre lines |y|
YO = YI + GW                       # outer faces
TAPER = 8.0                        # tapered underside at the girder ends
Z_END = GB + 0.35 * HG             # underside height at the very ends
TOP = GT + 0.02                    # top of the deck plate
SILL_Z0, SILL_Z1 = 3.4, 6.0        # sill beam underside / top
FOOT_Y = L.LEG_FOOT_Y - 3.0        # column centre |y| at the sill
RAIL_TOP = 0.2
WHEEL_R = 0.5
RIG_TOP = 60.0                     # rigid columns end under the leg head
FLX_TOP = 58.3                     # flexible columns end under the hinge
FLX_PIN = 59.9                     # flexible leg hinge pin height
LEG_HEAD_FLX = 61.5
RAIL_Y = 150.0                     # crane rails run y in [-RAIL_Y, RAIL_Y]

Y, W, SD, ST, GA = ("paint_yellow", "paint_white", "steel_dark", "steel",
                    "galvanized")


# ---- local helpers -----------------------------------------------------------
def orient(p):
    """Flip a closed mesh whose signed volume is negative (normals inward)."""
    V, F = p.V, p.F
    vol = np.einsum("ij,ij->i", V[F[:, 0]],
                    np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    if vol < 0:
        p.F = F[:, ::-1].copy()
    return p


def bx(x0, x1, y0, y1, z0, z1, mat, name="box"):
    """Axis-aligned box from extents (any order)."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    return box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
               (x1 - x0, y1 - y0, z1 - z0), mat, name)


def hexa(c8, mat, name="hexa"):
    """Hexahedron from 8 corners indexed ix*4 + iy*2 + iz (like geom.box)."""
    return orient(_quads(np.asarray(c8, float), _BOX_FACES, name, mat))


def frustum(c0, s0, c1, s1, mat, name="frustum"):
    """Horizontal rectangle c0 (centre xyz), s0 (sx, sy) at the bottom to
    rectangle c1, s1 at the top: tapered / leaning box columns."""
    C = []
    for ix in (-1, 1):
        for iy in (-1, 1):
            for iz in (0, 1):
                c, s = (c0, s0) if iz == 0 else (c1, s1)
                C.append((c[0] + ix * s[0] / 2, c[1] + iy * s[1] / 2, c[2]))
    return hexa(C, mat, name)


def prism_y(poly_xz, y0, y1, mat, name="prism"):
    """Convex polygon in the world (x, z) plane swept along y."""
    y0, y1 = sorted((y0, y1))       # sweep +y: extrude's side axis is -x
    P = np.array([(-x, z) for x, z in poly_xz], float)
    return orient(extrude(P, (0, y0, 0), (0, y1, 0), mat, name))


def prism_x(poly_yz, x0, x1, mat, name="prism"):
    """Convex polygon in the world (y, z) plane swept along x."""
    x0, x1 = sorted((x0, x1))       # sweep +x: side axis is +y
    return orient(extrude(np.asarray(poly_yz, float), (x0, 0, 0), (x1, 0, 0),
                          mat, name))


def arc_poly(cx, cz, r, a0, a1, n=12):
    a = np.radians(np.linspace(a0, a1, n))
    return [(cx + r * math.cos(t), cz + r * math.sin(t)) for t in a]


def sweep(pts, r, mat, seg=12, caps=True, name="sweep", smooth=True):
    """Tube of radius r (scalar or per point) along a polyline."""
    P = np.asarray(pts, float)
    K = len(P)
    R = np.broadcast_to(np.asarray(r, float), (K,))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    _, n, _ = frame(T[0])
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    rings, s_len = [], np.concatenate(
        [[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for k in range(K):
        t = T[k]
        n = n - np.dot(n, t) * t
        n /= np.linalg.norm(n)
        b = np.cross(t, n)
        rings.append(P[k] + R[k] * (np.cos(a)[:, None] * n
                                    + np.sin(a)[:, None] * b))
    V = np.concatenate(rings)
    F = []
    for k in range(K - 1):
        o = k * seg
        for i in range(seg):
            j = (i + 1) % seg
            F += [(o + i, o + j, o + seg + j), (o + i, o + seg + j, o + seg + i)]
    UV = np.stack([np.tile(a, K) * np.repeat(R, seg), np.repeat(s_len, seg)], 1)
    out = [Part(name, V, np.array(F, np.int64), mat, UV, smooth)]
    if caps:
        cp = []
        for k, sgn in ((0, -1), (K - 1, 1)):
            ring = rings[k]
            Vc = np.concatenate([[P[k]], ring])
            Fc = [(0, 1 + (i + 1) % seg, 1 + i) if sgn < 0 else
                  (0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
            cp.append(Part(name, Vc, np.array(Fc, np.int64), mat,
                           np.stack([Vc[:, 0] + Vc[:, 1], Vc[:, 2]], 1)))
        out.append(merge(cp, name, mat))
    return out


def disc_tube(c, axis, r, t, mat, seg=32, name="disc"):
    """Short closed cylinder (flange, sheave, wheel) centred at c."""
    c = np.asarray(c, float)
    d = np.asarray(axis, float)
    d = d / np.linalg.norm(d) * t / 2
    return tube(c - d, c + d, r, mat, name, seg=seg)


class Crane:
    def __init__(self):
        self.g = Group()        # structure, machinery
        self.lamp = Group()     # floodlight faces (emissive)
        self.avi = Group()      # aviation obstruction lights (emissive, red)
        self.rope = Group()     # hoist wire ropes
        self.glass = Group()
        self.rail = Group()     # crane rails + cable trough on the ground

    def add(self, *ps):
        for p in ps:
            self.g.add(p)

    # ---- small furniture -------------------------------------------------
    def flood(self, pos, d, size=(0.7, 0.5)):
        """Floodlight: dark housing with an emissive face looking along d."""
        p = np.asarray(pos, float)
        d = np.asarray(d, float)
        d /= np.linalg.norm(d)
        up = (1, 0, 0) if abs(d[2]) > 0.9 else (0, 0, 1)
        self.add(beam(p - d * 0.38, p, size[0], size[1], SD, "lamp_housing",
                      up=up))
        self.lamp.add(beam(p, p + d * 0.03, size[0] * 0.82, size[1] * 0.74,
                           "lamp", "floodlight", up=up))
        self.lamp_pos.append((tuple(np.round(p, 2)), tuple(np.round(d, 2))))

    def aviation(self, base, h=1.2):
        b = np.asarray(base, float)
        self.add(tube(b, b + (0, 0, h), 0.05, GA, seg=8))
        self.add(disc_tube(b + (0, 0, h + 0.04), (0, 0, 1), 0.16, 0.08, SD,
                           seg=12))
        self.avi.add(tube(b + (0, 0, h + 0.08), b + (0, 0, h + 0.36), 0.12,
                          "lamp", "aviation_light", seg=12))
        self.avi_pos.append(tuple(np.round(b + (0, 0, h + 0.22), 2)))

    def rail_run(self, p0, p1, h=1.1):
        self.add(railing(p0, p1, GA, h=h, post=1.8, r=0.035))
        # toe board
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        if abs(p1[2] - p0[2]) < 1e-6:
            self.add(beam(p0 + (0, 0, 0.075), p1 + (0, 0, 0.075), 0.012, 0.15,
                          GA, "toe"))

    def grating(self, x0, x1, y0, y1, z, t=0.05):
        self.add(bx(x0, x1, y0, y1, z - t, z, GA, "grating"))

    def ladder(self, p0, p1, out, cage=True, w=0.5):
        """Rung ladder p0 -> p1 (stile centre line), cage on the side out."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        out = np.asarray(out, float)
        out /= np.linalg.norm(out)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        lat = np.cross(u, out)
        lat /= np.linalg.norm(lat)
        Ln = np.linalg.norm(p1 - p0)
        for s in (-1, 1):
            o = lat * s * w / 2
            self.add(beam(p0 + o, p1 + o, 0.07, 0.012, GA, "stile",
                          up=tuple(out)))
        for k in range(1, int(Ln / 0.3)):
            q = p0 + u * k * 0.3
            self.add(tube(q - lat * w / 2, q + lat * w / 2, 0.016, GA,
                          seg=5, caps=False))
        if not cage:
            return
        rc = 0.38
        hoops = []
        for k in range(int(2.4 / 0.9) + 1, int(Ln / 0.9)):
            q = p0 + u * k * 0.9 + out * rc
            ang = np.linspace(-math.pi / 2 - 0.25, math.pi / 2 + 0.25, 9)
            pts = [q + rc * (math.cos(t) * out + math.sin(t) * lat)
                   for t in ang]
            hoops.append(sweep(pts, 0.014, GA, seg=4, caps=False))
        self.add(hoops)
        k0 = 2.4
        for t in np.linspace(-1.1, 1.1, 5):
            q0 = p0 + u * k0 + out * rc + rc * (math.cos(t) * out
                                                 + math.sin(t) * lat)
            q1 = p1 + out * rc + rc * (math.cos(t) * out + math.sin(t) * lat)
            self.add(beam(q0, q1, 0.05, 0.01, GA, "cage", up=tuple(out)))

    def louvre(self, c, n, w, h):
        """Louvre panel on a wall: c centre on the wall surface, n outward
        normal (axis aligned, horizontal), w width, h height."""
        c, n = np.asarray(c, float), np.asarray(n, float)
        side = np.cross((0, 0, 1), n)
        self.add(_plate(c + n * 0.03, n, side, w, h, 0.06, SD))
        # frame
        for s in (-1, 1):
            self.add(_plate(c + n * 0.08 + side * s * (w / 2 - 0.04), n, side,
                            0.08, h, 0.1, W))
            self.add(_plate(c + n * 0.08 + (0, 0, s * (h / 2 - 0.04)), n,
                            side, w, 0.08, 0.1, W))
        k = int(h / 0.28)
        tilt = math.radians(40)
        upv = np.array([0, 0, 1.0]) * math.cos(tilt) + n * math.sin(tilt)
        for i in range(k):
            z = -h / 2 + (i + 0.5) * h / k
            q = c + n * 0.1 + (0, 0, z)
            self.add(beam(q - side * (w / 2 - 0.08), q + side * (w / 2 - 0.08),
                          0.2, 0.025, W, "slat", up=tuple(upv)))

    def door(self, c, n, w=1.0, h=2.1, glass=True):
        """c = bottom centre on the wall, n outward normal."""
        c, n = np.asarray(c, float), np.asarray(n, float)
        side = np.cross((0, 0, 1), n)
        self.add(_plate(c + n * 0.02 + (0, 0, h / 2 + 0.05), n, side,
                        w + 0.16, h + 0.1, 0.04, SD))
        self.add(_plate(c + n * 0.05 + (0, 0, h / 2), n, side, w, h, 0.05, W))
        self.add(_plate(c + n * 0.09 + side * w * 0.36 + (0, 0, h * 0.48), n,
                        side, 0.05, 0.22, 0.05, ST))
        if glass:
            self.glass.add(_plate(c + n * 0.08 + (0, 0, h * 0.78), n, side,
                                  w * 0.45, h * 0.22, 0.03, "glass"))

    def ribs(self, x0, x1, y0, y1, z0, z1, step=0.8):
        """Vertical siding ribs on the four walls of an axis-aligned house."""
        for x in np.arange(x0 + step / 2, x1 - 0.1, step):
            for yf, s in ((y0, -1), (y1, 1)):
                self.add(bx(x - 0.05, x + 0.05, yf, yf + s * 0.05, z0, z1, W))
        for y in np.arange(y0 + step / 2, y1 - 0.1, step):
            for xf, s in ((x0, -1), (x1, 1)):
                self.add(bx(xf, xf + s * 0.05, y - 0.05, y + 0.05, z0, z1, W))


def _plate(c, n, side, w, h, t, mat):
    """Wall-parallel plate: centre c, normal n, width w along side, height h
    along z, thickness t along n."""
    c = np.asarray(c, float)
    n = np.asarray(n, float)
    side = np.asarray(side, float)
    R = np.stack([n, side, np.cross(n, side)], 1)
    return orient(box(c, (t, w, h), mat, "plate", R))


# ---- main girders --------------------------------------------------------------
def zbot(x):
    t = max(0.0, abs(x) - (XE - TAPER)) / TAPER
    return GB + (Z_END - GB) * t


def girders(C):
    poly = [(-XE, Z_END), (-XE + TAPER, GB), (XE - TAPER, GB), (XE, Z_END),
            (XE, GT), (-XE, GT)]
    for s in (-1, 1):
        y0, y1 = sorted((s * YI, s * YO))
        C.add(prism_y(poly, y0, y1, Y, "girder"))
        # deck plate and bottom flange lips (shadow lines)
        C.add(bx(-XE - 0.06, XE + 0.06, y0 - 0.12, y1 + 0.12, GT - 0.12, TOP, Y))
        C.add(bx(-XE + TAPER, XE - TAPER, y0 - 0.1, y1 + 0.1, GB - 0.03,
                 GB + 0.1, Y))
        for xs in (-1, 1):   # sloped bottom lips at the tapered ends
            a = (xs * (XE - TAPER), GB - 0.03)
            b = (xs * XE, Z_END - 0.03)
            d = np.array([b[0] - a[0], 0, b[1] - a[1]])
            for yy in ((y0 - 0.1, y1 + 0.1),):
                C.add(beam((a[0], (yy[0] + yy[1]) / 2, a[1] + 0.06),
                           (b[0], (yy[0] + yy[1]) / 2, b[1] + 0.06),
                           yy[1] - yy[0], 0.13, Y))
        # vertical web stiffeners, both faces
        for x in np.arange(-XE + 1.5, XE - 1.0, 2.5):
            zb = zbot(abs(x) + 0.06) + 0.1
            for yf, d in ((y0, -1), (y1, 1)):
                C.add(bx(x - 0.07, x + 0.07, yf, yf + d * 0.1, zb, GT - 0.12, Y))
        # longitudinal stiffeners
        for z in (GB + 0.62 * HG,):
            for yf, d in ((y0, -1), (y1, 1)):
                C.add(bx(-XE + 0.3, XE - 0.3, yf, yf + d * 0.08, z - 0.06,
                         z + 0.06, Y))
        # end plates (slightly proud)
        for xs in (-1, 1):
            C.add(bx(xs * XE, xs * (XE + 0.04), y0 - 0.05, y1 + 0.05,
                     Z_END - 0.03, TOP, Y))
    # cross ties over the legs and at the girder ends
    C.add(bx(XR - 3.0, XR + 3.0, -YI, YI, GB, GT, Y))
    C.add(bx(XF - 2.0, XF + 2.0, -YI, YI, GB + 1.0, GT, Y))
    for xs in (-1, 1):
        x = xs * (XE - 1.4)
        C.add(bx(x - 1.2, x + 1.2, -YI, YI, zbot(x) + 0.6, GT, Y))
    # stiffener ribs on the cross ties
    for x0, hw in ((XR, 3.0), (XF, 2.0)):
        for xs in (-1, 1):
            for y in np.arange(-YI + 1.5, YI - 1.0, 2.5):
                C.add(bx(x0 + xs * hw, x0 + xs * (hw + 0.1), y - 0.07, y + 0.07,
                         GB + (1.0 if x0 == XF else 0.0) + 0.1, GT - 0.1, Y))


def girder_top(C):
    # trolley rails (two per girder, over the webs)
    for s in (-1, 1):
        for yr in (YC - 1.5, YC + 1.5):
            y = s * yr
            C.add(bx(-57.0, 57.0, y - 0.1, y + 0.1, TOP, TOP + 0.04, ST))
            C.add(bx(-57.0, 57.0, y - 0.06, y + 0.06, TOP + 0.04, TOP + 0.18,
                     "rail"))
        # trolley end stops with buffers
        for xs in (-1, 1):
            x = xs * 57.6
            C.add(bx(x - 0.5, x + 0.5, s * (YC - 2.1), s * (YC + 2.1), TOP,
                     TOP + 1.2, Y))
            C.add(bx(x - xs * 0.5, x - xs * 0.53, s * (YC - 2.1),
                     s * (YC + 2.1), TOP + 0.1, TOP + 1.1, "safety_stripe"))
            for yr in (YC - 1.5, YC + 1.5):
                C.add(tube((x - xs * 0.5, s * yr, TOP + 0.6),
                           (x - xs * 1.0, s * yr, TOP + 0.6), 0.22, "rubber",
                           seg=12))
        # walkway grating between the rails
        C.grating(-60.4, XE - 0.3, s * (YC - 1.15), s * (YC + 1.15), TOP + 0.05)
        # handrails on both edges of the deck
        for ye in (YO - 0.07, YI + 0.07):
            y = s * ye
            for xa, xb in ((-60.4, -58.4), (-56.8, 56.8), (58.4, XE - 0.1)):
                C.rail_run((xa, y, TOP), (xb, y, TOP))
        C.rail_run((XE - 0.1, s * (YI + 0.07), TOP), (XE - 0.1, s * (YO - 0.07),
                                                       TOP))
        # side catwalk on the outer face, low on the girder
        zc = GB + 1.0
        yw0, yw1 = s * (YO + 0.12), s * (YO + 1.25)
        C.grating(-66.0, 66.0, yw0, yw1, zc, 0.04)
        C.add(bx(-66.0, 66.0, yw1, yw1 + s * 0.012, zc - 0.04, zc + 0.12, GA))
        for x in np.arange(-66.0, 66.1, 3.0):
            zb = max(zbot(x) + 0.3, zc - 1.0)
            C.add(beam((x, s * (YO + 0.06), zb), (x, yw1, zc - 0.06), 0.1,
                       0.12, Y))
            C.add(bx(x - 0.05, x + 0.05, s * YO, yw1, zc - 0.16, zc - 0.04, Y))
        C.rail_run((-66.0, s * (YO + 1.2), zc), (66.0, s * (YO + 1.2), zc))
        for xs in (-1, 1):
            C.rail_run((xs * 66.0, s * (YO + 0.15), zc),
                       (xs * 66.0, s * (YO + 1.2), zc))
    # cross walkways over the rope gap near the legs
    for x in (XR + 3.6, XF - 2.6):
        C.grating(x - 0.6, x + 0.6, -YI - 0.1, YI + 0.1, TOP + 0.05)
        for xs in (-1, 1):
            C.rail_run((x + xs * 0.6, -YI, TOP + 0.05), (x + xs * 0.6, YI,
                                                         TOP + 0.05))
    # festoon cable system for the upper trolley (+y outer face, high)
    s = 1
    yf = YO + 0.55
    zt = GT - 0.9
    for x in np.arange(L.HOOK_X + 6.0, 62.0, 4.0):
        C.add(bx(x - 0.06, x + 0.06, YO, yf + 0.1, zt + 0.12, zt + 0.32, Y))
    C.add(bx(L.HOOK_X + 6.0, 62.0, yf - 0.06, yf + 0.06, zt, zt + 0.12, ST))
    xs_ = list(np.linspace(L.HOOK_X + 9.5, 50.0, 22)) + \
        list(np.linspace(50.9, 61.0, 12))
    for x in xs_:
        C.add(bx(x - 0.15, x + 0.15, yf - 0.15, yf + 0.15, zt - 0.3, zt, SD))
    cables = []
    for a, b in zip(xs_[:-1], xs_[1:]):
        span = b - a
        sag = min(1.6, 0.3 + 0.5 * span)
        xx = np.linspace(a, b, 9)
        t = (xx - a) / span
        zz = zt - 0.3 - sag * 4 * t * (1 - t)
        for dy in (-0.08, 0.0, 0.08):
            pts = np.stack([xx, np.full_like(xx, yf + dy), zz], 1)
            cables.append(sweep(pts, 0.03, "rubber", seg=5, caps=False))
    C.add(cables)


# ---- legs ------------------------------------------------------------------------
def col_y(z, ztop):
    return FOOT_Y + (YC - FOOT_Y) * (z - SILL_Z1) / (ztop - SILL_Z1)


def rigid_leg(C):
    x = XR
    sx0, sy0, sx1, sy1 = 3.4, 3.4, 9.0, 4.8

    def size(z):
        t = (z - SILL_Z1) / (RIG_TOP - SILL_Z1)
        return sx0 + (sx1 - sx0) * t, sy0 + (sy1 - sy0) * t

    for s in (-1, 1):
        C.add(frustum((x, s * FOOT_Y, SILL_Z1), (sx0, sy0),
                      (x, s * YC, RIG_TOP), (sx1, sy1), Y, "rigid_column"))
        # stiffener bands
        for z in np.arange(12.0, RIG_TOP - 3, 7.0):
            a, b = size(z), size(z + 0.3)
            C.add(frustum((x, s * col_y(z, RIG_TOP), z), (a[0] + 0.16,
                                                          a[1] + 0.16),
                          (x, s * col_y(z + 0.3, RIG_TOP), z + 0.3),
                          (b[0] + 0.16, b[1] + 0.16), Y, "band"))
        # foot plate
        C.add(bx(x - sx0 / 2 - 0.3, x + sx0 / 2 + 0.3, s * (FOOT_Y - sy0 / 2 - 0.3),
                 s * (FOOT_Y + sy0 / 2 + 0.3), SILL_Z1, SILL_Z1 + 0.25, Y))
        # access door at the column foot (span side)
        z = 7.0
        a = size(z + 1.2)
        C.door((x + a[0] / 2 + 0.02, s * col_y(z, RIG_TOP), z), (1, 0, 0),
               glass=False)
        # lamps on the columns looking into the span and outward
        for zl in (24.0, 46.0):
            a = size(zl)
            C.flood((x + a[0] / 2 + 0.4, s * col_y(zl, RIG_TOP), zl),
                    (1, 0, -0.35))
        a = size(30.0)
        C.flood((x - a[0] / 2 - 0.4, s * col_y(30.0, RIG_TOP), 30.0),
                (-1, 0, -0.4))
    # leg head (portal top under the girders)
    C.add(bx(x - 4.5, x + 4.5, -YO, YO, RIG_TOP, GB, Y, "leg_head"))
    for xs in (-1, 1):
        for y in np.arange(-YO + 1.5, YO - 1.0, 2.5):
            C.add(bx(x + xs * 4.5, x + xs * 4.6, y - 0.07, y + 0.07,
                     RIG_TOP + 0.1, GB - 0.1, Y))
    # tie beam and A-brace
    zt0, zt1 = 30.0, 32.6
    yin = col_y(31.3, RIG_TOP) - size(31.3)[1] / 2 + 0.2
    C.add(bx(x - 1.3, x + 1.3, -yin, yin, zt0, zt1, Y, "tie"))
    for s in (-1, 1):
        yb = FOOT_Y - sy0 / 2 + 0.3
        C.add(beam((x, s * yb, SILL_Z1 + 0.4), (x, 0, zt0 + 0.3), 1.6, 1.3, Y,
                   "brace"))
    # platforms round the leg head (both sides), railings
    zp = 61.0
    for xs in (-1, 1):
        x0, x1 = x + xs * 4.5, x + xs * 6.1
        C.grating(x0, x1, -YO, YO, zp)
        C.rail_run((x1, -YO, zp), (x1, YO, zp))
        for s in (-1, 1):
            if xs == 1 and s == 1:
                continue      # opening to the stair tower bridge
            C.rail_run((x0, s * YO, zp), (x1, s * YO, zp))
        for y in np.arange(-YO + 1.0, YO, 3.0):
            C.add(beam((x + xs * 4.5, y, zp - 1.4), (x1 - xs * 0.1, y, zp - 0.06),
                       0.1, 0.1, Y))
    C.flood((x + 6.0, 0.0, zp - 0.4), (1, 0, -0.6))
    C.flood((x - 6.0, 0.0, zp - 0.4), (-1, 0, -0.6))


def flex_leg(C):
    x = XF
    sx0, sy0, sx1, sy1 = 2.4, 2.2, 2.8, 2.6

    def size(z):
        t = (z - SILL_Z1) / (FLX_TOP - SILL_Z1)
        return sx0 + (sx1 - sx0) * t, sy0 + (sy1 - sy0) * t

    for s in (-1, 1):
        yc = s * YC
        C.add(frustum((x, s * FOOT_Y, SILL_Z1), (sx0, sy0), (x, yc, FLX_TOP),
                      (sx1, sy1), Y, "flex_column"))
        for z in np.arange(14.0, FLX_TOP - 4, 11.0):
            a, b = size(z), size(z + 0.25)
            C.add(frustum((x, s * col_y(z, FLX_TOP), z), (a[0] + 0.12, a[1] + 0.12),
                          (x, s * col_y(z + 0.25, FLX_TOP), z + 0.25),
                          (b[0] + 0.12, b[1] + 0.12), Y, "band"))
        C.add(bx(x - sx0 / 2 - 0.25, x + sx0 / 2 + 0.25,
                 s * (FOOT_Y - sy0 / 2 - 0.25), s * (FOOT_Y + sy0 / 2 + 0.25),
                 SILL_Z1, SILL_Z1 + 0.22, Y))
        # hinge: column cap, central lug, two head lugs and the pin (along y)
        C.add(bx(x - 1.65, x + 1.65, yc - 1.5, yc + 1.5, FLX_TOP, FLX_TOP + 0.3, Y))
        lug = [(-0.9, FLX_TOP + 0.3), (0.9, FLX_TOP + 0.3)] + \
            arc_poly(0, FLX_PIN, 0.9, 0, 180, 13)
        C.add(prism_y([(x + px, pz) for px, pz in lug], yc - 0.25, yc + 0.25, Y,
                      "lug"))
        head = [(0.9, LEG_HEAD_FLX), (-0.9, LEG_HEAD_FLX)] + \
            arc_poly(0, FLX_PIN, 0.9, 180, 360, 13)
        for d in (-1, 1):
            y0 = yc + d * 0.33
            C.add(prism_y([(x + px, pz) for px, pz in head], y0, y0 + d * 0.36,
                          Y, "lug"))
        C.add(tube((x, yc - 0.95, FLX_PIN), (x, yc + 0.95, FLX_PIN), 0.3, ST,
                   seg=20))
        for d in (-1, 1):
            C.add(disc_tube((x, yc + d * 0.75, FLX_PIN), (0, 1, 0), 0.44, 0.1,
                            SD, seg=6))
        # lamps
        for zl in (24.0, 46.0):
            a = size(zl)
            C.flood((x - a[0] / 2 - 0.4, s * col_y(zl, FLX_TOP), zl),
                    (-1, 0, -0.35))
        # hinge platforms both sides of the column
        zp = FLX_TOP - 0.7
        for xs in (-1, 1):
            x0, x1 = x + xs * 1.45, x + xs * 3.4
            C.grating(x0, x1, yc - 2.2, yc + 2.2, zp)
            C.rail_run((x1, yc - 2.2, zp), (x1, yc + 2.2, zp))
            for d in (-1, 1):
                C.rail_run((x0, yc + d * 2.2, zp), (x1, yc + d * 2.2, zp))
            C.add(beam((x + xs * 1.4, yc, zp - 1.6), (x1, yc, zp - 0.06), 0.12,
                       0.12, Y))
    # leg head with lug seats
    C.add(bx(x - 2.0, x + 2.0, -YO, YO, LEG_HEAD_FLX, GB, Y, "leg_head"))
    for xs in (-1, 1):
        for y in np.arange(-YO + 1.5, YO - 1.0, 2.5):
            C.add(bx(x + xs * 2.0, x + xs * 2.1, y - 0.07, y + 0.07,
                     LEG_HEAD_FLX + 0.1, GB - 0.1, Y))
    # ties and X bracing
    ties = (22.0, 42.0)
    for zt in ties:
        yin = col_y(zt, FLX_TOP) - size(zt)[1] / 2 + 0.15
        C.add(bx(x - 0.8, x + 0.8, -yin, yin, zt - 0.7, zt + 0.7, Y, "tie"))
    panels = ((SILL_Z1 + 0.6, ties[0] - 0.7), (ties[0] + 0.7, ties[1] - 0.7))
    for za, zb in panels:
        ya = col_y(za, FLX_TOP) - size(za)[1] / 2 + 0.1
        yb = col_y(zb, FLX_TOP) - size(zb)[1] / 2 + 0.1
        for s in (-1, 1):
            C.add(tube((x, s * ya, za), (x, -s * yb, zb), 0.3, Y, seg=14))
    # cage ladder up the +y column to the hinge platform
    xl = x - 1.75
    C.ladder((xl, col_y(SILL_Z1, FLX_TOP), SILL_Z1),
             (xl, col_y(FLX_TOP - 0.7, FLX_TOP), FLX_TOP - 0.7 + 1.1), (-1, 0, 0))


def sill(C, x, wx):
    C.add(bx(x - wx / 2, x + wx / 2, -L.LEG_FOOT_Y, L.LEG_FOOT_Y, SILL_Z0,
             SILL_Z1, Y, "sill"))
    C.add(bx(x - wx / 2 - 0.08, x + wx / 2 + 0.08, -L.LEG_FOOT_Y - 0.05,
             L.LEG_FOOT_Y + 0.05, SILL_Z1 - 0.12, SILL_Z1 + 0.02, Y))
    for s in (-1, 1):
        C.add(bx(x - wx / 2 + 0.05, x + wx / 2 - 0.05, s * L.LEG_FOOT_Y,
                 s * (L.LEG_FOOT_Y + 0.03), SILL_Z0 + 0.1, SILL_Z1 - 0.15,
                 "safety_stripe"))
        for xs in (-1, 1):   # web stiffeners on the sill sides
            for y in np.arange(-L.LEG_FOOT_Y + 1.0, L.LEG_FOOT_Y - 0.5, 2.0):
                C.add(bx(x + xs * wx / 2, x + xs * (wx / 2 + 0.08), y - 0.06,
                         y + 0.06, SILL_Z0 + 0.05, SILL_Z1 - 0.12, Y))
    # bogie groups at both sill ends
    for s in (-1, 1):
        bogie_group(C, x, s)
    # lamps under the sill ends looking along the rail
    for s in (-1, 1):
        C.flood((x, s * (L.LEG_FOOT_Y + 0.4), SILL_Z0 + 0.9), (0, s, -0.2),
                (0.6, 0.4))


def bogie_group(C, x, s):
    c_out = L.BOGIE_Y - 0.4 - 1.1
    cs = [c_out - 2.3 * k for k in range(4)][::-1]   # inner -> outer
    zc = RAIL_TOP + WHEEL_R
    outer = 1 if x > 0 else -1            # away from the span centre
    for k, c in enumerate(cs):
        y = s * c
        # side plates and top plate
        for d in (-1, 1):
            C.add(bx(x + d * 0.26, x + d * 0.4, y - 1.1, y + 1.1, zc + 0.05,
                     zc + 0.85, SD, "bogie"))
            C.add(bx(x + d * 0.26, x + d * 0.4, y - 0.18, y + 0.18, zc - 0.3,
                     zc + 0.05, SD, "bogie"))
        C.add(bx(x - 0.42, x + 0.42, y - 1.0, y + 1.0, zc + 0.85, zc + 1.0, SD))
        for dw in (-0.62, 0.62):
            yw = y + dw
            C.add(tube((x - 0.13, yw, zc), (x + 0.13, yw, zc), WHEEL_R, ST,
                       seg=28))
            C.add(tube((x - 0.17, yw, zc), (x - 0.13, yw, zc), WHEEL_R + 0.04,
                       ST, seg=28))
            C.add(tube((x + 0.13, yw, zc), (x + 0.17, yw, zc), WHEEL_R + 0.04,
                       ST, seg=28))
            C.add(tube((x - 0.52, yw, zc), (x + 0.52, yw, zc), 0.2, SD, seg=12))
            C.add(bx(x + 0.4, x + 0.55, yw - 0.25, yw + 0.25, zc - 0.25,
                     zc + 0.25, SD))
            C.add(bx(x - 0.55, x - 0.4, yw - 0.25, yw + 0.25, zc - 0.25,
                     zc + 0.25, SD))
        # drive unit on every other bogie (outer side)
        if k % 2 == 0:
            xo = x + outer * 0.55
            C.add(bx(xo, xo + outer * 0.55, y - 0.45, y + 0.45, zc - 0.15,
                     zc + 0.75, Y, "gearbox"))
            C.add(tube((xo + outer * 0.3, y + 0.45, zc + 0.35),
                       (xo + outer * 0.3, y + 1.35, zc + 0.35), 0.26, SD,
                       seg=14))
            C.add(disc_tube((xo + outer * 0.3, y + 1.42, zc + 0.35), (0, 1, 0),
                            0.3, 0.1, ST, seg=16))
        # pin to the secondary equalizer
        C.add(tube((x - 0.45, y, zc + 1.1), (x + 0.45, y, zc + 1.1), 0.16, ST,
                   seg=10))
    # secondary equalizers (pairs) and the primary equalizer
    mids = []
    for a, b in ((cs[0], cs[1]), (cs[2], cs[3])):
        C.add(bx(x - 0.36, x + 0.36, s * (a - 0.5), s * (b + 0.5), zc + 1.0,
                 zc + 1.75, SD, "equalizer"))
        m = (a + b) / 2
        mids.append(m)
        C.add(tube((x - 0.45, s * m, zc + 1.9), (x + 0.45, s * m, zc + 1.9),
                   0.17, ST, seg=10))
    C.add(bx(x - 0.48, x + 0.48, s * (mids[0] - 0.8), s * (mids[1] + 0.8),
             zc + 1.8, SILL_Z0 - 0.15, Y, "equalizer"))
    gm = (mids[0] + mids[1]) / 2
    C.add(bx(x - 0.6, x + 0.6, s * (gm - 0.8), s * (gm + 0.8), SILL_Z0 - 0.2,
             SILL_Z0, SD))
    # end buffer with hazard stripes
    ye = s * (cs[-1] + 1.1)
    C.add(bx(x - 0.45, x + 0.45, ye, ye + s * 0.12, zc - 0.2, zc + 0.9, SD))
    C.add(bx(x - 0.45, x + 0.45, ye + s * 0.12, ye + s * 0.14, zc - 0.15,
             zc + 0.85, "safety_stripe"))
    for d in (-0.25, 0.25):
        C.add(tube((x + d, ye + s * 0.14, zc + 0.35),
                   (x + d, ye + s * 0.38, zc + 0.35), 0.13, "rubber", seg=12))
    # rail sweeper
    C.add(bx(x - 0.18, x + 0.18, ye - s * 0.1, ye - s * 0.25, RAIL_TOP + 0.03,
             zc - 0.2, SD))


def rails(C):
    for xr in L.RAIL_X:
        C.rail.add(bx(xr - 0.06, xr + 0.06, -RAIL_Y, RAIL_Y, 0.14, RAIL_TOP,
                      "rail", "crane_rail"))
        C.rail.add(bx(xr - 0.022, xr + 0.022, -RAIL_Y, RAIL_Y, 0.03, 0.14,
                      "rail", "crane_rail"))
        C.rail.add(bx(xr - 0.1, xr + 0.1, -RAIL_Y, RAIL_Y, 0.0, 0.03, "rail",
                      "crane_rail"))
    # cable trough beside the +x rail (power cable from the reel)
    xt = XF + 2.8
    C.rail.add(bx(xt - 0.3, xt + 0.3, -RAIL_Y, RAIL_Y, 0.0, 0.02, GA, "trough"))
    for d in (-1, 1):
        C.rail.add(bx(xt + d * 0.3, xt + d * 0.33, -RAIL_Y, RAIL_Y, 0.0, 0.22,
                      GA, "trough"))


# ---- stair tower at the rigid leg ---------------------------------------------
TW_X = (XR + 4.0, XR + 8.0)          # (-51, -47)
TW_Y = (YO + 1.4, YO + 5.4)          # (13.4, 17.4)
TW_Z0 = 1.0


def stair_tower(C):
    x0, x1 = TW_X
    y0, y1 = TW_Y
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    ztop = TOP + 1.15
    C.add(lattice((xm, ym, TW_Z0 - 0.2), (xm, ym, ztop), 4.0, 4.0, 3.0, 0.28,
                  0.13, Y, "stair_tower"))
    # ties to the sill
    for yy in (FOOT_Y + 0.6, L.LEG_FOOT_Y - 0.3):
        C.add(bx(XR + 1.8, x0 + 0.15, yy - 0.3, yy + 0.3, 4.4, 5.2, Y))
    C.add(bx(x0, x0 + 0.3, y0, y1, 4.4, 5.2, Y))
    rise = 1.5
    n = int(round((TOP - TW_Z0) / rise))
    xa, xb = x0 + 0.8, x1 - 0.8
    ya = (y0 + 0.15, ym - 0.08)
    yb = (ym + 0.08, y1 - 0.15)
    steps = 7
    for k in range(n):
        z = TW_Z0 + k * rise
        yy, (xs, xe) = (ya, (xa, xb)) if k % 2 == 0 else (yb, (xb, xa))
        for ys in yy:
            C.add(beam((xs, ys, z - 0.15), (xe, ys, z + rise - 0.15), 0.04,
                       0.22, GA, "stringer"))
        for i in range(1, steps):
            t = i / steps
            xs_i = xs + (xe - xs) * t
            C.add(bx(xs_i - 0.16, xs_i + 0.16, yy[0], yy[1], z + rise * t - 0.04,
                     z + rise * t, GA, "tread"))
        yr = ym if k % 2 == 0 else ym
        C.add(railing((xs, yr, z), (xe, yr, z + rise), GA, h=1.0, post=3.0,
                      r=0.03))
        # landing at the arrival end
        zl = z + rise
        if k % 2 == 0:
            C.grating(xb, x1 - 0.12, y0 + 0.12, y1 - 0.12, zl)
        else:
            C.grating(x0 + 0.12, xa, y0 + 0.12, y1 - 0.12, zl)
    C.grating(x0 + 0.12, xa, y0 + 0.12, y1 - 0.12, TW_Z0)
    # bridges: rigid leg platform (z 61), side catwalk (GB+1), top deck
    C.grating(x0, x0 + 1.6, YO, y0 + 0.2, 61.0)
    C.grating(x0 + 0.2, x1 - 0.2, YO + 1.2, y0 + 0.2, GB + 1.0, 0.04)
    C.grating(x0 + 0.1, x1 - 0.1, YO - 0.2, y0 + 0.2, TOP + 0.05)
    C.grating(x0 + 0.12, x1 - 0.12, y0 + 0.12, y1 - 0.12, TOP + 0.05)
    for xx in (x0 + 0.1, x1 - 0.1):
        C.rail_run((xx, YO - 0.1, TOP + 0.05), (xx, y0, TOP + 0.05))
    C.flood((xm, y1 + 0.3, TOP - 1.0), (0, 1, -0.7))
    C.flood((x1 + 0.3, ym, 32.0), (1, 0, -0.5))


# ---- trolleys, ropes, hook blocks ----------------------------------------------
SHEAVE_R = 0.6
ROPE_R = 0.04


def hook_block(C, x, y, z_tip, k=1.0, falls_dy=(-0.9, -0.3, 0.3, 0.9)):
    """Ramshorn hook block whose lowest point is z_tip.  Returns the height of
    the lower sheave centres (rope ends)."""
    z = z_tip
    # horns
    for sx in (-1, 1):
        ang = np.radians(np.linspace(160, 385, 20))
        cx, cz, rr = 0.5 * k, z + 0.6 * k, 0.4 * k
        pts = [(x + sx * (cx + rr * math.cos(a)), y, cz + rr * math.sin(a))
               for a in ang]
        rad = np.interp(np.linspace(0, 1, 20), [0, 0.45, 1],
                        [0.26 * k, 0.2 * k, 0.09 * k])
        C.add(sweep(pts, rad, ST, seg=16))
    # body, shank, nut, crosshead
    C.add(frustum((x, y, z + 0.45 * k), (0.5 * k, 0.42 * k),
                  (x, y, z + 1.5 * k), (0.62 * k, 0.5 * k), ST, "hook_body"))
    C.add(tube((x, y, z + 1.5 * k), (x, y, z + 2.5 * k), 0.24 * k, ST, seg=16))
    C.add(tube((x, y, z + 2.45 * k), (x, y, z + 2.75 * k), 0.4 * k, SD, seg=6))
    C.add(bx(x - 0.85 * k, x + 0.85 * k, y - 0.62 * k, y + 0.62 * k,
             z + 2.75 * k, z + 3.35 * k, SD, "crosshead"))
    for sy in (-1, 1):
        C.add(disc_tube((x, y + sy * 0.7 * k, z + 3.05 * k), (0, 1, 0),
                        0.24 * k, 0.16 * k, ST, seg=12))
    # sheave housing: rounded side plates (yellow) and hazard stripes
    zs = z + 5.2 * k
    hw = 1.0 * k
    yl = max(abs(d) for d in falls_dy) + 0.35 * k
    prof = [(-hw, z + 3.35 * k), (hw, z + 3.35 * k)] + \
        arc_poly(0, zs, hw, 0, 180, 17)
    C.add(prism_y([(x + px, pz) for px, pz in prof], y - yl, y + yl, Y,
                  "hook_block"))
    # cheek plates, a little larger than the housing
    cheek = [(-hw - 0.08, z + 3.3 * k), (hw + 0.08, z + 3.3 * k)] + \
        arc_poly(0, zs, hw + 0.08, 0, 180, 17)
    for sy in (-1, 1):
        y0 = y + sy * (yl - 0.25 * k)
        C.add(prism_y([(x + px, pz) for px, pz in cheek], y0, y0 + sy * 0.12,
                      Y, "cheek"))
    for sy in (-1, 1):
        C.add(bx(x - hw + 0.05, x + hw - 0.05, y + sy * yl, y + sy * (yl + 0.02),
                 z + 3.45 * k, z + 4.5 * k, "safety_stripe"))
        C.add(disc_tube((x, y + sy * (yl + 0.05), zs), (0, 1, 0), 0.35 * k,
                        0.1, SD, seg=6))
    # sheave rims visible at the rope slots
    for dy in falls_dy:
        C.add(disc_tube((x, y + dy * k, zs), (0, 1, 0), SHEAVE_R * k + 0.06,
                        0.14 * k, SD, seg=24))
    return zs


def ropes(C, x, y, ztop, zbot, dxs, dys):
    for dx in dxs:
        for dy in dys:
            C.rope.add(tube((x + dx, y + dy, ztop), (x + dx, y + dy, zbot),
                            ROPE_R, SD, "wire_rope", seg=6, caps=False))


def upper_trolley(C):
    x0 = L.HOOK_X
    XL = 9.0
    zr = TOP + 0.18                 # trolley rail top
    zw = zr + 0.42
    zc0, zc1 = 77.5, 79.0           # end carriages
    zd = 79.5                       # deck top
    for s in (-1, 1):
        for yr in (YC - 1.5, YC + 1.5):
            y = s * yr
            for xs in (-1, 1):
                xb = x0 + xs * (XL - 1.6)
                for d in (-1, 1):
                    C.add(bx(xb - 1.35, xb + 1.35, y + d * 0.2, y + d * 0.34,
                             zr + 0.1, zc0 + 0.02, Y, "trolley_bogie"))
                for xw in (xb - 0.65, xb + 0.65):
                    C.add(tube((xw, y - 0.13, zw), (xw, y + 0.13, zw), 0.42, ST,
                               seg=24))
                    C.add(tube((xw, y - 0.44, zw), (xw, y + 0.44, zw), 0.13, SD,
                               seg=10))
        C.add(bx(x0 - XL, x0 + XL, s * (YC - 1.9), s * (YC + 1.9), zc0, zc1, Y,
                 "end_carriage"))
        for xs in (-1, 1):   # buffers
            xe = x0 + xs * XL
            C.add(bx(xe, xe + xs * 0.03, s * (YC - 1.9), s * (YC + 1.9), zc0 + 0.1,
                     zc1 - 0.1, "safety_stripe"))
            for yr in (YC - 1.5, YC + 1.5):
                C.add(tube((xe, s * yr, zc0 + 0.6), (xe + xs * 0.45, s * yr,
                                                     zc0 + 0.6), 0.2, "rubber",
                           seg=12))
    for xc in (x0 - 7.6, x0 - 2.9, x0 + 2.9, x0 + 7.6):
        C.add(bx(xc - 0.6, xc + 0.6, -(YC - 1.9), YC - 1.9, zc0 + 0.3, zc1, Y))
    C.add(bx(x0 - XL - 0.4, x0 + XL + 0.4, -YO - 0.45, YO + 0.45, zc1, zd, Y,
             "deck"))
    # upper sheave nests in the rope gap
    zs = 76.4
    for yh in L.HOOK_Y:
        for d in (-1, 1):
            C.add(bx(x0 - 1.4, x0 + 1.4, yh + d * 1.25, yh + d * 1.37, 75.5,
                     zc0 + 0.3, Y))
        C.add(bx(x0 - 1.4, x0 + 1.4, yh - 1.37, yh + 1.37, zc0 + 0.3 - 0.4,
                 zc0 + 0.3, Y))
        C.add(tube((x0, yh - 1.45, zs), (x0, yh + 1.45, zs), 0.16, ST, seg=10))
        for dy in (-0.9, -0.3, 0.3, 0.9):
            C.add(disc_tube((x0, yh + dy, zs), (0, 1, 0), SHEAVE_R + 0.06, 0.14,
                            SD, seg=24))
    # machinery house
    hx0, hx1, hy, hz0, hz1 = x0 - 8.6, x0 + 3.4, 11.4, zd, zd + 7.0
    C.add(bx(hx0, hx1, -hy, hy, hz0, hz1, W, "machinery_house"))
    C.add(bx(hx0 - 0.2, hx1 + 0.2, -hy - 0.2, hy + 0.2, hz1, hz1 + 0.3, W))
    C.add(bx(hx0 - 0.05, hx1 + 0.05, -hy - 0.05, hy + 0.05, hz0, hz0 + 0.25, W))
    C.ribs(hx0, hx1, -hy, hy, hz0 + 0.25, hz1)
    for s in (-1, 1):
        n = (0, s, 0)
        for xc in (x0 - 4.7, x0 - 1.5, x0 + 1.7):
            C.louvre((xc, s * (hy + 0.05), hz0 + 3.6), n, 2.4, 2.0)
        C.door((x0 - 7.3, s * (hy + 0.05), hz0), n)
        # windows high on the long walls
        for xc in (x0 - 7.3,):
            C.glass.add(_plate((xc, s * (hy + 0.08), hz0 + 4.5), n,
                               np.cross((0, 0, 1), n), 1.2, 0.8, 0.04, "glass"))
    for xs, xf in ((-1, hx0), (1, hx1)):
        n = (xs, 0, 0)
        for yc in (-6.5, 0.0, 6.5):
            C.louvre((xf + xs * 0.05, yc, hz0 + 3.6), n, 2.4, 2.0)
        C.door((xf + xs * 0.05, 3.3 * xs, hz0), n)
    # roof: equipment, railing, vents, aviation light mast
    zr1 = hz1 + 0.3
    for yc in (-5.5, 5.5):
        C.add(bx(x0 - 6.0, x0 - 3.0, yc - 1.2, yc + 1.2, zr1, zr1 + 1.1, W, "ac"))
        C.add(tube((x0 - 4.5, yc, zr1 + 1.1), (x0 - 4.5, yc, zr1 + 1.25), 0.6,
                   SD, seg=20))
    for yc in (-8.0, -3.0, 0.0, 3.0, 8.0):
        C.add(tube((x0 + 1.2, yc, zr1), (x0 + 1.2, yc, zr1 + 0.9), 0.35, ST,
                   seg=14))
        C.add(tube((x0 + 1.2, yc, zr1 + 0.9), (x0 + 1.2, yc, zr1 + 1.0), 0.5,
                   ST, seg=14))
    C.add(bx(x0 - 2.0, x0 - 0.6, -1.0, 1.0, zr1, zr1 + 0.5, W))
    rx0, rx1, ry = hx0 - 0.1, hx1 + 0.1, hy + 0.1
    for a, b in (((rx0, -ry), (rx1, -ry)), ((rx1, -ry), (rx1, ry)),
                 ((rx1, ry), (rx0, ry)), ((rx0, ry), (rx0, -ry))):
        C.rail_run((a[0], a[1], zr1), (b[0], b[1], zr1))
    mast = (hx0 + 0.6, -hy + 0.6, zr1)
    C.add(tube(mast, (mast[0], mast[1], zr1 + 3.5), 0.08, GA, seg=8))
    C.aviation((mast[0], mast[1], zr1 + 3.5), 0.3)
    C.add(tube((mast[0], mast[1], zr1 + 2.8), (mast[0] + 0.8, mast[1], zr1 + 2.8),
               0.03, GA, seg=6))
    for a in range(3):   # anemometer cups
        t = a * 2 * math.pi / 3
        C.add(tube((mast[0] + 0.8, mast[1], zr1 + 2.85),
                   (mast[0] + 0.8 + 0.25 * math.cos(t),
                    mast[1] + 0.25 * math.sin(t), zr1 + 2.85), 0.015, GA, seg=4,
                   caps=False))
    # hoist drums (open, +x end of the deck)
    xd, zdc, rd = x0 + 6.3, zd + 1.55, 1.2
    for s in (-1, 1):
        ya, yb = s * 2.4, s * 9.4
        C.add(tube((xd, ya, zdc), (xd, yb, zdc), rd, SD, "drum", seg=40))
        for yy in (ya, yb):
            C.add(disc_tube((xd, yy, zdc), (0, 1, 0), rd + 0.28, 0.12, ST,
                            seg=40))
        # grooves: thin rope layers
        for t in np.linspace(0.08, 0.92, 12):
            yy = ya + (yb - ya) * t
            C.add(disc_tube((xd, yy, zdc), (0, 1, 0), rd + 0.03, 0.06, ST,
                            seg=40))
        for yy in (s * 1.9, s * 9.9):    # pedestals
            C.add(bx(xd - 0.9, xd + 0.9, yy - 0.35, yy + 0.35, zd, zdc, Y))
            C.add(disc_tube((xd, yy, zdc), (0, 1, 0), 0.45, 0.8, SD, seg=16))
        # gearbox and motor at the outer end
        C.add(bx(xd - 1.1, xd + 1.1, s * 10.3, s * 11.9, zd, zdc + 1.1, Y,
                 "gearbox"))
        C.add(tube((xd - 1.1, s * 11.1, zdc + 0.3), (hx1 + 0.3, s * 11.1,
                                                     zdc + 0.3), 0.5, SD,
                   seg=20))
        C.add(disc_tube((xd - 1.6, s * 11.1, zdc + 0.3), (1, 0, 0), 0.62, 0.16,
                        ST, seg=24))
        # rope leads from the drum down into the deck
        for dy in (0.5, 6.5):
            C.rope.add(tube((xd - rd - ROPE_R, ya + s * dy * 0.95, zdc),
                            (xd - rd - ROPE_R, ya + s * dy * 0.95, zd),
                            ROPE_R, SD, "wire_rope", seg=6, caps=False))
    # deck railing (outer edges), floodlights at the corners
    dx0, dx1, dy_ = x0 - XL - 0.35, x0 + XL + 0.35, YO + 0.4
    for a, b in (((dx0, -dy_), (dx1, -dy_)), ((dx1, -dy_), (dx1, dy_)),
                 ((dx1, dy_), (dx0, dy_)), ((dx0, dy_), (dx0, -dy_))):
        C.rail_run((a[0], a[1], zd), (b[0], b[1], zd))
    for xs in (-1, 1):
        for s in (-1, 1):
            C.flood((x0 + xs * (XL + 0.1), s * (YO + 0.2), zc1 - 0.2),
                    (xs * 0.3, s * 0.3, -1))
    # access ladder from the girder deck to the trolley deck
    C.ladder((x0 - XL - 0.6, YO - 0.6, TOP), (x0 - XL - 0.6, YO - 0.6, zd + 1.0),
             (-1, 0, 0), cage=False)
    # festoon tow arm
    C.add(beam((x0 + 6.0, YO + 0.45, zc1), (x0 + 6.0, YO + 0.55, GT - 0.6),
               0.25, 0.25, Y))
    # ropes and hook blocks
    for yh in L.HOOK_Y:
        zb = hook_block(C, x0, yh, L.HOOK_Z)
        ropes(C, x0, yh, zs, zb, (-SHEAVE_R, SHEAVE_R), (-0.9, -0.3, 0.3, 0.9))


def lower_trolley(C):
    x1 = 30.0
    # rails on ledges along the inner girder faces
    for s in (-1, 1):
        C.add(bx(-52.0, 52.0, s * (YI - 0.6), s * YI, GB + 0.3, GB + 0.7, Y))
        C.add(bx(-52.0, 52.0, s * 7.08, s * 7.22, GB + 0.7, GB + 0.85, "rail"))
        for x in np.arange(-51.0, 52.0, 3.0):
            C.add(beam((x, s * YI, GB + 0.2 - 0.8), (x, s * (YI - 0.55),
                                                     GB + 0.3), 0.1, 0.12, Y))
    zr = GB + 0.85
    for s in (-1, 1):
        C.add(bx(x1 - 4.0, x1 + 4.0, s * 5.3, s * 6.75, zr + 0.1, zr + 1.6, Y))
        for xw in (x1 - 2.8, x1 + 2.8):
            C.add(tube((xw, s * 7.0, zr + 0.35), (xw, s * 7.3, zr + 0.35), 0.35,
                       ST, seg=20))
            C.add(tube((xw, s * 6.6, zr + 0.35), (xw, s * 7.0, zr + 0.35), 0.12,
                       SD, seg=10))
    C.add(bx(x1 - 4.4, x1 + 4.4, -6.75, 6.75, zr + 0.8, zr + 1.4, Y))
    hz0, hz1 = 61.3, zr + 0.8
    C.add(bx(x1 - 4.0, x1 + 4.0, -5.0, 5.0, hz0, hz1, W, "lower_trolley"))
    C.add(bx(x1 - 4.15, x1 + 4.15, -5.15, 5.15, hz0 - 0.25, hz0, Y))
    C.ribs(x1 - 4.0, x1 + 4.0, -5.0, 5.0, hz0, hz1 - 0.1)
    for s in (-1, 1):
        C.louvre((x1 + 1.2, s * 5.05, hz0 + 2.0), (0, s, 0), 2.2, 1.6)
        C.door((x1 - 2.4, s * 5.05, hz0), (0, s, 0), h=2.0)
    for xs in (-1, 1):
        C.louvre((x1 + xs * 4.05, 0, hz0 + 2.0), (xs, 0, 0), 2.6, 1.6)
    for xs in (-1, 1):
        for s in (-1, 1):
            C.flood((x1 + xs * 3.2, s * 4.2, hz0 - 0.25), (0, 0, -1))
    # small hook on four falls, raised
    zt = 53.5
    zb = hook_block(C, x1, 0.0, zt, k=0.7, falls_dy=(-0.35, 0.35))
    ropes(C, x1, 0.0, hz0 - 0.25, zb, (-SHEAVE_R * 0.7, SHEAVE_R * 0.7),
          (-0.245, 0.245))
    C.add(bx(x1 - 1.0, x1 + 1.0, -0.6, 0.6, hz0 - 0.9, hz0 - 0.25, SD))


# ---- cabin, e-house, cable reel, lights -------------------------------------
def cabin(C):
    xb, xf0, xf1 = -46.6, -42.9, -42.0       # back, front bottom, front top
    z0, z1 = 61.8, 64.8
    y0, y1 = -YC - 1.7, -YC + 1.7
    C.add(prism_y([(xb, z0), (xf0, z0), (xf1, z1), (xb, z1)], y0, y1, W,
                  "cabin"))
    C.add(bx(xb - 0.2, xf1 + 0.2, y0 - 0.2, y1 + 0.2, z1, z1 + 0.25, W))
    C.add(bx(xb - 0.1, xf0 + 0.1, y0 - 0.1, y1 + 0.1, z0 - 0.2, z0, SD))
    # raked front glass
    A, B = np.array([xf0, z0]), np.array([xf1, z1])
    d = (B - A) / np.linalg.norm(B - A)
    nrm = np.array([d[1], -d[0]])         # outward (+x, down)
    def pt(t, off):
        q = A + (B - A) * t + nrm * off
        return q
    corners = []
    for ix in (0, 1):            # along the slope: ix=0 bottom
        for iy in (0, 1):
            for iz in (0, 1):    # through thickness
                q = pt(0.08 + 0.86 * ix, 0.005 + 0.04 * iz)
                corners.append((q[0], (y0 + 0.15, y1 - 0.15)[iy], q[1]))
    # reorder so that index = a*4 + b*2 + c matches x/y/z-like axes
    C.glass.add(hexa(corners, "glass", "cabin_glass"))
    for yy in np.linspace(y0 + 0.15, y1 - 0.15, 4):
        cs = []
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    q = pt(0.0 + 1.0 * ix, 0.0 + 0.08 * iz)
                    cs.append((q[0], yy + (iy - 0.5) * 0.12, q[1]))
        C.add(hexa(cs, W, "mullion"))
    for s, yf in ((-1, y0), (1, y1)):
        C.glass.add(bx(-45.3, -43.0, yf, yf + s * 0.04, z0 + 1.0, z1 - 0.3,
                       "glass"))
        C.add(bx(-44.18, -44.12, yf, yf + s * 0.07, z0 + 1.0, z1 - 0.3, W))
    C.glass.add(bx(xb, xb - 0.04, y0 + 0.5, y1 - 1.6, z0 + 1.2, z1 - 0.3,
                   "glass"))
    C.door((xb - 0.04, y1 - 0.9, z0), (-1, 0, 0), w=0.9, h=2.05)
    C.glass.add(bx(-44.6, -43.2, y0 + 0.6, y1 - 0.6, z0 - 0.22, z0 - 0.2,
                   "glass"))
    # wiper, roof unit
    C.add(bx(-45.6, -44.4, y0 + 0.6, y1 - 0.6, z1 + 0.25, z1 + 0.7, W))
    # hangers and the frame under the girder
    C.add(bx(xb - 0.4, xf1 + 0.4, y0 - 0.3, y1 + 0.3, GB - 0.3, GB - 0.03, Y))
    for xx in (xb + 0.3, xf1 - 0.6):
        for yy in (y0 + 0.3, y1 - 0.3):
            C.add(bx(xx - 0.14, xx + 0.14, yy - 0.14, yy + 0.14, z1 + 0.25,
                     GB - 0.3, Y))
    # entrance platform behind the cabin, ladder up to the side catwalk
    zp = z0 - 0.2
    C.grating(xb - 2.0, xb - 0.05, y0 - 1.2, y1, zp)
    C.rail_run((xb - 2.0, y0 - 1.2, zp), (xb - 2.0, y1, zp))
    C.rail_run((xb - 2.0, y1, zp), (xb - 0.1, y1, zp))
    for xx in (xb - 1.9, xb - 0.2):
        C.add(bx(xx - 0.07, xx + 0.07, y1 - 0.2, y1 - 0.06, zp, GB - 0.3, Y))
    C.ladder((xb - 1.0, y0 - 0.95, zp), (xb - 1.0, y0 - 0.95, GB + 2.0),
             (0, -1, 0), cage=False)
    C.flood((xf1 + 0.1, y0 + 0.3, z1 + 0.1), (1, 0, -0.6), (0.5, 0.35))
    C.flood((xf1 + 0.1, y1 - 0.3, z1 + 0.1), (1, 0, -0.6), (0.5, 0.35))


def e_house(C):
    x0, x1, y = -XE + 0.6, -60.6, YO - 0.4
    z0, z1 = TOP, TOP + 4.2
    C.add(bx(x0, x1, -y, y, z0, z1, W, "e_house"))
    C.add(bx(x0 - 0.2, x1 + 0.2, -y - 0.2, y + 0.2, z1, z1 + 0.25, W))
    C.ribs(x0, x1, -y, y, z0, z1)
    for yc in (-7.0, -2.5, 6.0):
        C.louvre((x1 + 0.05, yc, z0 + 2.4), (1, 0, 0), 2.2, 1.6)
        C.louvre((x0 - 0.05, yc, z0 + 2.4), (-1, 0, 0), 2.2, 1.6)
    C.door((x1 + 0.05, 2.5, z0), (1, 0, 0))
    for s in (-1, 1):
        for xc in (x0 + 1.8, x0 + 4.6):
            C.louvre((xc, s * (y + 0.05), z0 + 2.4), (0, s, 0), 2.0, 1.4)
    for yc in (-6.0, 0.0, 6.0):
        C.add(bx(x0 + 1.0, x0 + 3.0, yc - 1.0, yc + 1.0, z1 + 0.25, z1 + 1.1, W))
        C.add(tube((x0 + 2.0, yc, z1 + 1.1), (x0 + 2.0, yc, z1 + 1.2), 0.55, SD,
                   seg=18))
    C.aviation((x1 - 0.5, 0.0, z1 + 0.25), 1.0)


def cable_reel(C):
    xs, yc, zc = XF + 1.5, -4.5, 4.6
    xa, xb = xs + 0.6, xs + 2.0
    C.add(tube((xs, yc, zc), (xb + 0.7, yc, zc), 0.22, ST, seg=14))
    for xx in (xa, xb):
        C.add(disc_tube((xx, yc, zc), (1, 0, 0), 2.8, 0.08, Y, seg=56))
    C.add(tube((xa + 0.04, yc, zc), (xb - 0.04, yc, zc), 1.7, "rubber", seg=48))
    for xx, sgn in ((xa - 0.04, -1), (xb + 0.04, 1)):
        for k in range(6):
            t = k * math.pi / 3
            p0 = np.array([xx, yc + 0.3 * math.cos(t), zc + 0.3 * math.sin(t)])
            p1 = np.array([xx, yc + 2.7 * math.cos(t), zc + 2.7 * math.sin(t)])
            C.add(beam(p0 + (sgn * 0.06, 0, 0), p1 + (sgn * 0.06, 0, 0), 0.16,
                       0.12, Y, up=(1, 0, 0)))
    C.add(bx(xs, xa - 0.1, yc - 0.9, yc + 0.9, zc - 0.9, zc + 0.9, SD))
    C.add(tube((xs + 0.25, yc + 0.9, zc), (xs + 0.25, yc + 2.0, zc), 0.4, SD,
               seg=16))
    # outer bearing on an arm from the sill top
    C.add(beam((xs, yc, SILL_Z1 + 0.3), (xb + 0.7, yc, 7.9), 0.35, 0.35, Y))
    C.add(beam((xb + 0.7, yc, 7.9), (xb + 0.7, yc, zc - 0.3), 0.35, 0.35, Y))
    C.add(bx(xb + 0.45, xb + 0.95, yc - 0.3, yc + 0.3, zc - 0.35, zc + 0.35, SD))
    # cable from the drum bottom into the trough
    xt = XF + 2.8
    zbot = zc - 1.7
    pts = [(xt, yc, zbot), (xt, yc, 1.2)]
    pts += [(xt, yc - 0.9 * (1 - math.cos(t)), 0.12 + 1.08 * (1 - math.sin(t)))
            for t in np.linspace(0.15, math.pi / 2, 8)]
    pts += [(xt, -L.LEG_FOOT_Y, 0.12), (xt, -60.0, 0.12)]
    C.add(sweep(pts, 0.07, "rubber", seg=10, caps=False))
    C.add(bx(xt - 0.35, xt + 0.35, yc - 0.3, yc + 0.3, 1.2, 1.6, SD))


def misc_lights(C):
    for s in (-1, 1):
        for x in (-36.0, -24.0, -6.0, 6.0, 18.0, 36.0, 46.0):
            C.flood((x, s * YC, GB - 0.05), (0, 0, -1))
        for x in (-XE + 0.3, XE - 0.3):   # aviation lights at the girder ends
            C.aviation((x, s * (YO - 0.4), TOP), 1.3 if x > 0 else 0.4)
    # anemometer mast at the flexible end
    b = (XE - 2.0, YO - 0.6, TOP)
    C.add(tube(b, (b[0], b[1], TOP + 6.0), 0.09, GA, seg=8))
    C.aviation((b[0], b[1], TOP + 6.0), 0.2)
    for a in range(3):
        t = a * 2 * math.pi / 3
        C.add(tube((b[0], b[1], TOP + 5.6), (b[0] + 0.3 * math.cos(t),
                                             b[1] + 0.3 * math.sin(t),
                                             TOP + 5.6), 0.02, GA, seg=4,
                   caps=False))
    # maintenance davit on the flexible overhang
    p = (XE - 4.0, -YC, TOP)
    C.add(tube(p, (p[0], p[1], TOP + 4.0), 0.18, Y, seg=12))
    C.add(beam((p[0], p[1], TOP + 3.8), (p[0] + 3.2, p[1], TOP + 3.8), 0.25, 0.3,
               Y))
    C.add(bx(p[0] + 2.6, p[0] + 3.0, p[1] - 0.2, p[1] + 0.2, TOP + 3.1,
             TOP + 3.65, SD))


# ---- assembly --------------------------------------------------------------------
def build():
    t0 = time.time()
    C = Crane()
    C.lamp_pos, C.avi_pos = [], []
    girders(C)
    girder_top(C)
    rigid_leg(C)
    flex_leg(C)
    sill(C, XR, 3.6)
    sill(C, XF, 3.0)
    stair_tower(C)
    upper_trolley(C)
    lower_trolley(C)
    cabin(C)
    e_house(C)
    cable_reel(C)
    misc_lights(C)
    rails(C)
    out = []
    for grp, prefix in ((C.g, "crane"), (C.glass, "crane_glass"),
                        (C.rope, "crane_ropes"), (C.lamp, "crane_floodlights"),
                        (C.avi, "crane_aviation_lights"),
                        (C.rail, "crane_rails")):
        for p in grp.merged():
            p.name = f"{prefix}_{p.name}"
            out.append(p)
    build.lamp_positions = C.lamp_pos
    build.aviation_positions = C.avi_pos
    build.seconds = time.time() - t0
    return flatten(out)
