"""Shipyard surroundings of the goliath crane (see CONTRACT.md).

Everything except the crane and the platform disc: the hull under
construction on keel blocks, the hanging hull block with its lifting
frame and slings, yard blocks, plate stacks, containers, vehicles, light
towers, people and ground markings. `build() -> list[Part]`.
"""
import math

import numpy as np

from . import layout as L
from .geom import (Group, Part, box, beam, ibeam, tube, extrude,
                   grid_surface, transform, rot_z, railing, frame)

# ---- layout-derived constants -------------------------------------------------
SX = L.SHIP_X
Y_END, Y_OPEN = L.SHIP_Y            # bow tip at -y, open end at +y
B = L.SHIP_BEAM
HB = B / 2
D = L.SHIP_DEPTH
KZ = L.KEEL_Z
DECK_Z = KZ + D
WL = 8.0                            # paint line above the keel
R_BILGE = 3.0
A_FLAT = HB - R_BILGE
BOW_LEN = 36.0
BULB_C = (L.SHIP_X, L.SHIP_Y[0] + 6.0, L.KEEL_Z + 5.0)
BULB_R = (2.3, 6.0, 3.0)
Y_BOW = Y_END + BOW_LEN             # start of the bow taper
G_MIN = 0.025
DB_H = 1.8                          # double bottom height
HOP_X, HOP_Z = 11.0, 7.5            # hopper: inner bottom edge -> side shell
FRAME_DY = 3.2                      # web frame spacing
RAIL_CLEAR = 59.5                   # |x| strip 51..59 belongs to the crane

GALV = "galvanized"
_LAMPS = []                         # (position, direction) of floodlights


# ---- small generic helpers -----------------------------------------------------
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def place(parts, yaw=0.0, t=(0, 0, 0)):
    R = rot_z(yaw)
    out = []
    for p in _flat(parts):
        out.append(transform(p, R, t))
    return out


def _flat(items):
    out = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, Part):
            out.append(it)
        elif isinstance(it, Group):
            out.extend(it.parts)
        else:
            out.extend(_flat(it))
    return out


def orient(part, ref):
    """Flip the whole (consistently wound) part so that its normals agree,
    area-weighted, with ref(centroids) (outward reference vectors)."""
    V, F = part.V, part.F
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    c = V[F].mean(1)
    if np.sum(n * ref(c)) < 0:
        part.F = F[:, ::-1].copy()
    return part


def grid(P, mat, smooth=True, name="grid"):
    """(rows, cols, 3) point array -> grid surface with metric UV."""
    P = np.asarray(P, float)
    du = np.linalg.norm(np.diff(P, axis=0), axis=2)
    dv = np.linalg.norm(np.diff(P, axis=1), axis=2)
    u = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(du, 0)], 0)
    v = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(dv, 1)], 1)
    UV = np.stack([u.ravel(), v.ravel()], 1)
    part = grid_surface(P[..., 0], P[..., 1], P[..., 2], mat, name, smooth, UV)
    V, F = part.V, part.F
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]),
                       axis=1)
    part.F = F[a > 1e-10]
    return part


def quad(p0, p1, p2, p3, mat, name="quad"):
    V = np.array([p0, p1, p2, p3], float)
    F = np.array([(0, 1, 2), (0, 2, 3)], np.int64)
    return Part(name, V, F, mat, None)


def sweep(P, r, mat, seg=8, hint=(0, 1, 0), smooth=True, name="sweep"):
    """Tube along a polyline (open ends)."""
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    rings = []
    for p, t in zip(P, T):
        _, v, w = frame(t, hint)
        rings.append(p + r * (np.cos(a)[:, None] * v + np.sin(a)[:, None] * w))
    V = np.concatenate(rings)
    F = []
    for i in range(len(P) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            a0, b0 = i * seg + j, i * seg + k
            a1, b1 = a0 + seg, b0 + seg
            F += [(a0, b0, b1), (a0, b1, a1)]
    L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                       axis=1))])
    UV = np.stack([np.tile(a * r, len(P)), np.repeat(L_, seg)], 1)
    return Part(name, V, np.array(F, np.int64), mat, UV, smooth)


def ell(c, r, mat, nu=14, nv=8, top=False, name="ell"):
    """Ellipsoid (or its top half, open at the equator), smooth."""
    c, r = np.asarray(c, float), np.asarray(r, float)
    us = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    if top:
        vs = np.linspace(0, math.pi / 2, nv + 1)[1:]
    else:
        vs = np.linspace(0, math.pi, nv + 1)[1:-1]
    V = [c + [0, 0, r[2]]]
    for v in vs:
        for u in us:
            V.append(c + r * [math.sin(v) * math.cos(u),
                              math.sin(v) * math.sin(u), math.cos(v)])
    F = [(0, 1 + i, 1 + (i + 1) % nu) for i in range(nu)]
    for k in range(len(vs) - 1):
        for i in range(nu):
            a = 1 + k * nu + i
            b = 1 + k * nu + (i + 1) % nu
            F += [(a, a + nu, b + nu), (a, b + nu, b)]
    if not top:
        s = len(V)
        V.append(c - [0, 0, r[2]])
        base = 1 + (len(vs) - 1) * nu
        F += [(s, base + (i + 1) % nu, base + i) for i in range(nu)]
    V = np.array(V)
    return Part(name, V, np.array(F, np.int64), mat,
                np.stack([V[:, 0] + V[:, 1], V[:, 2]], 1), True)


def stripe_box(p0, p1, w, z0, z1, mat="safety_stripe", name="stripe"):
    """Flat band on the ground from p0 to p1 (xy), UV u along the band."""
    p0 = np.array([p0[0], p0[1], (z0 + z1) / 2], float)
    p1 = np.array([p1[0], p1[1], (z0 + z1) / 2], float)
    part = beam(p0, p1, w, z1 - z0, mat, name)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    s = np.array([-d[1], d[0], 0])
    part.UV = np.stack([(part.V - p0) @ d, (part.V - p0) @ s], 1)
    return part


def wheel(c, r, width, axis_x=True, seg=20):
    """Tyre + hub, axle along local x."""
    c = np.asarray(c, float)
    ax = np.array([1.0, 0, 0]) if axis_x else np.array([0, 1.0, 0])
    out = [tube(c - ax * width / 2, c + ax * width / 2, r, "rubber", seg=seg)]
    out.append(tube(c - ax * (width / 2 + 0.02), c + ax * (width / 2 + 0.02),
                    r * 0.55, "steel", seg=12))
    return out


# ---- hull form -------------------------------------------------------------------
def _zb(t):
    return 5.5 * t ** 2.2


def _map(xu, zu, st):
    """Unit half section (xu from centreline, zu above keel) -> world, at a
    station ('mid', y) or ('bow', t)."""
    xu, zu = np.asarray(xu, float), np.asarray(zu, float)
    kind, s = st
    if kind == "mid":
        return np.stack([SX + xu, np.full_like(xu, s), KZ + zu], -1)
    t = s
    zn = zu / D
    zb = _zb(t)
    g = np.maximum(G_MIN, 1 - t ** (1.15 + 0.6 * zn))
    y = Y_BOW - BOW_LEN * t * (0.86 + 0.14 * zn)
    return np.stack([SX + xu * g, y, KZ + zb + zu * (D - zb) / D], -1)


def _zw(st):
    if st[0] == "mid":
        return WL
    zb = _zb(st[1])
    return (WL - zb) * D / (D - zb)


def _half_lower(zw, off=0.0):
    a = A_FLAT
    pts = [(x, off) for x in np.linspace(0, a, 5)]
    for th in np.linspace(-math.pi / 2, 0, 13)[1:]:
        pts.append((a + (R_BILGE - off) * math.cos(th),
                    R_BILGE + (R_BILGE - off) * math.sin(th)))
    for z in np.linspace(R_BILGE, zw, 6)[1:]:
        pts.append((HB - off, z))
    return np.array(pts)


def _half_upper(zw, off=0.0):
    z = np.linspace(zw, D, 14)
    return np.stack([np.full_like(z, HB - off), z], 1)


def _sections(st, off=0.0):
    zw = _zw(st)
    lo = _half_lower(zw, off)
    full = np.concatenate([lo[::-1] * [-1, 1], lo[1:]])
    up = _half_upper(zw, off)
    return (_map(full[:, 0], full[:, 1], st),
            _map(up[:, 0], up[:, 1], st),
            _map(-up[:, 0], up[:, 1], st))


def _hull_ref(c):
    return c - np.stack([np.full(len(c), SX), c[:, 1],
                         np.full(len(c), KZ + D * 0.55)], 1)


def _ring(st):
    lo, us, up = _sections(st)
    return np.concatenate([up[::-1], lo[1:-1], us])


def hull(g):
    segs = [  # stations, lower mat, upper mat
        ([("mid", y) for y in (-8.0, Y_OPEN)], "primer", "primer"),
        ([("mid", y) for y in (-24.0, -8.0)], "paint_red_hull", "primer"),
        ([("mid", y) for y in (Y_BOW, -24.0)], "paint_red_hull",
         "paint_grey_hull"),
        ([("bow", t) for t in np.linspace(0.5, 0.0, 22)], "paint_red_hull",
         "paint_grey_hull"),
        ([("bow", t) for t in np.linspace(1.0, 0.5, 30)], "paint_red_hull",
         "paint_grey_hull"),
    ]
    for sts, mlo, mup in segs:
        secs = [_sections(st) for st in sts]
        for k, mat in ((0, mlo), (1, mup), (2, mup)):
            P = np.array([s[k] for s in secs])
            g.add(orient(grid(P, mat, True, "hull"), _hull_ref))
        if sts[0][0] == "mid":       # inner skin (primer), plate thickness
            secs = [_sections(st, 0.03) for st in sts]
            for k in range(3):
                P = np.array([s[k] for s in secs])
                g.add(orient(grid(P, "primer", True, "hull_in"),
                             lambda c: -_hull_ref(c)))
            # cut edge at the open end: shell thickness strip
            if sts[-1][1] == Y_OPEN:
                a = _ring(("mid", Y_OPEN))
                secs_o = _sections(("mid", Y_OPEN), 0.03)
                b = np.concatenate([secs_o[2][::-1], secs_o[0][1:-1],
                                    secs_o[1]])
                g.add(grid(np.array([a, b]), "primer", False, "cut"))
    # weld seams at block joints (beads)
    for st in (("mid", -8.0), ("mid", -24.0), ("mid", Y_BOW), ("bow", 0.5)):
        g.add(sweep(_ring(st), 0.045, "steel_dark", 6, (0, 1, 0)))
    for side in (-1, 1):
        for zu in (15.0, 3.6 + 0.0):
            if zu < R_BILGE + 0.5:
                continue
            P = [_map(side * HB, zu, ("mid", y)) for y in (Y_OPEN, Y_BOW)]
            P += [_map(side * HB, zu, ("bow", t))
                  for t in np.linspace(0.03, 0.97, 30)]
            g.add(sweep(np.array(P), 0.04, "steel_dark", 6, (0, 0, 1)))
    g.add(ell(BULB_C, BULB_R, "paint_red_hull", 28, 16, name="bulb"))
    # stem bar
    P = np.array([_map(0.0, zu, ("bow", 1.0)) for zu in np.linspace(0, D, 24)])
    g.add(sweep(P, 0.5, "paint_grey_hull", 12, (1, 0, 0)))
    P = np.array([_map(0.0, 0.0, ("bow", t)) for t in np.linspace(0.85, 1, 8)])
    g.add(sweep(P, 0.42, "paint_red_hull", 10, (1, 0, 0)))


def _floor_strip(y, side, mat="primer"):
    """Double-bottom floor (transverse plate) between shell and inner bottom
    + hopper, one side, as a ruled strip."""
    lo = _half_lower(HOP_Z)
    top = np.array([(0, DB_H), (HOP_X, DB_H), (HB, HOP_Z)])

    def resample(P, n):
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                          axis=1))])
        s = np.linspace(0, d[-1], n)
        return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1)
    a, b = resample(lo, 30), resample(top, 30)
    A = _map(side * a[:, 0], a[:, 1], ("mid", y))
    Bp = _map(side * b[:, 0], b[:, 1], ("mid", y))
    return grid(np.array([A, Bp]), mat, False, "floor")


def hull_interior(g):
    y0, y1 = Y_BOW, Y_OPEN
    L_ = y1 - y0
    yc = (y0 + y1) / 2
    zt = KZ + DB_H
    # inner bottom + hoppers
    g.add(box((SX, yc, zt), (2 * HOP_X, L_ - 0.1, 0.04), "paint_grey_hull"))
    for s in (-1, 1):
        g.add(beam((SX + s * HOP_X, yc, zt), (SX + s * (HB - 0.03), yc,
                                               KZ + HOP_Z), L_ - 0.1, 0.04,
                   "paint_grey_hull", "hopper"))
    # double bottom girders
    for xo in (-8.0, -4.0, 0.0, 4.0, 8.0):
        g.add(box((SX + xo, yc, KZ + DB_H / 2), (0.03, L_ - 0.1, DB_H - 0.05),
                  "primer"))
    ys = np.arange(Y_OPEN - 1.6, y0, -FRAME_DY)
    for y in ys:
        for s in (-1, 1):
            g.add(_floor_strip(y, s))
            # side web frame
            g.add(box((SX + s * (HB - 0.5), y, KZ + (HOP_Z + D) / 2),
                      (1.0, 0.03, D - HOP_Z), "primer"))
            g.add(box((SX + s * (HB - 1.0), y, KZ + (HOP_Z + D) / 2),
                      (0.03, 0.3, D - HOP_Z), "primer"))
    # side stringers and longitudinals
    for s in (-1, 1):
        for zu in (13.0, 18.0):
            g.add(box((SX + s * (HB - 0.6), yc, KZ + zu), (1.2, L_ - 0.1,
                                                            0.03), "primer"))
        for zu in np.arange(HOP_Z + 0.8, D - 0.5, 0.8):
            g.add(box((SX + s * (HB - 0.15), yc, KZ + zu),
                      (0.27, L_ - 0.1, 0.025), "primer"))
            g.add(box((SX + s * (HB - 0.28), yc, KZ + zu - 0.03),
                      (0.025, L_ - 0.1, 0.08), "primer"))
    # transverse bulkheads at y = -24 and y = Y_BOW
    poly = np.array([(-HOP_X, DB_H), (HOP_X, DB_H), (HB - 0.03, HOP_Z),
                     (HB - 0.03, D), (-HB + 0.03, D), (-HB + 0.03, HOP_Z)])
    for yb, mat in ((-24.0, "primer"), (Y_BOW, "paint_grey_hull")):
        # frame(y axis): side = -x, up = z
        p0, p1 = np.array([SX, yb - 0.02, KZ]), np.array([SX, yb + 0.02, KZ])
        loc = np.stack([-poly[:, 0], poly[:, 1]], 1)[::-1]
        g.add(extrude(loc, p0, p1, mat, "bulkhead"))
    # stiffeners on the -24 bulkhead's open (+y) face
    for xo in np.arange(-HB + 1.0, HB - 0.9, 0.85):
        zb = DB_H if abs(xo) <= HOP_X else DB_H + (abs(xo) - HOP_X) * (
            (HOP_Z - DB_H) / (HB - HOP_X))
        g.add(box((SX + xo, -24.0 + 0.17, KZ + (zb + D - 0.9) / 2),
                  (0.025, 0.3, D - 0.9 - zb), "primer"))
    for zu in (9.0, 16.0):
        g.add(box((SX, -24.0 + 0.6, KZ + zu), (B - 0.2, 1.2, 0.03), "primer"))
    # deck: hatch opening over the -40..-24 hold, beams over the open part
    dz = DECK_Z - 0.02
    hx0, hx1, hy0, hy1 = -9.0, 9.0, -32.5, -26.5
    for (xa, xb, ya, yb) in ((-HB, hx0, Y_BOW, -24.0), (hx1, HB, Y_BOW, -24.0),
                             (hx0, hx1, Y_BOW, hy0), (hx0, hx1, hy1, -24.0)):
        g.add(box((SX + (xa + xb) / 2, (ya + yb) / 2, dz), (xb - xa, yb - ya,
                                                            0.04),
                  "paint_grey_hull"))
    for (xa, xb, ya, yb) in ((hx0, hx1, hy0, hy0), (hx0, hx1, hy1, hy1),
                             (hx0, hx0, hy0, hy1), (hx1, hx1, hy0, hy1)):
        g.add(box((SX + (xa + xb) / 2, (ya + yb) / 2, DECK_Z + 0.75),
                  (max(xb - xa, 0.05) + 0.05, max(yb - ya, 0.05) + 0.05, 1.5),
                  "paint_grey_hull"))
    # partial deck plating on the -24..-8 block (starboard half), beams
    g.add(box((SX + HB / 2, -18.0, dz), (HB, 12.0, 0.04), "primer"))
    for y in ys[ys > -24]:
        g.add(box((SX, y, DECK_Z - 0.42), (B - 0.1, 0.025, 0.8), "primer"))
        g.add(box((SX, y, DECK_Z - 0.81), (B - 0.1, 0.25, 0.025), "primer"))
    for xo in (-6.0, 6.0):
        g.add(box((SX + xo, (-24 + Y_OPEN) / 2, DECK_Z - 0.45),
                  (0.025, Y_OPEN + 24 - 0.1, 0.85), "primer"))
        g.add(box((SX + xo, (-24 + Y_OPEN) / 2, DECK_Z - 0.86),
                  (0.35, Y_OPEN + 24 - 0.1, 0.025), "primer"))
    # bow deck (forecastle) as a grid following the deck edge
    ts = np.linspace(0, 1, 40)
    rows = []
    for t in ts:
        e = _map(np.array([-HB, HB]), np.array([D, D]), ("bow", t))
        rows.append(np.linspace(e[0], e[1], 9))
    P = np.array(rows)
    P[..., 2] = dz
    g.add(orient(grid(P, "paint_grey_hull", False, "deck"),
                 lambda c: np.tile([0, 0, 1.0], (len(c), 1))))
    # deck railings (temporary) along the built deck edges
    for s in (-1, 1):
        edge = [_map(s * (HB - 0.3), D, ("bow", t)) for t in
                np.linspace(1, 0, 12)] + [_map(s * (HB - 0.3), D, ("mid", -24.0))]
        for a, b in zip(edge[:-1], edge[1:]):
            g.add(railing(np.array(a) * [1, 1, 0] + [0, 0, DECK_Z],
                          np.array(b) * [1, 1, 0] + [0, 0, DECK_Z], GALV))
    g.add(railing(np.array([SX - HB + 0.3, -24.3, DECK_Z]),
                  np.array([SX - 0.2, -24.3, DECK_Z]), GALV))
    g.add(railing(np.array([SX + 0.2, -12.2, DECK_Z]),
                  np.array([SX + HB - 0.3, -12.2, DECK_Z]), GALV))
    g.add(railing(np.array([SX + 0.2, -24.0, DECK_Z]),
                  np.array([SX + 0.2, -12.2, DECK_Z]), GALV))
    deck_fittings(g)
    # deck clutter: tool container, gas bundles, welding sets
    container(g, (SX - 6.5, -50.5, DECK_Z), math.pi / 2, 6.06,
              "container_blue")
    for k, (x, y) in enumerate(((SX + 5, -48), (SX + 7.5, -46.5))):
        gas_rack(g, (x, y, DECK_Z), 0.3 * k)
    for x, y in ((SX - 6, -45), (SX + 3, -52), (SX + 10, -18)):
        welding_set(g, (x, y, DECK_Z), 0.4)


def deck_fittings(g):
    z = DECK_Z
    # windlasses on the forecastle
    t = 0.72
    yw = _map(0.0, D, ("bow", t))[1]
    for s in (-1, 1):
        x = SX + s * 3.2
        g.add(box((x, yw, z + 0.3), (2.2, 2.6, 0.6), "paint_grey_hull"))
        g.add(tube((x - 1.0, yw, z + 1.1), (x + 1.0, yw, z + 1.1), 0.55,
                   "steel_dark", seg=20))
        g.add(tube((x - 0.4, yw, z + 1.1), (x + 0.4, yw, z + 1.1), 0.75,
                   "paint_grey_hull", seg=20))
        g.add(box((x + s * 1.6, yw + 0.4, z + 0.6), (1.0, 1.2, 1.2),
                  "paint_grey_hull"))
        yc = _map(0.0, D, ("bow", 0.86))[1]
        g.add(tube((x * 0.6 + SX * 0.4, yc, z), (x * 0.6 + SX * 0.4, yc,
                                                  z + 0.4), 0.35,
                   "steel_dark", seg=14))
    # bollards along both sides
    for st in (("bow", 0.15), ("bow", 0.45), ("mid", -30.0)):
        p = _map(HB, D, st)
        for s in (-1, 1):
            x = SX + s * (p[0] - SX - 1.6)
            g.add(box((x, p[1], z + 0.04), (0.9, 1.9, 0.08), "steel_dark"))
            for dy in (-0.5, 0.5):
                g.add(tube((x, p[1] + dy, z + 0.08), (x, p[1] + dy, z + 0.75),
                           0.24, "steel_dark", seg=14))
    # vent goosenecks and manholes
    for (dx, y) in ((-10.0, -40.0), (10.0, -40.0), (-6.0, -52.0), (7.0, -50.0),
                    (-12.0, -25.5), (12.0, -25.5)):
        x = SX + dx
        g.add(tube((x, y, z), (x, y, z + 1.1), 0.14, "paint_grey_hull", seg=12))
        a = np.linspace(0, math.pi, 9)
        P = np.stack([np.full(9, x), y + 0.25 - 0.25 * np.cos(a),
                      z + 1.1 + 0.25 * np.sin(a)], 1)
        g.add(sweep(P, 0.14, "paint_grey_hull", 12, (1, 0, 0)))
    for (dx, y) in ((-4.0, -38.0), (4.0, -38.0), (0.0, -46.0), (-3.0, -66.0)):
        g.add(tube((SX + dx, y, z), (SX + dx, y, z + 0.04), 0.4, "steel_dark",
                   seg=16))


def welding_set(g, p, yaw):
    x, y, z = p
    parts = [box((0, 0, 0.45), (0.6, 0.9, 0.7), "paint_white"),
             box((0, 0, 0.83), (0.62, 0.92, 0.06), "steel_dark"),
             box((0, 0.46, 0.55), (0.4, 0.02, 0.3), "steel_dark")]
    parts += wheel((0.0, -0.3, 0.12), 0.12, 0.7)
    parts.append(sweep([(0.2, 0.45, 0.4), (0.5, 1.0, 0.05), (1.4, 1.6, 0.04),
                        (2.2, 1.2, 0.04)], 0.02, "rubber", 6))
    g.extend(place(parts, yaw, (x, y, z)))


def gas_rack(g, p, yaw):
    x, y, z = p
    parts = [box((0, 0, 0.05), (1.0, 0.8, 0.1), "steel_dark")]
    for i in range(3):
        for j in range(3):
            parts.append(tube((-0.3 + 0.3 * i, -0.25 + 0.25 * j, 0.1),
                              (-0.3 + 0.3 * i, -0.25 + 0.25 * j, 1.55), 0.11,
                              "paint_white" if (i + j) % 2 else "steel_dark",
                              seg=10))
    for zz in (0.6, 1.3):
        parts.append(railing(np.array([-0.5, -0.4, zz - 0.5]),
                             np.array([0.5, -0.4, zz - 0.5]), GALV, h=0.5))
    for dx, dy in ((-0.5, -0.4), (0.5, -0.4), (-0.5, 0.4), (0.5, 0.4)):
        parts.append(tube((dx, dy, 0.1), (dx, dy, 1.7), 0.03, GALV, seg=6))
    parts.append(box((0, 0, 1.72), (1.05, 0.85, 0.04), GALV))
    g.extend(place(parts, yaw, (x, y, z)))


# ---- keel blocks, scaffolding, stairs ------------------------------------------
def keel_stack(g, x, y, top, cross=False):
    base = max(0.3, top - 0.85)
    n = max(1, int(round(base / 0.9)))
    h = base / n
    for k in range(n):
        sz = (1.3, 2.2) if k % 2 == 0 else (1.5, 1.9)
        g.add(box((x, y, h * k + h / 2), (sz[0], sz[1], h - 0.02), "concrete"))
    g.add(box((x, y, base + 0.22), (1.0, 1.8, 0.44), "steel_dark"))
    zz = base + 0.44
    for k in range(2):
        h = (top - 0.005 - zz) / (2 - k)
        if (k % 2) ^ cross:
            g.add(box((x, y, zz + h / 2), (1.2, 0.35 * 3, h), "wood"))
        else:
            for d in (-0.35, 0.0, 0.35):
                g.add(box((x + d, y, zz + h / 2), (0.3, 1.7, h * 0.98), "wood"))
        zz += h


def keel_blocks(g):
    for y in np.arange(Y_OPEN + 16.0, Y_END + 3.0, -2.4):
        if y >= Y_BOW:
            for xo in (-9.0, 0.0, 9.0):
                keel_stack(g, SX + xo, y, KZ)
        else:
            t = (Y_BOW - y) / (BOW_LEN * 0.86)
            top = KZ + _zb(min(t, 1.0)) if t <= 0.97 else 1e9
            dy = (y - BULB_C[1]) / BULB_R[1]
            if abs(dy) < 0.8:
                top = min(top, BULB_C[2] - BULB_R[2] * math.sqrt(1 - dy * dy))
            if top > 1e8:
                continue
            hw = A_FLAT * max(G_MIN, 1 - min(t, 1.0) ** 1.15)
            keel_stack(g, SX, y, top)
            if hw > 9.5:
                for xo in (-9.0, 9.0):
                    keel_stack(g, SX + xo, y, top)
    # side shores under the bilge (steel props) in the parallel body
    for y in np.arange(Y_BOW + 2.0, Y_OPEN, 8.0):
        for s in (-1, 1):
            p0 = np.array([SX + s * (HB + 1.2), y, 0.1])
            p1 = np.array([SX + s * (HB - 0.9), y, KZ + 0.45])
            g.add(tube(p0, p1, 0.11, "steel_dark", seg=10))
            g.add(box(p0 + [0, 0, 0.05], (0.8, 0.8, 0.1), "wood"))


def scaffold(g, x_in, side, y0, y1, z_top, bay=2.0, lift=2.0, depth=1.2):
    r = 0.026
    xo = x_in + side * depth
    ys = np.arange(y0, y1 + 1e-6, bay)
    zs = np.arange(lift, z_top + 1e-6, lift)
    for x in (x_in, xo):
        for y in ys:
            g.add(tube((x, y, 0.06), (x, y, z_top + 1.1), r, GALV, seg=6,
                       caps=False))
            g.add(box((x, y, 0.03), (0.25, 0.6, 0.06), "wood"))
    for z in zs:
        for x in (x_in, xo):
            g.add(tube((x, y0, z), (x, y1, z), r, GALV, seg=6, caps=False))
        for dz in (0.5, 1.0):
            g.add(tube((xo, y0, z + dz), (xo, y1, z + dz), r, GALV, seg=6,
                       caps=False))
        for y in ys:
            g.add(tube((x_in - side * 0.15, y, z - 0.05),
                       (xo + side * 0.15, y, z - 0.05), r, GALV, seg=6,
                       caps=False))
        for k in range(4):
            xc = x_in + side * (0.17 + k * 0.29)
            for a, b in zip(ys[:-1], ys[1:]):
                g.add(box((xc, (a + b) / 2, z - 0.05 + r + 0.02),
                          (0.24, b - a - 0.02, 0.04), "wood"))
        g.add(box((xo + side * 0.02, (y0 + y1) / 2, z + 0.09),
                  (0.02, y1 - y0, 0.15), "wood"))  # toe board
    for i, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
        if i % 3:
            continue
        for j, (za, zb) in enumerate(zip(np.r_[0.2, zs[:-1]], zs)):
            p, q = (a, b) if j % 2 == 0 else (b, a)
            g.add(tube((xo + side * 0.05, p, za), (xo + side * 0.05, q, zb),
                       r, GALV, seg=6, caps=False))


def stair_tower(g, x0, y0, z_top, w=2.6, l=4.6, bridge=None):
    """Scaffold stair tower: corner x0..x0+w, y0..y0+l; switchback flights,
    each 2 m lift split into two 1 m flights."""
    r = 0.03
    xs, ys = (x0, x0 + w), (y0, y0 + l)
    for x in xs:
        for y in ys:
            g.add(tube((x, y, 0.06), (x, y, z_top + 1.1), r, GALV, seg=6,
                       caps=False))
            g.add(box((x, y, 0.03), (0.4, 0.4, 0.06), "wood"))
    land = 1.0
    nlev = int(round(z_top / 1.0))
    for k in range(nlev):
        z = k * 1.0
        up_y = k % 2 == 0
        ya, yb = (y0 + land, y0 + l - land) if up_y else (y0 + l - land,
                                                           y0 + land)
        xa, xb = (x0 + 0.1, x0 + w / 2 - 0.05) if up_y else (x0 + w / 2 + 0.05,
                                                              x0 + w - 0.1)
        for x in (xa, xb):
            g.add(beam((x, ya, z + 0.12), (x, yb, z + 1.0), 0.04, 0.18, GALV,
                       "stringer"))
        n = 6
        for i in range(1, n):
            f = i / n
            g.add(box(((xa + xb) / 2, ya + (yb - ya) * f, z + f * 1.0),
                      (xb - xa, 0.26, 0.03), GALV))
        xr = x0 if up_y else x0 + w
        g.add(tube((xr, ya, z + 1.0), (xr, yb, z + 2.0), r, GALV, seg=6,
                   caps=False))
        # landing at the far end
        yl = y0 + l - land / 2 if up_y else y0 + land / 2
        g.add(box((x0 + w / 2, yl, z + 1.0), (w, land, 0.04), GALV))
    for z in np.arange(1.0, z_top + 0.1, 1.0):
        for x in xs:
            g.add(tube((x, y0, z + 1.0), (x, y0 + l, z + 1.0), r, GALV, seg=6,
                       caps=False))
    g.add(box((x0 + w / 2, y0 + l / 2, z_top), (w, l, 0.05), GALV))
    if bridge is not None:      # gangway to the deck: (x_end,)
        xe = bridge
        xa, xb = sorted((x0 if xe < x0 else x0 + w, xe))
        yc = y0 + l / 2
        g.add(box(((xa + xb) / 2, yc, z_top), (xb - xa, 1.0, 0.05), GALV))
        for dy in (-0.5, 0.5):
            g.add(railing(np.array([xa, yc + dy, z_top]),
                          np.array([xb, yc + dy, z_top]), GALV))
    # hazard-striped access gate at the foot
    g.add(stripe_box((x0, y0 - 0.2), (x0 + w, y0 - 0.2), 0.08, 1.0, 1.12))


def ship_access(g):
    xs = SX + HB + 0.35
    scaffold(g, xs, 1, Y_BOW + 2.0, -4.0, DECK_Z - 0.6)
    stair_tower(g, xs, Y_BOW - 2.8, DECK_Z - 0.6, w=2.4)
    # port side stair tower near the bow with a gangway to the deck edge
    xe = _map(-HB, D, ("bow", (Y_BOW - (-50.0)) / BOW_LEN))[0]
    stair_tower(g, xe - 6.0, -52.5, DECK_Z, bridge=xe + 0.6)
    # short scaffold at the open end inside the double bottom cut
    scaffold(g, SX - HB + 1.5, 1, Y_OPEN + 1.0, Y_OPEN + 7.0, 6.0, depth=1.2)


# ---- blocks --------------------------------------------------------------------
def bilge_block(sx, sy, sz, r, shell="primer", inner="primer", lugs=True):
    """Lower side/bilge hull block in local coords centred at the origin:
    curved shell on -x (bottom + bilge + side), double bottom with floors
    and girders, side web frames and longitudinals; open ends (±y), open
    top and inboard (+x) side."""
    g = Group()
    xs, xi = -sx / 2, sx / 2
    zb, zt = -sz / 2, sz / 2
    db = 1.8
    zib = zb + db
    xh = xs + sx * 0.32           # hopper foot
    zh = zb + sz * 0.42           # hopper top at the side shell
    prof = [(x, zb) for x in np.linspace(xi, xs + r, 4)]
    prof += [(xs + r - r * math.sin(a), zb + r - r * math.cos(a))
             for a in np.linspace(0, math.pi / 2, 14)[1:]]
    prof += [(xs, z) for z in np.linspace(zb + r, zt, 5)[1:]]
    prof = np.array(prof)
    for yy, mat, off in ((0, shell, 0.0), (0, inner, 0.03)):
        pr = prof.copy()
        if off:
            cx, cz = xs + r, zb + r
            d = pr - [cx, cz]
            m = (pr[:, 0] < cx) & (pr[:, 1] < cz)
            pr[m] -= d[m] / np.linalg.norm(d[m], axis=1)[:, None] * off
            pr[pr[:, 1] <= zb + 1e-9, 1] += off
            pr[np.abs(pr[:, 0] - xs) < 1e-9, 0] += off
        P = np.array([[(x, y, z) for x, z in pr] for y in (-sy / 2, sy / 2)])
        part = grid(P, mat, True, "shell")
        sign = 1 if off == 0 else -1
        g.add(orient(part, lambda c, s=sign: s * (c - [xs + r * 1.5, 0,
                                                       zb + r * 1.5])
                     * [1, 0, 1]))
    # inner bottom + hopper
    g.add(box(((xh + xi) / 2, 0, zib), (xi - xh, sy, 0.04), inner))
    g.add(beam((xh, 0, zib), (xs + 0.03, 0, zh), sy, 0.04, inner, "hopper"))
    # girders
    for x in np.arange(xi - 0.05, xh, -2.6):
        g.add(box((x, 0, (zb + zib) / 2), (0.03, sy, db), inner))
    # floors & web frames
    ys = np.linspace(-sy / 2 + 0.05, sy / 2 - 0.05,
                     max(2, int(round(sy / FRAME_DY)) + 1))
    top = np.array([(xi, zib), (xh, zib), (xs, zh)])

    def res(P, n):
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                          axis=1))])
        s = np.linspace(0, d[-1], n)
        return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1)
    lo = prof[prof[:, 1] <= zh + 1e-9]
    lo = np.vstack([lo, [(xs, zh)]])
    a, b = res(lo, 28), res(top, 28)
    for y in ys:
        A = np.stack([a[:, 0], np.full(28, y), a[:, 1]], 1)
        Bp = np.stack([b[:, 0], np.full(28, y), b[:, 1]], 1)
        g.add(grid(np.array([A, Bp]), inner, False, "floor"))
        g.add(box((xs + 0.5, y, (zh + zt) / 2), (1.0, 0.03, zt - zh), inner))
        g.add(box((xs + 1.0, y, (zh + zt) / 2), (0.03, 0.3, zt - zh), inner))
    for z in np.arange(zh + 0.8, zt - 0.3, 0.8):
        g.add(box((xs + 0.15, 0, z), (0.27, sy, 0.025), inner))
    g.add(box((xs + 0.6, 0, (zh + zt) / 2 + 0.4), (1.2, sy, 0.03), inner))
    # deck stringer strip on top of the side shell
    g.add(box((xs + 0.8, 0, zt - 0.02), (1.6, sy, 0.04), inner))
    if lugs:
        for y in (-sy / 2 + 1.0, sy / 2 - 1.0):
            g.add(box((xs + 0.8, y, zt + 0.25), (0.05, 0.5, 0.5), "steel_dark"))
            g.add(box((xi - 3.0, y, zib + 0.25), (0.05, 0.5, 0.5), "steel_dark"))
    return g.parts


def db_block(sx, sy, h, mat="primer", top_mat="paint_grey_hull"):
    """Double-bottom block (flat), local, bottom at z=0, centred in x/y."""
    g = Group()
    g.add(box((0, 0, 0.02), (sx, sy, 0.04), mat))
    g.add(box((0, 0, h - 0.02), (sx, sy, 0.04), top_mat))
    for x in np.linspace(-sx / 2 + 0.02, sx / 2 - 0.02,
                         int(round(sx / 2.6)) + 1):
        g.add(box((x, 0, h / 2), (0.03, sy, h - 0.08), mat))
    for y in np.linspace(-sy / 2 + 0.6, sy / 2 - 0.6,
                         int(round(sy / FRAME_DY)) + 1):
        g.add(box((0, y, h / 2), (sx, 0.03, h - 0.08), mat))
    for x, y in ((-sx / 4, -sy / 4), (sx / 4, sy / 5), (0, -sy / 8)):
        g.add(tube((x, y, h), (x, y, h + 0.03), 0.4, "steel_dark", seg=16))
    for x in (-sx / 2 + 1, sx / 2 - 1):
        for y in (-sy / 2 + 1, sy / 2 - 1):
            g.add(box((x, y, h + 0.22), (0.05, 0.45, 0.45), "steel_dark"))
    return g.parts


def deck_block(sx, sy, mat="primer"):
    """Deck block lying upside down (plate at the bottom), stiffener grid
    on top. Local, bottom at z=0."""
    g = Group()
    g.add(box((0, 0, 0.02), (sx, sy, 0.04), "paint_grey_hull"))
    for x in np.arange(-sx / 2 + 0.4, sx / 2, 0.8):
        g.add(box((x, 0, 0.2), (0.025, sy, 0.32), mat))
        g.add(box((x + 0.03, 0, 0.35), (0.07, sy, 0.03), mat))
    for y in np.linspace(-sy / 2 + 0.3, sy / 2 - 0.3,
                         int(round(sy / FRAME_DY)) + 1):
        g.add(box((0, y, 0.45), (sx, 0.03, 0.85), mat))
        g.add(box((0, y, 0.88), (sx, 0.3, 0.03), mat))
    for x in (-sx / 4, sx / 4):
        g.add(box((x, 0, 0.45), (0.03, sy, 0.85), mat))
        g.add(box((x, 0, 0.88), (0.35, sy, 0.03), mat))
    return g.parts


def stands(g, pts, h):
    for x, y in pts:
        g.add(box((x, y, 0.04), (1.0, 1.0, 0.08), "steel_dark"))
        g.add(tube((x, y, 0.08), (x, y, h - 0.16), 0.18, "paint_yellow", seg=12))
        g.add(box((x, y, h - 0.08), (0.9, 0.9, 0.16), "wood"))


def yard_block(g, kind, c, yaw, size, h_support=1.2, mat="primer"):
    x, y = c
    sx, sy, sz = size
    if kind == "bilge":
        parts = bilge_block(sx, sy, sz, sz * 0.42, mat, mat, lugs=True)
        parts = place(parts, 0, (0, 0, sz / 2 + h_support))
        pts = [(px, py) for px in (-sx / 2 + 2, sx / 2 - 1.5)
               for py in (-sy / 2 + 1.5, 0, sy / 2 - 1.5)]
        # shell bottom is flat from x = xs+r .. xi
        pts = [(max(px, -sx / 2 + sz * 0.42 + 0.6), py) for px, py in pts]
    elif kind == "db":
        parts = place(db_block(sx, sy, sz, mat), 0, (0, 0, h_support))
        pts = [(px, py) for px in (-sx / 2 + 1.5, 0, sx / 2 - 1.5)
               for py in (-sy / 2 + 1.5, sy / 2 - 1.5)]
    else:
        parts = place(deck_block(sx, sy, mat), 0, (0, 0, h_support))
        pts = [(px, py) for px in (-sx / 2 + 1.5, sx / 2 - 1.5)
               for py in (-sy / 2 + 1.5, 0, sy / 2 - 1.5)]
    sg = Group()
    stands(sg, pts, h_support)
    g.extend(place(parts + sg.parts, yaw, (x, y, 0)))
    g.add(box((x, y, 0.015), (sx * abs(math.cos(yaw)) + sy * abs(math.sin(yaw))
                              + 3, sy * abs(math.cos(yaw)) + sx *
                              abs(math.sin(yaw)) + 3, 0.03), "concrete"))


# ---- the hanging block + lifting frame ---------------------------------------------
def hanging_block(g):
    cx, cy, cz = L.BLOCK_CENTER
    sx, sy, sz = L.BLOCK_SIZE
    g.extend(place(bilge_block(sx, sy, sz, 5.0, "primer", "primer", False), 0,
                   (cx, cy, cz)))
    hx = L.HOOK_X
    hz = L.HOOK_Z
    ztop = cz + sz / 2
    zib = cz - sz / 2 + 1.8
    zb0, zb1 = hz - 2.4, hz - 1.2        # main beam bottom/top
    zc = (zb0 + zb1) / 2
    ylen = max(abs(L.HOOK_Y[0]), abs(L.HOOK_Y[1])) + 3.4
    # main lifting beam along y (box girder) with end cross beams along x
    g.add(box((hx, cy, zc), (0.9, 2 * ylen, zb1 - zb0), "paint_yellow"))
    xa, xb = cx - sx / 2 + 0.8, cx + sx / 2 - 2.6
    ye = [cy - sy / 2 + 1.0, cy + sy / 2 - 1.0]
    for y in ye:
        g.add(box(((xa + xb) / 2, y, zc - 0.1), (xb - xa + 1.0, 0.7, 0.9),
                  "paint_yellow"))
        for x in (xa, xb):
            g.add(box((x, y, zb0 - 0.35), (0.06, 0.5, 0.55), "steel_dark"))
    for xx in (hx - 0.47, hx + 0.47):
        g.add(stripe_box((xx, cy - ylen), (xx, cy + ylen), 0.02, zc - 0.15,
                         zc + 0.15))
    # pad-eyes + shackle links up to the hooks
    for y in L.HOOK_Y:
        g.add(box((hx, y, zb1 + 0.3), (0.08, 0.6, 0.6), "steel_dark"))
        # sling grommets over both horns of the crane's ramshorn hook
        # (horn saddles at x +- 0.5, z_tip + 0.2) down to a shackle
        sh = np.array([hx, y, zb1 + 0.5])
        g.add(tube(sh + [0, -0.12, 0], sh + [0, 0.12, 0], 0.06, "steel",
                   seg=8))
        for sx in (-1, 1):
            c = np.array([hx + sx * 0.5, y, hz + 0.2])
            a_ = np.linspace(0, 2 * math.pi, 17)
            ring = c + 0.27 * np.stack([0 * a_, np.cos(a_), np.sin(a_)], 1)
            g.add(sweep(ring, 0.045, "steel_dark", 8, (1, 0, 0)))
            for dy in (-0.06, 0.06):
                g.add(tube(c + [0, dy, -0.27], sh + [sx * 0.05, dy, 0.03],
                           0.045, "steel_dark", seg=8))
    # slings to the block lugs (side-shell top and inner bottom)
    lug = {xa: (cx - sx / 2 + 0.8, ztop + 0.45),
           xb: (cx + sx / 2 - 3.0, zib + 0.45)}
    for y in ye:
        for x in (xa, xb):
            lx, lz = lug[x]
            g.add(tube((x, y, zb0 - 0.55), (lx, y, lz), 0.05, "steel_dark",
                       seg=8))
            g.add(box((lx, y, lz - 0.2), (0.05, 0.5, 0.5), "steel_dark"))
            g.add(tube((lx - 0.12, y, lz), (lx + 0.12, y, lz), 0.06, "steel",
                       seg=8))
    # tag lines hanging from the block corners
    for (x, y) in ((cx - sx / 2 + 0.3, cy - sy / 2 + 0.3),
                   (cx + sx / 2 - 0.3, cy + sy / 2 - 0.3)):
        zt = ztop if x < cx else cz - sz / 2 + 0.2
        P = [(x, y, zt), (x - 0.4, y + 0.2, zt * 0.5), (x - 0.6, y + 0.8, 1.2),
             (x - 0.2, y + 2.0, 0.03)]
        g.add(sweep(np.array(P), 0.012, "rubber", 5))


# ---- containers, office, plates ----------------------------------------------------
def container(g, p, yaw, length=12.19, mat="container_blue"):
    W, H = 2.44, 2.59
    parts = []
    hl, hw = length / 2, W / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(box((sx * (hl - 0.08), sy * (hw - 0.08), H / 2),
                             (0.16, 0.16, H), mat))
            for z in (0.08, H - 0.08):
                parts.append(box((sx * (hl - 0.09), sy * (hw - 0.09), z),
                                 (0.18, 0.18, 0.16), "steel_dark"))
    for sy in (-1, 1):
        for z, hh in ((0.09, 0.18), (H - 0.07, 0.14)):
            parts.append(box((0, sy * (hw - 0.06), z), (length - 0.3, 0.12,
                                                        hh), mat))
    for sx in (-1, 1):
        parts.append(box((sx * (hl - 0.06), 0, H - 0.1), (0.12, W - 0.3,
                                                          0.2), mat))
        parts.append(box((sx * (hl - 0.06), 0, 0.12), (0.12, W - 0.3, 0.24),
                         mat))
    # corrugated side walls (trapezoid, pitch 0.278)
    n = int((length - 0.32) / 0.278)
    xs = []
    for i in range(n):
        x0 = -hl + 0.16 + i * 0.278
        xs += [(x0, 0), (x0 + 0.07, 1), (x0 + 0.139, 1), (x0 + 0.209, 0)]
    xs.append((-hl + 0.16 + n * 0.278, 0))
    xs = np.array(xs)
    for sy in (-1, 1):
        yv = sy * (hw - 0.01 - 0.036 * (1 - xs[:, 1]))
        P = np.array([np.stack([xs[:, 0], yv, np.full(len(xs), z)], 1)
                      for z in (0.18, H - 0.14)])
        parts.append(orient(grid(P, mat, False, "corr"),
                            lambda c, s=sy: np.tile([0, s, 0.0], (len(c), 1))))
    # rear end wall corrugated (vertical), doors at +x
    m = int((W - 0.32) / 0.278)
    ys = []
    for i in range(m):
        y0 = -hw + 0.16 + i * 0.278
        ys += [(y0, 0), (y0 + 0.07, 1), (y0 + 0.139, 1), (y0 + 0.209, 0)]
    ys.append((-hw + 0.16 + m * 0.278, 0))
    ys = np.array(ys)
    xv = -(hl - 0.01 - 0.036 * (1 - ys[:, 1]))
    P = np.array([np.stack([xv, ys[:, 0], np.full(len(ys), z)], 1)
                  for z in (0.24, H - 0.2)])
    parts.append(orient(grid(P, mat, False, "corr"),
                        lambda c: np.tile([-1.0, 0, 0], (len(c), 1))))
    parts.append(box((hl - 0.03, 0, H / 2), (0.04, W - 0.3, H - 0.44), mat))
    parts.append(box((hl - 0.01, 0, H / 2), (0.02, 0.02, H - 0.44), "steel_dark"))
    for yb in (-0.85, -0.35, 0.35, 0.85):
        parts.append(tube((hl + 0.04, yb, 0.25), (hl + 0.04, yb, H - 0.2), 0.022,
                          GALV, seg=6))
        parts.append(box((hl + 0.03, yb + 0.06, 1.2), (0.04, 0.14, 0.06), GALV))
    parts.append(box((0, 0, H - 0.03), (length - 0.3, W - 0.2, 0.04), mat))
    parts.append(box((0, 0, 0.2), (length - 0.3, W - 0.2, 0.04), "wood"))
    g.extend(place(parts, yaw, p))


def office(g, p, yaw):
    """Two stacked site-office containers with an outside stair."""
    W, Lc, H = 2.44, 6.06, 2.9
    parts = []
    for lev in range(2):
        z0 = lev * (H + 0.02)
        parts.append(box((0, 0, z0 + H / 2), (Lc, W, H), "paint_white"))
        parts.append(box((0, 0, z0 + H - 0.05), (Lc + 0.06, W + 0.06, 0.1),
                         "steel_dark"))
        parts.append(box((0, 0, z0 + 0.06), (Lc + 0.06, W + 0.06, 0.12),
                         "steel_dark"))
        for xw in (-1.9, 0.0):
            parts.append(box((xw, -W / 2 - 0.01, z0 + 1.6), (1.2, 0.04, 1.0),
                             "glass"))
            parts.append(box((xw, -W / 2 - 0.035, z0 + 1.6), (1.3, 0.02, 1.1),
                             "steel_dark"))
        parts.append(box((Lc / 2 + 0.01, 0, z0 + 1.6), (0.04, 1.1, 0.9), "glass"))
        parts.append(box((1.9, -W / 2 - 0.02, z0 + 1.05), (0.9, 0.05, 2.05),
                         "steel_dark"))
        parts.append(box((-2.3, W / 2 + 0.25, z0 + 2.0), (0.8, 0.5, 0.55),
                         "paint_white"))
        parts.append(tube((-2.3, W / 2 + 0.505, z0 + 2.0),
                          (-2.3, W / 2 + 0.51, z0 + 2.0), 0.2, "steel_dark",
                          seg=16))
    # upper walkway + stair along the front (-y side)
    zt = H + 0.02
    parts.append(box((1.0, -W / 2 - 0.6, zt), (4.0, 1.2, 0.06), GALV))
    parts += railing(np.array([-1.0, -W / 2 - 1.2, zt]),
                     np.array([3.0, -W / 2 - 1.2, zt]), GALV)
    parts += railing(np.array([3.0, -W / 2 - 1.2, zt]),
                     np.array([3.0, -W / 2, zt]), GALV)
    x_top, x_bot = -1.0, -5.2
    yc = -W / 2 - 0.6
    for dy in (-0.5, 0.5):
        parts.append(beam((x_bot, yc + dy, 0.0), (x_top, yc + dy, zt), 0.04,
                          0.2, GALV, "stringer"))
        parts += railing(np.array([x_bot, yc + dy, 0.0]),
                         np.array([x_top, yc + dy, zt]), GALV)
    for i in range(1, 16):
        f = i / 16
        parts.append(box((x_bot + (x_top - x_bot) * f, yc, zt * f),
                         (0.26, 1.0, 0.03), GALV))
    for x in (-1.0, 1.0, 3.0):
        parts.append(tube((x, -W / 2 - 1.15, 0), (x, -W / 2 - 1.15, zt), 0.05,
                          GALV, seg=8))
    parts.append(box((0, -2.0, 0.015), (Lc + 4, W + 6, 0.03), "concrete"))
    parts.append(box((1.9, -W / 2 - 0.45, 0.1), (1.2, 0.9, 0.2), "steel"))
    g.extend(place(parts, yaw, p))


def plate_stack(g, p, yaw, Lp=12.0, Wp=2.6, n=16, rng=None, mat="steel"):
    parts = []
    z = 0.0
    for k in range(n):
        if k % 6 == 0:
            for x in (-Lp * 0.38, 0.0, Lp * 0.38):
                parts.append(box((x, 0, z + 0.06), (0.15, Wp + 0.3, 0.12),
                                 "wood"))
            z += 0.12
        t = 0.025 + 0.01 * rng.random()
        dx, dy = rng.normal(0, 0.06, 2)
        R = rot_z(rng.normal(0, 0.006))
        m = mat if rng.random() > 0.25 else "rust"
        parts.append(box((dx, dy, z + t / 2), (Lp + rng.normal(0, 0.1),
                                               Wp + rng.normal(0, 0.05), t),
                         m, R=R))
        z += t
    g.extend(place(parts, yaw, p))


def profile_bundle(g, p, yaw, Lp=10.0, rng=None):
    parts = []
    for row in range(3):
        for i in range(5 - row):
            x0 = (i - (4 - row) / 2) * 0.32
            z0 = 0.12 + row * 0.33
            parts.append(ibeam((x0, -Lp / 2, z0 + 0.15), (x0, Lp / 2, z0 + 0.15),
                               0.2, 0.3, 0.015, 0.01, "steel" if row else
                               "rust"))
    for y in (-Lp * 0.35, Lp * 0.35):
        parts.append(box((0, y, 0.06), (1.9, 0.15, 0.12), "wood"))
    g.extend(place(parts, yaw, p))


def pickup(g, p, yaw, mat="paint_white"):
    parts = []
    for yy in (-1.6, 1.6):
        for sx in (-1, 1):
            parts += wheel((sx * 0.8, yy, 0.38), 0.38, 0.26, seg=16)
    parts.append(box((0, 0, 0.75), (1.85, 5.2, 0.6), mat))
    parts.append(box((0, 0.5, 1.4), (1.75, 2.1, 0.75), mat))
    parts.append(box((0, 1.56, 1.42), (1.6, 0.04, 0.6), "glass"))
    for sx in (-1, 1):
        parts.append(box((sx * 0.885, 0.55, 1.45), (0.02, 1.8, 0.5), "glass"))
        parts.append(box((sx * 0.9, -1.65, 1.2), (0.05, 1.8, 0.35), mat))
    parts.append(box((0, -2.52, 1.2), (1.85, 0.05, 0.35), mat))
    parts.append(box((0, 2.62, 0.7), (1.7, 0.06, 0.3), "steel_dark"))
    parts.append(box((0, 0.5, 1.8), (0.9, 0.2, 0.08), "vest_orange"))
    g.extend(place(parts, yaw, p))


def skip_bin(g, p, yaw, mat="container_blue"):
    poly = np.array([(-1.0, 0.0), (1.0, 0.0), (1.6, 1.5), (-1.6, 1.5)])
    x, y, z = p
    parts = [extrude(poly[::-1] * [1, 1], (0, -0.9, 0), (0, 0.9, 0), mat,
                     "skip")]
    parts.append(box((0, 0, 1.46), (3.0, 1.7, 0.05), "rust"))
    g.extend(place(parts, yaw, p))


def pipe_stack(g, p, yaw, Lp=9.0, r=0.32, rows=3, mat="steel"):
    parts = []
    for row in range(rows):
        n = 5 - row
        for i in range(n):
            xx = (i - (n - 1) / 2) * 2 * r
            zz = 0.15 + r + row * r * 1.73
            parts += tube((xx, -Lp / 2, zz), (xx, Lp / 2, zz), r,
                          mat if (i + row) % 3 else "rust", seg=18)
    for yy in (-Lp * 0.35, Lp * 0.35):
        parts.append(box((0, yy, 0.075), (5 * 2 * r + 0.4, 0.2, 0.15), "wood"))
    g.extend(place(parts, yaw, p))


def cable_drum(g, p, yaw, r=1.0, w=0.9):
    parts = []
    for s in (-1, 1):
        parts += tube((s * w / 2, 0, r), (s * (w / 2 + 0.06), 0, r), r, "wood",
                      seg=24)
    parts += tube((-w / 2, 0, r), (w / 2, 0, r), r * 0.6, "rubber", seg=20)
    g.extend(place(parts, yaw, p))


# ---- vehicles -----------------------------------------------------------------
def mobile_crane(g, p, yaw, slew, elev=math.radians(60), boom=31.0):
    parts = []
    for yy in (-4.6, -3.0, 2.6, 4.2):
        for s in (-1, 1):
            parts += wheel((s * 1.05, yy, 0.62), 0.62, 0.55)
    parts.append(box((0, 0, 1.0), (1.2, 12.6, 0.6), "steel_dark"))
    parts.append(box((0, -0.6, 1.6), (2.75, 10.8, 0.55), "paint_white"))
    parts.append(stripe_box((-1.38, -6.0), (1.38, -6.0), 0.04, 1.35, 1.85))
    parts.append(box((-0.62, 5.6, 2.35), (1.35, 1.7, 1.9), "paint_white"))
    parts.append(box((-0.62, 6.46, 2.7), (1.2, 0.04, 0.9), "glass"))
    parts.append(box((-1.30, 5.7, 2.7), (0.04, 1.3, 0.8), "glass"))
    parts.append(box((0.55, 5.5, 1.95), (1.4, 1.9, 0.9), "paint_white"))
    for yy in (-5.7, 4.9):
        parts.append(beam((-3.7, yy, 1.15), (3.7, yy, 1.15), 0.4, 0.45,
                          "paint_white", "outrigger"))
        for s in (-1, 1):
            parts.append(tube((s * 3.55, yy, 0.25), (s * 3.55, yy, 1.1), 0.16,
                              "steel", seg=10))
            parts.append(tube((s * 3.55, yy, 0.17), (s * 3.55, yy, 0.27), 0.38,
                              "steel_dark", seg=16))
            parts.append(box((s * 3.55, yy, 0.085), (1.5, 1.5, 0.17), "wood"))
    # superstructure (local frame: boom towards +y), pivot at y = -2.2
    sp = []
    sp.append(tube((0, 0, 1.88), (0, 0, 2.25), 1.25, "steel_dark", seg=24))
    sp.append(box((0.75, -1.0, 2.95), (1.3, 4.6, 1.4), "paint_white"))
    sp.append(box((0, -3.9, 2.9), (2.7, 1.1, 1.5), "container_red"))
    sp.append(box((-1.05, 1.3, 3.05), (0.85, 1.9, 1.5), "paint_white"))
    sp.append(box((-1.05, 2.26, 3.2), (0.75, 0.04, 1.0), "glass"))
    sp.append(box((-1.49, 1.3, 3.3), (0.04, 1.5, 0.8), "glass"))
    P0 = np.array([0, -1.6, 3.6])
    d = np.array([0, math.cos(elev), math.sin(elev)])
    secs = [(0.0, 11.5, 1.0, 1.25), (10.3, 21.0, 0.84, 1.05),
            (19.8, boom, 0.68, 0.86)]
    for a, b, w, h in secs:
        sp.append(beam(P0 + d * a, P0 + d * b, w, h, "paint_yellow", "boom"))
    tip = P0 + d * boom
    sp.append(box(tip + d * 0.4 + [0, 0, -0.1], (0.7, 1.2, 0.9), "paint_yellow"))
    sp.append(tube(tip + d * 0.8 + [-0.3, 0, 0], tip + d * 0.8 + [0.3, 0, 0],
                   0.45, "steel_dark", seg=16))
    sp.append(tube((0, 0.4, 2.4), P0 + d * 6.0 - [0, -0.3, 0.7], 0.22, "steel",
                   seg=12))
    hook_z = 9.0
    top = tip + d * 0.8 + [0, 0.45, 0]
    for dx in (-0.12, 0.12):
        sp.append(tube(top + [dx, 0, 0], (top[0] + dx, top[1], hook_z + 0.9),
                       0.025, "steel_dark", seg=6, caps=False))
    hk = np.array([top[0], top[1], hook_z])
    sp.append(box(hk + [0, 0, 0.45], (0.45, 0.9, 0.9), "paint_yellow"))
    sp.append(box(hk + [0, 0, 0.45], (0.5, 0.5, 0.6), "steel_dark"))
    sp.append(tube(hk, hk - [0, 0, 0.5], 0.09, "steel_dark", seg=8))
    # hanging profile bundle
    lz = 3.2
    for s in (-1, 1):
        sp.append(tube(hk - [0, 0, 0.5], hk + [0, s * 3.0, lz + 1.05 - hook_z],
                       0.03, "steel_dark", seg=6))
    for i in range(4):
        x0 = (i - 1.5) * 0.3
        sp.append(ibeam(hk + [x0, -4.5, lz + 0.5 - hook_z],
                        hk + [x0, 4.5, lz + 0.5 - hook_z], 0.2, 0.3, 0.015,
                        0.01, "steel"))
    parts += place(sp, slew, (0, -2.2, 0))
    g.extend(place(parts, yaw, p))


def forklift(g, p, yaw, load=True, rng=None):
    parts = []
    for yy, r in ((0.9, 0.55), (-1.4, 0.45)):
        for s in (-1, 1):
            parts += wheel((s * 0.78, yy, r), r, 0.38)
    parts.append(box((0, -0.25, 0.95), (1.5, 2.9, 0.9), "paint_yellow"))
    parts.append(box((0, -1.85, 1.05), (1.55, 0.55, 1.3), "paint_yellow"))
    parts.append(box((0, -0.6, 1.55), (0.55, 0.5, 0.2), "rubber"))
    parts.append(box((0, -0.85, 1.85), (0.55, 0.1, 0.6), "rubber"))
    for sx in (-0.7, 0.7):
        for yy in (-1.2, 0.6):
            parts.append(tube((sx, yy, 1.4), (sx, yy, 2.55), 0.04,
                              "steel_dark", seg=6))
    parts.append(box((0, -0.3, 2.57), (1.5, 1.9, 0.05), "steel_dark"))
    for sx in (-0.42, 0.42):
        parts.append(box((sx, 1.35, 1.75), (0.12, 0.18, 3.3), "steel_dark"))
    parts.append(box((0, 1.5, 0.75), (1.2, 0.08, 0.9), "steel_dark"))
    for sx in (-0.38, 0.38):
        parts.append(box((sx, 2.35, 0.36), (0.14, 1.7, 0.06), "steel_dark"))
        parts.append(box((sx, 1.57, 0.7), (0.14, 0.06, 0.7), "steel_dark"))
    parts.append(stripe_box((-0.75, -2.13), (0.75, -2.13), 0.02, 0.6, 0.9))
    if load:
        for k in range(5):
            parts.append(box((rng.normal(0, 0.02), 2.4, 0.42 + k * 0.03),
                             (2.4, 1.5, 0.028), "steel"))
    g.extend(place(parts, yaw, p))


def truck(g, p, yaw, rng):
    parts = []
    # tractor (front at +y)
    for yy, n in ((11.0, 1), (7.6, 2), (6.3, 2)):
        for s in (-1, 1):
            parts += wheel((s * 1.0, yy, 0.52), 0.52, 0.3 if n == 1 else 0.6)
    parts.append(box((0, 8.7, 0.95), (1.0, 6.6, 0.35), "steel_dark"))
    parts.append(box((0, 10.9, 2.55), (2.5, 1.9, 2.5), "container_blue"))
    parts.append(box((0, 11.87, 2.85), (2.2, 0.04, 1.0), "glass"))
    for s in (-1, 1):
        parts.append(box((s * 1.26, 11.2, 2.85), (0.04, 0.9, 0.7), "glass"))
    parts.append(box((0, 11.88, 1.55), (2.3, 0.05, 0.55), "steel_dark"))
    parts.append(box((0, 11.9, 0.85), (2.5, 0.25, 0.4), "steel_dark"))
    parts.append(tube((1.0, 9.2, 1.0), (1.0, 8.2, 1.0), 0.32, "steel", seg=14))
    parts.append(box((0, 7.0, 1.25), (1.8, 1.0, 0.12), "steel_dark"))
    # flatbed trailer
    parts.append(box((0, -0.7, 1.45), (2.5, 13.4, 0.3), "steel_dark"))
    parts.append(box((0, -0.7, 1.62), (2.48, 13.4, 0.04), "wood"))
    for yy in (-4.6, -5.95, -7.3):
        for s in (-1, 1):
            parts += wheel((s * 0.95, yy, 0.52), 0.52, 0.6)
    for s in (-1, 1):
        parts.append(tube((s * 0.9, 2.5, 0.1), (s * 0.9, 2.5, 1.3), 0.06,
                          "steel_dark", seg=8))
        parts.append(box((s * 0.9, 2.5, 0.06), (0.3, 0.3, 0.12), "steel_dark"))
    g.extend(place(parts, yaw, p))
    pr = np.array(p, float)
    plate_stack(g, tuple(pr + rot_z(yaw) @ [0, -1.0, 1.64]), yaw + math.pi / 2,
                Lp=9.0, Wp=2.2, n=10, rng=rng)


def light_tower(g, x, y, aim, h=26.0):
    yaw = math.atan2(aim[0] - x, aim[1] - y) * -1
    parts = [box((0, 0, 0.35), (2.6, 2.6, 0.7), "concrete"),
             box((0, 0, 0.74), (1.1, 1.1, 0.08), "steel")]
    parts += tube((0, 0, 0.78), (0, 0, h * 0.55), 0.34, GALV, seg=16)
    parts += tube((0, 0, h * 0.55), (0, 0, h - 0.2), 0.22, GALV, seg=16)
    parts.append(box((0, 0.3, h - 0.25), (3.2, 1.8, 0.1), GALV))
    parts += railing(np.array([-1.6, -0.6, h - 0.2]), np.array([1.6, -0.6, h - 0.2]),
                     GALV, h=1.0)
    parts.append(beam((-1.6, 0.9, h + 0.9), (1.6, 0.9, h + 0.9), 0.12, 0.12,
                      "steel_dark", "lamp_bar"))
    parts.append(beam((-1.6, 0.9, h + 2.1), (1.6, 0.9, h + 2.1), 0.12, 0.12,
                      "steel_dark", "lamp_bar"))
    for xb in (-1.5, 1.5):
        parts.append(tube((xb, 0.9, h - 0.2), (xb, 0.9, h + 2.2), 0.05,
                          "steel_dark", seg=6))
    tilt = rot_x(-math.radians(28))
    for zz in (h + 0.9, h + 2.1):
        for xb in (-1.05, 0.0, 1.05):
            fl = [box((0, 0, 0), (0.8, 0.22, 0.6), "steel_dark"),
                  box((0, 0.115, 0), (0.7, 0.012, 0.5), "lamp")]
            parts += [transform(q, tilt, (xb, 1.12, zz - 0.05)) for q in fl]
            R = rot_z(yaw)
            _LAMPS.append((tuple(R @ [xb, 1.25, zz - 0.1] + [x, y, 0]),
                           tuple(R @ (tilt @ [0, 1.0, 0]))))
    # ladder on the pole
    for dx in (-0.22, 0.22):
        parts.append(tube((dx, -0.42, 0.78), (dx, -0.42, h - 0.25), 0.025,
                          GALV, seg=6, caps=False))
    for z in np.arange(1.2, h - 0.3, 0.6):
        parts.append(tube((-0.22, -0.42, z), (0.22, -0.42, z), 0.018, GALV,
                          seg=6, caps=False))
    g.extend(place(parts, yaw, (x, y, 0)))


# ---- people ---------------------------------------------------------------------
_POSES = {
    "stand": dict(arms=(((-0.25, 0.0, 1.10), (-0.26, 0.06, 0.84)),
                        ((0.25, 0.0, 1.10), (0.26, 0.06, 0.84))),
                  legs=(((-0.1, 0.02, 0.5), (-0.1, 0.0, 0.1)),
                        ((0.1, 0.02, 0.5), (0.1, 0.0, 0.1)))),
    "walk": dict(arms=(((-0.24, 0.12, 1.11), (-0.25, 0.3, 0.9)),
                       ((0.24, -0.12, 1.11), (0.25, -0.22, 0.86))),
                 legs=(((-0.1, -0.08, 0.5), (-0.1, -0.26, 0.12)),
                       ((0.1, 0.17, 0.5), (0.1, 0.3, 0.1)))),
    "point": dict(arms=(((-0.25, 0.0, 1.10), (-0.26, 0.06, 0.84)),
                        ((0.27, 0.25, 1.33), (0.3, 0.56, 1.46))),
                  legs=(((-0.11, 0.02, 0.5), (-0.13, 0.0, 0.1)),
                        ((0.11, 0.02, 0.5), (0.13, 0.0, 0.1)))),
    "tablet": dict(arms=(((-0.24, 0.03, 1.12), (-0.12, 0.33, 1.12)),
                         ((0.24, 0.03, 1.12), (0.12, 0.33, 1.12))),
                   legs=(((-0.1, 0.02, 0.5), (-0.1, 0.0, 0.1)),
                         ((0.1, 0.02, 0.5), (0.1, 0.0, 0.1)))),
    "radio": dict(arms=(((-0.25, 0.0, 1.10), (-0.26, 0.06, 0.84)),
                        ((0.3, 0.06, 1.3), (0.12, 0.08, 1.55))),
                  legs=(((-0.1, 0.02, 0.5), (-0.1, 0.0, 0.1)),
                        ((0.1, 0.02, 0.5), (0.1, 0.0, 0.1)))),
}


def person(g, x, y, yaw, pose="stand", z0=0.0, vest=True):
    q = _POSES[pose]
    P = []
    cloth = "cloth_dark"
    for (knee, ankle), hipx in zip(q["legs"], (-0.1, 0.1)):
        hip = np.array([hipx, 0, 0.92])
        knee, ankle = np.array(knee), np.array(ankle)
        P += tube(hip, knee, 0.083, cloth, seg=10)
        P += tube(knee, ankle, 0.062, cloth, seg=10)
        P.append(ell(knee, (0.075, 0.075, 0.075), cloth, 10, 6))
        P.append(box((ankle[0], ankle[1] + 0.05, 0.055), (0.115, 0.28, 0.11),
                     "rubber"))
    P.append(ell((0, 0, 0.94), (0.18, 0.115, 0.11), cloth, 14, 6))
    # torso: vest over a dark shirt
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    poly = np.stack([0.115 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.6,
                     0.2 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.6], 1)
    P.append(extrude(poly, (0, 0, 0.96), (0, 0, 1.38),
                     "vest_orange" if vest else cloth, "torso"))
    P.append(ell((0, 0, 1.38), (0.205, 0.12, 0.085),
                 "vest_orange" if vest else cloth, 14, 6))
    if vest:   # reflective band
        P.append(extrude(poly * 1.02, (0, 0, 1.08), (0, 0, 1.13), "galvanized",
                         "band"))
    P += tube((0, 0, 1.42), (0, 0.01, 1.53), 0.055, "skin", seg=10)
    P.append(ell((0, 0.012, 1.615), (0.08, 0.095, 0.108), "skin", 14, 8))
    P.append(ell((0, 0.0, 1.638), (0.122, 0.138, 0.118), "helmet_white", 14, 5,
                 top=True))
    P.append(ell((0, 0.03, 1.638), (0.135, 0.17, 0.008), "helmet_white", 14, 3))
    for (elbow, wrist), sx in zip(q["arms"], (-1, 1)):
        sh = np.array([sx * 0.215, 0, 1.38])
        elbow, wrist = np.array(elbow), np.array(wrist)
        P += tube(sh, elbow, 0.052, cloth, seg=8)
        P += tube(elbow, wrist, 0.043, cloth, seg=8)
        P.append(ell(elbow, (0.048, 0.048, 0.048), cloth, 8, 5))
        dirn = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        P.append(ell(wrist + dirn * 0.07, (0.038, 0.038, 0.038), "skin", 8, 5))
    if pose == "tablet":
        P.append(box((0, 0.38, 1.15), (0.26, 0.2, 0.02), "steel_dark"))
    g.extend(place(P, yaw, (x, y, z0)))


def people(g):
    def facing(x, y, tx, ty):       # yaw so that local +y faces (tx, ty)
        return math.atan2(-(tx - x), ty - y)
    crew = [  # near the crane front line (outside it)
        (-10.0, 37.2, facing(-10, 37.2, -12, 0), "radio"),
        (-8.6, 37.9, facing(-8.6, 37.9, -12, 0), "point"),
        (-11.3, 38.3, facing(-11.3, 38.3, -9, 37.5), "tablet"),
        (18.0, 36.5, facing(18, 36.5, 30, 45), "walk"),
        # at the open end of the hull
        (3.5, 14.0, facing(3.5, 14.0, 8, 10), "tablet"),
        (5.2, 13.2, facing(5.2, 13.2, 3, 14), "stand"),
        # near the bow
        (2.0, -73.5, facing(2, -73.5, 8, -68), "point"),
        (3.4, -74.6, facing(3.4, -74.6, 8, -68), "stand"),
    ]
    for x, y, yaw, pose in crew:
        person(g, x, y, yaw, pose)
    # one on the forecastle deck, one on the scaffold
    person(g, SX + 2.0, -50.0, 0.8, "walk", DECK_Z + 0.02)
    xs = SX + HB + 0.35 + 0.6
    person(g, xs, -20.0, math.pi, "stand", 12.0 - 0.05 + 0.026 + 0.04 + 0.002)


# ---- ground ---------------------------------------------------------------------
def _clip_y(x, r=146.0):
    return math.sqrt(max(r * r - x * x, 0.0))


def dashes(g, p0, p1, w, mat, dash=1.5, gap=1.0, z=(0.006, 0.018)):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    Ln = np.linalg.norm(p1 - p0)
    d = (p1 - p0) / Ln
    s = 0.0
    while s < Ln:
        e = min(s + dash, Ln)
        g.add(stripe_box(p0 + d * s, p0 + d * e, w, z[0], z[1], mat, "dash"))
        s += dash + gap


def grate(g, c, length, width, yaw=0.0, pitch=0.12):
    parts = [box((0, 0, 0.008), (length + 0.1, width + 0.1, 0.016),
                 "steel_dark")]
    n = max(2, int(length / pitch))
    for i in range(n + 1):
        x = -length / 2 + i * length / n
        parts.append(box((x, 0, 0.02), (0.025, width, 0.01), GALV))
    for yy in (-width / 2, width / 2):
        parts.append(box((0, yy, 0.02), (length, 0.03, 0.012), GALV))
    g.extend(place(parts, yaw, (c[0], c[1], 0)))


def ground(g, rng):
    # crane-front safety line
    g.add(box((0.0, L.FRONT_Y, 0.012), (140.0, 0.6, 0.012), "safety_green"))
    # hazard bands along the crane rail zones
    for xr in L.RAIL_X:
        for s in (-1, 1):
            x = xr + s * 4.25
            yy = _clip_y(x, 146.0)
            g.add(stripe_box((x, -yy), (x, yy), 0.4, 0.004, 0.014))
    # asphalt road outside the +x rail with lane markings
    x0, x1 = 63.0, 73.0
    yy = _clip_y(x1, 147.0)
    g.add(box(((x0 + x1) / 2, 0, 0.005), (x1 - x0, 2 * yy, 0.01), "asphalt"))
    dashes(g, (68.0, -yy + 2), (68.0, yy - 2), 0.15, "paint_white", 3.0, 3.0)
    for x in (x0 + 0.3, x1 - 0.3):
        g.add(stripe_box((x, -yy + 1), (x, yy - 1), 0.15, 0.01, 0.016,
                         "paint_white"))
    for k in range(8):       # zebra crossing
        y = -30.0 + k * 0.9
        g.add(stripe_box((x0 + 0.6, y), (x1 - 0.6, y), 0.45, 0.01, 0.016,
                         "paint_white"))
    # pedestrian walkways (dashed yellow)
    for y in (L.FRONT_Y + 4.0, L.FRONT_Y + 7.0):
        dashes(g, (-49.0, y), (49.0, y), 0.15, "paint_yellow")
    for x in (-30.0, -27.0):
        dashes(g, (x, -120.0), (x, L.FRONT_Y - 1.5), 0.15, "paint_yellow")
    for x in (-110.0, -107.0):
        dashes(g, (x, -80.0), (x, 80.0), 0.15, "paint_yellow")
    # asphalt / concrete patches
    for (cx, cy, sx, sy, a, m) in ((-38, 62, 9, 6, 0.1, "asphalt"),
                                   (34, -108, 12, 7, -0.07, "asphalt"),
                                   (-90, -95, 14, 10, 0.2, "asphalt"),
                                   (92, 92, 8, 6, 0.3, "asphalt"),
                                   (40, 52, 14, 9, 0.0, "concrete"),
                                   (-42, -40, 10, 14, 0.0, "concrete")):
        g.add(box((cx, cy, 0.004), (sx, sy, 0.008), m, R=rot_z(a)))
    # slab joints (dark thin lines), skipping the rail zones
    for xj in np.arange(-144, 145, 12.0):
        if abs(abs(xj) - 55) < 5:
            continue
        yy = _clip_y(xj, 146.0)
        g.add(box((xj, 0, 0.0015), (0.06, 2 * yy, 0.003), "steel_dark"))
    for yj in np.arange(-138, 139, 12.0):
        xx = _clip_y(yj, 146.0)
        for a, b in ((-xx, -60.0), (-50.0, 50.0), (60.0, xx)):
            if b - a > 0.5:
                g.add(box(((a + b) / 2, yj, 0.0015), (b - a, 0.06, 0.003),
                          "steel_dark"))
    # drains: trench drain behind the bow, single gully grates
    grate(g, (0.0, -82.0), 70.0, 0.4)
    for (x, y) in ((-16.0, -30.0), (-16.0, 0.0), (32.0, -55.0), (32.0, 22.0),
                   (-62.0, 40.0), (62.0, -40.0), (78.0, 28.0)):
        grate(g, (x, y), 0.9, 0.5, 0.0, 0.08)


def yard(g, rng):
    # inside the legs, behind the bow and in front of the crane line
    yard_block(g, "db", (-22.0, -104.0), 0.05, (18.0, 14.0, 2.6), 1.2)
    db2 = place(db_block(16.0, 12.0, 2.4, "primer", "primer"), 0.05,
                (-22.0, -104.0, 1.2 + 2.6 + 0.4))
    g.extend(db2)
    for x in (-28.0, -16.0):
        g.add(box((x, -104.0, 1.2 + 2.6 + 0.2), (0.3, 12.0, 0.4), "wood"))
    plate_stack(g, (18.0, -96.0, 0), 0.0, rng=rng)
    plate_stack(g, (18.0, -102.0, 0), 0.02, n=10, rng=rng)
    profile_bundle(g, (32.0, -96.0, 0), 0.0, rng=rng)
    yard_block(g, "bilge", (2.0, 82.0), math.pi + 0.0, (18.0, 14.0, 10.0), 1.4,
               "paint_grey_hull")
    yard_block(g, "deck", (-30.0, 104.0), 0.15, (20.0, 14.0, 1.0), 1.0)
    container(g, (36.0, 70.0, 0), math.pi / 2, 12.19, "container_red")
    container(g, (39.0, 70.0, 0), math.pi / 2, 12.19, "container_blue")
    # +x side, beyond the road
    office(g, (95.0, 42.0, 0), math.pi / 2 + math.pi)
    container(g, (104.0, -8.0, 0), math.pi / 2, 12.19, "container_blue")
    container(g, (106.6, -8.0, 0), math.pi / 2, 12.19, "container_red")
    container(g, (105.3, -8.0, 2.61), math.pi / 2, 6.06, "container_blue")
    for k in range(3):
        plate_stack(g, (86.0 + k * 3.6, -42.0, 0), math.pi / 2, n=10 + 4 * k,
                    rng=rng)
    profile_bundle(g, (86.0, -60.0, 0), math.pi / 2, rng=rng)
    forklift(g, (88.0, -28.0, 0), math.pi, True, rng)
    truck(g, (68.0, 14.0, 0), math.pi, rng)
    yard_block(g, "bilge", (112.0, 50.0), math.pi / 2, (16.0, 12.0, 9.0), 1.3,
               "primer")
    # -x side
    mobile_crane(g, (-84.0, -40.0, 0), 0.0, math.radians(95))
    yard_block(g, "deck", (-104.0, 28.0), math.pi / 2, (18.0, 12.0, 1.0), 0.9)
    yard_block(g, "db", (-100.0, -58.0), 0.2, (16.0, 12.0, 2.4), 1.1)
    container(g, (-86.0, 62.0, 0), 0.1, 12.19, "container_red")
    container(g, (-86.0, 65.0, 0), 0.1, 6.06, "container_blue")
    for x, y in ((-72.0, 20.0), (-70.0, -22.0)):
        gas_rack(g, (x, y, 0), 0.2)
    for x, y in ((-14.0, -24.0), (-15.0, -40.0), (30.0, -2.0), (30.5, -60.0)):
        welding_set(g, (x, y, 0), rng.uniform(0, 6.28))
    # more stock: blocks, pipes, bins, cars, drums
    yard_block(g, "db", (112.0, -40.0), math.pi / 2, (16.0, 12.0, 2.4), 1.1)
    yard_block(g, "deck", (98.0, -84.0), 0.3, (16.0, 12.0, 1.0), 0.9)
    yard_block(g, "bilge", (92.0, 96.0), math.pi + 0.2, (14.0, 12.0, 8.0),
               1.2, "paint_grey_hull")
    yard_block(g, "bilge", (-118.0, -12.0), math.pi / 2, (16.0, 12.0, 9.0),
               1.3, "primer")
    yard_block(g, "db", (-92.0, 90.0), -0.25, (16.0, 12.0, 2.4), 1.1,
               "paint_grey_hull")
    yard_block(g, "bilge", (12.0, -124.0), 0.0, (14.0, 10.0, 8.0), 1.2,
               "primer")
    for k in range(3):
        plate_stack(g, (-96.0 + k * 3.4, -96.0, 0), math.pi / 2 + 0.03 * k,
                    n=8 + 5 * k, rng=rng)
    pipe_stack(g, (38.0, -118.0, 0), 0.1)
    pipe_stack(g, (-66.0, 108.0, 0),
               0.4, r=0.25)
    pipe_stack(g, (122.0, 20.0, 0), 0.0, r=0.22, mat="paint_grey_hull")
    plate_stack(g, (22.0, 104.0, 0), 0.1, n=12, rng=rng)
    profile_bundle(g, (14.0, 110.0, 0), 0.1, rng=rng)
    for (x, y, a, m) in ((-38.0, -84.0, 0.0, "container_blue"),
                         (48.0, 60.0, 1.2, "container_red"),
                         (-64.0, -64.0, 0.4, "container_blue"),
                         (80.0, 8.0, 1.57, "container_red")):
        skip_bin(g, (x, y, 0), a, m)
    pickup(g, (84.0, 50.0, 0), 0.05, "paint_white")
    pickup(g, (84.0, 54.0, 0), 0.0, "container_blue")
    pickup(g, (-66.0, 0.0, 0), 0.3, "paint_white")
    for (x, y, a) in ((-36.0, 20.0, 0.3), (-34.0, 22.5, 1.2), (34.0, -70.0, 0.0)):
        cable_drum(g, (x, y, 0), a)
    container(g, (-124.0, 40.0, 0), math.pi / 2, 12.19, "container_blue")
    container(g, (-121.4, 40.0, 0), math.pi / 2, 12.19, "container_red")
    container(g, (-124.0, 40.0, 2.61), math.pi / 2, 12.19, "container_red")
    # light towers outside the rail strips
    for x, y in ((76.0, 74.0), (76.0, -76.0), (-74.0, 78.0), (-74.0, -82.0)):
        light_tower(g, x, y, (SX, -20.0))


def build():
    """Site parts merged per (material, smooth). build.lamp_positions lists
    (position, unit direction) of the light-tower floodlight faces."""
    rng = np.random.default_rng(7)
    _LAMPS.clear()
    g = Group()
    hull(g)
    hull_interior(g)
    keel_blocks(g)
    ship_access(g)
    hanging_block(g)
    yard(g, rng)
    people(g)
    ground(g, rng)
    build.lamp_positions = list(_LAMPS)
    return g.merged()
