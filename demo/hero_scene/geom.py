"""Triangle-mesh helpers for the start-screen scene (see CONTRACT.md).

Every builder returns a Part: vertices V (N,3) float64, faces F (M,3)
int64 (counter-clockwise seen from outside), a material key, and optional
per-vertex UV (N,2) in metres (for textures that tile in world units).
Flat-shaded parts get duplicated vertices per face, so normals are not
stored: the renderer uses face normals unless smooth=True.
"""
from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class Part:
    name: str
    V: np.ndarray
    F: np.ndarray
    mat: str
    UV: np.ndarray = None
    smooth: bool = False          # renderer computes vertex normals


@dataclass
class Group:
    """Collects parts; parts with the same material are merged at the end."""
    parts: list = field(default_factory=list)

    def add(self, part):
        """A Part, or a list of them (tube() with caps returns two)."""
        for q in flatten([part]):
            if len(q.F):
                self.parts.append(q)
        return part

    def extend(self, parts):
        for p in parts:
            self.add(p)

    def merged(self):
        """One Part per (material, smooth) pair."""
        out = {}
        for p in self.parts:
            out.setdefault((p.mat, p.smooth), []).append(p)
        merged = []
        for (mat, smooth), ps in out.items():
            merged.append(merge(ps, f"{mat}{'_s' if smooth else ''}", mat,
                                smooth))
        return merged


def merge(parts, name, mat, smooth=False):
    Vs, Fs, UVs, off = [], [], [], 0
    for p in parts:
        Vs.append(p.V)
        Fs.append(p.F + off)
        UVs.append(p.UV if p.UV is not None else planar_uv(p.V))
        off += len(p.V)
    return Part(name, np.concatenate(Vs), np.concatenate(Fs), mat,
                np.concatenate(UVs), smooth)


def planar_uv(V):
    """Box-ish UV from world coordinates (metres): x+y along, z up."""
    return np.stack([V[:, 0] + V[:, 1], V[:, 2]], 1)


# ---- frames -----------------------------------------------------------------
def frame(axis, up=(0, 0, 1)):
    """Orthonormal (u, v, w) with u along axis, w close to up."""
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    up = np.asarray(up, float)
    if abs(np.dot(u, up / np.linalg.norm(up))) > 0.99:
        up = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    v = np.cross(up, u)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    return u, v, w


def transform(part, R=None, t=(0, 0, 0), name=None, mat=None):
    """Rotate (3x3, about the origin) then translate a copy of part."""
    V = part.V if R is None else part.V @ np.asarray(R, float).T
    return Part(name or part.name, V + np.asarray(t, float), part.F.copy(),
                mat or part.mat, None if part.UV is None else part.UV.copy(),
                part.smooth)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ---- primitives ---------------------------------------------------------------
_BOX_FACES = (  # corner indices of a unit cube, each face as a quad (CCW out)
    (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4),
    (1, 5, 7, 3))


def _quads(corners, quads, name, mat):
    """Flat quads (duplicated vertices) -> Part with per-face planar UV."""
    V, F, UV = [], [], []
    for q in quads:
        P = corners[list(q)]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        n /= (np.linalg.norm(n) + 1e-12)
        a = np.argmax(np.abs(n))
        axes = [i for i in range(3) if i != a]
        base = len(V)
        V.extend(P)
        UV.extend(P[:, axes])
        F.append((base, base + 1, base + 2))
        F.append((base, base + 2, base + 3))
    return Part(name, np.array(V, float), np.array(F, np.int64), mat,
                np.array(UV, float))


def box(center, size, mat, name="box", R=None):
    """Axis-aligned box (size = full extents), optionally rotated by R."""
    c = np.asarray(center, float)
    s = np.asarray(size, float) / 2
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                        for z in (-1, 1)], float) * s
    if R is not None:
        corners = corners @ np.asarray(R, float).T
    return _quads(corners + c, _BOX_FACES, name, mat)


def beam(p0, p1, w, h, mat, name="beam", up=(0, 0, 1)):
    """Rectangular section from p0 to p1: width w (sideways), height h
    (towards up)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v, wv = frame(p1 - p0, up)
    L = np.linalg.norm(p1 - p0)
    R = np.stack([u, v, wv], 1)
    return box((p0 + p1) / 2, (L, w, h), mat, name, R)


def ibeam(p0, p1, w, h, tf, tw, mat, name="ibeam", up=(0, 0, 1)):
    """I-section: two flanges (w x tf) and a web (tw x h-2tf)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    _, v, wv = frame(p1 - p0, up)
    g = Group()
    for s in (-1, 1):
        off = wv * s * (h - tf) / 2
        g.add(beam(p0 + off, p1 + off, w, tf, mat, name, up))
    g.add(beam(p0, p1, tw, h - 2 * tf, mat, name, up))
    return merge(g.parts, name, mat)


def tube(p0, p1, r, mat, name="tube", seg=16, caps=True, smooth=True):
    """Cylinder from p0 to p1 with radius r."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v, wv = frame(p1 - p0)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    ring = np.cos(a)[:, None] * v + np.sin(a)[:, None] * wv
    V = np.concatenate([p0 + r * ring, p1 + r * ring])
    F = []
    for i in range(seg):
        j = (i + 1) % seg
        F += [(i, j, seg + j), (i, seg + j, seg + i)]
    L = np.linalg.norm(p1 - p0)
    UV = np.concatenate([np.stack([a * r, np.zeros(seg)], 1),
                         np.stack([a * r, np.full(seg, L)], 1)])
    part = Part(name, V, np.array(F, np.int64), mat, UV, smooth)
    if not caps:
        return part
    g = [part]
    for c, sgn in ((p0, -1), (p1, 1)):
        Vc = np.concatenate([[c], c + r * ring])
        Fc = [(0, 1 + (i + 1) % seg, 1 + i) if sgn < 0 else
              (0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
        g.append(Part(name, Vc, np.array(Fc, np.int64), mat, planar_uv(Vc)))
    # caps are flat; keep the side smooth by returning them separately
    return [g[0], merge(g[1:], name, mat)]


def extrude(poly, p0, p1, mat, name="extrude", up=(0, 0, 1), caps=True):
    """Prism: 2D polygon (K,2) in the (side, up) plane, swept p0 -> p1.
    Polygon CCW, convex or star-shaped about its centroid (caps fan)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v, wv = frame(p1 - p0, up)
    P = np.asarray(poly, float)
    K = len(P)
    ring = P[:, 0:1] * v + P[:, 1:2] * wv
    quads_V, quads_F, UV = [], [], []
    L = np.linalg.norm(p1 - p0)
    edge = np.concatenate([[0], np.cumsum(np.linalg.norm(
        np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))])
    for i in range(K):
        j = (i + 1) % K
        b = len(quads_V)
        quads_V += [p0 + ring[i], p0 + ring[j], p1 + ring[j], p1 + ring[i]]
        UV += [(edge[i], 0), (edge[i + 1], 0), (edge[i + 1], L), (edge[i], L)]
        quads_F += [(b, b + 2, b + 1), (b, b + 3, b + 2)]
    V = np.array(quads_V)
    F = np.array(quads_F, np.int64)
    # orient outward: flip if the first face normal points to the axis
    n = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])
    mid = V[F[0]].mean(0)
    axis_pt = p0 + np.dot(mid - p0, u) * u + P.mean(0)[0] * v \
        + P.mean(0)[1] * wv
    if np.dot(n, mid - axis_pt) < 0:
        F = F[:, ::-1]
    parts = [Part(name, V, F, mat, np.array(UV, float))]
    if caps:
        cen = P.mean(0)
        for c, sgn in ((p0, -1), (p1, 1)):
            Vc = np.concatenate([[c + cen[0] * v + cen[1] * wv], c + ring])
            Fc = np.array([(0, 1 + i, 1 + (i + 1) % K) for i in range(K)],
                          np.int64)
            nn = np.cross(Vc[Fc[0, 1]] - Vc[0], Vc[Fc[0, 2]] - Vc[0])
            if np.dot(nn, u * sgn) < 0:
                Fc = Fc[:, ::-1]
            parts.append(Part(name, Vc, Fc, mat, planar_uv(Vc)))
    return merge(parts, name, mat)


def grid_surface(X, Y, Z, mat, name="surface", smooth=True, UV=None):
    """Quad grid (rows x cols arrays) -> triangles. Winding: (i,j),(i+1,j),
    (i+1,j+1) -- flip with X[::-1] etc. if it faces the wrong way."""
    r, c = X.shape
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(r * c).reshape(r, c)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    cc, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
    return Part(name, V, F, mat, UV if UV is not None else planar_uv(V),
                smooth)


def disc(center, r, mat, name="disc", seg=96, normal_up=True):
    c = np.asarray(center, float)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    V = np.concatenate([[c], c + np.stack([r * np.cos(a), r * np.sin(a),
                                           np.zeros(seg)], 1)])
    F = np.array([(0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)],
                 np.int64)
    if not normal_up:
        F = F[:, ::-1]
    return Part(name, V, F, mat, V[:, :2].copy())


def lattice(p0, p1, w, h, step, chord, brace, mat, name="lattice",
            up=(0, 0, 1)):
    """Open truss (4 chords + zigzag braces on all four faces), e.g. stair
    towers, handrail panels or lattice booms."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v, wv = frame(p1 - p0, up)
    L = np.linalg.norm(p1 - p0)
    g = Group()
    corners = [(sv, sw) for sv in (-w / 2, w / 2) for sw in (-h / 2, h / 2)]
    for sv, sw in corners:
        o = v * sv + wv * sw
        g.add(beam(p0 + o, p1 + o, chord, chord, mat, name, up))
    n = max(1, int(L / step))
    faces = (((-w / 2, -h / 2), (w / 2, -h / 2)), ((-w / 2, h / 2), (w / 2, h / 2)),
             ((-w / 2, -h / 2), (-w / 2, h / 2)), ((w / 2, -h / 2), (w / 2, h / 2)))
    for (a0, a1) in faces:
        A = v * a0[0] + wv * a0[1]
        B = v * a1[0] + wv * a1[1]
        for k in range(n):
            s0, s1 = p0 + u * (L * k / n), p0 + u * (L * (k + 1) / n)
            q0, q1 = (s0 + A, s1 + B) if k % 2 == 0 else (s0 + B, s1 + A)
            g.add(beam(q0, q1, brace, brace, mat, name, up))
    return merge(g.parts, name, mat)


def railing(p0, p1, mat, h=1.1, post=1.8, r=0.035, name="railing"):
    """Handrail: top rail, knee rail and posts (thin tubes)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    for z in (h, h * 0.5):
        out.append(tube(p0 + [0, 0, z], p1 + [0, 0, z], r, mat, name, seg=6,
                        caps=False))
    L = np.linalg.norm(p1 - p0)
    for k in range(int(L / post) + 1):
        q = p0 + (p1 - p0) * min(1.0, k * post / max(L, 1e-9))
        out.append(tube(q, q + [0, 0, h], r, mat, name, seg=6, caps=False))
    return out


def flatten(items):
    """Parts, lists of parts (tube returns a list), Groups -> flat list."""
    out = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, Part):
            out.append(it)
        elif isinstance(it, Group):
            out.extend(it.parts)
        else:
            out.extend(flatten(it))
    return out
