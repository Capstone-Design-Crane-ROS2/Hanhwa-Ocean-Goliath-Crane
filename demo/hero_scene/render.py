"""Photoreal turntable frames for the start screen (see CONTRACT.md).

Mitsuba 3 (scalar_rgb, CPU) path tracing of crane.build() + site.build()
on a round concrete platform that fades into black, lit by a late-afternoon
sun and sky; the camera orbits the scene once per loop, moving to its own
right so the model turns right-to-left on screen.

Run from demo/:
  PYTHONPATH=~/capstone_rt/pylib /usr/bin/python3 -m hero_scene.render \
      [--frames 270] [--spp N] [--size 1080x720] [--start 0 --end 270] \
      [--out assets/hero] [--still] [--preview "20,-70,-160,-250"] [--force]

  --start/--end    render a frame range (parallel chunks; resume skips
                   frames that already exist unless --force)
  --still          frame 0 only, written as still.jpg
  --preview A,B..  contact sheet at the given orbit angles (degrees) into
                   <out>/preview.png (or --sheet PATH)
  --module M[,M2]  geometry modules (default hero_scene.crane,hero_scene.site);
                   a .py path works too (stand-in geometry for testing)

Orbit angle convention (same as preview.py): the eye sits at
CENTER + DIST * (sin a, cos a); a = 0 looks from +y towards -y.
Frame k uses a = START - 360 * k / N (camera moves to its right).
"""
import argparse
import hashlib
import importlib
import importlib.util
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/capstone_rt/pylib"))
import mitsuba as mi  # noqa: E402

mi.set_variant("scalar_rgb")

from hero_scene import layout as L  # noqa: E402
from hero_scene.geom import flatten, merge  # noqa: E402
from hero_scene.preview import write_ply  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.expanduser("~/capstone_rt/hero_rt/render")
CACHE = os.path.join(SCRATCH, "cache")
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "assets", "hero"))
TEX_VERSION = 5

# ---- look -------------------------------------------------------------------
SUN_ELEV = 32.0           # degrees above the horizon (late afternoon)
SUN_AZ = 60.0             # compass degrees from +y towards +x (where the sun is)
TURBIDITY = 5.0           # hazy coastal air: whiter sky, less green shade on yellow
SKY_SCALE = 1.3
SUN_SCALE = 1.0
FILL = 0.0                # cool directional fill from opposite the sun (x sun)
EXPOSURE = 0.0            # stops, on top of the calibrated base
BASE_GAIN = 5.0           # calibrated: sunlit white paint near 0.85

# ---- camera -----------------------------------------------------------------
CENTER = (0.0, -8.0)      # orbit centre (x, y)
TARGET_Z = 38.0
EYE_Z = 36.0
DIST = 280.0
FOV = 38.0                # horizontal
START = 24.0              # orbit angle of frame 0 (degrees)

DEFAULT_SPP = 121         # 11^2 (multijitter wants a square)
DEFAULT_SIZE = "1080x720"


# =============================================================================
# geometry
# =============================================================================
def load_module(spec):
    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location(
            "hero_stand_in_" + hashlib.md5(spec.encode()).hexdigest()[:6], spec)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        return mod
    if spec in ("crane", "site"):
        spec = "hero_scene." + spec
    return importlib.import_module(spec)


def load_parts(modules):
    parts = []
    for spec in modules:
        t = time.time()
        mod = load_module(spec)
        ps = flatten(mod.build())
        print(f"  {spec}: {len(ps)} parts, {sum(len(p.F) for p in ps):,} tris "
              f"({time.time() - t:.1f} s)")
        parts += ps
    return parts


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n  # area-weighted (length = 2 * area)


def vertex_normals(V, F):
    fn = face_normals(V, F)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(ln > 1e-12, N / np.maximum(ln, 1e-12), [0, 0, 1.0])
    return N


def submesh(V, F, mask, *extra):
    used, inv = np.unique(F[mask].ravel(), return_inverse=True)
    F2 = inv.reshape(-1, 3)
    return (V[used], F2) + tuple(None if e is None else e[used] for e in extra)


def write_mesh_ply(path, V, F, N=None, UV=None):
    """Binary PLY with optional vertex normals and texcoords."""
    if N is None and UV is None:
        return write_ply(path, V, F)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    props = "property float x\nproperty float y\nproperty float z\n"
    if N is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
        props += "property float nx\nproperty float ny\nproperty float nz\n"
    if UV is not None:
        fields += [("u", "<f4"), ("v", "<f4")]
        props += "property float u\nproperty float v\n"
    vert = np.empty(len(V), fields)
    vert["x"], vert["y"], vert["z"] = V[:, 0], V[:, 1], V[:, 2]
    if N is not None:
        vert["nx"], vert["ny"], vert["nz"] = N[:, 0], N[:, 1], N[:, 2]
    if UV is not None:
        vert["u"], vert["v"] = UV[:, 0], UV[:, 1]
    tri = np.empty(len(F), [("n", "u1"), ("i", "<u4", 3)])
    tri["n"] = 3
    tri["i"] = F
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
                 f"{props}element face {len(F)}\n"
                 "property list uchar uint vertex_indices\nend_header\n").encode())
        f.write(vert.tobytes())
        f.write(tri.tobytes())


def build_meshes(modules):
    """Merge parts per (material, smooth), split world-UV materials into
    horizontal ('top') and other ('side') faces, write PLYs to the cache.
    Returns [(mat, role, path, smooth, ntri)]."""
    parts = load_parts(modules)
    by = {}
    for p in parts:
        by.setdefault((p.mat, bool(p.smooth)), []).append(p)
    h = hashlib.sha1(f"mesh{TEX_VERSION}".encode())
    merged = []
    for (mat, smooth) in sorted(by):
        m = merge(by[(mat, smooth)], mat, mat, smooth)
        V = np.asarray(m.V, np.float64)
        F = np.asarray(m.F, np.int64)
        UV = np.asarray(m.UV, np.float64)
        h.update(mat.encode() + bytes([smooth]))
        h.update(np.ascontiguousarray(V, "<f4").tobytes())
        h.update(np.ascontiguousarray(F, "<i8").tobytes())
        h.update(np.ascontiguousarray(UV, "<f4").tobytes())
        merged.append((mat, smooth, V, F, UV))
    d = os.path.join(CACHE, h.hexdigest()[:16])
    os.makedirs(d, exist_ok=True)
    out, ntot = [], 0
    for mat, smooth, V, F, UV in merged:
        spec = MATERIALS.get(mat)
        world = spec is not None and spec.get("uv") == "world"
        N = vertex_normals(V, F)
        jobs = []
        if world:
            fn = face_normals(V, F)
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            top = np.abs(fn[:, 2]) > 0.7
            for role, mask in (("top", top), ("side", ~top)):
                if not mask.any():
                    continue
                Vs, Fs, Ns, UVs = submesh(V, F, mask, vertex_normals(V, F), UV)
                Ns = vertex_normals(Vs, Fs) if not smooth else Ns
                if role == "top":
                    W = Vs[:, :2].copy()
                elif smooth:
                    W = np.stack([UVs[:, 0] + UVs[:, 1] * 0.0, Vs[:, 2]], 1)
                else:
                    a = np.abs(Ns)
                    W = np.stack([np.where(a[:, 0] > a[:, 1], Vs[:, 1], Vs[:, 0]),
                                  Vs[:, 2]], 1)
                jobs.append((role, Vs, Fs, Ns if smooth else None, W))
        else:
            jobs.append(("all", V, F, N if smooth else None, UV))
        for role, Vs, Fs, Ns, W in jobs:
            path = os.path.join(d, f"{mat}_{'s' if smooth else 'f'}_{role}.ply")
            if not os.path.exists(path):
                write_mesh_ply(path + ".tmp", Vs, Fs, Ns, W)
                os.replace(path + ".tmp", path)
            out.append((mat, role, path, smooth, len(Fs)))
            ntot += len(Fs)
    print(f"  meshes: {len(out)} shapes, {ntot:,} triangles -> {d}")
    allV = np.concatenate([m[2] for m in merged]) if merged else np.zeros((1, 3))
    return out, allV


# =============================================================================
# procedural textures (numpy -> mi.Bitmap), cached as .npy
# =============================================================================
def tex_cached(name, fn):
    d = os.path.join(CACHE, f"tex{TEX_VERSION}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".npy")
    if os.path.exists(path):
        return np.load(path)
    a = np.ascontiguousarray(fn(), np.float32)
    np.save(path + ".tmp.npy", a)
    os.replace(path + ".tmp.npy", path)
    return a


def fbm(shape, size_m, beta=2.0, seed=0, stretch=(1.0, 1.0), fmin=0.0,
        fmax=None):
    """Tileable 1/f^beta noise (zero mean, unit std) via FFT. shape=(rows, cols)
    covering size_m=(v metres, u metres). stretch=(sv, su) > 1 smooths along
    that axis (elongated features)."""
    rng = np.random.default_rng(seed)
    hgt, wid = shape
    fv = np.fft.fftfreq(hgt)[:, None] * hgt / size_m[0] * stretch[0]
    fu = np.fft.rfftfreq(wid)[None, :] * wid / size_m[1] * stretch[1]
    f = np.sqrt(fu ** 2 + fv ** 2)
    f[0, 0] = 1.0
    amp = 1.0 / np.maximum(f, fmin if fmin > 0 else 1e-6) ** (beta / 2)
    if fmax:
        amp *= np.exp(-(f / fmax) ** 2)
    amp[0, 0] = 0.0
    spec = (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)) * amp
    n = np.fft.irfft2(spec, s=shape)
    return (n - n.mean()) / (n.std() + 1e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


PX_PER_M = 32
SIDE_U, SIDE_V = 16.0, 128.0     # side texture covers 16 m (u) x 128 m height
TOP_M = 16.0


def paint_textures(name, base, seed, rough=0.45, dirt=1.0, chips=0.15,
                   chip_col=(0.20, 0.07, 0.03), grime_col=(0.075, 0.06, 0.045)):
    """Weathered paint: albedo + roughness for vertical faces (v = height,
    dirt and run-off streaks near the ground) and for horizontal faces
    (dust)."""
    base = np.asarray(base, np.float32)

    def side():
        hgt, wid = int(SIDE_V * PX_PER_M), int(SIDE_U * PX_PER_M)
        z = (np.arange(hgt) / PX_PER_M)[:, None]
        n_big = fbm((hgt, wid), (SIDE_V, SIDE_U), 2.2, seed, fmin=0.08)
        n_mid = fbm((hgt, wid), (SIDE_V, SIDE_U), 1.6, seed + 1, fmin=0.4)
        streak = fbm((hgt, wid), (SIDE_V, SIDE_U), 1.8, seed + 2,
                     stretch=(14.0, 1.0), fmin=0.3)
        fine = fbm((hgt, wid), (SIDE_V, SIDE_U), 0.6, seed + 3)
        low = np.exp(-z / 3.5) * 0.65 + np.exp(-z / 14.0) * 0.25
        g = (0.05 + low) * smoothstep(-1.0, 1.6, n_big * 0.6 + n_mid * 0.6)
        g += smoothstep(0.4, 2.2, streak) * (0.10 + 0.25 * np.exp(-z / 20.0))
        g = np.clip(g * dirt, 0, 0.85)
        tone = 1.0 + 0.045 * n_big + 0.025 * n_mid + 0.012 * fine
        col = base[None, None] * tone[..., None]
        col = col * (1 - g[..., None]) + np.asarray(grime_col)[None, None] * g[..., None]
        ch = smoothstep(2.6, 3.1, fbm((hgt, wid), (SIDE_V, SIDE_U), 0.9,
                                      seed + 4, fmin=1.5) + 0.5 * fine) * chips
        ch *= 0.4 + 0.6 * np.exp(-z / 10.0)
        col = col * (1 - ch[..., None]) + np.asarray(chip_col)[None, None] * ch[..., None]
        r = np.clip(rough + 0.25 * g + 0.04 * n_mid + 0.2 * ch, 0.08, 0.98)
        return np.concatenate([col, r[..., None]], 2)

    def top():
        n = int(TOP_M * PX_PER_M)
        n_big = fbm((n, n), (TOP_M, TOP_M), 2.2, seed + 10, fmin=0.1)
        n_mid = fbm((n, n), (TOP_M, TOP_M), 1.5, seed + 11, fmin=0.5)
        g = np.clip(0.18 + 0.12 * n_big + 0.08 * n_mid, 0, 0.6) * dirt
        dust = np.array([0.30, 0.25, 0.19], np.float32)
        col = base[None, None] * (1 + 0.04 * n_mid[..., None])
        col = col * (1 - g[..., None]) + dust * g[..., None]
        r = np.clip(rough + 0.3 * g + 0.04 * n_mid, 0.08, 0.98)
        return np.concatenate([col, r[..., None]], 2)

    return (tex_cached(f"{name}_side", side), tex_cached(f"{name}_top", top))


def concrete_tile():
    """8 m tileable concrete (site parts): mottling, stains, pores."""
    def mk():
        n = 1024
        m = 8.0
        a = fbm((n, n), (m, m), 2.0, 101, fmin=0.15)
        b = fbm((n, n), (m, m), 1.2, 102, fmin=1.0)
        pores = fbm((n, n), (m, m), 0.0, 103)
        st = smoothstep(0.8, 2.2, fbm((n, n), (m, m), 2.4, 104, fmin=0.2))
        base = np.array([0.40, 0.385, 0.355], np.float32)
        tone = 1 + 0.07 * a + 0.04 * b - 0.05 * smoothstep(1.8, 2.6, pores)
        col = base * tone[..., None] * (1 - 0.35 * st[..., None])
        r = np.clip(0.86 + 0.05 * b - 0.15 * st, 0.4, 0.98)
        return np.concatenate([col, r[..., None]], 2)
    return tex_cached("concrete_tile", mk)


def ground_texture():
    """The platform: one 4096^2 texture over the whole 2R disc (no visible
    repetition): slabs with joints, per-slab tone, oil and rust stains,
    tyre-worn lanes. RGB albedo + roughness."""
    R = L.PLATFORM_R

    def mk():
        n = 4096
        size = 2 * R
        px = size / n
        a = fbm((n, n), (size, size), 2.2, 201, fmin=0.02)
        b = fbm((n, n), (size, size), 1.6, 202, fmin=0.3)
        c = fbm((n, n), (size, size), 0.5, 203)
        x = (np.arange(n) + 0.5) * px - R
        X, Y = np.meshgrid(x, x)         # row 0 = v 0 = y -R (platform uv)
        slab = 7.5
        jx = np.abs(((X + 0.3) / slab + 0.5) % 1 - 0.5) * slab
        jy = np.abs(((Y + 0.3) / slab + 0.5) % 1 - 0.5) * slab
        joint = np.exp(-(np.minimum(jx, jy) / (0.6 * px)) ** 2)
        rng = np.random.default_rng(204)
        tones = rng.normal(0, 0.045, (64, 64))
        ix = np.floor((X + 0.3) / slab).astype(int) % 64
        iy = np.floor((Y + 0.3) / slab).astype(int) % 64
        slab_tone = tones[iy, ix]
        big = fbm((n, n), (size, size), 3.0, 205, fmin=0.025, fmax=0.35)
        oil = smoothstep(0.7, 2.0, big + 0.25 * b) * (0.55 + 0.45 *
                                                      smoothstep(-1.2, 1.0, b))
        rust = smoothstep(2.3, 3.2, fbm((n, n), (size, size), 2.0, 206,
                                        fmin=0.25, fmax=2.0))
        # rust run-off along the crane rails, tyre lanes along y
        near_rail = np.exp(-((np.abs(X) - abs(L.RAIL_X[0])) / 2.5) ** 2)
        lane = np.exp(-((np.abs(X) - 30.0) / 3.0) ** 2) * 0.5
        base = np.array([0.31, 0.30, 0.28], np.float32)
        tone = 1 + 0.08 * a + 0.04 * b + 0.02 * c + slab_tone
        col = base * tone[..., None]
        col *= (1 - 0.22 * lane * smoothstep(-1, 1, b))[..., None]
        col *= (1 - 0.55 * joint)[..., None]
        col *= (1 - 0.38 * oil)[..., None]
        rr = np.clip(rust * 0.45 + near_rail * 0.25 * smoothstep(-0.5, 1.5, b), 0, 0.7)
        rust_col = np.array([0.26, 0.12, 0.05], np.float32)
        col = col * (1 - rr[..., None]) + rust_col * rr[..., None] * tone[..., None]
        rough = np.clip(0.88 + 0.04 * b - 0.22 * oil - 0.1 * lane, 0.35, 0.98)
        return np.concatenate([col, rough[..., None]], 2)
    return tex_cached("ground", mk)


def fade_mask():
    """Blend weight: 0 (concrete) in the middle -> 1 (black) at the rim."""
    def mk():
        n = 1024
        x = (np.arange(n) + 0.5) / n * 2 - 1
        X, Y = np.meshgrid(x, x)
        r = np.sqrt(X ** 2 + Y ** 2)
        return smoothstep(0.42, 0.98, r) ** 0.8
    return tex_cached("fade", mk)


def stripe_texture():
    """Yellow/black 45-degree hazard stripes, 0.2 m bands, 0.8 m tile."""
    def mk():
        n, m, w = 256, 0.8, 0.2
        ss = 4
        t = (np.arange(n * ss) + 0.5) / (n * ss) * m
        U, V = np.meshgrid(t, t)
        s = ((np.floor((U + V) / w)) % 2).astype(np.float32)
        s = s.reshape(n, ss, n, ss).mean((1, 3))
        yel = np.array([0.78, 0.50, 0.01], np.float32)
        blk = np.array([0.025, 0.025, 0.025], np.float32)
        col = yel * (1 - s[..., None]) + blk * s[..., None]
        nz = fbm((n, n), (m, m), 1.5, 301)
        col *= (1 + 0.04 * nz)[..., None]
        r = np.full((n, n, 1), 0.5, np.float32)
        return np.concatenate([col, r], 2)
    return tex_cached("stripe", mk)


def noise_rgb(name, base, size_m, amp, rough, ramp, seed, n=512, beta=1.8,
              stretch=(1.0, 1.0)):
    base = np.asarray(base, np.float32)

    def mk():
        a = fbm((n, n), (size_m, size_m), beta, seed, stretch=stretch, fmin=0.2)
        b = fbm((n, n), (size_m, size_m), 1.0, seed + 1)
        col = base * (1 + amp * (0.7 * a + 0.3 * b))[..., None]
        r = np.clip(rough + ramp * a, 0.05, 0.98)
        return np.concatenate([np.clip(col, 0, 1), r[..., None]], 2)
    return tex_cached(name, mk)


# =============================================================================
# materials
# =============================================================================
def bm(arr, size_u, size_v, ch=slice(0, 3), wrap="repeat"):
    a = np.ascontiguousarray(arr[..., ch], np.float32)
    return {"type": "bitmap", "bitmap": mi.Bitmap(a), "wrap_mode": wrap,
            "filter_type": "bilinear", "raw": True,
            "to_uv": mi.ScalarTransform3f().scale([1.0 / size_u, 1.0 / size_v])}


def rgb(c):
    return {"type": "rgb", "value": list(map(float, c))}


def two(b):
    return {"type": "twosided", "bsdf": b}


def principled(base, rough, **kw):
    d = {"type": "principled",
         "base_color": base if isinstance(base, dict) else rgb(base),
         "roughness": rough if isinstance(rough, dict) else float(rough)}
    d.update({k: float(v) if isinstance(v, (int, float)) else v
              for k, v in kw.items()})
    return two(d)


def tex_principled(tex, size_u, size_v, **kw):
    return principled(bm(tex, size_u, size_v), bm(tex, size_u, size_v, ch=3), **kw)


def paint(name, base, seed, rough=0.45, coat=0.0, **tkw):
    def make():
        side, top = paint_textures(name, base, seed, rough, **tkw)
        kw = {"clearcoat": coat, "clearcoat_gloss": 0.55} if coat else {}
        return {"side": tex_principled(side, SIDE_U, SIDE_V, **kw),
                "top": tex_principled(top, TOP_M, TOP_M, **kw)}
    return {"uv": "world", "make": make}


def simple(make):
    return {"uv": "part", "make": lambda: {"all": make()}}


def textured(name, base, size_m, amp, rough, ramp, seed, extra=None, **nkw):
    def make():
        t = noise_rgb(name, base, size_m, amp, rough, ramp, seed, **nkw)
        return {"all": tex_principled(t, size_m, size_m, **(extra or {}))}
    return {"uv": "part", "make": make}


def rail_mat():
    def make():
        side = noise_rgb("rail_side", (0.20, 0.10, 0.05), 4.0, 0.25, 0.8, 0.08, 401)
        top = noise_rgb("rail_top", (0.55, 0.54, 0.52), 4.0, 0.08, 0.22, 0.05, 402,
                        stretch=(1.0, 8.0))
        return {"side": tex_principled(side, 4.0, 4.0),
                "top": tex_principled(top, 4.0, 4.0, metallic=1.0)}
    return {"uv": "world", "make": make}


def lamp_mat():
    def make():
        return {"all": two({"type": "diffuse", "reflectance": rgb((0.8, 0.78, 0.7))})}
    return {"uv": "part", "make": make, "emit": (1.0, 0.72, 0.42), "emit_scale": 6.0}


MATERIALS = {
    "paint_yellow": paint("yellow", (0.74, 0.43, 0.015), 11, 0.42, coat=0.12),
    "paint_white": paint("white", (0.68, 0.68, 0.65), 21, 0.45, coat=0.15),
    "paint_red_hull": paint("redhull", (0.29, 0.045, 0.03), 31, 0.72, dirt=0.6,
                            chips=0.05),
    "paint_grey_hull": paint("greyhull", (0.20, 0.225, 0.24), 41, 0.55, dirt=0.7,
                             chips=0.08),
    "primer": paint("primer", (0.27, 0.105, 0.065), 51, 0.75, dirt=0.4,
                    chips=0.0),
    "container_blue": paint("cblue", (0.035, 0.11, 0.26), 61, 0.5, dirt=0.6),
    "container_red": paint("cred", (0.33, 0.045, 0.03), 71, 0.5, dirt=0.6),
    "safety_green": paint("green", (0.12, 0.42, 0.015), 81, 0.5, dirt=0.5,
                          chips=0.05),
    "steel": textured("steel", (0.52, 0.51, 0.49), 4.0, 0.12, 0.42, 0.08, 91,
                      extra={"metallic": 0.9}),
    "steel_dark": textured("steel_dark", (0.07, 0.07, 0.075), 4.0, 0.15, 0.45,
                           0.08, 92, extra={"metallic": 0.6}),
    "galvanized": textured("galv", (0.58, 0.60, 0.61), 2.0, 0.10, 0.38, 0.1, 93,
                           extra={"metallic": 1.0}, beta=0.8),
    "rubber": simple(lambda: principled((0.022, 0.022, 0.024), 0.85)),
    "glass": simple(lambda: principled((0.008, 0.010, 0.013), 0.04,
                                       specular=0.6, clearcoat=0.5,
                                       clearcoat_gloss=0.95)),
    "concrete": {"uv": "part", "make": lambda: {
        "all": tex_principled(concrete_tile(), 8.0, 8.0)}},
    "asphalt": textured("asphalt", (0.055, 0.055, 0.055), 4.0, 0.25, 0.9, 0.05,
                        94, beta=0.3),
    "rail": rail_mat(),
    "safety_stripe": {"uv": "part", "make": lambda: {
        "all": tex_principled(stripe_texture(), 0.8, 0.8)}},
    "vest_orange": simple(lambda: principled((0.95, 0.22, 0.012), 0.6,
                                             sheen=0.3)),
    "skin": simple(lambda: principled((0.42, 0.25, 0.17), 0.55)),
    "cloth_dark": simple(lambda: principled((0.035, 0.04, 0.05), 0.9,
                                            sheen=0.5)),
    "helmet_white": simple(lambda: principled((0.78, 0.78, 0.75), 0.28,
                                              clearcoat=0.5)),
    "lamp": lamp_mat(),
    "rust": textured("rust", (0.21, 0.08, 0.03), 2.0, 0.35, 0.85, 0.06, 95),
    "wood": textured("wood", (0.33, 0.20, 0.10), 2.0, 0.22, 0.7, 0.06, 96,
                     stretch=(1.0, 12.0)),
}
UNKNOWN = {"uv": "part", "make": lambda: {"all": principled((0.3, 0.3, 0.3), 0.6)}}


# =============================================================================
# scene
# =============================================================================
def sun_dir(elev=None, az=None):
    e = math.radians(SUN_ELEV if elev is None else elev)
    a = math.radians(SUN_AZ if az is None else az)
    return [math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)]


def platform_ply():
    R = L.PLATFORM_R
    p = os.path.join(CACHE, f"platform{TEX_VERSION}.ply")
    if os.path.exists(p):
        return p
    a = np.linspace(0, 2 * math.pi, 257)[:-1]
    rings = np.linspace(0, R, 25)[1:]
    V = np.array([[0.0, 0.0, 0.0]] + [[r * math.cos(t), r * math.sin(t), 0.0]
                                      for r in rings for t in a])
    na = len(a)
    F = [(0, 1 + i, 1 + (i + 1) % na) for i in range(na)]
    for k in range(len(rings) - 1):
        b0, b1 = 1 + k * na, 1 + (k + 1) * na
        for i in range(na):
            j = (i + 1) % na
            F += [(b0 + i, b1 + i, b1 + j), (b0 + i, b1 + j, b0 + j)]
    write_mesh_ply(p + ".tmp", V, np.array(F), None, V[:, :2] / (2 * R) + 0.5)
    os.replace(p + ".tmp", p)
    return p


def platform_bsdf():
    g = ground_texture()
    conc = {"type": "principled",
            "base_color": bm(g, 1, 1, wrap="clamp"),
            "roughness": bm(g, 1, 1, ch=3, wrap="clamp")}
    return {"type": "blendbsdf",
            "weight": bm(fade_mask(), 1, 1, ch=slice(None), wrap="clamp"),
            "bsdf_0": conc,
            "bsdf_1": {"type": "diffuse", "reflectance": rgb((0, 0, 0))}}


def build_scene(meshes, args):
    t = time.time()
    sc = mi.load_dict(scene_dict(meshes, args))
    print(f"  scene loaded ({time.time() - t:.1f} s)")
    return sc


def scene_dict(meshes, args):
    s = {"type": "scene",
         "integrator": {"type": "path", "max_depth": args.depth,
                        "hide_emitters": True},
         "sky": {"type": "sunsky", "sun_direction": sun_dir(args.sun_elev,
                                                             args.sun_az),
                 "turbidity": args.turbidity, "sky_scale": args.sky,
                 "sun_scale": SUN_SCALE}}
    if FILL > 0:
        d = sun_dir(args.sun_elev, args.sun_az)
        s["fill"] = {"type": "directional",
                     "direction": [d[0], d[1], 0.6],
                     "irradiance": rgb(np.array([0.75, 0.85, 1.0]) * FILL)}
    # platform: a planar-uv disc mesh, concrete fading to pure black
    s["platform"] = {"type": "ply", "filename": platform_ply(),
                     "face_normals": True, "bsdf": platform_bsdf()}
    made = {}
    for i, (mat, role, path, smooth, _) in enumerate(meshes):
        spec = MATERIALS.get(mat)
        if spec is None:
            if mat not in made:
                print(f"  WARNING: unknown material key {mat!r}: neutral grey")
            spec = UNKNOWN
        if mat not in made:
            made[mat] = spec["make"]()
        bs = made[mat].get(role) or made[mat].get("side") or made[mat]["all"]
        shape = {"type": "ply", "filename": path, "face_normals": not smooth,
                 "bsdf": bs}
        if spec.get("emit"):
            shape["emitter"] = {"type": "area", "radiance": rgb(
                np.array(spec["emit"]) * spec["emit_scale"] * args.lamp)}
        s[f"shape{i:03d}_{mat}"] = shape
    return s


def eye_at(angle, dist=None):
    a = math.radians(angle)
    d = DIST if dist is None else dist
    return [CENTER[0] + math.sin(a) * d, CENTER[1] + math.cos(a) * d, EYE_Z]


def make_sensor(angle, W, H, spp, args):
    eye = eye_at(angle, args.dist)
    tgt = [CENTER[0], CENTER[1], TARGET_Z]
    sens = {"type": "perspective", "fov": args.fov, "fov_axis": "x",
            "to_world": mi.ScalarTransform4f().look_at(origin=eye, target=tgt,
                                                       up=[0, 0, 1]),
            "film": {"type": "hdrfilm", "width": W, "height": H,
                     "rfilter": {"type": "gaussian", "stddev": 0.45}},
            "sampler": {"type": args.sampler, "sample_count": spp}}
    if args.dof > 0:
        sens["type"] = "thinlens"
        sens["aperture_radius"] = args.dof
        sens["focus_distance"] = float(np.linalg.norm(np.subtract(eye, tgt)))
    return mi.load_dict(sens)


def fit_report(allV, args, n=72):
    """Worst-case projected extent of the geometry over the orbit
    (|ndc| = 1 is the frame edge)."""
    P = allV[:: max(1, len(allV) // 200000)]
    rr = np.hypot(P[:, 0] - CENTER[0], P[:, 1] - CENTER[1])
    P = P[rr < 0.6 * L.PLATFORM_R]     # ignore long rails / far props
    W, H = args.W, args.H
    tx = math.tan(math.radians(args.fov) / 2)
    ty = tx * H / W
    worst = (0, 0, 0, 0)
    for k in range(n):
        ang = 360.0 * k / n
        e = np.array(eye_at(ang, args.dist))
        t = np.array([CENTER[0], CENTER[1], TARGET_Z])
        f = t - e
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        d = P - e
        z = d @ f
        x = (d @ r) / z / tx
        y = (d @ u) / z / ty
        ok = z > 1
        mx, my = np.abs(x[ok]).max(), y[ok].max()
        mb = -y[ok].min()
        if max(mx, my, mb) > max(worst[1:]):
            worst = (ang, mx, my, mb)
    print(f"  framing worst case at angle {worst[0]:.0f}: |x| {worst[1]:.2f}, "
          f"top {worst[2]:.2f}, bottom {worst[3]:.2f} (1.0 = frame edge)")


# =============================================================================
# post-processing
# =============================================================================
ACES_IN = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566],
                    [0.02840, 0.13383, 0.83777]])
ACES_OUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605],
                     [-0.00327, -0.07276, 1.07602]])


def aces(x):
    v = x @ ACES_IN.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510)
                                               + 0.238081)
    return np.clip(v @ ACES_OUT.T, 0, 1)


def srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def remove_fireflies(img, k=2.5):
    """Isolated pixels much brighter than all 8 neighbours -> neighbour max."""
    import cv2
    lum = img @ np.array([0.2126, 0.7152, 0.0722])
    kern = np.ones((3, 3), np.uint8)
    kern[1, 1] = 0
    nmax = cv2.dilate(lum.astype(np.float32), kern)
    bad = lum > k * nmax + 0.02
    if bad.any():
        s = np.where(bad, nmax / np.maximum(lum, 1e-9), 1.0)
        img = img * s[..., None]
    return img, int(bad.sum())


def denoise(img, alb, nrm, depth, strength, workers=8):
    """Edge-aware a-trous filter (3 passes of a 5x5 B3 kernel) of the
    demodulated illumination, guided by albedo, normal and depth -- a cheap
    stand-in for a learned denoiser. Row blocks run in threads."""
    from concurrent.futures import ThreadPoolExecutor
    if strength <= 0:
        return img
    f = np.float32
    eps = f(0.02)
    alb = np.ascontiguousarray(alb, f)
    nrm = np.ascontiguousarray(nrm, f)
    logd = np.log(np.maximum(depth, 1e-3)).astype(f)
    out = (np.asarray(img, f) / (alb + eps)).astype(f)
    H, W = out.shape[:2]
    k1 = (1, 4, 6, 4, 1)
    lw = np.array([0.2126, 0.7152, 0.0722], f)
    pool = ThreadPoolExecutor(workers)
    for step in (1, 2, 4):
        pad = 2 * step
        lum = out @ lw

        def P(a):
            return np.pad(a, ((pad, pad), (pad, pad)) + ((0, 0),) * (a.ndim - 2),
                          mode="edge")
        Op, Np_, Dp, Ap, Lp = P(out), P(nrm), P(logd), P(alb), P(lum)
        sig_l = f(strength) * (f(0.05) + f(0.25) * lum)
        new = np.empty_like(out)

        def block(r0, r1):
            acc = np.zeros((r1 - r0, W, 3), f)
            wsum = np.zeros((r1 - r0, W), f)
            c_n, c_d, c_a = nrm[r0:r1], logd[r0:r1], alb[r0:r1]
            c_l, c_s = lum[r0:r1], sig_l[r0:r1]
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    y0, x0 = pad + dy * step + r0, pad + dx * step
                    sl = (slice(y0, y0 + r1 - r0), slice(x0, x0 + W))
                    kw = f(k1[dy + 2] * k1[dx + 2] / 256.0)
                    wn = np.clip(np.einsum("ijk,ijk->ij", c_n, Np_[sl]), 0, 1)
                    for _ in range(6):
                        wn = wn * wn                       # ^64
                    e = np.abs(c_d - Dp[sl]) * f(1 / (0.02 * (abs(dy) + abs(dx) + 1)))
                    e += np.abs(c_a - Ap[sl]).sum(2) * f(1 / 0.06)
                    e += np.abs(c_l - Lp[sl]) / (c_s + f(1e-6))
                    w = kw * wn * np.exp(-e)
                    acc += Op[sl] * w[..., None]
                    wsum += w
            new[r0:r1] = acc / np.maximum(wsum, f(1e-9))[..., None]

        rows = np.linspace(0, H, workers * 2 + 1).astype(int)
        list(pool.map(lambda i: block(rows[i], rows[i + 1]), range(len(rows) - 1)))
        out = new
    pool.shutdown()
    return out.astype(np.float64) * (alb + eps)


def post(img, aovs, args, W, H):
    import cv2
    img = np.nan_to_num(np.asarray(img, np.float64), nan=0.0, posinf=0.0)
    img = np.maximum(img, 0)
    img, nff = remove_fireflies(img)
    if args.denoise > 0 and aovs is not None:
        img = denoise(img, aovs["alb"], aovs["nn"], aovs["dd"], args.denoise)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2 * 0.8
    vig = 1 - 0.22 * np.clip(rr / 1.8, 0, 1) ** 1.3
    x = img * (BASE_GAIN * 2 ** (EXPOSURE + args.ev)) * vig[..., None]
    out = srgb(aces(x))
    if (w, h) != (W, H):
        out = cv2.resize(out.astype(np.float32), (W, H),
                         interpolation=cv2.INTER_LANCZOS4)
    return np.clip(out, 0, 1), nff


_GUIDE = None


def render_frame(scene, angle, args):
    """Linear RGB (rendered at ss x the output size) and, when denoising,
    albedo/normal/depth guides from a cheap separate AOV pass (the aov
    integrator is ~13x slower per sample in scalar mode, so it never wraps
    the path tracer)."""
    global _GUIDE
    W, H = args.W, args.H
    rw, rh = int(round(W * args.ss)), int(round(H * args.ss))
    sensor = make_sensor(angle, rw, rh, args.spp, args)
    img = np.array(mi.render(scene, sensor=sensor, seed=args.seed,
                             spp=args.spp))[..., :3]
    if args.denoise <= 0:
        return img, None
    if _GUIDE is None:
        _GUIDE = mi.load_dict({"type": "aov",
                               "aovs": "alb:albedo,nn:sh_normal,dd:depth"})
    g = np.array(mi.render(scene, sensor=make_sensor(angle, rw, rh, 2, args),
                           integrator=_GUIDE, seed=args.seed, spp=2))
    aovs = {"alb": g[..., 0:3], "nn": g[..., 3:6], "dd": g[..., 6]}
    nl = np.linalg.norm(aovs["nn"], axis=2, keepdims=True)
    aovs["nn"] = aovs["nn"] / np.maximum(nl, 1e-6)
    return img, aovs


def save_jpg(path, img):
    import cv2
    bgr = (img[..., ::-1] * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(path + ".tmp.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    os.replace(path + ".tmp.jpg", path)


def frame_angle(k, n):
    return START - 360.0 * k / n


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=270)
    ap.add_argument("--spp", type=int, default=DEFAULT_SPP)
    ap.add_argument("--size", default=DEFAULT_SIZE)
    ap.add_argument("--ss", type=float, default=1.0,
                    help="supersample factor (render larger, Lanczos down)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--preview", default=None, help="angles, e.g. '24,-66,-156,-246'")
    ap.add_argument("--preview-scale", type=float, default=0.5)
    ap.add_argument("--sheet", default=None, help="contact sheet path")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--module", default="hero_scene.crane,hero_scene.site")
    ap.add_argument("--sun-elev", type=float, default=SUN_ELEV)
    ap.add_argument("--sun-az", type=float, default=SUN_AZ)
    ap.add_argument("--turbidity", type=float, default=TURBIDITY)
    ap.add_argument("--sky", type=float, default=SKY_SCALE, help="sky brightness x")
    ap.add_argument("--ev", type=float, default=0.0, help="extra exposure (stops)")
    ap.add_argument("--lamp", type=float, default=1.0, help="lamp brightness x")
    ap.add_argument("--dist", type=float, default=DIST)
    ap.add_argument("--fov", type=float, default=FOV)
    ap.add_argument("--dof", type=float, default=0.0,
                    help="thin-lens aperture radius in metres (0 = pinhole)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--denoise", type=float, default=1.0,
                    help="edge-aware denoise strength (0 = off)")
    ap.add_argument("--sampler", default="multijitter")
    ap.add_argument("--seed", type=int, default=7,
                    help="same seed every frame: noise does not boil")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-exr", action="store_true",
                    help="also keep the linear frame (.npy) for tuning")
    args = ap.parse_args()
    args.W, args.H = map(int, args.size.lower().split("x"))
    if args.threads:
        import drjit as dr
        dr.set_thread_count(args.threads)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)

    t0 = time.time()
    print("geometry:")
    meshes, allV = build_meshes([m.strip() for m in args.module.split(",") if m])
    fit_report(allV, args)
    scene = build_scene(meshes, args)

    if args.preview:
        import cv2
        angles = [float(a) for a in args.preview.replace(",", " ").split()]
        full = (args.W, args.H)
        args.W = int(full[0] * args.preview_scale)
        args.H = int(full[1] * args.preview_scale)
        tiles = []
        for a in angles:
            t = time.time()
            img, aovs = render_frame(scene, a, args)
            out, nff = post(img, aovs, args, args.W, args.H)
            if args.save_exr:
                np.save(os.path.join(args.out, f"prev_{a:+.0f}.npy"), img)
            cv2.putText(out, f"{a:+.0f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0.6, 0.6, 0.6), 1, cv2.LINE_AA)
            tiles.append(out)
            print(f"  angle {a:+.0f}: {time.time() - t:.1f} s ({nff} fireflies)")
        cols = 2 if len(tiles) > 1 else 1
        rows = math.ceil(len(tiles) / cols)
        sheet = np.zeros((rows * args.H, cols * args.W, 3))
        for i, t_ in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * args.H:(r_ + 1) * args.H, c_ * args.W:(c_ + 1) * args.W] = t_
        path = args.sheet or os.path.join(args.out, "preview.png")
        cv2.imwrite(path, (sheet[..., ::-1] * 255 + 0.5).astype(np.uint8))
        print("wrote", path)
        return

    if args.still:
        todo = [0]
    else:
        end = args.frames if args.end is None else min(args.end, args.frames)
        todo = list(range(args.start, end))
    times = []
    for k in todo:
        name = "still.jpg" if args.still else f"frame_{k:03d}.jpg"
        path = os.path.join(args.out, name)
        if os.path.exists(path) and not args.force:
            continue
        t = time.time()
        img, aovs = render_frame(scene, frame_angle(k, args.frames), args)
        out, nff = post(img, aovs, args, args.W, args.H)
        save_jpg(path, out)
        if args.save_exr:
            np.save(path[:-4] + ".npy", img.astype(np.float32))
        if k == 0 and not args.still:
            save_jpg(os.path.join(args.out, "still.jpg"), out)
        times.append(time.time() - t)
        print(f"  {name}  angle {frame_angle(k, args.frames):+7.2f}  "
              f"{times[-1]:.1f} s  ({nff} fireflies)", flush=True)
    if times:
        print(f"done: {len(times)} frames, {np.mean(times):.1f} s/frame, "
              f"total {time.time() - t0:.0f} s")
    else:
        print("nothing to do (frames exist; --force to redo)")


if __name__ == "__main__":
    main()
