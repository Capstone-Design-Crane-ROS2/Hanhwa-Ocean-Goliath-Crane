"""Seamless tiling textures for the photoreal scene (pure numpy, no Isaac needed).

  python photoreal/make_textures.py            -> a/tex/*.png

Base colours are measured from the recordings (ground IPM) and later scaled by the render calibration.
"""
import os
import sys

import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "a", "tex")
RNG = np.random.default_rng(7)


def periodic_noise(n, scale_px, rng=RNG):
    """Gaussian random field with characteristic size scale_px, periodic over n x n (seamless)."""
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f)
    k = np.sqrt(fx ** 2 + fy ** 2)
    spec = np.exp(-(k * scale_px) ** 2 * 2.0) * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    spec[0, 0] = 0
    out = np.real(np.fft.ifft2(spec))
    return out / (out.std() + 1e-9)


def save(name, arr):
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(os.path.join(OUT, name))
    print("wrote", name)


def concrete(n=2048, base=(238, 238, 236)):
    """Light broom-finished concrete: sandy aggregate grain (5-10 mm), scattered dark pores (1-3 cm), faint mottling,
    plus a matching normal map so the grain catches the low sun like in the recordings. Tile = 4 m (2 mm / px)."""
    mott = periodic_noise(n, 260) * 0.8 + periodic_noise(n, 60) * 0.5
    grain = periodic_noise(n, 4.0) * 6.5 + periodic_noise(n, 1.5) * 3.0
    height = periodic_noise(n, 4.0) + 0.5 * periodic_noise(n, 1.5)
    yy, xx = np.mgrid[0:n, 0:n]
    pores = np.zeros((n, n))
    for _ in range(int(n * n * 0.00006)):  # ~250 pores per tile
        cx, cy = RNG.integers(0, n, 2)
        r = RNG.uniform(2.0, 7.0)
        x0, x1, y0, y1 = cx - 10, cx + 11, cy - 10, cy + 11
        sub = (np.arange(y0, y1)[:, None] % n, np.arange(x0, x1)[None, :] % n)
        d2 = (np.arange(y0, y1)[:, None] - cy) ** 2 + (np.arange(x0, x1)[None, :] - cx) ** 2
        pores[sub] = np.minimum(pores[sub], -RNG.uniform(25, 60) * np.exp(-d2 / (r * r)))
        height[sub] += 3.0 * np.minimum(0, -np.exp(-d2 / (r * r)))
    tone = mott + grain + pores
    img = np.stack([base[0] + tone, base[1] + tone, base[2] + tone * 0.95], -1)
    save("concrete_albedo.png", img)
    rough = 205 + periodic_noise(n, 60) * 10 + periodic_noise(n, 2) * 8
    save("concrete_rough.png", np.repeat(rough[..., None], 3, -1))
    gy, gx = np.gradient(height)
    k = 0.6
    nrm = np.stack([-gx * k, -gy * k, np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    save("concrete_normal.png", (nrm * 0.5 + 0.5) * 255)


def asphalt(n=2048, base=(228, 228, 231)):
    """Light-grey sealed road surface with fine aggregate. Tile = 4 m."""
    mott = periodic_noise(n, 220) * 1.0
    grain = periodic_noise(n, 1.0) * 2.2 + periodic_noise(n, 3) * 1.0
    stones = (RNG.random((n, n)) < 0.004) * RNG.normal(0, 8, (n, n))
    tone = mott + grain + stones
    img = np.stack([base[0] + tone, base[1] + tone, base[2] + tone], -1)
    save("asphalt_albedo.png", img)


def corrugated(n=1024, base=(22, 62, 168), ribs=10):
    """Trapezoidal-profile steel cladding: vertical ribs (ribs per tile), slight streaking. Tile = 2 m."""
    x = np.linspace(0, ribs, n, endpoint=False)
    ph = x % 1.0
    # trapezoid profile height in [0, 1]
    prof = np.clip(np.minimum((ph - 0.1) / 0.15, (0.9 - ph) / 0.15), 0, 1)
    dh = np.gradient(prof) * n / ribs
    shade = 1.0 + 0.22 * np.tanh(dh / 3.0) + 0.12 * (prof > 0.99)  # lit / shaded rib flanks, bright crowns
    streak = 1.0 + 0.04 * periodic_noise(n, 30)[:, :] * np.linspace(1, 0.4, n)[:, None]
    img = np.stack([base[c] * shade[None, :] * streak for c in range(3)], -1)
    img += periodic_noise(n, 1.5)[..., None] * 2.0
    save("corrugated_albedo.png", img)
    nx = -np.tanh(dh / 3.0)  # tangent-space normal, x component from the profile slope
    nz = np.sqrt(np.clip(1 - nx ** 2, 0, 1))
    nrm = np.stack([np.repeat(nx[None, :], n, 0), np.zeros((n, n)), np.repeat(nz[None, :], n, 0)], -1)
    save("corrugated_normal.png", (nrm * 0.5 + 0.5) * 255)


def hull_paint(n=1024, base=(166, 118, 92)):  # matched to the near hull face in S2
    """Anti-fouling hull paint: salmon/copper with soft weld-seam rows and blotches. Tile = 8 m."""
    tone = periodic_noise(n, 120) * 4 + periodic_noise(n, 8) * 1.5 + periodic_noise(n, 1.2) * 1.0
    img = np.stack([base[0] + tone, base[1] + tone * 0.8, base[2] + tone * 0.7], -1)
    seams = (np.arange(n) % (n // 4) < 2)[:, None]
    img = np.where(seams[..., None], img * 0.93, img)
    save("hull_albedo.png", img)


def block_concrete(n=512, base=(70, 68, 68)):  # keel blocks read almost black in the recordings
    tone = periodic_noise(n, 40) * 6 + periodic_noise(n, 1.5) * 4
    save("block_albedo.png", np.stack([base[0] + tone] * 3, -1))


if __name__ == "__main__":
    concrete()
    asphalt()
    corrugated()
    hull_paint()
    block_concrete()
