"""BEV comparison plots. python bev.py S01 [t_rel_s ...]  (default: 4 evenly spaced scans) -> plots/<S>_<k>.png"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vcommon import *

sc = sys.argv[1]
R = json.load(open(os.path.join(HERE, "res", f"{sc}.json")))
S = {s["k"]: s for s in R["scans"]}
ks = sorted(S)
if len(sys.argv) > 2:
    want = [min(ks, key=lambda k: abs(S[k]["t"] - float(x))) for x in sys.argv[2:]]
else:
    want = [ks[int(i)] for i in np.linspace(0, len(ks) - 1, 6)[1:-1]]
os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
s_, ORIG, ISA = scen_paths(sc)
want = set(want)
FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(ORIG), iter_custom(ISA))):
    if k not in want:
        continue
    do, di = bio.decode_custom(bo), bio.decode_custom(bi)
    po, pi = do["points"], di["points"]
    chg = np.zeros(len(po), bool)
    for f in FIELDS: chg |= po[f] != pi[f]
    t = scan_time(do)
    xo = np.stack([po["x"], po["y"], po["z"]], 1).astype(float); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1).astype(float)
    ro, ri = np.linalg.norm(xo, axis=1) > 0, np.linalg.norm(xi, axis=1) > 0
    wo, wi = to_world(xo, t), to_world(xi, t)
    rec = S[k]; sx, sy = rec["sx"], rec["sy"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.6), sharex=True, sharey=True)
    for ax, w, ret, title, C, other in ((axs[0], wo, ro, "original", rec["o"], "o"), (axs[1], wi, ri, "Isaac", rec["i"], "i")):
        g = ret & (w[:, 2] <= 0.2)
        a = ret & (w[:, 2] > 0.2) & (w[:, 2] < 2.2)
        ax.scatter(w[g, 0], w[g, 1], s=0.3, c="#cfcfcf", lw=0)
        ax.scatter(w[a & ~chg, 0], w[a & ~chg, 1], s=1.5, c="#404040", lw=0, label="above ground, unchanged")
        ax.scatter(w[a & chg, 0], w[a & chg, 1], s=2.5, c="#d62728" if other == "o" else "#1f77b4", lw=0,
                   label="above ground, changed in Isaac" + (" (orig value)" if other == "o" else ""))
        ax.scatter(w[g & chg, 0], w[g & chg, 1], s=1.5, c="#ff9896" if other == "o" else "#9edae5", lw=0, label="ground, changed")
        for j, c in enumerate(C):
            col = "#2ca02c"
            ax.add_patch(plt.Circle((c["cx"], c["cy"]), 0.45, fill=False, ec=col, lw=1.2))
            ax.text(c["cx"] + 0.4, c["cy"] + 0.3, f"{j}:{c['n']}", fontsize=7, color=col)
        ax.plot([sx], [sy], "k^", ms=8)
        hf = np.radians(35.3); yw = np.radians(rec.get("yaw", 0.0))
        for sgn in (-1, 1):
            ax.plot([sx, sx + 30 * np.cos(yw + sgn * hf)], [sy, sy + 30 * np.sin(yw + sgn * hf)], "k:", lw=0.7)
        ax.set_title(f"{sc} {title}  t={rec['t']:.1f}s (rec)  scan {k}  person clusters={len(C)}")
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
    for a_, b_, d in rec["m"]:
        for ax in axs:
            ax.plot([rec["o"][a_]["cx"], rec["i"][b_]["cx"]], [rec["o"][a_]["cy"], rec["i"][b_]["cy"]], "m-", lw=1)
    mo = {a for a, b, d in rec["m"]}; mi = {b for a, b, d in rec["m"]}
    for j, c in enumerate(rec["o"]):
        if j not in mo: axs[0].plot(c["cx"], c["cy"], "rx", ms=12, mew=2)
    for j, c in enumerate(rec["i"]):
        if j not in mi: axs[1].plot(c["cx"], c["cy"], "rx", ms=12, mew=2)
    axs[0].set_xlim(sx - 6, sx + 26); axs[0].set_ylim(sy - 14, sy + 14)
    axs[0].legend(loc="lower left", fontsize=7, markerscale=4)
    fig.text(0.5, 0.01, "green circle = person-like dynamic cluster (idx:points); magenta = Hungarian match (<1 m); red X = unmatched; dotted = camera HFOV",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fn = os.path.join(HERE, "plots", f"{sc}_t{rec['t']:06.1f}.png")
    fig.savefig(fn, dpi=80); plt.close(fig)
    print(fn)
