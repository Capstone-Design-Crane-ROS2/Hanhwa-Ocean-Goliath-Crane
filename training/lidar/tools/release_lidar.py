"""Create the model-only LiDAR prerelease (tag only, no branch change). Run tools/make_release.py first.
Release text comes from release/notes.md. Never prints the token."""
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

REL = Path(__file__).resolve().parents[1] / "release"
DAY = "20261108"
FILES = ((f"lidar_cluster_cls_{DAY}.pt", "application/octet-stream"), (f"lidar_det_{DAY}.pt", "application/octet-stream"),
         ("lidar_models.py", "text/x-python"))
R, TAG = "Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane", f"model-lidar-{DAY}"
body = (REL / "notes.md").read_text(encoding="utf-8")
# the local user name and the GitHub login (env GITHUB_LOGIN) are read at run time instead of being written here
LOCAL_NAMES = tuple(x for x in (os.path.basename(os.path.expanduser("~")), os.environ.get("GITHUB_LOGIN", "")) if x)
for b in LOCAL_NAMES + ("Users", "C:\\", "C:/", "ghp_", "github_pat"):
    assert b not in body, b

out = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True).stdout
tok = dict(line.split("=", 1) for line in out.splitlines() if "=" in line).get("password")
assert tok
H = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json", "User-Agent": "capstone-release"}


def call(u, data=None, method=None, ctype="application/json"):
    b = json.dumps(data).encode() if isinstance(data, dict) else data
    h = dict(H)
    if b is not None:
        h["Content-Type"] = ctype
    try:
        with urllib.request.urlopen(urllib.request.Request(u, data=b, headers=h, method=method)) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


_, repo = call(f"https://api.github.com/repos/{R}")
assert call(f"https://api.github.com/repos/{R}/releases/tags/{TAG}")[0] == 404
assert call(f"https://api.github.com/repos/{R}/git/ref/tags/{TAG}")[0] == 404
s, rel = call(f"https://api.github.com/repos/{R}/releases", dict(tag_name=TAG, target_commitish=repo["default_branch"], name=f"LiDAR models {DAY[:4]}-{DAY[4:6]}-{DAY[6:]}",
                                                                 body=body, prerelease=True, draft=False, make_latest="false"))
print("create", s, rel.get("html_url"), rel.get("message"))
assert s == 201
up = rel["upload_url"].split("{")[0]
for f, ct in FILES:
    s, a = call(up + "?name=" + f, (REL / f).read_bytes(), "POST", ct)
    print(f, s, a.get("size"), a.get("state"), a.get("browser_download_url"))
    assert s == 201
print("RELEASE_DONE", rel.get("html_url"))
