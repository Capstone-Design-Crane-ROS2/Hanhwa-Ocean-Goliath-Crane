import json, re, os
OUT = os.path.dirname(os.path.abspath(__file__))
V = json.load(open(os.path.join(OUT, 'check', 'verification.json')))
rows = [f"| {k} | {v['people']} | {v['matched']}/{v['yolo_dets']} = {v['frac_matched']*100:.1f} % | {v['median_foot_reproj_px']} | {v['median_cam_world_err_m']} | {v['median_track_lidar_dist_m']} ({v['lidar_clusters_near_track']}/{v['lidar_person_clusters']} clusters near a track) |" for k, v in V.items()]
s = open(os.path.join(OUT, 'README.md'), encoding='utf-8').read()
s = re.sub(r"(\|---\|---\|---\|---\|---\|---\|\n)(?:VERIFY_TABLE|(?:\| S0.*\n?)+)", lambda m: m.group(1) + "\n".join(rows) + "\n", s)
n = len(json.load(open(os.path.join(OUT, 'overrides.json'))))
s = re.sub(r"\d+ manual fixes", f"{n} manual fixes", s)
open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8').write(s)
print("\n".join(rows))
