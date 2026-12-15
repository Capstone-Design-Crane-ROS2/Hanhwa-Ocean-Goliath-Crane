"""Summarise out/compare_b2/*.txt: topic counts and LiDAR points per GT box, original vs Isaac."""
import glob, os, re, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "out", "compare_b2", "*.txt"))):
    t = open(f, encoding="utf-8").read()
    bag = os.path.basename(f)[:-4]
    sc = json.load(open(os.path.join(ROOT, "scenes", bag + ".json"), encoding="utf-8"))
    topics = {m[0]: (int(m[1]), int(m[2])) for m in re.findall(r"^\s+(/\S+)\s+(\d+) /\s+(\d+)", t, re.M)}
    objs = [(m[0], int(m[1]), int(m[2])) for m in re.findall(r"^\s+([A-Za-z]\w+_\d\d)\s+(\d+)\s+(\d+)\s*$", t, re.M)]
    oa, ob = sum(o[1] for o in objs), sum(o[2] for o in objs)
    ratio = [o[2] / o[1] for o in objs if o[1] >= 20]
    rows.append(dict(bag=bag, label=sc["label_ko"], topics=topics, objs=objs, total=(oa, ob),
                     ratio_med=round(sorted(ratio)[len(ratio) // 2], 3) if ratio else None))
    print(f"{sc['label_ko']:24s} rgb {topics.get('/rgb')} pc {topics.get('/point_cloud_A')} gt {topics.get('/eval/ground_truth')} "
          f"box pts {oa} / {ob}  median ratio {rows[-1]['ratio_med']}")
json.dump(rows, open(os.path.join(ROOT, "out", "compare_b2", "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
