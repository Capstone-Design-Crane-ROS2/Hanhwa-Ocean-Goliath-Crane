"""Markdown table of all 35 bags: offline values of the released model plus the NUC real-time values."""
import csv
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
s = json.load(open("results/real_synth/scenarios.json", encoding="utf-8"))
nuc = {r["bag"]: r for r in csv.DictReader(open("results/nuc_all_cached.csv", encoding="utf-8"))}
print("| 시나리오 | 원본 홀드아웃 이미지 | mAP50-95 | 정밀도 | 재현율 |")
print("| --- | --- | --- | --- | --- |")
for k, v in s["holdout_by_scenario"].items():
    print(f"| {k} | {v['images']} | {v['mAP50_95']} | {v['precision']} | {v['recall']} |")
print()
print("| 시나리오 | bag | 구분 | 물체 | 검출 | 클래스 | x 오차 중앙값(m) | x 오차 최대(m) | NUC FPS | 드롭 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
assert len(s["bags"]) == 35 and all(b["bag"] in nuc for b in s["bags"])
for b in s["bags"]:
    m = re.search(r"(x\d+\.\dm|yaw\d+|static)", b["bag"])
    n = nuc[b["bag"]]
    name = m.group(1).replace(".0m", " m").replace("x0", "").replace("x", "") if m.group(1).startswith("x") else m.group(1)
    if b["scenario"].startswith("S1"):
        name = "s00" + " " + name if "s00" in b["bag"] else "s01 " + name
    fmt = lambda v: "-" if v == "" else v  # noqa: E731
    print(f"| {b['scenario'].split()[0]} | {name} | {b['split']} | {b['objects']} | {b['found']:.2f} | {b['class_ok']:.2f} | {fmt(b['x_err_median'])} | {fmt(b['x_err_max'])} | {n['fps']} | {n['dropped']} |")
