"""Annotate the risk snapshots and build one contact sheet + the S2 distance strip."""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SH = os.path.join(HERE, "shots")
F = r"C:\Windows\Fonts\malgun.ttf"
FB = r"C:\Windows\Fonts\malgunbd.ttf"
font = lambda s, b=False: ImageFont.truetype(FB if b else F, s)
LC = {0: (22, 163, 74), 1: (234, 106, 0), 2: (215, 25, 20)}
LN = {0: "정상", 1: "주의", 2: "경고"}
TITLE = {
    "S1a": "S1a 차량 갤러리 · 약 25 m",
    "S1b": "S1b 자재 갤러리 · 약 18 m",
    "S2_01m": "S2 사람 3명 · 1 m", "S2_02m": "S2 사람 3명 · 2 m", "S2_03m": "S2 사람 3명 · 3 m",
    "S2_05m": "S2 사람 3명 · 5 m", "S2_06m": "S2 사람 3명 · 6 m", "S2_08m": "S2 사람 3명 · 8 m",
    "S2_10m": "S2 사람 3명 · 10 m",
    "S7": "S7 트럭 횡단 20 m (2 m/s) · 사람 10 m",
    "S10_yaw000": "S4 차량 방향 0° · 최근접 7.5 m",
    "S10_yaw090": "S4 차량 방향 90° · 최근접 8.7 m",
}
ORDER = list(TITLE)


def badge(d, x, y, lv, text, f):
    w = d.textlength(text, font=f)
    d.rounded_rectangle([x, y, x + w + 28, y + f.size + 16], radius=8, fill=LC[lv])
    d.text((x + 14, y + 6), text, font=f, fill="white")
    return x + w + 28


def annotate(key, r, W=1920):
    im = Image.open(os.path.join(SH, key + ".png")).convert("RGB")
    H0 = 150
    can = Image.new("RGB", (W, im.height + H0), (24, 26, 30))
    can.paste(im, (0, H0))
    d = ImageDraw.Draw(can)
    d.text((32, 22), TITLE[key], font=font(52, True), fill="white")
    dmin = min(o["d"] for o in r["objects"])
    s = r["scene_steady"]
    x = W - 32 - d.textlength(f"현재 단계  {LN[s]}", font=font(50, True)) - 28
    badge(d, x, 18, s, f"현재 단계  {LN[s]}", font(50, True))
    line = (f"최근접 거리 {dmin:.1f} m   ·   속도 추정 전(8 m 규칙): {LN[r['scene_init8']]}   ·   "
            f"6 m 후보 적용 시 추정 전: {LN[r['scene_init6']]}")
    d.text((34, 96), line, font=font(32), fill=(205, 210, 218))
    return can


def legend(W):
    im = Image.new("RGB", (W, 90), (24, 26, 30))
    d = ImageDraw.Draw(im)
    x = 32
    for col, t in [((215, 25, 20), "경고 0–2 m (TTC ≤ 3 s)"), ((234, 106, 0), "주의 2–5 m (TTC ≤ 6 s)"),
                   ((242, 209, 38), "점선: 속도 추정 전에만 주의 5–8 m"), ((22, 163, 74), "정상")]:
        d.rectangle([x, 28, x + 44, 62], fill=col)
        d.text((x + 56, 24), t, font=font(32), fill="white")
        x += 64 + d.textlength(t, font=font(32)) + 50
    d.text((W - 32 - d.textlength("객체 테두리 색 = 속도 확정 후 단계", font=font(28)), 30), "객체 테두리 색 = 속도 확정 후 단계",
           font=font(28), fill=(170, 175, 185))
    return im


if __name__ == "__main__":
    R = json.load(open(os.path.join(SH, "results.json"), encoding="utf-8"))
    keys = [k for k in ORDER if k in R and os.path.exists(os.path.join(SH, k + ".png"))]
    os.makedirs(os.path.join(HERE, "annotated"), exist_ok=True)
    tiles = []
    for k in keys:
        a = annotate(k, R[k])
        a.save(os.path.join(HERE, "annotated", k + ".jpg"), quality=90)
        tiles.append(a)
    cols, tw = 3, 1280
    th = int(tiles[0].height * tw / tiles[0].width)
    rows = (len(tiles) + cols - 1) // cols
    W = cols * tw + (cols + 1) * 16
    sheet = Image.new("RGB", (W, 120 + rows * (th + 16) + 16 + 90), (16, 17, 20))
    d = ImageDraw.Draw(sheet)
    d.text((32, 28), "Isaac Sim 장면별 위험 단계 (팀 위험 판단 기준 적용, 1차 시나리오 재현 장면)", font=font(54, True), fill="white")
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t.resize((tw, th), Image.LANCZOS), (16 + c * (tw + 16), 120 + r * (th + 16)))
    sheet.paste(legend(W), (0, sheet.height - 90))
    sheet.save(os.path.join(HERE, "risk_sheet.jpg"), quality=88)
    print("sheet", sheet.size, len(tiles))


def s2_strip():
    A = json.load(open(os.path.join(HERE, "risk_all.json"), encoding="utf-8"))
    S = [r for r in A if r["case"].startswith("cap02")]
    S10 = [r for r in A if r["case"].startswith("s10")]
    cw, ch, lw = 74, 64, 470
    W = lw + cw * len(S) + 40
    im = Image.new("RGB", (W, 470), (24, 26, 30))
    d = ImageDraw.Draw(im)
    d.text((32, 20), "S2 사람 거리별 위험 단계 (22개 장면 전부)", font=font(44, True), fill="white")
    rows = [("속도 확정 후 (현재)", "scene_steady"), ("속도 추정 전 · 8 m 규칙 (현재)", "scene_init8"),
            ("속도 추정 전 · 6 m 후보", "scene_init6")]
    for j, (name, k) in enumerate(rows):
        y = 110 + j * (ch + 14)
        d.text((32, y + 14), name, font=font(30), fill=(220, 224, 230))
        for i, r in enumerate(S):
            x = lw + i * cw
            d.rectangle([x, y, x + cw - 6, y + ch], fill=LC[r[k]])
            d.text((x + (cw - 6) / 2, y + ch / 2), LN[r[k]], font=font(22, True), fill="white", anchor="mm")
    y = 110 + 3 * (ch + 14) + 6
    for i, r in enumerate(S):
        x = lw + i * cw
        dist = r["bag"].split("_x")[1].split("m")[0]
        d.text((x + (cw - 6) / 2, y + 14), f"{float(dist):g}", font=font(26), fill=(200, 204, 210), anchor="mm")
    d.text((lw - 20, y + 14), "거리(m)", font=font(26), fill=(200, 204, 210), anchor="rm")
    n8 = sum(r["scene_init8"] == 1 and r["scene_steady"] == 0 for r in S + S10)
    n6 = sum(r["scene_init6"] == 1 and r["scene_steady"] == 0 for r in S + S10)
    d.text((32, 410), f"정지 객체인데 속도 추정 전에 '주의'가 뜨는 장면 (S2+S4): 8 m 규칙 {n8}개 → 6 m 후보 {n6}개",
           font=font(30), fill=(242, 209, 38))
    im.save(os.path.join(HERE, "risk_s2_strip.jpg"), quality=92)
    print("strip", im.size)


if __name__ == "__main__":
    s2_strip()
