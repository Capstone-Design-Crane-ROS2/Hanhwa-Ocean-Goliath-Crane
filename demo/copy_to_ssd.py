#!/usr/bin/env python3
"""Put the demo window's scene bags on the internal SSD, compressed
(~/capstone_rt/bag_cache, same paths below /srv/capstone_data).

Every file is stored as <file>.zst (zstd, lossless) with manifest.json
holding each original file's name, size and sha256. A copy counts only after
it has been unpacked again and every sha256 matched: the window unpacks it
into RAM at start and plays exactly the recorded bytes (images, point
clouds unchanged). zstd halves the bags (ratio 1.7-2.8), so all 24 scenes fit.

  demo/copy_to_ssd.py            # every scene in the window's list
  demo/copy_to_ssd.py --list     # scenes, sizes, on the SSD or not
  demo/copy_to_ssd.py --remove   # delete all SSD copies

An old uncompressed copy is used as the source (fast) and deleted once its
compressed copy is verified. Work goes to <name>.partial first.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crane_demo import (DATA, MANIFEST, SSD_BAGS, _find_bag_dir,  # noqa: E402
                        packed_copy, scene_catalog, ssd_copy)

KEEP_FREE = 10 << 30          # leave at least 10 GB free on the SSD
CHUNK = 8 << 20
LEVEL = "-3"


def files_of(d):
    return sorted(p for p in d.iterdir() if p.is_file())


def size_of(d):
    return sum(p.stat().st_size for p in files_of(d))


def pack_dir(src, dst):
    """src (raw bag folder) -> dst (compressed + manifest), verified."""
    part = dst.with_name(dst.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    total, done, start = size_of(src), 0, time.monotonic()
    shown, man = 0.0, {}
    for f in files_of(src):
        h = hashlib.sha256()
        z = subprocess.Popen(["zstd", "-q", LEVEL, "-T4", "-f", "-",
                              "-o", str(part / (f.name + ".zst"))],
                             stdin=subprocess.PIPE)
        with open(f, "rb") as fi:
            while True:
                chunk = fi.read(CHUNK)
                if not chunk:
                    break
                h.update(chunk)
                z.stdin.write(chunk)
                done += len(chunk)
                if time.monotonic() - shown < 5 and done < total:
                    continue
                shown = time.monotonic()
                dt = max(time.monotonic() - start, 1e-3)
                left = (total - done) / max(done / dt, 1)
                print(f"\r  압축 {done / total:6.1%}  {done / dt / 1e6:5.0f}"
                      f" MB/s  남은 시간 {left:4.0f}초", flush=True)
        z.stdin.close()
        if z.wait() != 0:
            raise RuntimeError(f"zstd 실패: {f.name}")
        man[f.name] = {"size": f.stat().st_size, "sha256": h.hexdigest()}
    # verify: unpack again, every byte must match
    for name, info in man.items():
        h, n = hashlib.sha256(), 0
        z = subprocess.Popen(["zstd", "-q", "-d", "-c",
                              str(part / (name + ".zst"))],
                             stdout=subprocess.PIPE)
        while True:
            chunk = z.stdout.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
        if z.wait() != 0 or n != info["size"] or h.hexdigest() != info["sha256"]:
            shutil.rmtree(part)
            raise RuntimeError(f"검증 실패: {name} (복사본 지움)")
    (part / MANIFEST).write_text(json.dumps(
        {"files": man, "source": str(src), "zstd": LEVEL}, indent=1))
    packed = sum(p.stat().st_size for p in files_of(part))
    print(f"  검증 끝 (sha256 일치): {total / 1e9:.2f} GB -> "
          f"{packed / 1e9:.2f} GB")
    return part


def main(argv):
    scenes = []
    for g, bags in scene_catalog():
        for b in bags:
            try:
                scenes.append((g, b, _find_bag_dir(b.path)))
            except OSError as e:      # renamed folder, USB not mounted, ...
                print(f"{g} | {b.title}: 건너뜀 ({e})")
    if "--remove" in argv:
        for g, bag, src in scenes:
            local = SSD_BAGS / src.relative_to(DATA)
            if local.exists():
                shutil.rmtree(local)
                print(f"{g} {bag.title}: 지움")
        return 0
    todo = []
    for g, bag, src in scenes:
        raw = ssd_copy(src) is not None
        packed = packed_copy(src) is not None
        state = ("SSD 압축본 있음" if packed else
                 "SSD 원본 복사본 (압축 예정)" if raw else "SSD에 없음")
        print(f"{g} | {bag.title}: {size_of(src) / 1e9:.2f} GB, {state}")
        if not packed:
            todo.append((g, bag, src, raw))
    if "--list" in argv or not todo:
        return 0
    todo.sort(key=lambda t: not t[3])     # raw SSD copies first: frees space
    SSD_BAGS.mkdir(parents=True, exist_ok=True)
    for i, (g, bag, src, raw) in enumerate(todo, 1):
        local = SSD_BAGS / src.relative_to(DATA)
        need = size_of(src) * 0.65           # worst measured ratio 1.7
        free = shutil.disk_usage(SSD_BAGS).free
        if free - need < KEEP_FREE:
            print(f"SSD 여유 {free / 1e9:.1f} GB: 여기서 멈춥니다 "
                  f"({KEEP_FREE >> 30} GB는 남겨 둠).")
            return 1
        print(f"[{i}/{len(todo)}] {g} | {bag.title} "
              f"({'SSD 원본에서' if raw else 'USB에서'})")
        part = pack_dir(local if raw else src, local)
        if local.exists():
            shutil.rmtree(local)             # the old raw copy
        part.rename(local)
    print("끝. 시연 창은 다음에 장면을 고를 때부터 압축본을 씁니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
