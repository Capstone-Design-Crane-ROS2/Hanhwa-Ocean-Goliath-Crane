# Start-screen scene: photoreal goliath crane turntable

The demo window's start screen (demo/hero_view.py) loops JPEG frames from
demo/assets/hero/frame_000.jpg ... at 15 fps, cover-scaled behind the
centred title "GOLIATH CRANE" (white, wide caps). The look: a photoreal
architectural-presentation render of a shipyard goliath crane at work,
on a round platform that fades into a pure black background (the window
is NVIDIA-style black with #76b900 accents). The camera circles the
scene once per loop so that the model turns from right to left on screen.

## Files and owners
- geom.py, layout.py, preview.py, CONTRACT.md: shared (do not change the
  API; additive helpers are fine if you need them, keep them generic).
- crane.py: the crane. `build() -> list[Part]`.
- site.py: everything else (ship under construction, hanging hull block,
  lifting beam and rigging below the hook blocks, keel blocks, yard
  blocks, scaffolding, people, vehicles, ground details: rails, crane-front
  green line). `build() -> list[Part]`. NOT the platform/ground disc
  itself: the renderer owns that.
- render.py: materials, lighting, platform, camera orbit, sampling,
  post-processing, frame output. Imports crane.build() and site.build().

## Coordinates (layout.py has the numbers)
Metres, z up, ground z = 0. The crane spans x (legs at x = +-55) and
travels along y on rails at x = +-55. Ship along y between the legs.
The hook blocks end at HOOK_Z at (HOOK_X, HOOK_Y[i]); the crane draws the
ropes from its upper trolley down to those points and the hook blocks;
site.py hangs the lifting beam + slings + hull block below them
(BLOCK_CENTER, BLOCK_SIZE).

## Parts
geom.Part(name, V (N,3), F (M,3) CCW-outward, mat, UV metres, smooth).
Thin open surfaces are fine (renderer uses two-sided materials).
Keep the whole scene under ~3 M triangles; use real geometry for detail
that shows at 1080x720 when the crane fills ~70 % of the width
(walkways, handrails, stiffener ribs, ladders, bogies with wheels,
cabin windows, lamps, cable reels), not sub-pixel clutter.

## Material keys (exactly these strings; renderer defines the looks)
paint_yellow (crane structure), paint_white (machinery houses, cabin),
paint_red_hull (below waterline), paint_grey_hull (topsides, blocks),
primer (fresh steel blocks, reddish-brown), steel (bare/worn steel),
steel_dark (machinery, wheels, wire ropes), galvanized (handrails,
gratings, ladders), rubber, glass, concrete, asphalt, rail,
safety_green (the crane-front line), safety_stripe (yellow-black hazard
stripes; UV u runs along the stripe direction, in metres), vest_orange,
skin, cloth_dark, helmet_white, lamp (emissive), rust, wood,
container_blue, container_red.

## Running
Mitsuba 3.9 is installed only in ~/capstone_rt/pylib; use the variant
scalar_rgb (llvm_* crashes on this machine). Run from demo/:
    PYTHONPATH=~/capstone_rt/pylib /usr/bin/python3 -m hero_scene.preview crane out.png
CPU (18 cores) is shared with other agents: keep test renders small.
Scratch output goes under ~/capstone_rt/hero_rt/ only.
