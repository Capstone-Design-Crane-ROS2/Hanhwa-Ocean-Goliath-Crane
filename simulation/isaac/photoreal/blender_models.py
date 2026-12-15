"""Procedural 3D models for the classes NVIDIA's library does not have, built in Blender and exported to USD.

  blender -b --python photoreal/blender_models.py -- <out_dir> [names...] [--preview]

Every model: metres, +X forward, +Y left, +Z up, origin at the centre of the footprint on the ground.
The scene builder scales each model to its GT box, so proportions matter more than absolute size.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = ARGS[0] if ARGS else os.path.abspath("models")
PREVIEW = "--preview" in ARGS
ONLY = [a for a in ARGS[1:] if not a.startswith("--")]


# --------------------------------------------------------------------------- scene helpers
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _MATS.clear()
    bpy.context.scene.unit_settings.system = "METRIC"


_MATS = {}


def mat(name, rgb, metal=0.0, rough=0.5, alpha=1.0, emit=None, coat=0.0):
    key = name
    if key in _MATS:
        return _MATS[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb_to_lin(rgb), 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
    if emit:
        b.inputs["Emission Color"].default_value = (*srgb_to_lin(emit), 1.0)
        b.inputs["Emission Strength"].default_value = 2.0
    _MATS[key] = m
    return m


def srgb_to_lin(rgb):
    def f(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(f(c) for c in rgb)


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj)
    if parent:
        obj.parent = parent
    return obj


def empty(name, parent=None):
    o = bpy.data.objects.new(name, None)
    return link(o, parent)


def mesh_obj(name, bm, material, parent=None, smooth=False, bevel=0.0, segs=2, subsurf=0):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    link(o, parent)
    if material:
        me.materials.append(material)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    if bevel > 0:
        md = o.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = segs
        md.limit_method = "ANGLE"
        md.harden_normals = False
    if subsurf:
        md = o.modifiers.new("sub", "SUBSURF")
        md.levels = subsurf
        md.render_levels = subsurf
    return o


def box(name, size, loc, material, parent=None, bevel=0.0, segs=2, rot=(0, 0, 0), taper=None):
    """Axis-aligned box (size = full extents). taper=(sx, sy) scales the top face (for wedges)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
        if taper and v.co.z > 0:
            v.co.x *= taper[0]
            v.co.y *= taper[1]
    o = mesh_obj(name, bm, material, parent, bevel=bevel, segs=segs)
    o.location = loc
    o.rotation_euler = rot
    return o


def poly_prism(name, pts_xz, width, loc, material, parent=None, bevel=0.0, segs=3, subsurf=0, smooth=False, axis="y"):
    """Extrude a closed polygon given in the X-Z plane along Y (centred), or along X if axis == 'x' (pts are Y-Z)."""
    bm = bmesh.new()
    vs = []
    for a, b in pts_xz:
        if axis == "y":
            vs.append(bm.verts.new((a, -width / 2, b)))
        else:
            vs.append(bm.verts.new((-width / 2, a, b)))
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    dv = Vector((0, width, 0)) if axis == "y" else Vector((width, 0, 0))
    bmesh.ops.translate(bm, verts=[e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)], vec=dv)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = mesh_obj(name, bm, material, parent, smooth=smooth, bevel=bevel, segs=segs, subsurf=subsurf)
    o.location = loc
    return o


def cyl(name, r, depth, loc, material, parent=None, axis="y", verts=32, bevel=0.0, r2=None, smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=verts, radius1=r, radius2=r if r2 is None else r2, depth=depth)
    o = mesh_obj(name, bm, material, parent, smooth=smooth, bevel=bevel)
    o.location = loc
    if axis == "y":
        o.rotation_euler = (math.pi / 2, 0, 0)
    elif axis == "x":
        o.rotation_euler = (0, math.pi / 2, 0)
    return o


def tube(name, p0, p1, r, material, parent=None, verts=12):
    """Cylinder between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    o = cyl(name, r, d.length, (p0 + p1) / 2, material, parent, axis="z", verts=verts)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    return o


def wheel(name, r, w, loc, parent, rim_rgb=(170, 170, 175), tire_r=0.62, spokes=0, hub_rgb=None):
    root = empty(name, parent)
    root.location = loc
    rubber = mat("tire_rubber", (28, 28, 30), rough=0.85)
    rim = mat(f"rim_{rim_rgb}", rim_rgb, metal=0.8, rough=0.3)
    # tyre: lathe a rounded profile around the Y axis
    bm = bmesh.new()
    prof = []
    ri = r * tire_r
    for i in range(13):
        a = -math.pi / 2 + math.pi * i / 12
        prof.append((r - (w / 2) * 0.35 * (1 - math.cos(a)) * 0.6, (w / 2) * math.sin(a)))
    prof = [(ri, -w / 2 * 0.92)] + prof + [(ri, w / 2 * 0.92)]
    vs = [bm.verts.new((rad, y, 0)) for rad, y in prof]
    for a, b in zip(vs[:-1], vs[1:]):
        bm.edges.new((a, b))
    bmesh.ops.spin(bm, geom=bm.verts[:] + bm.edges[:], cent=(0, 0, 0), axis=(0, 1, 0), angle=2 * math.pi, steps=36)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    mesh_obj(name + "_tyre", bm, rubber, root, smooth=True)
    cyl(name + "_rim", ri * 1.01, w * 0.97, (0, 0, 0), rim, root, axis="y", verts=32)
    cyl(name + "_rim_face", ri * 0.92, w * 1.0, (0, 0, 0), mat(f"rimface_{rim_rgb}", tuple(int(c * 0.8) for c in rim_rgb), metal=0.7, rough=0.4), root, axis="y", verts=32)
    cyl(name + "_hub", ri * 0.35, w * 0.86, (0, 0, 0), mat(f"hub_{hub_rgb or rim_rgb}", hub_rgb or rim_rgb, metal=0.7, rough=0.35), root, axis="y", verts=16)
    for k in range(spokes):
        a = 2 * math.pi * k / spokes
        tube(name + f"_sp{k}", (0, 0, 0), (ri * 0.95 * math.cos(a), 0, ri * 0.95 * math.sin(a)), 0.006, rim, root, verts=6)
    return root


def export(name, root):
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.context.scene.objects:
        o.select_set(True)
    path = os.path.join(OUT, name + ".usd")
    kw = dict(filepath=path, selected_objects_only=False, export_materials=True, generate_preview_surface=True,
              export_textures=True, root_prim_path="/" + name, evaluation_mode="RENDER")
    try:
        bpy.ops.wm.usd_export(**kw, export_global_up_selection="Z", export_global_forward_selection="X")
    except TypeError:
        bpy.ops.wm.usd_export(**kw)
    print("exported", path)
    if PREVIEW:
        preview(name)


def preview(name):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 48
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        sc.cycles.device = "GPU"
    except Exception:
        pass
    sc.render.resolution_x, sc.render.resolution_y = 960, 640
    objs = [o for o in sc.objects if o.type == "MESH"]
    lo = Vector((min(v[0] for o in objs for v in o.bound_box), 0, 0))
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr, ext = (mn + mx) / 2, (mx - mn).length
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.8, 0.9, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(35), math.radians(15), math.radians(-60))
    link(sun)
    plane = bpy.data.meshes.new("ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=ext * 3)
    bm.to_mesh(plane)
    gp = bpy.data.objects.new("ground", plane)
    link(gp)
    plane.materials.append(mat("ground_prev", (225, 225, 222), rough=0.9))
    for k, (az, el) in enumerate([(-35, 22), (145, 22)]):
        cam = bpy.data.objects.new(f"cam{k}", bpy.data.cameras.new(f"cam{k}"))
        link(cam)
        d = ext * 1.55
        cam.location = ctr + Vector((d * math.cos(math.radians(el)) * math.cos(math.radians(az)),
                                     d * math.cos(math.radians(el)) * math.sin(math.radians(az)),
                                     d * math.sin(math.radians(el))))
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = (ctr - cam.location).to_track_quat("-Z", "Y")
        sc.camera = cam
        sc.render.filepath = os.path.join(OUT, "_preview", f"{name}_{k}.png")
        bpy.ops.render.render(write_still=True)
    for o in (sun, gp) + tuple(o for o in sc.objects if o.type == "CAMERA"):
        bpy.data.objects.remove(o, do_unlink=True)


# --------------------------------------------------------------------------- models
def light_truck(loaded=False):
    """Cab-over 1-ton truck (Hyundai Porter / Kia Bongo class), blue cab, steel drop-side bed."""
    reset()
    root = empty("light_truck")
    paint = mat("truck_blue", (78, 104, 214), metal=0.55, rough=0.2, coat=1.0)
    dark = mat("trim_black", (22, 22, 24), rough=0.6)
    chrome = mat("chrome", (200, 200, 205), metal=1.0, rough=0.15)
    glass = mat("glass_dark", (25, 32, 40), metal=0.1, rough=0.05)
    lamp = mat("head_lamp", (200, 205, 210), metal=0.6, rough=0.05)
    amber = mat("amber", (240, 150, 30), rough=0.3)
    steel = mat("bed_steel", (88, 110, 210), metal=0.6, rough=0.22, coat=0.6)
    chassis_m = mat("chassis", (35, 35, 38), metal=0.3, rough=0.7)
    L, W = 5.0, 1.72
    wb_f, wb_r, r = 1.95, -1.05, 0.33  # front axle under the cab, rear axle under the bed
    # chassis rails
    box("rail_l", (4.4, 0.08, 0.18), (0.0, 0.42, 0.52), chassis_m, root)
    box("rail_r", (4.4, 0.08, 0.18), (0.0, -0.42, 0.52), chassis_m, root)
    # cab: side profile (x forward, z up), flat cab-over front
    cab_x0, cab_x1 = 0.95, 2.5
    prof = [(cab_x0, 0.62), (cab_x1, 0.62), (cab_x1 + 0.02, 0.95), (cab_x1, 1.25), (cab_x1 - 0.2, 1.95), (cab_x1 - 0.3, 2.02),
            (cab_x0 + 0.05, 2.02), (cab_x0, 1.95)]
    poly_prism("cab", prof, W, (0, 0, 0), paint, root, bevel=0.11, segs=5)
    # rear cab window (seen over the low head board) and wrap-around corner glass
    box("rear_window", (0.02, W * 0.78, 0.5), (cab_x0 - 0.008, 0, 1.62), glass, root, bevel=0.04)
    # windscreen and side windows
    poly_prism("windscreen", [(cab_x1 - 0.045, 1.27), (cab_x1 + 0.005, 1.27), (cab_x1 - 0.19, 1.93), (cab_x1 - 0.24, 1.93)], W * 0.9, (0, 0, 0), glass, root)
    for s in (1, -1):
        poly_prism(f"side_win_{s}", [(cab_x0 + 0.55, 1.3), (cab_x1 - 0.12, 1.3), (cab_x1 - 0.3, 1.9), (cab_x0 + 0.55, 1.9)], 0.02,
                   (0, s * (W / 2 + 0.002), 0), glass, root)
        box(f"door_line_{s}", (0.012, 0.005, 1.15), (cab_x0 + 0.5, s * (W / 2 + 0.004), 1.25), dark, root)
        box(f"handle_{s}", (0.16, 0.02, 0.03), (cab_x0 + 0.68, s * (W / 2 + 0.01), 1.18), dark, root)
        # mirror on a stalk
        tube(f"mirror_arm_{s}", (cab_x1 - 0.15, s * (W / 2), 1.55), (cab_x1 - 0.05, s * (W / 2 + 0.22), 1.65), 0.012, dark, root)
        box(f"mirror_{s}", (0.05, 0.12, 0.28), (cab_x1 - 0.05, s * (W / 2 + 0.25), 1.55), dark, root, bevel=0.01)
        # step and fender
        box(f"step_{s}", (0.42, 0.18, 0.05), (cab_x0 + 0.95, s * (W / 2 - 0.05), 0.5), dark, root)
        # lamps
        box(f"headlamp_{s}", (0.05, 0.4, 0.24), (cab_x1 + 0.012, s * 0.6, 1.07), lamp, root, bevel=0.03)
        box(f"headlamp_reflector_{s}", (0.03, 0.14, 0.12), (cab_x1 + 0.035, s * 0.66, 1.08), chrome, root, bevel=0.02)
        box(f"indicator_{s}", (0.04, 0.12, 0.08), (cab_x1 + 0.01, s * 0.8, 0.86), amber, root, bevel=0.01)
    box("grille", (0.03, 0.9, 0.2), (cab_x1 + 0.015, 0, 1.0), dark, root, bevel=0.01)
    box("badge", (0.02, 0.18, 0.05), (cab_x1 + 0.03, 0, 1.12), chrome, root)
    box("bumper", (0.18, W + 0.04, 0.22), (cab_x1 + 0.03, 0, 0.6), dark, root, bevel=0.03)
    box("plate", (0.02, 0.5, 0.12), (cab_x1 + 0.13, 0, 0.62), mat("plate", (235, 235, 235), rough=0.4), root)
    box("roof_trim", (1.3, W * 0.96, 0.03), (cab_x0 + 0.75, 0, 2.03), paint, root, bevel=0.01)
    # bed: floor + drop sides + headboard
    bx0, bx1, bz = -2.5, cab_x0 - 0.05, 0.78
    box("bed_floor", (bx1 - bx0, W + 0.06, 0.06), ((bx0 + bx1) / 2, 0, bz), steel, root)
    gh = 0.42
    for s in (1, -1):
        box(f"bed_side_{s}", (bx1 - bx0, 0.04, gh), ((bx0 + bx1) / 2, s * (W / 2 + 0.03), bz + gh / 2), steel, root, bevel=0.01)
        for k in range(3):
            box(f"rib_{s}_{k}", (0.03, 0.05, gh), (bx0 + 0.6 + k * 1.0, s * (W / 2 + 0.05), bz + gh / 2), steel, root)
        box(f"top_rail_{s}", (bx1 - bx0, 0.06, 0.03), ((bx0 + bx1) / 2, s * (W / 2 + 0.035), bz + gh), chrome, root)
        box(f"tail_lamp_{s}", (0.03, 0.14, 0.2), (bx0 - 0.02, s * 0.7, 0.62), mat("tail_red", (200, 20, 25), rough=0.3), root)
        box(f"rear_fender_{s}", (0.8, 0.22, 0.05), (wb_r, s * (W / 2 - 0.05), 0.72), dark, root)
    box("tail_gate", (0.04, W + 0.06, gh), (bx0, 0, bz + gh / 2), steel, root, bevel=0.01)
    box("head_board", (0.05, W + 0.06, gh + 0.12), (bx1, 0, bz + (gh + 0.12) / 2), steel, root, bevel=0.01)
    for s in (1, -1):  # protector frame posts on the head board
        box(f"protector_{s}", (0.05, 0.05, 0.75), (bx1, s * (W / 2 - 0.05), bz + 0.37), steel, root)
    box("rear_bumper", (0.1, W * 0.9, 0.1), (bx0 - 0.05, 0, 0.45), dark, root)
    if loaded:
        card = mat("cardboard", (206, 176, 128), rough=0.85)
        tape = mat("box_tape", (180, 150, 100), rough=0.5)
        cz = 1.5  # one big carton reaching just above the cab roof (GT box height 2.33 m)
        box("cargo", (1.5, 1.45, cz), (bx1 - 1.0, 0, bz + 0.03 + cz / 2), card, root, bevel=0.015)
        box("cargo_tape", (1.52, 0.08, cz + 0.01), (bx1 - 1.0, 0, bz + 0.03 + cz / 2), tape, root)
        box("cargo2", (1.1, 1.3, 0.8), (bx1 - 2.6, 0.05, bz + 0.03 + 0.4), card, root, bevel=0.015)
    # wheels (dual rear)
    for s in (1, -1):
        # spoked rims so the rotation of a driving truck is visible
        alloy_wheel(f"wf_{s}", r, 0.19, (wb_f, s * (W / 2 - 0.18), r), root, s, rim_rgb=(150, 152, 158), spokes=6)
        alloy_wheel(f"wr_{s}", r, 0.19, (wb_r, s * (W / 2 - 0.18), r), root, s, rim_rgb=(150, 152, 158), spokes=6)
        wheel(f"wr2_{s}", r, 0.19, (wb_r, s * (W / 2 - 0.39), r), root)
    export("truck_loaded" if loaded else "truck_empty", root)


def loft(name, sections, mats, seg_mat, parent, subsurf=2):
    """Closed body lofted through cross-sections. sections = [(x, half_ring)], half_ring = [(y>=0, z)] from the
    bottom centre round the side to the roof centre; it is mirrored for the other side. seg_mat(i_section, j_segment)
    returns the material index of the quad between section i and i+1 on half-ring segment j (mirrored too)."""
    bm = bmesh.new()
    rings = []
    for x, half in sections:
        full = half + [(-y, z) for (y, z) in reversed(half[1:-1])]
        rings.append([bm.verts.new((x, y, z)) for (y, z) in full])
    n = len(rings[0])
    h = len(sections[0][1]) - 1
    for i in range(len(rings) - 1):
        for j in range(n):
            a, b = rings[i][j], rings[i][(j + 1) % n]
            c, d = rings[i + 1][(j + 1) % n], rings[i + 1][j]
            f = bm.faces.new((a, d, c, b))
            jj = j if j < h else n - 1 - j  # mirrored segment index
            f.material_index = seg_mat(i, jj)
    f0 = bm.faces.new(rings[0])
    f1 = bm.faces.new(list(reversed(rings[-1])))
    f0.material_index = seg_mat(-1, -1)
    f1.material_index = seg_mat(len(rings), -1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    link(o, parent)
    for m in mats:
        me.materials.append(m)
    for pl in me.polygons:
        pl.use_smooth = True
    if subsurf:
        md = o.modifiers.new("sub", "SUBSURF")
        md.levels = md.render_levels = subsurf
    return o


def car_ring(zb, zbelt, ztop, w, wr):
    """Half cross-section of a car body (10 points, bottom centre to roof centre)."""
    r = [(0.0, zb), (0.8 * w, zb), (w, zb + 0.1), (w, zb + 0.55 * (zbelt - zb)), (w, zbelt - 0.04), (w - 0.01, zbelt)]
    if ztop - zbelt < 0.12:  # hood / tail: greenhouse collapsed onto the panel
        r += [(w - 0.05, zbelt + 0.45 * (ztop - zbelt)), (0.84 * w, ztop - 0.008), (0.45 * w, ztop), (0.0, ztop + 0.006)]
    else:
        r += [(w - 0.035, zbelt + 0.025), (wr, ztop - 0.07), (0.72 * wr, ztop - 0.012), (0.0, ztop)]
    return r


def shell_tube(name, r, y0, y1, loc_x, loc_z, material, parent, verts=40, a0=-0.15, a1=math.pi + 0.15):
    """Open cylinder-segment shell along Y (wheel-arch liner, upper arc a0..a1), solidified so both sides render."""
    bm = bmesh.new()
    ang = [a0 + (a1 - a0) * k / (verts - 1) for k in range(verts)]
    ring0 = [bm.verts.new((loc_x + r * math.cos(a), y0, loc_z + r * math.sin(a))) for a in ang]
    ring1 = [bm.verts.new((loc_x + r * math.cos(a), y1, loc_z + r * math.sin(a))) for a in ang]
    for k in range(verts - 1):
        bm.faces.new((ring0[k], ring0[k + 1], ring1[k + 1], ring1[k]))
    bm.faces.new(ring0)  # closed on the inboard side
    o = mesh_obj(name, bm, material, parent)
    md = o.modifiers.new("solid", "SOLIDIFY")
    md.thickness = 0.012
    return o


def alloy_wheel(name, r, w, loc, parent, side, rim_rgb=(92, 94, 100), spokes=5):
    """Tyre with a recessed alloy face and twin spokes; side = +1 left / -1 right (face points outward)."""
    root = empty(name, parent)
    root.location = loc
    rubber = mat("tire_rubber", (26, 26, 28), rough=0.85)
    rim = mat(f"alloy_{rim_rgb}", rim_rgb, metal=0.85, rough=0.28)
    dark = mat("alloy_dark", (22, 22, 24), metal=0.4, rough=0.5)
    bm = bmesh.new()
    ri = r * 0.66
    prof = [(ri, -w / 2 * 0.9)]
    for i in range(13):
        a = -math.pi / 2 + math.pi * i / 12
        prof.append((r - (w / 2) * 0.22 * (1 - math.cos(a)), (w / 2) * math.sin(a)))
    prof.append((ri, w / 2 * 0.9))
    vs = [bm.verts.new((rad, y, 0)) for rad, y in prof]
    for a, b in zip(vs[:-1], vs[1:]):
        bm.edges.new((a, b))
    bmesh.ops.spin(bm, geom=bm.verts[:] + bm.edges[:], cent=(0, 0, 0), axis=(0, 1, 0), angle=2 * math.pi, steps=40)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    mesh_obj(name + "_tyre", bm, rubber, root, smooth=True)
    yo = side * w * 0.36  # outer face plane of the rim
    cyl(name + "_barrel", ri, w * 0.9, (0, 0, 0), rim, root, axis="y", verts=40)
    cyl(name + "_well", ri * 0.97, 0.01, (0, yo + side * 0.003, 0), dark, root, axis="y", verts=40)
    cyl(name + "_cap", ri * 0.22, 0.03, (0, yo + side * 0.02, 0), rim, root, axis="y", verts=24)
    for k in range(spokes):
        for dk in (-0.13, 0.13):
            a = 2 * math.pi * k / spokes + dk
            L = ri * 0.78
            rm = 0.5 * (ri * 0.2 + ri * 0.95)
            sp = box(f"{name}_sp{k}_{dk}", (L, 0.03, 0.028), (rm * math.cos(a), yo + side * 0.012, rm * math.sin(a)), rim, root, bevel=0.006)
            sp.rotation_euler = (0, -a, 0)
    return root


def hatchback():
    """Small 5-door city car (Kia Picanto / Morning class), silver; body lofted through cross-sections."""
    reset()
    root = empty("hatchback")
    paint = mat("car_silver", (198, 200, 205), metal=0.75, rough=0.22, coat=1.0)
    glass = mat("car_glass", (14, 17, 22), metal=0.0, rough=0.03)
    trim = mat("car_black", (16, 16, 18), rough=0.5)
    red = mat("car_tail", (175, 18, 24), metal=0.1, rough=0.12)
    lens = mat("car_lens", (190, 195, 202), metal=0.85, rough=0.05)
    led = mat("car_led", (245, 245, 240), metal=0.2, rough=0.1, emit=(255, 255, 250))
    chrome = mat("car_chrome", (225, 225, 228), metal=1.0, rough=0.08)
    plate = mat("plate", (236, 236, 232), rough=0.4)
    # x, z_bottom, z_belt, z_top, half width, half roof width
    S = [(1.83, 0.36, 0.62, 0.66, 0.58, 0.45), (1.80, 0.28, 0.70, 0.76, 0.71, 0.55), (1.68, 0.24, 0.78, 0.83, 0.77, 0.62),
         (1.40, 0.22, 0.84, 0.89, 0.80, 0.66), (1.00, 0.22, 0.90, 0.96, 0.80, 0.68),
         (0.62, 0.22, 0.93, 1.18, 0.80, 0.665), (0.25, 0.22, 0.95, 1.38, 0.80, 0.635), (0.05, 0.22, 0.96, 1.45, 0.80, 0.625),
         (-0.50, 0.22, 0.98, 1.48, 0.80, 0.62), (-1.10, 0.22, 1.00, 1.47, 0.80, 0.615), (-1.40, 0.24, 1.01, 1.43, 0.79, 0.60),
         (-1.62, 0.26, 1.01, 1.27, 0.77, 0.58), (-1.74, 0.28, 0.99, 1.06, 0.74, 0.56), (-1.80, 0.31, 0.94, 0.98, 0.69, 0.54),
         (-1.82, 0.36, 0.88, 0.90, 0.58, 0.45)]
    secs = [(x, car_ring(zb, zbe, zt, w, wr)) for (x, zb, zbe, zt, w, wr) in S]
    xs = [q[0] for q in S]

    def seg_mat(i, j):
        if i < 0 or i >= len(S) - 1:
            return 0
        xm = 0.5 * (xs[i] + xs[i + 1])
        if j == 0:
            return 2
        if 4 <= i <= 6 and j in (7, 8):
            return 1  # windscreen
        if 10 <= i <= 11 and j == 8:
            return 1  # tailgate glass
        if j == 6 and -1.25 < xm < 0.9:
            return 2 if -0.32 < xm < -0.18 else 1  # side glass with a black B-pillar
        if j == 1 and 1.0 > xm > -1.5:
            return 2  # black side skirt
        return 0
    body = loft("body", secs, [paint, glass, trim], seg_mat, root, subsurf=2)
    r, fx, rx = 0.29, 1.17, -1.23
    for s in (1, -1):
        for x in (fx, rx):
            c = cyl(f"arch_{s}_{x}", r + 0.065, 0.6, (x, s * 0.8, r + 0.01), trim, None, axis="y", verts=48)
            c.hide_render = True
            mb = body.modifiers.new(f"arch_{s}_{x}", "BOOLEAN")
            mb.operation = "DIFFERENCE"
            mb.object = c
            mb.solver = "EXACT"
    bpy.context.view_layer.objects.active = body
    for m in list(body.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    for o in [o for o in bpy.context.scene.objects if o.name.startswith("arch_")]:
        bpy.data.objects.remove(o, do_unlink=True)
    for s in (1, -1):
        for x in (fx, rx):
            shell_tube(f"liner_{s}_{x}", r + 0.06, s * 0.30, s * 0.81, x, r + 0.01, trim, root)
            alloy_wheel(f"w_{s}_{x}", r, 0.18, (x, s * 0.665, r), root, s)
        # side mirror: black base on the door, body-coloured cap
        box(f"mirror_base_{s}", (0.16, 0.06, 0.08), (0.80, s * 0.80, 1.0), trim, root, bevel=0.02)
        box(f"mirror_{s}", (0.12, 0.18, 0.11), (0.76, s * 0.90, 1.04), paint, root, bevel=0.035, segs=3)
        box(f"mirror_glass_{s}", (0.01, 0.15, 0.08), (0.695, s * 0.90, 1.04), chrome, root)
        for k, x in enumerate((0.15, -0.85)):
            box(f"handle_{s}_{k}", (0.14, 0.022, 0.028), (x, s * 0.805, 0.88), chrome if k == 0 else paint, root, bevel=0.008)
        for k, x in enumerate((0.95, -0.25, -1.17)):
            box(f"door_gap_{s}_{k}", (0.004, 0.008, 0.48), (x, s * 0.80, 0.68), trim, root)
        # swept headlamps along the hood edge
        hl = box(f"headlamp_{s}", (0.3, 0.26, 0.1), (1.70, s * 0.56, 0.735), lens, root, bevel=0.03, segs=3)
        hl.rotation_euler = (0, math.radians(38), s * math.radians(-22))
        hb = box(f"headlamp_led_{s}", (0.2, 0.02, 0.015), (1.70, s * 0.62, 0.76), led, root, bevel=0.004)
        hb.rotation_euler = (0, math.radians(38), s * math.radians(-22))
        hc = box(f"headlamp_chrome_{s}", (0.09, 0.09, 0.06), (1.745, s * 0.52, 0.71), chrome, root, bevel=0.02)
        hc.rotation_euler = (0, math.radians(38), s * math.radians(-22))
        box(f"fog_{s}", (0.05, 0.16, 0.08), (1.80, s * 0.58, 0.40), trim, root, bevel=0.02)
        # vertical tail lamps wrapping the rear corners
        tl = box(f"taillamp_{s}", (0.07, 0.19, 0.3), (-1.775, s * 0.55, 0.97), red, root, bevel=0.025, segs=3)
        tl.rotation_euler = (0, math.radians(-14), 0)
        box(f"reflector_{s}", (0.03, 0.12, 0.04), (-1.82, s * 0.55, 0.45), red, root, bevel=0.01)
        box(f"repeater_{s}", (0.06, 0.012, 0.02), (1.30, s * 0.80, 0.86), mat("amber", (240, 150, 30), rough=0.3), root)
    # front: tiger-nose grille, big lower intake, plate
    box("grille", (0.06, 0.62, 0.11), (1.81, 0, 0.62), trim, root, bevel=0.04, segs=3)
    box("grille_frame", (0.05, 0.66, 0.13), (1.80, 0, 0.62), chrome, root, bevel=0.045, segs=3)
    box("intake", (0.08, 0.86, 0.12), (1.79, 0, 0.40), trim, root, bevel=0.04, segs=3)
    box("plate_f", (0.02, 0.52, 0.11), (1.835, 0, 0.47), plate, root)
    box("badge_f", (0.02, 0.09, 0.045), (1.845, 0, 0.66), chrome, root, bevel=0.01)
    # rear: plate recess, bumper insert, roof spoiler with brake light, wiper
    box("plate_r", (0.02, 0.52, 0.11), (-1.825, 0, 0.66), plate, root)
    box("plate_recess", (0.02, 0.6, 0.16), (-1.818, 0, 0.66), trim, root, bevel=0.01)
    box("rear_insert", (0.06, 1.15, 0.1), (-1.80, 0, 0.40), trim, root, bevel=0.03)
    box("badge_r", (0.02, 0.09, 0.045), (-1.81, 0, 0.86), chrome, root, bevel=0.01)
    sp = box("spoiler", (0.16, 0.98, 0.04), (-1.46, 0, 1.415), paint, root, bevel=0.018)
    sp.rotation_euler = (0, math.radians(8), 0)
    box("brake_light", (0.03, 0.26, 0.018), (-1.535, 0, 1.40), red, root)
    tube("rear_wiper", (-1.70, 0.0, 1.10), (-1.62, 0.32, 1.26), 0.008, trim, root, verts=6)
    tube("antenna", (-1.15, 0, 1.47), (-1.32, 0, 1.55), 0.006, trim, root, verts=6)
    export("car", root)


def beam(name, p0, p1, h, w, material, parent, bevel=0.04):
    """Box beam between two points in the X-Z plane (constant y)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    o = box(name, (d.length, w, h), (p0 + p1) / 2, material, parent, bevel=bevel)
    o.rotation_euler = (0, -math.atan2(d.z, d.x), 0)
    return o


def lug_tyre(name, r, w, loc, parent, rim_m, lugs=22):
    """Big off-road tyre with chevron lugs and a pale rim/hub (telehandler)."""
    root = empty(name, parent)
    root.location = loc
    rubber = mat("tire_rubber", (26, 26, 28), rough=0.85)
    bm = bmesh.new()
    ri = r * 0.55
    prof = [(ri, -w / 2 * 0.95)]
    for i in range(13):
        a = -math.pi / 2 + math.pi * i / 12
        prof.append((r * 0.95 - (w / 2) * 0.18 * (1 - math.cos(a)), (w / 2) * math.sin(a)))
    prof.append((ri, w / 2 * 0.95))
    vs = [bm.verts.new((rad, y, 0)) for rad, y in prof]
    for a, b in zip(vs[:-1], vs[1:]):
        bm.edges.new((a, b))
    bmesh.ops.spin(bm, geom=bm.verts[:] + bm.edges[:], cent=(0, 0, 0), axis=(0, 1, 0), angle=2 * math.pi, steps=48)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    mesh_obj(name + "_tyre", bm, rubber, root, smooth=True)
    for k in range(lugs):
        a = 2 * math.pi * k / lugs
        for s in (1, -1):
            lg = box(f"{name}_lug{k}_{s}", (0.16, w * 0.46, 0.07), (r * 0.965 * math.cos(a), s * w * 0.24, r * 0.965 * math.sin(a)), rubber, root)
            lg.rotation_euler = (0, -a + math.pi / 2, s * 0.35)
    cyl(name + "_rim", ri, w * 0.8, (0, 0, 0), rim_m, root, axis="y", verts=32)
    cyl(name + "_hub", ri * 0.45, w * 0.95, (0, 0, 0), rim_m, root, axis="y", verts=16)
    for k in range(8):
        a = 2 * math.pi * k / 8
        cyl(f"{name}_nut{k}", 0.025, w * 0.99, (ri * 0.3 * math.cos(a), 0, ri * 0.3 * math.sin(a)),
            mat("nut_steel", (150, 150, 150), metal=0.9, rough=0.3), root, axis="y", verts=6)
    return root


def excavator():
    """20-t class crawler excavator (Doosan DX style), orange; proportions from the recordings' LiDAR:
    boom foot ~1.5 m ahead of the track centre, boom top 5.5 m, arm hanging almost vertical, bucket on the ground."""
    reset()
    root = empty("excavator")
    orange = mat("exc_orange", (240, 118, 24), metal=0.25, rough=0.3, coat=0.6)
    black = mat("exc_black", (24, 24, 26), metal=0.3, rough=0.55)
    track = mat("track_steel", (38, 38, 40), metal=0.6, rough=0.7)
    glass = mat("exc_glass", (28, 34, 40), metal=0.0, rough=0.03)
    grey = mat("exc_grey", (110, 110, 108), metal=0.5, rough=0.5)
    steel = mat("exc_steel", (190, 190, 192), metal=1.0, rough=0.15)
    tw, tl, th = 0.6, 4.4, 1.0
    for s in (1, -1):
        y = s * 1.48
        poly_prism(f"track_{s}", [(-tl / 2, 0.0), (tl / 2, 0.0), (tl / 2 + 0.4, th * 0.5), (tl / 2, th), (-tl / 2, th), (-tl / 2 - 0.4, th * 0.5)],
                   tw, (0, y, 0), track, root, bevel=0.14, segs=4)
        for k in range(30):
            a = -tl / 2 + k * tl / 29
            box(f"shoe_{s}_{k}", (0.07, tw + 0.03, 0.06), (a, y, 0.025), black, root)
            box(f"shoe_top_{s}_{k}", (0.07, tw + 0.03, 0.06), (a, y, th - 0.02), black, root)
        for k in range(7):
            cyl(f"roller_{s}_{k}", 0.13, tw + 0.05, (-1.8 + k * 0.6, y, 0.22), grey, root, axis="y", verts=16)
        cyl(f"idler_{s}", 0.4, tw + 0.06, (tl / 2 + 0.05, y, th * 0.5), black, root, axis="y")
        cyl(f"sprocket_{s}", 0.4, tw + 0.06, (-tl / 2 - 0.05, y, th * 0.5), grey, root, axis="y")
        box(f"frame_{s}", (tl * 0.85, 0.2, 0.32), (0, s * 1.12, th * 0.55), black, root, bevel=0.04)
    box("car_body", (2.2, 1.9, 0.5), (0, 0, 0.85), black, root, bevel=0.05)
    cyl("slew", 1.0, 0.3, (0, 0, 1.2), black, root, axis="z")
    house = empty("house", root)
    box("deck", (3.6, 2.8, 0.3), (-0.35, 0, 1.5), orange, house, bevel=0.06)
    box("engine", (1.9, 2.75, 0.95), (-1.15, 0, 2.1), orange, house, bevel=0.12, segs=3)
    box("engine_cover", (1.4, 1.6, 0.12), (-1.2, -0.45, 2.62), black, house, bevel=0.04)
    poly_prism("counterweight", [(-2.15, 1.35), (-1.85, 1.35), (-1.85, 2.55), (-2.25, 2.4), (-2.35, 1.8)], 2.8, (0, 0, 0), orange, house, bevel=0.12, segs=4)
    box("grille_l", (1.1, 0.02, 0.5), (-1.2, 1.385, 2.1), black, house)
    box("muffler", (0.12, 0.12, 0.4), (-1.0, -0.8, 2.85), black, house)
    box("rail", (1.6, 0.04, 0.04), (-1.1, -1.3, 2.75), steel, house)
    box("toolbox", (1.2, 0.9, 0.85), (0.6, -0.85, 2.05), orange, house, bevel=0.06)
    cab = [(-0.1, 1.65), (1.2, 1.65), (1.32, 2.4), (1.12, 3.25), (-0.1, 3.25)]
    poly_prism("cab", cab, 1.0, (0, 0.82, 0), orange, house, bevel=0.05, segs=3)
    poly_prism("cab_glass_f", [(1.24, 2.25), (1.32, 2.4), (1.12, 3.18), (1.05, 3.18)], 0.9, (0.006, 0.82, 0), glass, house)
    for s in (1, -1):
        poly_prism(f"cab_glass_side_{s}", [(0.05, 2.2), (1.18, 2.2), (1.03, 3.15), (0.05, 3.15)], 0.02, (0, 0.82 + s * 0.501, 0), glass, house)
    box("cab_roof", (1.25, 1.03, 0.07), (0.55, 0.82, 3.28), black, house, bevel=0.02)
    box("cab_guard", (0.04, 0.9, 0.04), (1.2, 0.82, 1.95), black, house)
    box("beacon", (0.12, 0.12, 0.12), (0.2, 1.1, 3.38), mat("amber", (240, 150, 30), rough=0.3), house)
    # boom (LiDAR: straight, ~30 deg, top edge 5.5 m), arm hanging down to the bucket on the ground
    box("boom_foot", (0.7, 0.8, 0.8), (1.3, -0.15, 1.95), orange, house, bevel=0.06)
    pb0, pb1, pb2 = (1.4, -0.15, 2.05), (4.6, -0.15, 4.85), (6.15, -0.15, 5.05)
    beam("boom_a", pb0, pb1, 0.78, 0.62, orange, house, bevel=0.08)
    beam("boom_b", pb1, pb2, 0.7, 0.58, orange, house, bevel=0.08)
    pa1 = (6.75, -0.15, 1.15)
    beam("arm", (6.05, -0.15, 5.35), pa1, 0.6, 0.5, orange, house, bevel=0.06)
    tube("boom_cyl_a", (1.75, 0.15, 1.6), (3.6, 0.15, 4.05), 0.1, steel, house)
    tube("boom_cyl_b", (1.75, -0.45, 1.6), (3.6, -0.45, 4.05), 0.1, steel, house)
    for a, b, r in (((1.75, 0.15, 1.6), (2.7, 0.15, 2.85), 0.14), ((1.75, -0.45, 1.6), (2.7, -0.45, 2.85), 0.14)):
        tube(f"boom_barrel_{a[1]}", a, b, r, orange, house)
    tube("arm_cyl", (4.4, -0.15, 5.55), (6.2, -0.15, 5.75), 0.09, steel, house)
    tube("arm_barrel", (4.4, -0.15, 5.55), (5.4, -0.15, 5.66), 0.13, orange, house)
    tube("bucket_cyl", (6.45, -0.15, 4.6), (6.85, -0.15, 1.6), 0.08, steel, house)
    for k in range(4):
        tube(f"hose_{k}", (2.0, -0.15 + (k - 1.5) * 0.08, 2.6), (5.8, -0.15 + (k - 1.5) * 0.08, 5.35), 0.022, black, house, verts=6)
    poly_prism("bucket", [(6.3, 1.25), (7.25, 1.1), (7.55, 0.05), (6.95, 0.0), (6.25, 0.45)], 1.25, (0, -0.15, 0), black, house, bevel=0.04)
    for k in range(5):
        box(f"tooth_{k}", (0.2, 0.09, 0.07), (7.58, -0.15 - 0.5 + k * 0.25, 0.05), steel, house)
    export("excavator", root)


def telehandler():
    """Telescopic handler, white body / yellow hood and boom; proportions from the recordings' LiDAR:
    boom pivot at the rear top (z 3.6), 33 deg, 9 m long, a tall carriage hanging at the tip, 1.6 m tyres."""
    reset()
    root = empty("telehandler")
    white = mat("th_white", (226, 228, 230), metal=0.2, rough=0.32, coat=0.5)
    yellow = mat("th_yellow", (246, 238, 20), metal=0.15, rough=0.3, coat=0.5)
    black = mat("th_black", (25, 25, 27), rough=0.6)
    glass = mat("th_glass", (105, 115, 125), metal=0.3, rough=0.04)  # reads pale grey in the recordings
    steel = mat("th_steel", (180, 180, 182), metal=0.95, rough=0.2)
    red = mat("th_red", (200, 25, 25), rough=0.3)
    rimm = mat("th_rim", (215, 216, 218), metal=0.4, rough=0.35)
    r = 0.8
    xf, xr, yt = 0.6, -2.9, 1.25
    box("chassis", (5.2, 1.0, 0.7), (-1.15, 0, 1.15), white, root, bevel=0.08)
    box("axle_f", (0.35, 2.3, 0.3), (xf, 0, r), black, root, bevel=0.04)
    box("axle_r", (0.35, 2.3, 0.3), (xr, 0, r), black, root, bevel=0.04)
    poly_prism("hood", [(-3.95, 1.3), (-1.0, 1.3), (-0.8, 1.7), (-1.1, 2.25), (-3.6, 2.25), (-3.95, 1.9)], 0.95, (0, -0.72, 0), yellow, root, bevel=0.1, segs=3)
    box("hood_vent", (1.0, 0.02, 0.35), (-2.3, -1.2, 1.85), black, root)
    box("rear_plate", (0.08, 1.4, 0.75), (-4.0, 0, 1.25), yellow, root, bevel=0.03)
    box("tow_hitch", (0.3, 0.3, 0.2), (-4.15, 0, 0.85), black, root)
    for s in (1, -1):
        box(f"tail_{s}", (0.04, 0.12, 0.5), (-4.05, s * 0.55, 1.35), red, root)
        box(f"rear_lamp_{s}", (0.06, 0.18, 0.1), (-3.98, s * 0.85, 1.85), red, root, bevel=0.02)
        for x in (xf, xr):
            lug_tyre(f"w_{s}_{x}", r, 0.62, (x, s * yt, r), root, rimm)
            box(f"fender_{s}_{x}", (1.7, 0.7, 0.08), (x, s * yt, 1.72), white, root, bevel=0.03)
        box(f"stripe_{s}", (1.1, 0.012, 0.09), (-2.2, s * 0.99 if s < 0 else s * 0.6, 1.62), black, root)
    # cab on the left side, white frame and big glass, top z 3.4
    cab = empty("cab", root)
    cx0, cx1, cy0, cy1 = -1.6, 0.6, 0.35, 1.35
    box("cab_floor", (cx1 - cx0, cy1 - cy0, 0.15), ((cx0 + cx1) / 2, (cy0 + cy1) / 2, 1.55), white, cab)
    for (x, y) in ((cx1, cy0), (cx1, cy1), (cx0, cy0), (cx0, cy1)):
        box(f"post_{x}_{y}", (0.08, 0.08, 1.8), (x, y, 2.5), white, cab)
    box("cab_roof", (cx1 - cx0 + 0.15, cy1 - cy0 + 0.1, 0.12), ((cx0 + cx1) / 2, (cy0 + cy1) / 2, 3.42), white, cab, bevel=0.04)
    box("glass_f", (0.02, cy1 - cy0 - 0.08, 1.7), (cx1 + 0.01, (cy0 + cy1) / 2, 2.5), glass, cab)
    box("glass_l", (cx1 - cx0 - 0.08, 0.02, 1.7), ((cx0 + cx1) / 2, cy1 + 0.01, 2.5), glass, cab)
    box("glass_b", (0.02, cy1 - cy0 - 0.08, 1.7), (cx0 - 0.01, (cy0 + cy1) / 2, 2.5), glass, cab)
    box("door_frame", (0.05, 0.03, 1.7), (-0.4, cy1 + 0.02, 2.5), white, cab)
    box("seat", (0.5, 0.5, 0.55), (-0.6, 0.85, 1.9), black, cab, bevel=0.05)
    box("stripe_cab", (0.9, 0.012, 0.12), (-0.4, cy1 + 0.03, 1.72), yellow, cab)
    # boom: rear-top pivot, 33 deg, three telescopic sections
    pivot = Vector((-3.75, -0.3, 3.45))
    ang = math.radians(33)
    d = Vector((math.cos(ang), 0, math.sin(ang)))
    box("boom_tower", (0.8, 0.9, 1.4), (-3.55, -0.3, 2.75), white, root, bevel=0.06)
    secs = [(0.0, 4.6, 0.7, 0.62, yellow), (4.3, 7.4, 0.58, 0.5, yellow), (7.1, 9.1, 0.46, 0.4, yellow)]
    for k, (a0, b0, h, w, m) in enumerate(secs):
        p0, p1 = pivot + d * a0, pivot + d * b0
        o = box(f"boom_{k}", ((p1 - p0).length, w, h), (p0 + p1) / 2, m, root, bevel=0.03)
        o.rotation_euler = (0, -ang, 0)
    for k in range(3):
        p0, p1 = pivot + d * 0.5 + Vector((0, 0.31, 0.22 - k * 0.08)), pivot + d * 7.0 + Vector((0, 0.26, 0.2 - k * 0.08))
        tube(f"hose_{k}", tuple(p0), tuple(p1), 0.02, black, root, verts=6)
    tube("lift_cyl", (-1.2, -0.3, 1.5), tuple(pivot + d * 3.0 - Vector((0, 0, 0.35))), 0.11, steel, root)
    tube("lift_barrel", (-1.2, -0.3, 1.5), tuple(pivot + d * 1.6 + Vector((1.2, 0, -0.9))), 0.15, white, root)
    tip = pivot + d * 9.1
    # tall carriage hanging at the head (LiDAR: x 4.8-6.2, z 4.3-8.1)
    car = empty("carriage", root)
    cx, cz0, cz1 = tip.x + 1.05, 4.3, 8.1
    for s in (1, -1):
        box(f"car_post_f_{s}", (0.12, 0.12, cz1 - cz0), (cx + 0.6, -0.3 + s * 0.55, (cz0 + cz1) / 2), yellow, car)
        box(f"car_post_b_{s}", (0.12, 0.12, cz1 - cz0), (cx - 0.6, -0.3 + s * 0.55, (cz0 + cz1) / 2), yellow, car)
        for z in (cz0 + 0.05, (cz0 + cz1) / 2, cz1 - 0.05):
            box(f"car_rail_{s}_{z}", (1.3, 0.08, 0.08), (cx, -0.3 + s * 0.55, z), yellow, car)
    for z in (cz0 + 0.05, cz1 - 0.05):
        box(f"car_cross_f_{z}", (0.08, 1.2, 0.08), (cx + 0.6, -0.3, z), yellow, car)
        box(f"car_cross_b_{z}", (0.08, 1.2, 0.08), (cx - 0.6, -0.3, z), yellow, car)
    box("car_floor", (1.3, 1.2, 0.06), (cx, -0.3, cz0 + 0.03), steel, car)
    box("head_plate", (0.5, 0.6, 0.5), (tip.x + 0.2, -0.3, tip.z), black, car, bevel=0.03)
    export("telehandler", root)


def scissor_lift():
    """Electric scissor lift, white flat-bar scissor stack fully raised, light-blue chassis, railed deck
    with a roll-out extension (GT box 4.1 m long, 8.1 m tall)."""
    reset()
    root = empty("scissor_lift")
    white = mat("sl_white", (240, 240, 238), metal=0.0, rough=0.55)
    blue = mat("sl_blue", (95, 185, 235), metal=0.1, rough=0.35, coat=0.4)
    dblue = mat("sl_dblue", (40, 95, 160), metal=0.1, rough=0.45)
    black = mat("sl_black", (25, 25, 27), rough=0.6)
    yellow = mat("sl_yellow", (240, 200, 30), rough=0.4)
    steel = mat("sl_steel", (175, 175, 178), metal=0.9, rough=0.3)
    L, W = 2.45, 1.15
    box("chassis", (L, W, 0.45), (0, 0, 0.36), blue, root, bevel=0.07, segs=3)
    box("skirt", (L - 0.3, W + 0.02, 0.12), (0, 0, 0.2), dblue, root, bevel=0.02)
    for s in (1, -1):
        box(f"tray_{s}", (1.5, 0.12, 0.34), (0, s * (W / 2 + 0.05), 0.42), blue, root, bevel=0.03)
        box(f"pothole_{s}", (1.8, 0.05, 0.06), (0, s * (W / 2 + 0.01), 0.14), steel, root)
        for x in (0.85, -0.85):
            wheel(f"w_{s}_{x}", 0.19, 0.13, (x, s * (W / 2 - 0.13), 0.19), root, rim_rgb=(200, 200, 200), tire_r=0.6)
    box("ladder", (0.06, 0.4, 0.55), (-L / 2 - 0.05, 0, 0.55), steel, root)
    n, z0, top = 7, 0.62, 6.95
    stage = (top - z0) / n
    half = L * 0.42
    for k in range(n):
        za = z0 + k * stage
        for s in (1, -1):
            y = s * (W / 2 - 0.1)
            beam(f"arm_a_{k}_{s}", (-half, y + s * 0.04, za), (half, y + s * 0.04, za + stage), 0.13, 0.06, white, root, bevel=0.015)
            beam(f"arm_b_{k}_{s}", (half, y - s * 0.04, za), (-half, y - s * 0.04, za + stage), 0.13, 0.06, white, root, bevel=0.015)
        cyl(f"pin_c_{k}", 0.05, W - 0.05, (0, 0, za + stage / 2), steel, root, axis="y", verts=12)
        for x in (half, -half):
            cyl(f"pin_e_{k}_{x}", 0.045, W - 0.05, (x, 0, za), steel, root, axis="y", verts=12)
        box(f"cross_{k}", (0.1, W - 0.2, 0.1), (half * 0.95, 0, za + 0.12), white, root)
    tube("lift_cyl", (-0.5, 0, z0 + 0.1), (0.35, 0, z0 + stage * 1.7), 0.08, steel, root)
    tube("lift_barrel", (-0.5, 0, z0 + 0.1), (-0.1, 0, z0 + stage * 0.9), 0.11, blue, root)
    pz = top + 0.08
    box("platform", (L + 0.1, W + 0.05, 0.14), (0, 0, pz), blue, root, bevel=0.02)
    box("extension", (1.6, W - 0.05, 0.1), (L / 2 + 0.75, 0, pz + 0.04), steel, root)
    rail_h = 1.1
    xs = (-L / 2 - 0.02, 0.0, L / 2 + 1.53)
    for x in xs:
        for y in (0.56, -0.56):
            box(f"post_{x}_{y}", (0.045, 0.045, rail_h), (x, y, pz + rail_h / 2), yellow, root)
    for z in (pz + rail_h, pz + rail_h * 0.55):
        for y in (0.56, -0.56):
            box(f"rail_{y}_{z}", (xs[-1] - xs[0], 0.045, 0.045), ((xs[0] + xs[-1]) / 2, y, z), yellow, root)
        box(f"rail_f_{z}", (0.045, 1.16, 0.045), (xs[-1], 0, z), yellow, root)
        box(f"rail_b_{z}", (0.045, 1.16, 0.045), (xs[0], 0, z), yellow, root)
    box("toe_l", (xs[-1] - xs[0], 0.02, 0.15), ((xs[0] + xs[-1]) / 2, 0.56, pz + 0.12), white, root)
    box("toe_r", (xs[-1] - xs[0], 0.02, 0.15), ((xs[0] + xs[-1]) / 2, -0.56, pz + 0.12), white, root)
    box("control_box", (0.25, 0.35, 0.3), (L / 2 + 1.2, 0.3, pz + 1.0), black, root, bevel=0.02)
    export("scissor_lift", root)


def spoke_wheel(name, r, w, loc, parent, spokes=28):
    """Bicycle wheel: thin tyre on a rim ring and real spokes, open between them (not a solid disc)."""
    root = empty(name, parent)
    root.location = loc
    rubber = mat("tire_rubber", (28, 28, 30), rough=0.85)
    alu = mat("bike_rim", (190, 190, 195), metal=1.0, rough=0.25)
    for nm, r0, r1, half, m_ in ((name + "_tyre", r - 0.035, r, w / 2, rubber), (name + "_rim", r - 0.05, r - 0.03, w * 0.4, alu)):
        bm = bmesh.new()
        prof = [(r0, -half * 0.6), (r0 + (r1 - r0) * 0.5, -half), (r1, -half * 0.3), (r1, half * 0.3), (r0 + (r1 - r0) * 0.5, half), (r0, half * 0.6), (r0, -half * 0.6)]
        vs = [bm.verts.new((rad, y, 0)) for rad, y in prof]
        for a_, b_ in zip(vs[:-1], vs[1:]):
            bm.edges.new((a_, b_))
        bmesh.ops.spin(bm, geom=bm.verts[:] + bm.edges[:], cent=(0, 0, 0), axis=(0, 1, 0), angle=2 * math.pi, steps=48)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        mesh_obj(nm, bm, m_, root, smooth=True)
    cyl(name + "_hub", 0.022, 0.08, (0, 0, 0), alu, root, axis="y", verts=16)
    for k in range(spokes):
        a_ = 2 * math.pi * k / spokes
        side = 0.03 if k % 2 else -0.03
        tube(f"{name}_sp{k}", (0.018 * math.cos(a_ + 0.6), side, 0.018 * math.sin(a_ + 0.6)), ((r - 0.05) * math.cos(a_), 0, (r - 0.05) * math.sin(a_)), 0.0016, alu, root, verts=4)
    return root


def bicycle():
    """City bicycle, dark frame."""
    reset()
    root = empty("bicycle")
    frame = mat("bike_frame", (40, 45, 70), metal=0.6, rough=0.3)
    black = mat("bike_black", (20, 20, 20), rough=0.6)
    steel = mat("bike_steel", (190, 190, 195), metal=1.0, rough=0.2)
    r = 0.34
    spoke_wheel("w_f", r, 0.045, (0.55, 0, r), root)
    spoke_wheel("w_r", r, 0.045, (-0.5, 0, r), root)
    bb, seat, head = (0.0, 0, 0.3), (-0.12, 0, 0.82), (0.42, 0, 0.88)
    tube("down", bb, (0.4, 0, 0.78), 0.022, frame, root)
    tube("seat_t", bb, seat, 0.02, frame, root)
    tube("top", seat, (0.4, 0, 0.84), 0.018, frame, root)
    for s in (1, -1):
        tube(f"chain_stay_{s}", bb, (-0.5, s * 0.06, r), 0.012, frame, root)
        tube(f"seat_stay_{s}", seat, (-0.5, s * 0.06, r), 0.011, frame, root)
        tube(f"fork_{s}", (0.43, 0, 0.8), (0.55, s * 0.05, r), 0.014, frame, root)
    tube("head", (0.4, 0, 0.76), head, 0.025, frame, root)
    tube("stem", head, (0.38, 0, 1.0), 0.015, steel, root)
    tube("bar", (0.38, -0.3, 1.0), (0.38, 0.3, 1.0), 0.012, steel, root)
    for s in (1, -1):
        tube(f"grip_{s}", (0.38, s * 0.26, 1.0), (0.38, s * 0.33, 1.0), 0.018, black, root)
    tube("seat_post", seat, (-0.14, 0, 0.95), 0.013, steel, root)
    box("saddle", (0.26, 0.15, 0.06), (-0.14, 0, 0.98), black, root, bevel=0.03)
    cyl("chainring", 0.1, 0.01, (0, -0.05, 0.3), steel, root, axis="y")
    for s in (1, -1):
        tube(f"crank_{s}", (0, s * 0.07, 0.3), (0.0, s * 0.09, 0.3 - s * 0.17), 0.01, steel, root)
        box(f"pedal_{s}", (0.1, 0.08, 0.02), (0.0, s * 0.12, 0.3 - s * 0.17), black, root)
    box("fender_r", (0.5, 0.06, 0.01), (-0.5, 0, 0.72), black, root, rot=(0, math.radians(10), 0))
    export("bicycle", root)


def keel_block():
    """Ship keel block: concrete trapezoid base with a timber cap."""
    reset()
    root = empty("keel_block")
    conc = mat("kb_concrete", (205, 205, 200), rough=0.85)
    wood = mat("kb_wood", (210, 180, 130), rough=0.7)
    poly_prism("base", [(-0.7, 0.0), (0.7, 0.0), (0.42, 0.95), (-0.42, 0.95)], 1.0, (0, 0, 0), conc, root, bevel=0.02)
    box("cap", (1.0, 1.0, 0.25), (0, 0, 1.075), wood, root, bevel=0.01)
    export("keel_block", root)


def cantilever_rack():
    """Single-sided cantilever rack: three uprights with four arm levels, blue."""
    reset()
    root = empty("cantilever_rack")
    blue = mat("cr_blue", (35, 95, 200), metal=0.3, rough=0.4)
    L, D, H = 3.2, 0.55, 2.0
    for k, x in enumerate((-L / 2 + 0.1, 0, L / 2 - 0.1)):
        box(f"upright_{k}", (0.1, 0.12, H), (x, -D / 2 + 0.06, H / 2), blue, root)
        box(f"base_{k}", (0.1, D, 0.1), (x, 0, 0.05), blue, root)
        for j, z in enumerate((0.45, 0.95, 1.45, 1.9)):
            box(f"arm_{k}_{j}", (0.07, D * 0.9, 0.08), (x, 0.0, z), blue, root, rot=(math.radians(-4), 0, 0))
    for z in (0.7, 1.7):
        tube(f"brace_{z}", (-L / 2 + 0.1, -D / 2 + 0.05, z - 0.4), (0, -D / 2 + 0.05, z + 0.25), 0.015, blue, root)
        tube(f"brace2_{z}", (0, -D / 2 + 0.05, z - 0.4), (L / 2 - 0.1, -D / 2 + 0.05, z + 0.25), 0.015, blue, root)
    export("storage_rack", root)


def road_roller():
    """Single-drum vibratory soil compactor with an enclosed ROPS cab. Sized from the recordings' LiDAR (the parked
    unit is ~1.45x life size: 8.3 m long, cab roof 4.45 m, drum 2.1 m)."""
    reset()
    root = empty("road_roller")
    orange = mat("rr_orange", (236, 146, 30), metal=0.25, rough=0.32, coat=0.6)
    black = mat("rr_black", (28, 28, 30), metal=0.3, rough=0.6)
    steel = mat("rr_steel", (128, 126, 122), metal=0.85, rough=0.4)
    glass = mat("rr_glass", (120, 132, 140), metal=0.3, rough=0.04)
    white = mat("rr_white", (226, 228, 230), metal=0.3, rough=0.35)
    grey = mat("rr_grey", (90, 92, 95), metal=0.4, rough=0.5)
    r, dx, dw = 1.05, 2.9, 3.0
    cyl("drum", r, dw, (dx, 0, r), steel, root, axis="y", verts=48)
    for s in (1, -1):
        cyl(f"drum_rim_{s}", r * 0.9, 0.05, (dx, s * (dw / 2 + 0.03), r), grey, root, axis="y", verts=48)
        poly_prism(f"yoke_{s}", [(dx - 1.3, 0.9), (dx + 0.5, 0.9), (dx + 0.9, 1.6), (dx + 0.6, 2.45), (dx - 1.6, 2.45)], 0.16,
                   (0, s * (dw / 2 + 0.14), 0), orange, root, bevel=0.06, segs=3)
        box(f"yoke_cap_{s}", (0.5, 0.2, 0.5), (dx, s * (dw / 2 + 0.25), r), black, root, bevel=0.04)
    box("yoke_top", (2.2, dw + 0.45, 0.45), (dx - 0.5, 0, 2.3), orange, root, bevel=0.08, segs=3)
    box("scraper", (0.12, dw, 0.35), (dx + r + 0.12, 0, 0.6), black, root)
    box("headlamp_bar", (0.1, 1.2, 0.12), (dx + 0.5, 0, 2.6), black, root)
    box("joint", (0.9, 0.9, 0.9), (1.4, 0, 1.4), black, root, bevel=0.06)
    box("chassis", (5.0, 2.2, 1.0), (-1.5, 0, 1.45), black, root, bevel=0.08)
    poly_prism("hood", [(-4.05, 1.9), (-1.5, 1.9), (-1.35, 2.55), (-1.7, 3.05), (-3.9, 3.05), (-4.1, 2.6)], 2.3, (0, 0, 0), orange, root,
               bevel=0.12, segs=4)
    for s in (1, -1):
        box(f"hood_grille_{s}", (1.6, 0.02, 0.45), (-2.8, s * 1.16, 2.45), black, root)
        box(f"rear_lamp_{s}", (0.05, 0.18, 0.12), (-4.12, s * 0.85, 2.6), mat("rr_red", (200, 25, 25), rough=0.3), root)
        lug_tyre(f"tyre_{s}", r, 0.8, (-2.6, s * 1.25, r), root, mat("rr_rim", (230, 150, 30), metal=0.3, rough=0.4), lugs=20)
        box(f"fender_{s}", (2.4, 0.9, 0.1), (-2.6, s * 1.25, 2.2), orange, root, bevel=0.04)
        box(f"step_{s}", (0.5, 0.35, 0.06), (-0.4, s * 1.25, 1.2), steel, root)
    box("rear_grille", (0.03, 1.6, 0.6), (-4.12, 0, 2.3), black, root)
    cab = empty("cab", root)
    cx0, cx1, cw, cz0, cz1 = -1.7, 0.95, 2.0, 2.0, 4.35
    box("cab_floor", (cx1 - cx0, cw, 0.15), ((cx0 + cx1) / 2, 0, cz0), black, cab)
    box("cab_lower", (cx1 - cx0, cw, 0.5), ((cx0 + cx1) / 2, 0, cz0 + 0.3), orange, cab, bevel=0.05)
    for (x, y) in ((cx1, cw / 2), (cx1, -cw / 2), (cx0, cw / 2), (cx0, -cw / 2)):
        box(f"post_{x}_{y}", (0.1, 0.1, cz1 - cz0), (x, y, (cz0 + cz1) / 2), white, cab)
    box("roof", (cx1 - cx0 + 0.25, cw + 0.25, 0.14), ((cx0 + cx1) / 2, 0, cz1 + 0.05), white, cab, bevel=0.05, segs=3)
    gz = (cz0 + 0.55 + cz1) / 2
    gh = cz1 - cz0 - 0.6
    box("glass_f", (0.03, cw - 0.1, gh), (cx1, 0, gz), glass, cab)
    box("glass_b", (0.03, cw - 0.1, gh), (cx0, 0, gz), glass, cab)
    box("glass_l", (cx1 - cx0 - 0.1, 0.03, gh), ((cx0 + cx1) / 2, cw / 2, gz), glass, cab)
    box("glass_r", (cx1 - cx0 - 0.1, 0.03, gh), ((cx0 + cx1) / 2, -cw / 2, gz), glass, cab)
    box("seat", (0.6, 0.6, 0.7), (-0.6, 0, 2.6), black, cab, bevel=0.06)
    box("beacon", (0.15, 0.15, 0.15), (-0.4, 0.6, cz1 + 0.2), mat("amber", (240, 150, 30), rough=0.3), cab)
    export("road_roller", root)


def wire_cart():
    """Chrome wire basket cart: four posts on casters, five wire basket tiers, push handle."""
    reset()
    root = empty("wire_cart")
    chrome = mat("wc_chrome", (215, 215, 220), metal=1.0, rough=0.18)
    black = mat("wc_black", (25, 25, 27), rough=0.6)
    L, W, H = 1.3, 0.85, 1.45
    for (x, y) in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, W / 2), (-L / 2, -W / 2)):
        tube(f"post_{x}_{y}", (x, y, 0.13), (x, y, H + 0.1), 0.014, chrome, root, verts=10)
        wheel(f"caster_{x}_{y}", 0.06, 0.04, (x, y, 0.06), root, rim_rgb=(160, 160, 160), tire_r=0.5)
    for k in range(5):
        z = 0.2 + k * (H - 0.2) / 4
        for i in range(9):
            x = -L / 2 + i * L / 8
            tube(f"g_{k}_{i}", (x, -W / 2, z), (x, W / 2, z), 0.004, chrome, root, verts=6)
        for j in range(6):
            y = -W / 2 + j * W / 5
            tube(f"h_{k}_{j}", (-L / 2, y, z), (L / 2, y, z), 0.004, chrome, root, verts=6)
        zz = z + 0.12
        tube(f"rim_a_{k}", (-L / 2, -W / 2, zz), (L / 2, -W / 2, zz), 0.006, chrome, root, verts=6)
        tube(f"rim_b_{k}", (-L / 2, W / 2, zz), (L / 2, W / 2, zz), 0.006, chrome, root, verts=6)
        tube(f"rim_c_{k}", (-L / 2, -W / 2, zz), (-L / 2, W / 2, zz), 0.006, chrome, root, verts=6)
        tube(f"rim_d_{k}", (L / 2, -W / 2, zz), (L / 2, W / 2, zz), 0.006, chrome, root, verts=6)
        for i in range(0, 9, 2):
            x = -L / 2 + i * L / 8
            for s in (1, -1):
                tube(f"sw_{k}_{i}_{s}", (x, s * W / 2, z), (x, s * W / 2, zz), 0.003, chrome, root, verts=6)
    tube("handle", (-L / 2 - 0.08, -W / 2 + 0.05, H + 0.05), (-L / 2 - 0.08, W / 2 - 0.05, H + 0.05), 0.016, black, root)
    for s in (1, -1):
        tube(f"handle_arm_{s}", (-L / 2, s * (W / 2 - 0.05), H - 0.1), (-L / 2 - 0.08, s * (W / 2 - 0.05), H + 0.05), 0.012, chrome, root)
    export("hand_cart", root)


def van(name="van", paint_rgb=(200, 202, 206), kind="starex"):
    """One-box van (Hyundai Starex / Staria class), ambulance variant, and a County-class minibus; lofted body."""
    reset()
    root = empty(name)
    paint = mat(f"{name}_paint", paint_rgb, metal=0.1, rough=0.3, coat=0.6)  # solid white / silver: little metal, or Isaac renders it dark
    glass = mat("van_glass", (70, 80, 92), metal=0.2, rough=0.08)  # recorded vans' windows mirror the bright sky
    trim = mat("van_black", (18, 18, 20), rough=0.5)
    red = mat("van_tail", (175, 18, 24), metal=0.1, rough=0.12)
    lens = mat("van_lens", (190, 195, 202), metal=0.85, rough=0.05)
    chrome = mat("van_chrome", (225, 225, 228), metal=1.0, rough=0.08)
    plate = mat("plate", (236, 236, 232), rough=0.4)
    lower = mat(f"{name}_lower", (205, 220, 40), metal=0.2, rough=0.3, coat=0.8) if kind == "ambulance" else         mat(f"{name}_lower2", (120, 70, 60), metal=0.3, rough=0.3, coat=0.8) if kind == "minibus" else paint
    if kind == "minibus":  # 7.1 x 2.1 x 2.8, near-vertical nose
        S = [(3.55, 0.42, 0.95, 1.00, 0.98, 0.80), (3.52, 0.32, 1.05, 1.12, 1.03, 0.92), (3.45, 0.30, 1.10, 1.70, 1.05, 0.98),
             (3.30, 0.30, 1.12, 2.55, 1.05, 1.00), (3.10, 0.30, 1.13, 2.78, 1.05, 1.00), (2.6, 0.30, 1.14, 2.80, 1.05, 1.00),
             (0.0, 0.30, 1.14, 2.80, 1.05, 1.00), (-3.3, 0.30, 1.14, 2.80, 1.05, 1.00), (-3.50, 0.32, 1.13, 2.76, 1.04, 0.98),
             (-3.56, 0.40, 1.10, 2.65, 1.00, 0.94)]
        wins = (3, 5)
        r, fx, rx, half_w = 0.40, 2.35, -1.75, 1.05
    else:  # 5.15 x 2.0 x 1.93 (staria / ambulance are taken to their GT boxes by the scene builder)
        S = [(2.58, 0.40, 0.80, 0.84, 0.80, 0.60), (2.55, 0.30, 0.90, 0.95, 0.92, 0.75), (2.45, 0.28, 0.98, 1.03, 0.97, 0.82),
             (2.25, 0.27, 1.02, 1.12, 0.99, 0.86), (1.95, 0.27, 1.04, 1.45, 0.99, 0.90), (1.60, 0.27, 1.05, 1.80, 0.99, 0.92),
             (1.35, 0.27, 1.06, 1.90, 0.99, 0.93), (0.5, 0.27, 1.07, 1.93, 0.99, 0.93), (-1.0, 0.27, 1.07, 1.93, 0.99, 0.93),
             (-2.2, 0.28, 1.07, 1.92, 0.99, 0.92), (-2.45, 0.30, 1.06, 1.88, 0.98, 0.90), (-2.55, 0.34, 1.04, 1.80, 0.96, 0.88),
             (-2.58, 0.40, 1.00, 1.70, 0.90, 0.82)]
        wins = (3, 6)
        r, fx, rx, half_w = 0.33, 1.62, -1.58, 0.99
    secs = [(x, car_ring(zb, zbe, zt, w, wr)) for (x, zb, zbe, zt, w, wr) in S]
    xs = [q[0] for q in S]

    def seg_mat(i, j):
        if i < 0 or i >= len(S) - 1:
            return 0
        xm = 0.5 * (xs[i] + xs[i + 1])
        if j == 0:
            return 2
        if wins[0] <= i < wins[1] and j in (6, 7, 8):
            return 1  # windscreen
        if j == 6 and xs[-1] + 0.25 < xm < xs[wins[1]]:
            return 1  # side glass band
        if j in (2, 3, 4) and kind in ("ambulance", "minibus"):
            return 3
        if j == 1:
            return 2
        return 0
    body = loft("body", secs, [paint, glass, trim, lower], seg_mat, root, subsurf=2)
    for sd in (1, -1):
        for x in (fx, rx):
            c = cyl(f"arch_{sd}_{x}", r + 0.07, 0.6, (x, sd * half_w, r + 0.01), trim, None, axis="y", verts=48)
            c.hide_render = True
            mb = body.modifiers.new(f"arch_{sd}_{x}", "BOOLEAN")
            mb.operation = "DIFFERENCE"
            mb.object = c
            mb.solver = "EXACT"
    bpy.context.view_layer.objects.active = body
    for m in list(body.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    for o in [o for o in bpy.context.scene.objects if o.name.startswith("arch_")]:
        bpy.data.objects.remove(o, do_unlink=True)
    xf, xr = xs[0], xs[-1]
    for sd in (1, -1):
        for x in (fx, rx):
            shell_tube(f"liner_{sd}_{x}", r + 0.06, sd * (half_w - 0.5), sd * (half_w + 0.01), x, r + 0.01, trim, root)
            alloy_wheel(f"w_{sd}_{x}", r, 0.22, (x, sd * (half_w - 0.14), r), root, sd)
        box(f"mirror_{sd}", (0.12, 0.2, 0.2), (xs[wins[0]] - 0.25, sd * (half_w + 0.1), S[wins[0]][3] - 0.05), trim, root, bevel=0.03)
        box(f"headlamp_{sd}", (0.06, 0.34, 0.14), (xf - 0.06, sd * (half_w - 0.3), S[1][2] - 0.02), lens, root, bevel=0.03)
        box(f"taillamp_{sd}", (0.05, 0.12, 0.45), (xr + 0.02, sd * (half_w - 0.08), S[-1][2] + 0.2), red, root, bevel=0.02)
        if kind == "minibus":
            for k in range(5):
                box(f"pillar_{sd}_{k}", (0.08, 0.01, 0.9), (2.1 - 1.2 * k, sd * (half_w + 0.003), 2.05), trim, root)
        else:
            box(f"slide_rail_{sd}", (1.4, 0.015, 0.02), (-1.1, sd * (half_w + 0.002), 1.18), trim, root)
    box("grille", (0.05, 1.0 if kind != "minibus" else 1.4, 0.22), (xf + 0.0, 0, S[1][2] - 0.18), trim, root, bevel=0.03)
    box("bumper_f", (0.12, 2 * half_w - 0.05, 0.22), (xf - 0.02, 0, 0.42), trim if kind != "ambulance" else lower, root, bevel=0.05)
    box("plate_f", (0.02, 0.52, 0.11), (xf + 0.05, 0, 0.45), plate, root)
    box("bumper_r", (0.12, 2 * half_w - 0.05, 0.22), (xr + 0.02, 0, 0.45), trim, root, bevel=0.05)
    box("rear_glass", (0.02, 2 * half_w - 0.5, 0.55), (xr - 0.005, 0, S[-1][3] - 0.42), glass, root, bevel=0.02)
    box("plate_r", (0.02, 0.52, 0.11), (xr - 0.01, 0, 0.75), plate, root)
    if kind == "ambulance":
        box("lightbar", (0.35, 1.3, 0.12), (xs[wins[1]] - 0.2, 0, S[wins[1]][3] + 0.06), mat("amb_red", (220, 25, 30), rough=0.2), root, bevel=0.03)
        box("box_roof", (2.6, 2 * half_w - 0.1, 0.42), (-1.1, 0, 1.93 + 0.2), paint, root, bevel=0.06)
        for sd in (1, -1):
            box(f"stripe_{sd}", (4.4, 0.01, 0.1), (-0.15, sd * (half_w + 0.004), 1.12), mat("amb_red", (220, 25, 30), rough=0.2), root)
    if kind == "minibus":
        box("roof_vent", (0.9, 0.9, 0.1), (-0.5, 0, 2.83), paint, root, bevel=0.03)
    export(name, root)


MODELS = {"truck_empty": lambda: light_truck(False), "truck_loaded": lambda: light_truck(True), "car": hatchback,
          "excavator": excavator, "telehandler": telehandler, "scissor_lift": scissor_lift, "bicycle": bicycle,
          "keel_block": keel_block, "storage_rack": cantilever_rack, "road_roller": road_roller, "hand_cart": wire_cart,
          "van_starex": lambda: van("van_starex", (196, 198, 202), "starex"),
          "van_staria": lambda: van("van_staria", (238, 238, 236), "staria"),
          "ambulance_staria": lambda: van("ambulance_staria", (240, 240, 238), "ambulance"),
          "minibus": lambda: van("minibus", (226, 224, 218), "minibus")}

if __name__ == "__main__":
    for n, fn in MODELS.items():
        if not ONLY or n in ONLY:
            fn()
