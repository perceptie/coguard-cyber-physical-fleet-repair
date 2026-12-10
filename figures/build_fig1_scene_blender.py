"""Render Fig. 1(a) clean orthographic isometric 3D narrow-aisle AMR factory scene in Blender 5.2.2 LTS.

Uses direct mesh vertex scaling (zero operator selection bleed) and transparent background
so the 3D scene composites seamlessly over pure #FFFFFF inside native editable fig1_scenario_jsa.pptx.
"""
import math
from pathlib import Path
import bpy
from mathutils import Vector

OUT_PNG = Path(__file__).resolve().parent / "fig1a_scene_3d.png"

def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def hex_rgba(h: str):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0)

def make_mat(name: str, hex_col: str, roughness: float = 0.72, metallic: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_rgba(hex_col)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat

def add_box(name, loc, dim, mat, yaw_deg=0.0, bevel=0.0):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    # Scale vertices directly in local mesh space so Bevel is uniform and selection never bleeds
    sx, sy, sz = dim
    for v in obj.data.vertices:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    obj.data.update()
    if yaw_deg != 0.0:
        obj.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    if bevel > 0:
        mod = obj.modifiers.new(name="Bevel", type="BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return obj

def add_cyl(name, loc, radius, depth, mat, verts=28, rot_euler=(0.0, 0.0, 0.0)):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = rot_euler
    obj.data.materials.append(mat)
    return obj

def add_amr(name, x, y, yaw_deg, body_mat, accent_mat, ink_mat):
    """Low-poly matte industrial AMR with locked local chassis, cargo deck, lidar, and wheels."""
    z0 = 0.03
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    add_box(f"{name}_body", (x, y, z0 + 0.16), (0.64, 0.48, 0.24), body_mat, yaw_deg=yaw_deg, bevel=0.04)
    add_box(f"{name}_deck", (x, y, z0 + 0.305), (0.48, 0.36, 0.07), accent_mat, yaw_deg=yaw_deg, bevel=0.015)
    # Front directional nose stripe
    nx, ny = x + 0.26 * ca, y + 0.26 * sa
    add_box(f"{name}_nose", (nx, ny, z0 + 0.21), (0.08, 0.30, 0.07), accent_mat, yaw_deg=yaw_deg)
    # Top lidar turret
    lx, ly = x + 0.06 * ca, y + 0.06 * sa
    add_cyl(f"{name}_lidar", (lx, ly, z0 + 0.385), 0.085, 0.09, ink_mat, verts=20)
    # Four dark rubber wheels
    for sx in (-0.19, 0.19):
        for sy in (-0.245, 0.245):
            wx = x + sx * ca - sy * sa
            wy = y + sx * sa + sy * ca
            add_cyl(
                f"{name}_w_{sx}_{sy}",
                (wx, wy, z0 + 0.075),
                0.08,
                0.055,
                ink_mat,
                verts=16,
                rot_euler=(math.radians(90), 0.0, rad),
            )

def add_workcell(name, x, y, w, d, pad_mat, frame_mat, accent_mat, is_hub=False):
    """Architectural industrial workcell pad + clean gantry portal + machine table."""
    add_box(f"{name}_pad", (x, y, 0.03), (w, d, 0.06), pad_mat, bevel=0.015)
    by = y + d * 0.34
    h = 0.96 if is_hub else 0.72
    add_box(f"{name}_colL", (x - w * 0.36, by, h / 2 + 0.05), (0.11, 0.11, h), frame_mat, bevel=0.015)
    add_box(f"{name}_colR", (x + w * 0.36, by, h / 2 + 0.05), (0.11, 0.11, h), frame_mat, bevel=0.015)
    add_box(f"{name}_beam", (x, by, h + 0.05), (w * 0.84, 0.15, 0.12), accent_mat, bevel=0.02)
    add_box(f"{name}_tbl",  (x, y + 0.16, 0.22), (0.58, 0.38, 0.32), frame_mat, bevel=0.02)

def add_ribbon(name, pts, width, z, mat, dashed=False, dash_len=0.34, gap_len=0.20):
    """Extruded floor path segments (solid or dashed) with crisp corner joints."""
    idx = 0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-4:
            continue
        ang_deg = math.degrees(math.atan2(dy, dx))
        if not dashed:
            add_box(f"{name}_{idx}", ((x0 + x1) / 2, (y0 + y1) / 2, z), (L + width * 0.7, width, 0.042), mat, yaw_deg=ang_deg, bevel=0.006)
            idx += 1
        else:
            s = 0.0
            while s < L - 0.04:
                seg = min(dash_len, L - s)
                cx = x0 + (s + seg / 2) * dx / L
                cy = y0 + (s + seg / 2) * dy / L
                add_box(f"{name}_{idx}", (cx, cy, z), (seg, width, 0.042), mat, yaw_deg=ang_deg, bevel=0.006)
                s += dash_len + gap_len
                idx += 1

def add_arrowhead(name, x, y, yaw_deg, size, z, mat):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.mesh.primitive_cone_add(vertices=3, radius1=size, depth=size * 1.5, location=(x, y, z))
    obj = bpy.context.active_object
    obj.name = name
    for v in obj.data.vertices:
        v.co.x *= 0.24
    obj.data.update()
    obj.rotation_euler = (0.0, math.radians(90), math.radians(yaw_deg))
    obj.data.materials.append(mat)
    return obj

def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1320
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.08

    # Soft studio world light
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    # Unified JSA palette materials (high-contrast matte architectural finish)
    m_floor   = make_mat("Floor",     "#E7ECF1", roughness=0.88)
    m_zone1   = make_mat("Zone1Tint", "#DCE6F0", roughness=0.90)
    m_zone2   = make_mat("Zone2Tint", "#DCECE8", roughness=0.90)
    m_grid    = make_mat("Grid",      "#C3CDD8", roughness=0.85)
    m_wall    = make_mat("Wall",      "#AEBCCE", roughness=0.74)
    m_wall_dk = make_mat("WallTrim",  "#68788A", roughness=0.68)
    m_steel   = make_mat("SteelBlue", "#2B5B84", roughness=0.45)
    m_steel_l = make_mat("SteelLt",   "#B7CEE2", roughness=0.76)
    m_teal    = make_mat("Teal",      "#1F7A6E", roughness=0.45)
    m_teal_l  = make_mat("TealLt",    "#B4DAD4", roughness=0.76)
    m_ochre   = make_mat("Ochre",     "#B87A28", roughness=0.48)
    m_ochre_l = make_mat("OchreLt",   "#EED4A8", roughness=0.78)
    m_crimson = make_mat("Crimson",   "#B03A2E", roughness=0.48)
    m_purple  = make_mat("Purple",    "#6B5B8A", roughness=0.50)
    m_ink     = make_mat("Ink",       "#1F2933", roughness=0.60)
    m_slate   = make_mat("Slate",     "#5C6773", roughness=0.66)
    m_white   = make_mat("WhiteBody", "#FFFFFF", roughness=0.48)

    # Base architectural slab (10.2 x 7.4 world units)
    add_box("FloorSlab", (0.0, 0.0, -0.10), (10.3, 7.5, 0.20), m_floor, bevel=0.03)
    add_box("Zone1Floor", (2.52, 0.0, 0.004), (4.75, 7.0, 0.008), m_zone1)
    add_box("Zone2Floor", (-2.52, 0.0, 0.004), (4.75, 7.0, 0.008), m_zone2)
    for gx in range(-4, 5):
        add_box(f"GridX_{gx}", (gx * 1.15, 0.0, 0.007), (0.018, 7.0, 0.006), m_grid)
    for gy in range(-3, 4):
        add_box(f"GridY_{gy}", (0.0, gy * 1.15, 0.007), (9.8, 0.018, 0.006), m_grid)

    # Cutaway perimeter walls (taller back-left walls, low crisp curb on front-right!)
    add_box("WallBack",  (0.0,   3.66, 0.34), (10.24, 0.18, 0.68), m_wall, bevel=0.02)
    add_box("WallLeft",  (-5.04, 0.0,  0.34), (0.18,  7.46, 0.68), m_wall, bevel=0.02)
    add_box("WallRight", (5.04,  0.0,  0.11), (0.14,  7.46, 0.22), m_wall, bevel=0.02)
    add_box("WallFront", (0.0,  -3.66, 0.11), (10.24, 0.14, 0.22), m_wall, bevel=0.02)

    # Central narrow-aisle divider creating 1-cell upper doorway & 2-cell lower doorway
    add_box("DivWallTop", (0.0,  2.88, 0.34), (0.26, 1.42, 0.68), m_wall, bevel=0.02)
    add_box("DivWallMid", (0.0,  0.15, 0.34), (0.26, 1.92, 0.68), m_wall, bevel=0.02)
    add_box("DivWallBot", (0.0, -2.98, 0.34), (0.26, 1.24, 0.68), m_wall, bevel=0.02)

    # Ochre Gold narrow doorway frames & threshold pads
    add_box("Door1_Pad", (0.0,  1.62, 0.016), (0.88, 0.96, 0.024), m_ochre_l)
    add_box("Door1_P1",  (0.0,  2.12, 0.38),  (0.32, 0.11, 0.76),  m_ochre, bevel=0.015)
    add_box("Door1_P2",  (0.0,  1.12, 0.38),  (0.32, 0.11, 0.76),  m_ochre, bevel=0.015)

    add_box("Door2_Pad", (0.0, -1.60, 0.016), (0.88, 1.50, 0.024), m_ochre_l)
    add_box("Door2_P1",  (0.0, -0.84, 0.38),  (0.32, 0.11, 0.76),  m_ochre, bevel=0.015)
    add_box("Door2_P2",  (0.0, -2.36, 0.38),  (0.32, 0.11, 0.76),  m_ochre, bevel=0.015)

    # Four workcells: u1 Hub (upper-right), u2 (upper-left), u3 (lower-left), u4 (lower-right)
    add_workcell("u1_Hub", 3.35,  1.80, 2.10, 1.55, m_steel_l, m_wall_dk, m_steel, is_hub=True)
    # Ochre admission guard gate bar in front of u1 Hub
    add_box("u1_GuardBar",   (2.20, 1.62, 0.25), (0.08, 1.28, 0.085), m_ochre, bevel=0.01)
    add_cyl("u1_GuardPost1", (2.20, 2.26, 0.19), 0.075, 0.38, m_ochre)
    add_cyl("u1_GuardPost2", (2.20, 0.98, 0.19), 0.075, 0.38, m_ochre)

    add_workcell("u2", -3.30,  1.85, 1.75, 1.35, m_teal_l,  m_wall_dk, m_slate, is_hub=False)
    add_workcell("u3", -3.30, -1.80, 1.75, 1.35, m_teal_l,  m_wall_dk, m_slate, is_hub=False)
    add_workcell("u4",  3.35, -1.80, 1.75, 1.35, m_steel_l, m_wall_dk, m_slate, is_hub=False)
    # Crimson outage beacon at u4
    add_cyl("OutageBase",   (4.25, -0.85, 0.18), 0.20, 0.36, m_crimson)
    add_cyl("OutageBeacon", (4.25, -0.85, 0.44), 0.13, 0.18, m_crimson)

    # --- PATHS ---
    # 1. Locked Base (Steel Blue solid): from u3 through 2-cell doorway to release boundary (0.95, -1.60)
    add_ribbon("LockedBase", [(-2.35, -1.60), (0.95, -1.60)], 0.21, 0.036, m_steel, dashed=False)
    add_cyl("ReleaseOuter", (0.95, -1.60, 0.052), 0.25, 0.06, m_steel)
    add_cyl("ReleaseInner", (0.95, -1.60, 0.068), 0.13, 0.05, m_white)

    # 2. Old Horizon (Crimson dashed): cancelled continuation straight to u4
    add_ribbon("OldHorizon", [(1.25, -1.60), (2.45, -1.60)], 0.15, 0.034, m_crimson, dashed=True, dash_len=0.25, gap_len=0.18)

    # 3. Redirected Horizon (Teal bold dashed): from release node north up Zone 1 aisle into u1 Hub (y=1.22, clean lane!)
    add_ribbon("RedirHorizon", [(0.95, -1.30), (0.95, 1.22), (2.02, 1.22)], 0.20, 0.040, m_teal, dashed=True, dash_len=0.34, gap_len=0.16)
    add_arrowhead("RedirArrow", 2.02, 1.22, 0.0, 0.18, 0.065, m_teal)

    # 4. Incumbent launch path (Purple dashed): from u2 through 1-cell doorway at y=1.68 into u1 Hub!
    add_ribbon("IncumbentPath", [(-2.25, 1.68), (2.02, 1.68)], 0.15, 0.034, m_purple, dashed=True, dash_len=0.28, gap_len=0.18)
    add_arrowhead("IncArrow", 2.02, 1.68, 0.0, 0.15, 0.06, m_purple)

    # --- 5 CLEAN, LOCKED AMRs ---
    add_amr("AMR_Base",   -0.95, -1.60,   0.0, m_white, m_steel,   m_ink)   # Mid-transit on Locked Base
    add_amr("AMR_Hub",     3.30,  1.25,  90.0, m_white, m_steel,   m_ink)   # Incumbent active at u1 Hub
    add_amr("AMR_Yield",  -0.95,  2.55, -25.0, m_white, m_ochre,   m_ink)   # Yielding in pocket before 1-cell door
    add_amr("AMR_Cand",   -2.25,  1.68,   0.0, m_white, m_teal,    m_ink)   # Candidate coalition robot from u2
    add_amr("AMR_Outage",  2.95, -2.25, 180.0, m_white, m_crimson, m_ink)   # Outage-delayed AMR cleanly in front of u4

    # Orthographic isometric studio camera framing the ENTIRE slab cleanly inside margins!
    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 12.6
    cam_obj = bpy.data.objects.new("IsoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_pos = Vector((8.2, -9.8, 10.6))
    target = Vector((0.0, 0.05, 0.12))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()

    # Soft studio directional lights
    key_data = bpy.data.lights.new("KeySun", type="SUN")
    key_data.energy = 2.6
    key_data.angle = math.radians(20.0)
    key_obj = bpy.data.objects.new("KeySun", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.rotation_euler = (math.radians(46), math.radians(16), math.radians(34))

    fill_data = bpy.data.lights.new("FillSun", type="SUN")
    fill_data.energy = 0.95
    fill_data.angle = math.radians(45.0)
    fill_obj = bpy.data.objects.new("FillSun", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_obj.rotation_euler = (math.radians(52), math.radians(-18), math.radians(-135))

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(OUT_PNG)
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED: {OUT_PNG}")

if __name__ == "__main__":
    build_scene()
