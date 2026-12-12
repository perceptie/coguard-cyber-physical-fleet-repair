"""Orthographic two-station example for the opening figure. No experimental geometry."""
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
    scene.render.resolution_x = 1800
    scene.render.resolution_y = 1400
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
    bg.inputs["Strength"].default_value = 0.52
    # Two workcells on independently gated lanes. This is a schematic.
    ink = make_mat("Frame", "#223954")
    plate = make_mat("Base", "#DDE5EC")
    white = make_mat("Enamel", "#F8FAFE")
    gray = make_mat("Steel", "#8599B0")
    blue = make_mat("Incumbent", "#285E9E")
    rust = make_mat("Long", "#BF512B")
    green = make_mat("Urgent", "#008276")
    add_box("Plinth",(0,0,-.16),(7.15,5.15,.25),gray,bevel=.06)
    add_box("Floor",(0,0,-.04),(7.12,5.12,.08),plate,bevel=.025)
    for j in range(-3,4):
        add_box("Grid",(j,0,.003),(.016,5,.006),white)
    for j in range(-2,3):
        add_box("Grid",(0,j,.003),(7,.016,.006),white)
    for y,col in [(1.37,blue),(-1.12,rust)]:
        add_workcell("Cell",2.46,y,1.75,1.62,white,ink,col,True)
        add_box("Cargo",(2.46,y+.16,.51),(.47,.35,.29),col,bevel=.02)
        for off in [-.47,.47]:
            add_box("Lane",(-.96,y+off,.017),(4.55,.05,.018),white)
    for x in [-2.80,-1.71,-.62]:
        add_box("Divider",(x,.13,.22),(.96,.31,.44),gray,bevel=.026)
        add_box("Trim",(x,.13,.45),(.96,.33,.05),white)
    for x in [-2.7,-1.54,-.38]:
        add_amr("Background",x,1.37,0,white,blue,ink)
    add_ribbon("Background",[(.02,1.37),(1.17,1.37)],.112,.035,blue)
    add_arrowhead("Background",1.23,1.37,0,.24,.055,blue)
    add_amr("Incumbent",.04,-1.12,0,white,rust,ink)
    add_ribbon("Long",[(.44,-1.12),(1.18,-1.12)],.12,.035,rust)
    add_arrowhead("Long",1.22,-1.12,0,.24,.055,rust)
    add_amr("Expedited",-2.6,-1.97,0,white,green,ink)
    add_ribbon("Urgent",[(-2.2,-1.97),(1.8,-1.97)],.108,.035,green,True)
    add_arrowhead("Urgent",1.89,-1.97,0,.24,.055,green)
    # Orthographic isometric studio camera framing the ENTIRE slab cleanly inside margins!
    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 8.95
    cam_obj = bpy.data.objects.new("IsoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_pos = Vector((3.2, -11, 13.5))
    target = Vector((0.0, 0.05, 0.12))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()

    # Soft studio directional lights
    key_data = bpy.data.lights.new("KeySun", type="SUN")
    key_data.energy = 1.65
    key_data.angle = math.radians(20.0)
    key_obj = bpy.data.objects.new("KeySun", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.rotation_euler = (math.radians(46), math.radians(16), math.radians(34))

    fill_data = bpy.data.lights.new("FillSun", type="SUN")
    fill_data.energy = 0.52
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
