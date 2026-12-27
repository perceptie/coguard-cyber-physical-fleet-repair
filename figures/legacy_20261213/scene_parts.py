import math
from itertools import pairwise

import bpy


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(h: str):
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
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
    add_box(
        f"{name}_body", (x, y, z0 + 0.16), (0.64, 0.48, 0.24), body_mat, yaw_deg=yaw_deg, bevel=0.04
    )
    add_box(
        f"{name}_deck",
        (x, y, z0 + 0.305),
        (0.48, 0.36, 0.07),
        accent_mat,
        yaw_deg=yaw_deg,
        bevel=0.015,
    )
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
    add_box(
        f"{name}_colL", (x - w * 0.36, by, h / 2 + 0.05), (0.11, 0.11, h), frame_mat, bevel=0.015
    )
    add_box(
        f"{name}_colR", (x + w * 0.36, by, h / 2 + 0.05), (0.11, 0.11, h), frame_mat, bevel=0.015
    )
    add_box(f"{name}_beam", (x, by, h + 0.05), (w * 0.84, 0.15, 0.12), accent_mat, bevel=0.02)
    add_box(f"{name}_tbl", (x, y + 0.16, 0.22), (0.58, 0.38, 0.32), frame_mat, bevel=0.02)


def add_ribbon(name, pts, width, z, mat, dashed=False, dash_len=0.34, gap_len=0.20):
    """Extruded floor path segments (solid or dashed) with crisp corner joints."""
    idx = 0
    for (x0, y0), (x1, y1) in pairwise(pts):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-4:
            continue
        ang_deg = math.degrees(math.atan2(dy, dx))
        if not dashed:
            add_box(
                f"{name}_{idx}",
                ((x0 + x1) / 2, (y0 + y1) / 2, z),
                (L + width * 0.7, width, 0.042),
                mat,
                yaw_deg=ang_deg,
                bevel=0.006,
            )
            idx += 1
        else:
            s = 0.0
            while s < L - 0.04:
                seg = min(dash_len, L - s)
                cx = x0 + (s + seg / 2) * dx / L
                cy = y0 + (s + seg / 2) * dy / L
                add_box(
                    f"{name}_{idx}",
                    (cx, cy, z),
                    (seg, width, 0.042),
                    mat,
                    yaw_deg=ang_deg,
                    bevel=0.006,
                )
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
