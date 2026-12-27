"""Blender schematic. Robot positions are illustrative, not measured trajectories."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector


def render():
    folder = Path(__file__).resolve().parent
    sys.path.insert(0, str(folder))
    from coguard_jsa_style import PALETTE
    from scene_parts import add_amr, add_arrowhead, add_ribbon, make_mat
    from scene_parts import add_box as box

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 36
    s.cycles.use_denoising = True
    s.cycles.seed = 17
    s.render.resolution_x, s.render.resolution_y = 1660, 1200
    s.render.resolution_percentage = 100
    s.render.film_transparent = True
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.view_settings.view_transform = "Standard"
    s.world = bpy.data.worlds.new("Skylight")
    if s.world.node_tree is None:
        s.world.use_nodes = True
    s.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.68
    s.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (0.93, 0.96, 1, 1)

    def sun(x, y, z, energy):
        lamp = bpy.data.lights.new("Sun", "SUN")
        lamp.energy = energy
        lamp.angle = 0.38
        obj = bpy.data.objects.new("Sun", lamp)
        s.collection.objects.link(obj)
        obj.rotation_euler = Vector((-x, -y, -z)).to_track_quat("-Z", "Y").to_euler()

    sun(-6, -4, 10, 1.55)
    sun(6, 3, 8, 0.65)
    ink, blue, green, orange = [make_mat(k, PALETTE[k]) for k in ("ink", "steel", "teal", "ochre")]
    snow = make_mat("Enamel", "#FCFCFF")
    floor = make_mat("Floor", "#DAE2ED")
    trim = make_mat("Rails", "#7E94AD", 0.42, 0.2)
    dark = make_mat("Tire", "#17243A")
    pale = make_mat("Rack", "#B3C5D4")
    box("Base", (0, 0, -0.16), (7.95, 5.20, 0.29), trim, bevel=0.095)
    box("Top", (0, 0, -0.042), (7.92, 5.18, 0.085), floor, bevel=0.04)
    for i in range(-3, 4):
        box("Seam", (i, 0, 0.003), (0.017, 5.11, 0.004), snow)
    for i in range(-2, 3):
        box("Seam", (0, i, 0.003), (7.88, 0.017, 0.004), snow)

    def gantry(x, y, col):
        box("Dock", (x, y, 0.04), (1.85, 1.45, 0.08), snow, bevel=0.02)
        for u in (-0.74, 0.74):
            for v in (-0.51, 0.51):
                box("Strut", (x + u, y + v, 0.68), (0.105, 0.105, 1.2), ink, bevel=0.018)
                box("Foot", (x + u, y + v, 0.17), (0.19, 0.19, 0.24), trim, bevel=0.015)
            box("Rail", (x + u, y, 1.26), (0.15, 1.27, 0.14), trim, bevel=0.016)
        for v in (-0.55, 0.55):
            box("Cross member", (x, y + v, 1.28), (1.66, 0.15, 0.19), col, bevel=0.022)
        box("Hoist", (x - 0.24, y, 1.32), (0.28, 1.22, 0.1), ink, bevel=0.01)
        box("Head", (x - 0.24, y, 1.06), (0.17, 0.22, 0.38), orange, bevel=0.018)
        box("Belt", (x, y, 0.26), (1.34, 0.71, 0.34), trim, bevel=0.02)
        for i in range(9):
            box("Roller", (x - 0.58 + i * 0.145, y, 0.45), (0.115, 0.66, 0.044), snow, bevel=0.018)
        box("Load", (x + 0.23, y, 0.65), (0.48, 0.48, 0.4), col, bevel=0.02)
        box("Strap", (x + 0.23, y, 0.65), (0.06, 0.5, 0.41), snow)

    gantry(-2.83, 1.44, blue)
    gantry(2.79, 1.44, green)
    for x in (-1.12, 0, 1.12):
        for j in range(2):
            box("Shelf", (x, 2.06, 0.18 + 0.44 * j), (1.02, 0.65, 0.10), ink, bevel=0.02)
            for d in (-0.23, 0.23):
                box("Tote", (x + d, 2.06, 0.402 + 0.44 * j), (0.4, 0.54, 0.32), pale, bevel=0.025)
    for x, col in ((-2.83, blue), (2.79, green)):
        for u in (-0.50, 0.50):
            for d in range(7):
                box("Lane", (x + u, -1.99 + d * 0.390, 0.012), (0.05, 0.28, 0.02), snow)
        add_ribbon("Lane", [(x, -0.59), (x, 0.32)], 0.105, 0.033, col)
        add_arrowhead("Head", x, 0.43, 90, 0.185, 0.066, col)
    for idx, (x, y, yaw, col) in enumerate(
        [
            (-2.83, -1.04, 90, blue),
            (-2.83, -2.02, 90, blue),
            (-1.65, -1.04, 180, blue),
            (1.0, -1.04, 0, green),
            (0.06, -1.04, 0, green),
        ]
    ):
        add_amr(f"Carrier{idx}", x, y, yaw, snow, col, dark)
        box("Cargo", (x, y, 0.445), (0.39, 0.36, 0.185), col, bevel=0.025)
    add_ribbon("To dock", [(1.43, -1.04), (2.79, -1.04), (2.79, -0.59)], 0.11, 0.033, green)
    for i in range(4):
        box("Guide", (0, -2.04 + i * 0.125, 0.014), (1.2, 0.06, 0.018), snow)
    camera = bpy.data.cameras.new("Axonometric")
    camera.type = "ORTHO"
    camera.ortho_scale = 9.63
    s.camera = bpy.data.objects.new("View", camera)
    s.collection.objects.link(s.camera)
    s.camera.location = Vector((5.5, -15, 13.8))
    s.camera.rotation_euler = (
        (Vector((0, 0, 0.42)) - s.camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    s.render.filepath = str(folder / "workcells.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render()
