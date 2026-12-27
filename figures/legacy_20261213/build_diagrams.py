"""Four native PowerPoint plates. Use the shipped workcells.png or render it in Blender.
The opening sequence and edit strip are computed from the released Hub trace.
"""

import json
import math
import os
from pathlib import Path

from coguard_jsa_style import PALETTE, pptx_to_pdf_and_png, tint
from lxml import etree
from ppt_shapes import (
    add_line,
    add_oval,
    add_rect,
    add_text,
    clear_shadow,
    new_slide,
    rgb,
)
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

OUT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("COGUARD_DATA", OUT.parents[1] / "data"))
INK, B, G, A, R, P, S, H, W = [
    PALETTE[k]
    for k in ("ink", "steel", "teal", "ochre", "crimson", "purple", "slate", "border", "white")
]
GOLD = "#95500A"


class Plate:
    def __init__(self, h):
        self.doc, self.s = new_slide(520, h)
        self.parts = []

    def text(self, x, y, t, size=9, c=INK, b=False, w=78, left=False):
        obj = add_text(
            self.s,
            x if left else x - w / 2,
            y - 7,
            w,
            14,
            [(t, size, b, False, c)],
            PP_ALIGN.LEFT if left else PP_ALIGN.CENTER,
            MSO_ANCHOR.MIDDLE,
            1,
            0,
        )
        obj.text_frame.word_wrap = False
        obj.name = t
        return obj

    def line(self, x, y, u, v, c=S, lw=0.8, arrow=False, dash=False):
        if not arrow:
            return add_line(self.s, x, y, u, v, c, lw, "dash" if dash else None, None)
        # Flow glyphs contained in editable, named groups, including the two time axes.
        d = math.hypot(u - x, v - y)
        h = min(4.5 * lw, d * 0.55)
        sh = self.s.shapes.add_shape(
            MSO_SHAPE.RIGHT_ARROW, Pt((x + u - d) / 2), Pt((y + v - h) / 2), Pt(d), Pt(h)
        )
        sh.rotation = math.degrees(math.atan2(v - y, u - x)) % 360
        sh.adjustments[0] = lw / h
        sh.adjustments[1] = 0.86
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(c)
        sh.line.fill.background()
        clear_shadow(sh)
        return sh

    def box(self, x, y, w, h, f=W, s=None, lw=0.65, dash=False, r=False):
        return add_rect(self.s, x, y, w, h, f, s, lw, "dash" if dash else None, r)

    def dot(self, x, y, r=2.85, c=INK, edge=None, lw=0.7):
        return add_oval(self.s, x, y, r, c, edge, lw)

    def symbol(self, x, y, k, c, d=8):
        if k == "circle":
            return self.dot(x, y, d / 2, c, W, 0.48)
        sh = self.s.shapes.add_shape(
            {
                "tri": MSO_SHAPE.ISOSCELES_TRIANGLE,
                "diamond": MSO_SHAPE.DIAMOND,
                "sq": MSO_SHAPE.RECTANGLE,
            }[k],
            Pt(x - d / 2),
            Pt(y - d / 2),
            Pt(d),
            Pt(d),
        )
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(c)
        sh.line.fill.background()
        clear_shadow(sh)
        return sh

    def group(self, label):
        items = list(self.s.shapes)[len(self.parts) :]
        if len(items) > 1:
            obj = self.s.shapes.add_group_shape(items)
        else:
            obj = items[0]
        obj.name = label
        self.parts.append(obj)

    def save(self, name):
        path = OUT / (name + ".pptx")
        self.doc.core_properties.author = "CoGuard"
        self.doc.core_properties.title = name
        for part in self.doc.part.package.iter_parts():
            if part.partname.startswith("/ppt/theme/") and part.partname.endswith(".xml"):
                root = etree.fromstring(part.blob)
                for effect in root.findall(".//{*}effectLst"):
                    effect.clear()
                part.blob = etree.tostring(root, encoding="utf-8", xml_declaration=True)
        self.doc.save(path)
        pptx_to_pdf_and_png(path)
        print(name, flush=True)


def opening():
    folder = DATA / "case_study"
    seed = json.loads((folder / "selection.json").read_text())["hub"]["selected"]
    events = json.loads((folder / f"medium_hub_{seed}_coguard2_full.json").read_text())["events"]

    def first(k, **args):
        return next(
            e for e in events if e["event"] == k and all(e[z] == v for z, v in args.items())
        )

    obs, commit = first("OBSERVE"), first("COMMIT")
    ids = sorted(obs["changes"])
    restored = [i for i in ids if obs["old"][i] == commit["plan"][i]]
    assert restored == [30, 44, 57] and len(ids) == 53
    p = Plate(146)
    p.s.shapes.add_picture(str(OUT / "workcells.png"), Pt(0), Pt(3), width=Pt(192))
    p.text(56, 9, "Hub  S₀", 9.5, B, True, w=60)
    p.text(165, 28, "S₁", 9.5, G, True, w=30)
    p.group("Workcells (schematic)")
    p.line(201, 8, 201, 138, H)
    p.text(216, 10, "a   Service at the hub", 10, INK, True, left=True, w=132)
    p.text(463, 10, "Event order", 8.6, S, w=85)
    p.line(227, 43, 507, 43, S, 0.85, True)
    for x, title, event, col, shape in [
        (256, "Job 30 starts", first("START", task=30), B, "circle"),
        (359, "Proposal arrives", first("INSTALL"), INK, "diamond"),
        (464, "Guard acquired", first("LOCK", category="selected"), A, "sq"),
    ]:
        p.symbol(x, 43, shape, col, 8)
        p.text(x, 30, title, 9.35, INK, True, w=91)
        p.text(x, 56, f"{event['t']:.3f}", 9.4, GOLD if col == A else col)
    p.group("Three events in order (model time)")
    p.line(215, 70, 513, 70, H, 0.55)
    p.text(216, 83, f"b   {len(ids)} proposed edits", 10, INK, True, left=True, w=150)
    for j, i in enumerate(ids):
        x = 217 + j * 5.56
        p.box(x, 98, 4.6, 15, tint(B, 0.12) if i in restored else G, B if i in restored else None)
        if i in restored:
            p.line(x, 112, x + 4.6, 99, B, 1.05)
            p.text(x + 2.3, 90, str(i), 8.4, B, True, w=16)
    p.text(286, 129, "3 recorded priorities restored", 9.5, B, True, w=145)
    p.text(437, 129, "50 edits published", 9.5, G, True, w=110)
    p.group("Edit mask, sorted by job identifier")
    p.save("fig01_repair")


def graph(p, x, y, d, mini=False):
    coords = [(0, 0), (24, 0), (48, 0), (12, 19), (36, 19), (60, 19), (24, 36), (48, 36)]
    xy = [(x + a * d, y + b * d) for a, b in coords]
    for i, j in ((0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (0, 6), (1, 6), (2, 7), (4, 6), (5, 7)):
        p.line(*xy[i], *xy[j], "#93A4B9", 0.64)
    for i in (0, 1):
        p.line(xy[i][0] + 4 * d, y, xy[i + 1][0] - 5 * d, y, INK, 0.9, True)
    for k, (a, b) in enumerate(xy):
        kind, col = [("circle", B), ("tri", G), ("sq", P)][k // 3]
        p.symbol(a, b, kind, col, (8 if k < 3 else 7.2) * d)


def architecture():
    p = Plate(169)
    p.box(1, 2, 344, 139, "#F3F7FC", None)
    p.box(359, 2, 160, 139, "#EFF8F6", None)
    p.line(1, 2, 345, 2, B, 1.55)
    p.line(359, 2, 519, 2, G, 1.55)
    p.text(173, 13, "Coordinator", 11.3, B, True, w=155)
    p.text(439, 13, "Executor", 11.3, G, True, w=106)
    for x, t in [
        (50, "Public snapshot"),
        (178, "Batched inference"),
        (294, "Proposal"),
        (439, "Global admission"),
    ]:
        p.text(x, 32, t, 9.7, INK, True, w=95)
    p.group("Ownership and execution boundary")
    graph(p, 14, 53, 1.16)
    for j, (kind, c, name) in enumerate(
        [("circle", B, "Jobs"), ("tri", G, "Robots"), ("sq", P, "Stations")]
    ):
        x = [12, 53, 12][j]
        y = 113 if j < 2 else 127
        p.symbol(x, y, kind, c, 7)
        p.text(x + 6, y, name, 8.6, INK, w=35, left=True)
    p.group("Heterogeneous graph")
    p.line(89, 73, 109, 73, INK, 1.1, True)
    for j, col in enumerate((B, G)):
        y = 46 + j * 37
        p.box(112, y, 48, 33, W, col, 0.68, True, True)
        graph(p, 118, y + 6, 0.58, True)
        p.line(160, y + 16, 180, 73, col, 1, True)
    p.text(137, 128, "Zones", 8.9, S)
    p.group("Disjoint decision pools")
    for k in (2, 1, 0):
        p.box(185 + 3 * k, 51 - 3 * k, 50, 50, W, "#9CAEC6", 0.68)
    for r in range(6):
        for c in range(6):
            on = r // 3 == c // 3
            col = B if c < 3 else G
            p.box(
                187 + 7.9 * c,
                53 + 7.9 * r,
                6.7,
                6.7,
                tint(col, 0.72 if on else 0.04) if on else "#EEF1F5",
            )
    p.text(210, 112, "Job–robot pairs", 8.65, INK, w=84)
    p.text(210, 128, "One HGAT pass", 8.75, S, w=85)
    p.line(242, 73, 258, 73, INK, 1.15, True)
    p.group("Within-zone pair scores")
    for j, (title, k, col) in enumerate((("Team", 2, G), ("Priority", 3, B), ("Guard", 1, A))):
        y = 50 + 23 * j
        p.text(261, y + 3, title, 8.9, INK, w=36, left=True)
        for a in range(4):
            p.box(299 + a * 9, y, 7.7, 7.7, col if a < k else W, col, 0.5)
    p.text(298, 123, "Plan ~{B}, holds ~{L}", 9.4, INK, True, w=92)
    p.line(340, 48, 340, 107, INK, 0.7)
    p.line(340, 73, 369, 73, INK, 1.1, True)
    p.group("Decode, merge and select guards")
    p.text(440, 49, "History + all dependencies", 8.95, INK, w=148)
    p.line(401, 56, 401, 64, G, 1, True)
    for j, (kind, col) in enumerate([("Restore", B), ("Validate", G)]):
        x = 371 + j * 70
        p.box(x, 65, 59, 19, W, col, 0.82, False, True)
        p.text(x + 29.5, 74, kind, 9.2, col, True, w=56)
    p.line(430, 74, 441, 74, INK, 0.93, True)
    p.line(470, 84, 470, 93, INK)
    p.line(403, 93, 470, 93, INK)
    p.line(403, 93, 403, 105, INK, 0.85, True)
    p.line(470, 93, 470, 105, INK, 0.85, True)
    for x, c, lab in [(403, S, "Keep ~{P}"), (470, G, "Publish")]:
        p.text(x, 113, lab, 9.5, c, True, w=57)
        p.text(x, 128, "~{g}" if c == S else "~{g} + 1", 9.25, c, w=58)
    p.group("Reconciliation and serialized publication")
    p.line(403, 141, 403, 155, G)
    p.line(470, 141, 470, 155, G)
    p.line(470, 155, 51, 155, G)
    p.line(51, 155, 51, 141, G, 0.85, True)
    p.box(185, 146, 137, 18, W)
    p.text(253, 154, "Next execution snapshot", 9.4, G, w=135)
    p.group("Read-back after execution advances")
    p.save("fig02_runtime")


def frontier():
    p = Plate(133)
    for x, t, w in (
        (48, "Incumbent edge", 90),
        (205, "Start bounds", 120),
        (361, "Requested edit", 86),
        (467, "At prepare", 85),
    ):
        p.text(x, 9, t, 9.95, INK, True, w=w)
    p.line(4, 21, 515, 21, H)
    p.line(310, 24, 310, 109, H)
    p.line(412, 24, 412, 109, H)
    p.box(99, 27, 123, 79, "#EEF4FC")
    p.line(222, 24, 222, 109, B, 1.1, dash=True)
    p.group("Screen through the horizon")
    for j, (station, robot, lower, change, after) in enumerate(
        [
            ("S₁", "~{r}₁", 2, "Priority  8 → 9", "Restore  8"),
            ("S₂", "~{r}₁", 6, "Team  ~{r}₁ → ~{r}₃", "Retain  ~{r}₃"),
            ("S₃", "~{r}₂", 9, "Team  ~{r}₂ → ~{r}₄", "Retain  ~{r}₄"),
        ]
    ):
        y = 41 + 25 * j
        p.text(11, y, "abc"[j], 10.7, INK, True, w=18)
        p.line(37, y, 70, y, S)
        p.box(26, y - 8, 22, 16, tint(P, 0.12), P, r=True)
        p.text(37, y, station, 9.5, INK, True, w=22)
        col = A if j < 2 else S
        p.dot(71, y, 9, tint(col, 0.15), col, 0.9)
        p.text(71, y, robot, 9.7, GOLD if j < 2 else INK, True, w=19)
        x = 102 + lower * 20
        p.line(102, y, x, y, B if j < 2 else S, 1.5)
        p.dot(x, y, 3.35, W, B if j < 2 else S, 1.1)
        p.text(x - 6 if j == 1 else x, y - 9, str(lower), 8.5, B if j < 2 else S, True, w=17)
        p.text(360, y, change, 9.4, INK, w=90)
        p.text(465, y, after, 9.5, B if j == 0 else G, True, w=78)
        p.group("Edited job " + "abc"[j])
    p.line(162, 29, 162, 101, A, 1.15)
    p.dot(152, 41, 3.2, B)
    p.text(222, 119, "~{h} = 6", 9.4, B, True, w=54)
    p.text(154, 119, "Hold ~{r}₁ at 3", 9.2, GOLD, True, w=77)
    p.line(162, 102, 162, 111, A, 0.65)
    p.group("The bound is not the actual start")
    p.save("fig03_frontier")


def clocks():
    p = Plate(149)
    p.text(5, 9, "a   Search", 9.9, INK, True, left=True, w=85)
    p.line(92, 28, 493, 28, S, 0.85, True)
    for x, w, col, title in [(92, 76, B, "Greedy"), (168, 108, G, "Optional search")]:
        p.box(x, 20, w, 16, tint(col, 0.11), col, 0.75, col == G, True)
        p.text(x + w / 2, 27.5, title, 9.1, col, True, w=w - 2)
    for x, label, c in ((276, "End", G), (350, "Receipt", B), (455, "Launch bound", R)):
        p.text(x, 9, label, 9.1, c, True, w=76)
        p.line(x, 17, x, 36, c, 0.95, dash=True)
        p.dot(x, 28, 2.8, c)
    p.line(350, 40, 455, 40, B)
    p.line(350, 37, 350, 43, B)
    p.line(455, 37, 455, 43, B)
    p.text(402, 48, "Receipt margin", 8.8, B, w=93)
    p.line(3, 56, 517, 56, H, 0.6)
    p.group("Two checks against the same launch bound")
    for j, offset in enumerate([0, 43]):
        y = 82 + offset
        p.text(5, y - 13, ["b   Success", "c   Lost ACK"][j], 9.9, INK, True, left=True, w=76)
        p.text(5, y + 1, "Selected", 8.65, GOLD, left=True, w=64)
        p.text(5, y + 11, "Participant", 8.65, G, left=True, w=65)
        for u, end, col, lab, dy in [(108, 420, A, "Acquire", 0), (201, 489, G, "Prepare", 10)]:
            p.line(83, y + dy, 507, y + dy, H, 0.5)
            p.box(u, y - 2.7 + dy, (end if j else 378) - u, 5.4, tint(col, 0.69), col, 0.55)
            p.text(u, y - 13, lab, 8.9, INK, w=68)
            p.line(u, y - 6, u, y + dy + 4, col, 0.87)
            if j:
                p.line(end, y - 6, end, y + dy + 4, col, 1)
                p.text(end, y - 13, "Expiry", 8.9, GOLD if dy == 0 else G, w=46)
        if not j:
            p.text(273, y - 13, "ACK", 8.9, INK, w=37)
            p.text(326, y - 13, "Commit", 8.9, INK, w=55)
            p.line(326, y - 6, 326, y + 16, INK, 0.9)
            p.symbol(326, y + 10, "diamond", INK, 7)
            p.text(378, y - 13, "Release", 8.9, INK, w=55)
            p.line(403, y - 6, 403, y + 16, R, 0.83, False, True)
            p.dot(403, y + 10, 3, W, R, 1)
            p.text(444, y - 13, "Commit cutoff", 8.9, R, w=78)
            p.line(403, y - 6, 413, y - 9, R, 0.65)
        else:
            p.text(273, y - 13, "ACK", 8.9, R, True, w=45)
            p.line(269, y + 1, 277, y + 9, R, 1.8)
            p.line(269, y + 9, 277, y + 1, R, 1.8)
            p.text(342, y - 13, "No publication", 9.1, R, True, w=83)
        p.group("Lost prepare ACK" if j else "Successful commit")
    p.save("fig04_clocks")


if __name__ == "__main__":
    opening()
    architecture()
    frontier()
    clocks()
