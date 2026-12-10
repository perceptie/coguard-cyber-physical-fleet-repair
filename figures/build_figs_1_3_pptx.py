"""Build publication-grade native editable PPTX figures for CoGuard 2.0 (JSA):
  - Fig. 1 (520.05 x 180 bp): Blender 3D Narrow-Aisle Scene + Native PPTX Live Race Swimlane (Option A)
  - Fig. 2 (520.05 x 195 bp): OSDI Three-Column Cyber-Physical Runtime Architecture (Option B)
  - Fig. 3 (520.05 x 175 bp): OSDI Bounded-Lease Swimlane + Dedicated Anytime State Machine (Option B)

Zero drop shadows, real OOXML baseline subscripts/superscripts, Times New Roman >= 7.8 pt,
100% native editable shapes/arrows/textboxes, exported via LibreOffice to vector PDF + 300 dpi PNG.
"""
from __future__ import annotations

from pathlib import Path
import re
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

from coguard_jsa_style import (
    DOUBLE_COL_BP,
    PALETTE,
    TEXT_FAMILY,
    hex_to_rgb_tuple,
    tint,
    pptx_to_pdf_and_png,
)

FIG_DIR = Path(__file__).resolve().parent


def rgb(hex_col: str) -> RGBColor:
    return RGBColor(*hex_to_rgb_tuple(hex_col))


def clear_shadow(shape):
    """Explicitly attach empty <a:effectLst/> so LibreOffice renders flat, shadow-free publication shapes."""
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst"):
            spPr.remove(child)
    spPr.append(OxmlElement("a:effectLst"))


def new_slide(w_bp: float, h_bp: float):
    prs = Presentation()
    prs.slide_width = Pt(w_bp)
    prs.slide_height = Pt(h_bp)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb("#FFFFFF")
    return prs, slide


def set_dash(line, dash_kind: str | None):
    if not dash_kind:
        return
    ln = line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    prst = OxmlElement("a:prstDash")
    prst.set("val", dash_kind)
    ln.append(prst)


def set_arrow_ends(line, tail: str | None = None, head: str | None = None, size: str = "med"):
    ln = line._get_or_add_ln()
    for tag in ("headEnd", "tailEnd"):
        for child in list(ln):
            if child.tag.endswith(tag):
                ln.remove(child)
    if head:
        el = OxmlElement("a:headEnd")
        el.set("type", head)
        el.set("w", size)
        el.set("len", size)
        ln.append(el)
    if tail:
        el = OxmlElement("a:tailEnd")
        el.set("type", tail)
        el.set("w", size)
        el.set("len", size)
        ln.append(el)


def add_rect(
    slide,
    x: float, y: float, w: float, h: float,
    fill_hex: str | None = "#FFFFFF",
    border_hex: str | None = None,
    border_pt: float = 0.75,
    dash: str | None = None,
    rounded: bool = True,
    radius: float = 0.08,
):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Pt(x), Pt(y), Pt(w), Pt(h))
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = radius
    clear_shadow(sh)
    if fill_hex is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_hex)
    if border_hex is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(border_hex)
        sh.line.width = Pt(border_pt)
        set_dash(sh.line, dash)
    return sh


def add_oval(slide, cx: float, cy: float, r: float, fill_hex: str, border_hex: str | None = None, border_pt: float = 0.7):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Pt(cx - r), Pt(cy - r), Pt(2 * r), Pt(2 * r))
    clear_shadow(sh)
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill_hex)
    if border_hex:
        sh.line.color.rgb = rgb(border_hex)
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    return sh


# Rich markup parser supporting:
#   _{sub} -> real OOXML subscript (baseline="-24000")
#   ^{sup} -> real OOXML superscript (baseline="30000")
#   ~{var} -> italic math variable
_TOKEN_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\}|~\{[^}]+\})")


def _append_rich_runs(p, text: str, sz: float, bld: bool, itl: bool, col: str):
    parts = _TOKEN_RE.split(text)
    for part in parts:
        if not part:
            continue
        baseline = None
        run_itl = itl
        run_sz = sz
        content = part
        if part.startswith("_{") and part.endswith("}"):
            content = part[2:-1]
            baseline = "-24000"
            run_sz = sz  # LibreOffice scales baseline sub/sup visually cleanly when set via baseline
            # Keep single-letter index subscripts italic, descriptive multi-letter upright
            if len(content) == 1 and content.isalpha():
                run_itl = True
            elif content in ("ri", "t'"):
                run_itl = True
            else:
                run_itl = False
        elif part.startswith("^{") and part.endswith("}"):
            content = part[2:-1]
            baseline = "30000"
            run_itl = False
        elif part.startswith("~{") and part.endswith("}"):
            content = part[2:-1]
            run_itl = True
        r = p.add_run()
        r.text = content
        r.font.name = TEXT_FAMILY
        r.font.size = Pt(run_sz)
        r.font.bold = bld
        r.font.italic = run_itl
        r.font.color.rgb = rgb(col)
        if baseline is not None:
            r._r.get_or_add_rPr().set("baseline", baseline)


def _populate_tf(tf, lines, align, valign, line_spacing, margin_pt):
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Pt(margin_pt)
    tf.margin_right = Pt(margin_pt)
    tf.margin_top = Pt(margin_pt * 0.5)
    tf.margin_bottom = Pt(margin_pt * 0.5)
    for idx, item in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_before = Pt(0)
        p.space_after = Pt(0.4)
        runs = item if isinstance(item, list) else [item]
        for txt, sz, bld, itl, col in runs:
            _append_rich_runs(p, txt, sz, bld, itl, col)


def add_text(
    slide, x: float, y: float, w: float, h: float, lines,
    align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing: float = 1.04, margin_pt: float = 1.0,
):
    tb = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    _populate_tf(tb.text_frame, lines, align, valign, line_spacing, margin_pt)
    return tb


def add_box_text(
    slide, x: float, y: float, w: float, h: float, lines,
    fill_hex: str = "#FFFFFF", border_hex: str = PALETTE["border"], border_pt: float = 0.75,
    dash: str | None = None, rounded: bool = True, radius: float = 0.09,
    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing: float = 1.05, margin_pt: float = 1.8,
):
    sh = add_rect(slide, x, y, w, h, fill_hex, border_hex, border_pt, dash, rounded, radius)
    _populate_tf(sh.text_frame, lines, align, valign, line_spacing, margin_pt)
    return sh


def add_line(
    slide, x1: float, y1: float, x2: float, y2: float,
    color_hex: str = PALETTE["ink"], width_pt: float = 0.95, dash: str | None = None,
    arrow_tail: str | None = None, arrow_head: str | None = None, arrow_size: str = "med",
):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
    clear_shadow(conn)
    conn.line.color.rgb = rgb(color_hex)
    conn.line.width = Pt(width_pt)
    set_dash(conn.line, dash)
    set_arrow_ends(conn.line, tail=arrow_tail, head=arrow_head, size=arrow_size)
    return conn


def add_polyline(
    slide, pts: list[tuple[float, float]], color_hex: str = PALETTE["ink"],
    width_pt: float = 0.95, dash: str | None = None, arrow_end: str | None = "triangle", arrow_size: str = "med",
):
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        tail = arrow_end if i == len(pts) - 2 else None
        add_line(slide, x1, y1, x2, y2, color_hex, width_pt, dash, arrow_tail=tail, arrow_size=arrow_size)


# =============================================================================
# FIGURE 1: Blender 3D Narrow-Aisle Factory Scene + Native PPTX Live Race Swimlane
# Canvas: 520.05 x 180 bp (Option A)
# =============================================================================
def build_fig1():
    W, H = DOUBLE_COL_BP, 180.0
    prs, s = new_slide(W, H)

    # Panel titles
    add_text(s, 6, 3, 270, 13, [[
        ("(a) ", 9.5, True, False, PALETTE["ink"]),
        ("Physical floor & VDA 5050 narrow-aisle coupling", 9.0, True, False, PALETTE["ink"]),
    ]])
    add_text(s, 282, 3, 234, 13, [[
        ("(b) ", 9.5, True, False, PALETTE["ink"]),
        ("Concurrent repair vs. live fleet execution", 9.0, True, False, PALETTE["ink"]),
    ]])

    # --- Panel (a): Blender 3D Scene + Native PPTX Callouts ---
    add_rect(s, 6, 18, 268, 157, fill_hex="#FFFFFF", border_hex=PALETTE["border"], border_pt=0.65, radius=0.03)
    s.shapes.add_picture(str(FIG_DIR / "fig1a_scene_3d.png"), Pt(26), Pt(20), width=Pt(222), height=Pt(152.6))

    # Crisp shadow-free overlays around 3D scene perimeter
    add_box_text(s, 10, 22, 42, 13, [("Zone 2", 8.0, True, False, PALETTE["teal"])],
                 fill_hex=tint(PALETTE["teal"], 0.12), border_hex=PALETTE["teal"], border_pt=0.65, radius=0.22)
    add_box_text(s, 84, 23, 26, 13, [("~{u}_{2}", 8.0, True, False, PALETTE["ink"])],
                 fill_hex="#FFFFFF", border_hex=PALETTE["slate"], border_pt=0.65, radius=0.20)
    add_box_text(s, 140, 22, 54, 13, [("Yield pocket", 7.8, False, False, PALETTE["ochre"])],
                 fill_hex=tint(PALETTE["ochre"], 0.12), border_hex=PALETTE["ochre"], border_pt=0.65, radius=0.20)
    add_line(s, 160, 35, 148, 49, PALETTE["ochre"], 0.8, arrow_tail="triangle", arrow_size="sm")

    add_box_text(s, 226, 22, 44, 13, [("Zone 1", 8.0, True, False, PALETTE["steel"])],
                 fill_hex=tint(PALETTE["steel"], 0.12), border_hex=PALETTE["steel"], border_pt=0.65, radius=0.22)
    add_box_text(s, 212, 53, 58, 22, [
        [("~{u}_{1} Hub", 8.0, True, False, PALETTE["steel"])],
        [("Guarded gate", 7.8, False, False, PALETTE["ochre"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["steel"], border_pt=0.7, radius=0.14)
    add_line(s, 212, 64, 198, 76, PALETTE["steel"], 0.8, arrow_tail="triangle", arrow_size="sm")

    add_box_text(s, 10, 62, 26, 13, [("~{u}_{3}", 8.0, True, False, PALETTE["ink"])],
                 fill_hex="#FFFFFF", border_hex=PALETTE["slate"], border_pt=0.65, radius=0.20)
    add_line(s, 36, 68.5, 62, 75, PALETTE["slate"], 0.7)

    add_box_text(s, 10, 118, 66, 22, [
        [("Locked Base", 7.8, True, False, PALETTE["steel"])],
        [("2-cell doorway", 7.8, False, False, PALETTE["ochre"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["steel"], border_pt=0.7, radius=0.14)
    add_line(s, 76, 124, 106, 109, PALETTE["steel"], 0.8, arrow_tail="triangle", arrow_size="sm")

    add_box_text(s, 194, 126, 76, 22, [
        [("~{u}_{4} Outage (~{b}_{u4})", 7.8, True, False, PALETTE["crimson"])],
        [("Old horizon drop", 7.8, False, False, PALETTE["slate"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["crimson"], border_pt=0.7, radius=0.14)
    add_line(s, 194, 134, 180, 127, PALETTE["crimson"], 0.8, arrow_tail="triangle", arrow_size="sm")

    # Compact legend bar at bottom of Panel (a)
    add_rect(s, 10, 157, 260, 14.5, fill_hex=PALETTE["surface"], border_hex=PALETTE["border"], border_pt=0.55, radius=0.16)
    for lx, col, dsh, lbl in [
        (14,  PALETTE["steel"],   None,   "Base"),
        (54,  PALETTE["teal"],    "dash", "Redirect"),
        (108, PALETTE["purple"],  "dash", "Incumbent"),
        (174, PALETTE["ochre"],   None,   "Guard/Door"),
        (234, PALETTE["crimson"], "dash", "Old"),
    ]:
        add_line(s, lx, 164.2, lx + 11, 164.2, col, 1.8, dash=dsh)
        add_text(s, lx + 12, 158.2, 46, 12, [(lbl, 7.8, False, False, PALETTE["ink"])], margin_pt=0.3)

    # --- Panel (b): OSDI Parallel Coordinator / Executor Swimlane ---
    bx0, bx1 = 282.0, 514.0
    add_rect(s, bx0, 18, bx1 - bx0, 157, fill_hex="#FFFFFF", border_hex=PALETTE["border"], border_pt=0.65, radius=0.03)

    # Upper sub-block: Unprotected / Naive Commit
    add_text(s, bx0 + 6, 21, 222, 12, [[
        ("Unprotected / Naive Commit: ", 8.0, True, False, PALETTE["crimson"]),
        ("race or indefinite hold", 8.0, False, False, PALETTE["slate"]),
    ]])
    lx0, lx1 = bx0 + 44, bx1 - 7
    add_text(s, bx0 + 5, 36.5, 38, 12, [("Coord.", 7.8, True, False, PALETTE["ink"])])
    add_text(s, bx0 + 5, 61.5, 38, 12, [("Exec.", 7.8, True, False, PALETTE["ink"])])
    add_line(s, lx0, 42.5, lx1, 42.5, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_line(s, lx0, 67.5, lx1, 67.5, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")

    x_obs = lx0 + 7
    add_line(s, x_obs, 67.5, x_obs + 8, 42.5, PALETTE["steel"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_text(s, x_obs - 7, 70, 34, 11, [("Cut Ω_{t}", 7.8, False, False, PALETTE["steel"])])

    add_box_text(s, x_obs + 10, 35.5, 68, 14, [("Uncertified search", 7.8, False, False, PALETTE["ink"])],
                 fill_hex=tint(PALETTE["slate"], 0.16), border_hex=PALETTE["slate"], border_pt=0.65, radius=0.18, margin_pt=0.8)
    add_oval(s, x_obs + 54, 67.5, 3.2, PALETTE["crimson"], PALETTE["ink"], 0.6)
    add_text(s, x_obs + 28, 70.5, 62, 11, [("Old start (race)", 7.8, True, False, PALETTE["crimson"])])

    add_line(s, x_obs + 78, 42.5, x_obs + 88, 60.5, PALETTE["crimson"], 0.9, dash="dash", arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_obs + 80, 60.5, 88, 14, [("ACK drop → deadlock", 7.8, True, False, PALETTE["crimson"])],
                 fill_hex=tint(PALETTE["crimson"], 0.14), border_hex=PALETTE["crimson"], border_pt=0.75, radius=0.18, margin_pt=0.3)

    add_line(s, bx0 + 8, 86, bx1 - 8, 86, PALETTE["border"], 0.65, dash="sysDot")

    # Lower sub-block: CoGuard 2.0
    add_text(s, bx0 + 6, 89, 222, 12, [[
        ("CoGuard 2.0: ", 8.0, True, False, PALETTE["teal"]),
        ("certified window + bounded lease + suffix", 8.0, False, False, PALETTE["ink"]),
    ]])
    add_text(s, bx0 + 5, 113, 38, 12, [("Coord.", 7.8, True, False, PALETTE["ink"])])
    add_text(s, bx0 + 5, 138, 38, 12, [("Exec.", 7.8, True, False, PALETTE["ink"])])
    add_line(s, lx0, 119, lx1, 119, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_line(s, lx0, 144, lx1, 144, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")

    # Snapshot -> G + Burst inside tau_safe bracket
    add_line(s, x_obs, 144, x_obs + 8, 119, PALETTE["steel"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_obs + 9, 112, 46, 14, [("G + Burst", 7.8, True, False, PALETTE["teal"])],
                 fill_hex=tint(PALETTE["teal"], 0.16), border_hex=PALETTE["teal"], border_pt=0.75, radius=0.18, margin_pt=0.6)
    # Clean bracket strictly above G + Burst (y=107), label neatly above-right at y=100 (zero contact with Reconcile!)
    add_line(s, x_obs + 9, 108, x_obs + 55, 108, PALETTE["teal"], 0.85)
    add_line(s, x_obs + 9, 106, x_obs + 9, 110, PALETTE["teal"], 0.85)
    add_line(s, x_obs + 55, 106, x_obs + 55, 110, PALETTE["teal"], 0.85)
    add_text(s, x_obs + 58, 100.5, 62, 11, [("Thm. 4: < ~{τ}_{safe}", 7.8, False, False, PALETTE["teal"])])

    # Leased Acquire -> Lease bar -> Reconcile -> Atomic Commit
    add_line(s, x_obs + 57, 119, x_obs + 68, 137, PALETTE["ochre"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_obs + 68, 137, 68, 14, [("Lease ≤ ~{T}^{∗}+~{ε}_{clk}", 7.8, True, False, PALETTE["ochre"])],
                 fill_hex=tint(PALETTE["ochre"], 0.16), border_hex=PALETTE["ochre"], border_pt=0.75, radius=0.18, margin_pt=0.5)

    add_box_text(s, x_obs + 96, 112, 46, 14, [("Reconcile", 7.8, True, False, PALETTE["purple"])],
                 fill_hex=tint(PALETTE["purple"], 0.15), border_hex=PALETTE["purple"], border_pt=0.75, radius=0.18, margin_pt=0.5)
    add_line(s, x_obs + 98, 137, x_obs + 109, 126, PALETTE["purple"], 0.85, arrow_tail="triangle", arrow_size="sm")

    # Atomic commit dot cleanly inside right edge (x = x_obs + 148)
    add_line(s, x_obs + 142, 119, x_obs + 149, 140, PALETTE["steel"], 1.05, arrow_tail="triangle", arrow_size="sm")
    add_oval(s, x_obs + 150, 144, 3.3, PALETTE["steel"], PALETTE["ink"], 0.6)
    add_line(s, x_obs + 154, 144, lx1 - 6, 144, PALETTE["ochre"], 1.1, dash="dash")

    # Clean bottom summary line (single line, zero wrap, zero right-edge touch!)
    add_text(s, bx0 + 44, 152, 126, 11, [("Thms. 1–2, 4–5: bounded & fenced", 7.8, False, False, PALETTE["ink"])])
    add_text(s, bx0 + 165, 152, 62, 11, [("Atomic commit", 7.8, True, False, PALETTE["steel"])], align=PP_ALIGN.RIGHT)
    add_text(s, bx0 + 44, 162.5, 184, 11, [("Time (monotonic cut → install → commit / expiry)", 7.8, False, True, PALETTE["slate"])])

    out = FIG_DIR / "fig1_scenario_jsa.pptx"
    prs.save(out)
    print("BUILT Fig. 1 ->", pptx_to_pdf_and_png(out))


# =============================================================================
# FIGURE 2: OSDI Three-Column Cyber-Physical Runtime Architecture (Option B)
# Canvas: 520.05 x 195 bp
# =============================================================================
def build_fig2():
    W, H = DOUBLE_COL_BP, 195.0
    prs, s = new_slide(W, H)

    # Top title + clean flat device/process legend
    add_text(s, 6, 3, 275, 13, [("CoGuard 2.0 Cyber-Physical Runtime Architecture", 9.5, True, False, PALETTE["ink"])])
    add_rect(s, 304, 4.5, 14, 9, fill_hex=PALETTE["surface"], border_hex=PALETTE["ink"], border_pt=0.9, dash="dash", radius=0.16)
    add_text(s, 320, 3, 58, 12, [("OS Process", 7.8, False, False, PALETTE["ink"])])
    add_rect(s, 382, 4.5, 14, 9, fill_hex=tint(PALETTE["teal"], 0.14), border_hex=PALETTE["teal"], border_pt=0.8, radius=0.16)
    add_text(s, 398, 3, 46, 12, [("GPU 0", 7.8, False, False, PALETTE["teal"])])
    add_rect(s, 446, 4.5, 14, 9, fill_hex=tint(PALETTE["steel"], 0.10), border_hex=PALETTE["steel"], border_pt=0.8, radius=0.16)
    add_text(s, 462, 3, 54, 12, [("CPU / C++17", 7.8, False, False, PALETTE["steel"])])

    y_top, col_h = 18.0, 148.0

    # --- Plane 1 (x=6..129, w=123): Executor OS Process ---
    add_rect(s, 6, y_top, 123, col_h, fill_hex=PALETTE["surface"], border_hex=PALETTE["steel"], border_pt=0.95, dash="dash", radius=0.04)
    add_text(s, 10, y_top + 3, 115, 12, [("Plane 1 · Executor Process", 8.4, True, False, PALETTE["steel"])])

    add_box_text(s, 12, 33, 111, 46, [
        [("Public Cut Ω_{t}", 8.2, True, False, PALETTE["steel"])],
        [("Immutable prefix ~{S}_{started}", 7.7, False, False, PALETTE["ink"])],
        [("Tasks V, robots A, stations S", 7.7, False, False, PALETTE["ink"])],
        [("Outages ~{o}_{r} & release state", 7.7, False, False, PALETTE["slate"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["steel"], border_pt=0.85, radius=0.08, margin_pt=2.5)

    add_box_text(s, 12, 83, 111, 35, [
        [("Coupled 2D Space-Time", 8.2, True, False, PALETTE["ink"])],
        [("Windowed A* · 1/2-cell doors", 7.8, False, False, PALETTE["ink"])],
        [("VDA 5050 Base / Horizon", 7.8, False, False, PALETTE["teal"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["ink"], border_pt=0.75, radius=0.08)

    add_box_text(s, 12, 122, 111, 38, [
        [("Causal Telemetry & Clock", 8.0, True, False, PALETTE["ochre"])],
        [("Loss p̂_{drop}, traffic κ̂_{traf}", 7.8, False, False, PALETTE["ink"])],
        [("Shared monotonic clock", 7.8, False, False, PALETTE["slate"])],
    ], fill_hex=tint(PALETTE["ochre"], 0.09), border_hex=PALETTE["ochre"], border_pt=0.75, radius=0.08)

    # --- Plane 2 (x=147..363, w=216): Coordinator OS Process ---
    add_rect(s, 147, y_top, 216, col_h, fill_hex=PALETTE["surface"], border_hex=PALETTE["teal"], border_pt=0.95, dash="dash", radius=0.04)
    add_text(s, 152, y_top + 3, 206, 12, [("Plane 2 · Coordinator Process (CPU + GPU 0)", 8.4, True, False, PALETTE["teal"])])

    add_box_text(s, 153, 35, 204, 29, [
        [("Feature Indexing & Disjoint Spatial Zoning (CPU)", 8.0, True, False, PALETTE["steel"])],
        [("Single graph or ~{Z} zones (idle borrowing) · 19/14/10/13/9-d", 7.8, False, False, PALETTE["ink"])],
    ], fill_hex=tint(PALETTE["steel"], 0.09), border_hex=PALETTE["steel"], border_pt=0.8, radius=0.09)

    add_rect(s, 153, 70, 204, 44, fill_hex=tint(PALETTE["teal"], 0.13), border_hex=PALETTE["teal"], border_pt=0.9, radius=0.07)
    add_text(s, 157, 72, 196, 11.5, [("Batched HGATRepairNetV2 · 69,833 params (GPU 0)", 8.0, True, False, PALETTE["teal"])])
    for zi, zlbl in enumerate(["Zone 1", "Zone 2", "...", "Zone ~{Z}"]):
        zx = 158 + zi * 48.5
        fill_z = "#FFFFFF" if zlbl != "..." else tint(PALETTE["teal"], 0.05)
        bdr_z = PALETTE["teal"] if zlbl != "..." else PALETTE["border"]
        add_box_text(s, zx, 85.5, 43.5, 13.5, [(zlbl, 7.8, zlbl != "...", False, PALETTE["ink"])],
                     fill_hex=fill_z, border_hex=bdr_z, border_pt=0.65, radius=0.16)
    add_text(s, 157, 101.5, 196, 11, [("2 layers · 4 heads · ~{d} = 64 · 1 pass (26.6 MiB @ 1kR)", 7.8, False, False, PALETTE["ink"])])

    add_box_text(s, 153, 120, 99, 40, [
        [("Decoder & Anytime", 8.0, True, False, PALETTE["steel"])],
        [("Greedy G + C++17 burst", 7.8, False, False, PALETTE["ink"])],
        [("2.2 ms P50 (S+Any)", 7.8, True, False, PALETTE["teal"])],
    ], fill_hex=tint(PALETTE["steel"], 0.09), border_hex=PALETTE["steel"], border_pt=0.8, radius=0.08)

    add_box_text(s, 258, 120, 99, 40, [
        [("Lease & Guard Head", 8.0, True, False, PALETTE["ochre"])],
        [("{opt, surg-1, full} + ~{T}^{∗}", 7.8, False, False, PALETTE["ink"])],
        [("Thm. 5 Newsvendor", 7.8, True, False, PALETTE["ochre"])],
    ], fill_hex=tint(PALETTE["ochre"], 0.11), border_hex=PALETTE["ochre"], border_pt=0.8, radius=0.08)

    add_line(s, 255, 64, 255, 70, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_line(s, 202.5, 114, 202.5, 120, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")
    add_line(s, 252, 140, 258, 140, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")

    # --- Plane 3 (x=377..514, w=137): Symbolic Safety & Authority ---
    add_rect(s, 377, y_top, 137, col_h, fill_hex=PALETTE["surface"], border_hex=PALETTE["purple"], border_pt=0.95, radius=0.04)
    add_text(s, 381, y_top + 3, 129, 12, [("Plane 3 · Safety & Authority", 8.4, True, False, PALETTE["purple"])])

    add_box_text(s, 383, 35, 125, 36, [
        [("Freeze Frontier R(~{B},Ω_{t},~{h})", 8.0, True, False, PALETTE["purple"])],
        [("Outage max(~{b}^{arr}_{ri}, ~{o}_{r})", 7.8, False, False, PALETTE["ink"])],
        [("Cross-zone cover (Thms. 1, 6)", 7.8, False, False, PALETTE["slate"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["purple"], border_pt=0.85, radius=0.08)

    add_box_text(s, 383, 77, 125, 38, [
        [("Global C++17 Reconcile", 8.0, True, False, PALETTE["purple"])],
        [("O(|V|+|E|+|A|+|S|) prefix", 7.6, False, False, PALETTE["ink"])],
        [("2.18 ms P50 at 4k tasks", 7.8, True, False, PALETTE["teal"])],
    ], fill_hex=tint(PALETTE["purple"], 0.11), border_hex=PALETTE["purple"], border_pt=0.85, radius=0.08)

    add_box_text(s, 383, 121, 125, 39, [
        [("Serial Admission Authority", 8.0, True, False, PALETTE["steel"])],
        [("Fenced lease + epoch check", 7.8, False, False, PALETTE["ink"])],
        [("Sole atomic publish / start", 7.8, True, False, PALETTE["steel"])],
    ], fill_hex=tint(PALETTE["steel"], 0.14), border_hex=PALETTE["steel"], border_pt=1.0, radius=0.08)

    add_line(s, 445.5, 71, 445.5, 77, PALETTE["purple"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_line(s, 445.5, 115, 445.5, 121, PALETTE["purple"], 0.95, arrow_tail="triangle", arrow_size="sm")

    # Cross-plane handoffs (clean gap between x=129..147 for IPC!)
    add_line(s, 123, 52, 153, 52, PALETTE["steel"], 1.2, arrow_tail="triangle", arrow_size="med")
    add_text(s, 128, 39.5, 20, 11, [("IPC", 7.8, True, False, PALETTE["steel"])], align=PP_ALIGN.CENTER, margin_pt=0)

    add_polyline(s, [(357, 140), (370, 140), (370, 53), (383, 53)], PALETTE["teal"], 1.15, dash="dash", arrow_end="triangle", arrow_size="med")

    # Clean single-line bottom feedback return
    add_polyline(s, [(445.5, 160), (445.5, 181), (67.5, 181), (67.5, 160)], PALETTE["steel"], 1.15, arrow_end="triangle", arrow_size="med")
    add_box_text(s, 126, 173, 264, 16, [
        [("Published plan ~{B}_{rec}, VDA 5050 redirect, ACK & traffic receipts → Ω_{t'}", 7.8, False, False, PALETTE["ink"])]
    ], fill_hex="#FFFFFF", border_hex=PALETTE["steel"], border_pt=0.7, radius=0.25, margin_pt=0.8)

    out = FIG_DIR / "fig2_architecture_jsa.pptx"
    prs.save(out)
    print("BUILT Fig. 2 ->", pptx_to_pdf_and_png(out))


# =============================================================================
# FIGURE 3: OSDI Bounded-Lease Swimlane + Dedicated Anytime State Machine (Option B)
# Canvas: 520.05 x 175 bp
# =============================================================================
def build_fig3():
    W, H = DOUBLE_COL_BP, 175.0
    prs, s = new_slide(W, H)

    add_text(s, 6, 3, 290, 13, [[
        ("(a) ", 9.5, True, False, PALETTE["ink"]),
        ("Skew-aware bounded-lease transaction (Thm. 5)", 9.0, True, False, PALETTE["ink"]),
    ]])
    add_text(s, 304, 3, 212, 13, [[
        ("(b) ", 9.5, True, False, PALETTE["ink"]),
        ("Clock-certified anytime search (Thm. 4)", 9.0, True, False, PALETTE["ink"]),
    ]])

    # --- Panel (a): Left 57% (x=6..296, y=18..170) ---
    ax0, ax1 = 6.0, 296.0
    add_rect(s, ax0, 18, ax1 - ax0, 152, fill_hex="#FFFFFF", border_hex=PALETTE["border"], border_pt=0.65, radius=0.03)

    lane_x0, lane_x1 = ax0 + 52, ax1 - 7
    for ly, lbl, col in [(44, "Coord.", PALETTE["teal"]), (88, "Guards ~{L}", PALETTE["ochre"]), (130, "Authority", PALETTE["steel"])]:
        add_box_text(s, ax0 + 5, ly - 8.5, 45, 17, [(lbl, 8.0, True, False, col)],
                     fill_hex=tint(col, 0.09), border_hex=col, border_pt=0.7, radius=0.18)
        add_line(s, lane_x0, ly, lane_x1, ly, PALETTE["ink"], 0.9, arrow_tail="triangle", arrow_size="sm")

    x0 = lane_x0 + 6
    add_box_text(s, x0, 34, 40, 20, [
        [("Select ~{k}", 7.8, True, False, PALETTE["teal"])],
        [("opt/s1/full", 7.8, False, False, PALETTE["slate"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["teal"], border_pt=0.75, radius=0.14, margin_pt=0.6)

    # k=0 bypass
    add_polyline(s, [(x0 + 18, 54), (x0 + 18, 122), (lane_x0 + 118, 122)], PALETTE["teal"], 0.9, dash="dash", arrow_end="triangle", arrow_size="sm")
    add_text(s, x0 + 21, 110, 56, 11, [("~{k}=0 bypass", 7.8, False, True, PALETTE["teal"])])

    # ACQUIRE & ACK
    x_acq = x0 + 40
    add_line(s, x_acq, 44, x_acq + 14, 80.5, PALETTE["ochre"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_text(s, x_acq - 23, 57, 36, 11, [("ACQ(~{T}^{∗})", 7.8, True, False, PALETTE["ochre"])])

    add_box_text(s, x_acq + 14, 80.5, 114, 15, [("Non-renewable lease ≤ ~{T}^{∗}+~{ε}_{clk}", 7.8, True, False, PALETTE["ochre"])],
                 fill_hex=tint(PALETTE["ochre"], 0.15), border_hex=PALETTE["ochre"], border_pt=0.8, radius=0.16, margin_pt=0.5)

    add_line(s, x_acq + 34, 80.5, x_acq + 48, 44, PALETTE["ochre"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_text(s, x_acq + 44, 57, 26, 11, [("ACK", 7.8, False, False, PALETTE["ochre"])])

    # Reconcile -> Commit ✓
    x_val = lane_x0 + 118
    add_line(s, x_val + 4, 44, x_val + 14, 120, PALETTE["purple"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_val, 120, 50, 20, [
        [("Reconcile", 7.8, True, False, PALETTE["purple"])],
        [("~{t} < ~{E}−~{ε}_{clk}", 7.8, False, False, PALETTE["ink"])],
    ], fill_hex=tint(PALETTE["purple"], 0.13), border_hex=PALETTE["purple"], border_pt=0.8, radius=0.14, margin_pt=0.6)

    add_line(s, x_val + 50, 130, x_val + 61, 130, PALETTE["steel"], 1.15, arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_val + 61, 122, 46, 16, [("Commit ✓", 7.8, True, False, PALETTE["steel"])],
                 fill_hex=tint(PALETTE["steel"], 0.14), border_hex=PALETTE["steel"], border_pt=0.8, radius=0.18, margin_pt=0.4)

    # Auto-free ✗ alternative outcome branch (single line, cleanly above expiry arrow)
    add_line(s, x_acq + 128, 88, lane_x1 - 4, 88, PALETTE["crimson"], 1.05, dash="dash", arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, x_val + 51, 68, 56, 15, [("Or auto-free ✗", 7.8, True, False, PALETTE["crimson"])],
                 fill_hex=tint(PALETTE["crimson"], 0.13), border_hex=PALETTE["crimson"], border_pt=0.75, radius=0.18, margin_pt=0.3)

    # Single-line Newsvendor equation strip at bottom of Panel (a)
    add_box_text(s, ax0 + 6, 149, ax1 - ax0 - 12, 17, [[
        ("Newsvendor: ", 7.8, True, False, PALETTE["ink"]),
        ("~{T}^{∗}_{lease}=~{T}_{floor}(~{k})+~{H}·~{s}/[~{s}+~{λ}(1−~{s})],  ~{s}=(1−p̂_{drop})^{k+3}", 7.8, False, False, PALETTE["steel"]),
    ]], fill_hex=PALETTE["surface"], border_hex=PALETTE["border"], border_pt=0.6, radius=0.18, margin_pt=0.5)

    # --- Panel (b): Right 43% (x=304..514, y=18..170) — Zero-Crossing 4-State Anytime FSM ---
    bx0, bx1 = 304.0, 514.0
    add_rect(s, bx0, 18, bx1 - bx0, 152, fill_hex="#FFFFFF", border_hex=PALETTE["border"], border_pt=0.65, radius=0.03)

    # State 1 (top-left, y=25..52)
    add_box_text(s, bx0 + 9, 25, 90, 27, [
        [("1. Greedy Proposal ~{G}", 8.0, True, False, PALETTE["steel"])],
        [("Compute ~{C}(~{G}) & ~{τ}_{safe}", 7.8, False, False, PALETTE["ink"])],
    ], fill_hex=tint(PALETTE["steel"], 0.11), border_hex=PALETTE["steel"], border_pt=0.85, radius=0.14)

    # Gate (top-right, y=23..51)
    add_box_text(s, bx0 + 109, 23, 94, 28, [
        [("Entry Gate (Thm. 4)", 7.9, True, False, PALETTE["teal"])],
        [("~{C}(~{G})≠∅ & ~{τ}_{safe} > 5.5 ms ?", 7.5, True, False, PALETTE["ink"])],
    ], fill_hex=tint(PALETTE["teal"], 0.13), border_hex=PALETTE["teal"], border_pt=0.9, radius=0.22)

    add_line(s, bx0 + 99, 37, bx0 + 109, 37, PALETTE["ink"], 0.95, arrow_tail="triangle", arrow_size="sm")

    # Clean non-crossing route for "No (tight/∅)" exiting bottom-left of Clock Gate
    add_polyline(s, [(bx0 + 126, 51), (bx0 + 126, 59), (bx0 + 50, 59), (bx0 + 50, 74)], PALETTE["ochre"], 0.95, arrow_end="triangle", arrow_size="sm")
    add_text(s, bx0 + 53, 59.5, 58, 11, [("No (tight/∅)", 7.6, True, False, PALETTE["ochre"])])

    # "Yes" straight down from Clock Gate
    add_line(s, bx0 + 162, 51, bx0 + 162, 69, PALETTE["teal"], 1.0, arrow_tail="triangle", arrow_size="sm")
    add_text(s, bx0 + 165, 53.5, 34, 11, [("Yes", 7.6, True, False, PALETTE["teal"])])

    # State 3 (mid-left, y=74..108) — skips burst & burst-certificate logging
    add_box_text(s, bx0 + 9, 74, 82, 34, [
        [("3. Keep Proposal ~{G}", 7.8, True, False, PALETTE["steel"])],
        [("Zero search lag", 7.6, False, False, PALETTE["slate"])],
        [("No burst cert. logged", 7.5, False, True, PALETTE["slate"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["steel"], border_pt=0.8, radius=0.14)

    # State 2 (mid-right, y=69..99)
    add_box_text(s, bx0 + 101, 69, 104, 30, [
        [("2. C++17 Burst (~{S})", 7.8, True, False, PALETTE["teal"])],
        [("5 neigh. · select > 2 ms", 7.6, False, False, PALETTE["ink"])],
    ], fill_hex="#FFFFFF", border_hex=PALETTE["teal"], border_pt=0.85, dash="dash", radius=0.12)

    # State 4a (Yes-only certificate box, y=106..129)
    add_line(s, bx0 + 153, 99, bx0 + 153, 106, PALETTE["teal"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_box_text(s, bx0 + 101, 106, 104, 23, [
        [("4. Log Burst Certificate", 7.7, True, False, PALETTE["purple"])],
        [("~{t}_{end} < dead. on ~{C}(~{G})∪~{C}(~{B}^{∗})", 7.4, False, False, PALETTE["ink"])],
    ], fill_hex=tint(PALETTE["purple"], 0.11), border_hex=PALETTE["purple"], border_pt=0.85, radius=0.14)

    # Common handoff strip at bottom (y=136..151)
    add_box_text(s, bx0 + 12, 136, 186, 15, [
        [("Forward ~{B}^{∗} to Lease Admission (Panel a)", 7.8, True, False, PALETTE["steel"])],
    ], fill_hex=tint(PALETTE["steel"], 0.10), border_hex=PALETTE["steel"], border_pt=0.8, radius=0.18, margin_pt=0.4)

    add_line(s, bx0 + 50, 108, bx0 + 50, 136, PALETTE["steel"], 0.95, arrow_tail="triangle", arrow_size="sm")
    add_line(s, bx0 + 153, 129, bx0 + 153, 136, PALETTE["purple"], 0.95, arrow_tail="triangle", arrow_size="sm")

    # Crisp single-line bottom caption inside Panel (b)
    add_text(s, bx0 + 6, 154, 198, 13, [
        [("55/55 entered bursts certified (0 in-burst races; min +2.95 ms).", 7.6, False, True, PALETTE["slate"])]
    ], align=PP_ALIGN.CENTER, margin_pt=0.4)

    out = FIG_DIR / "fig3_protocol_jsa.pptx"
    prs.save(out)
    print("BUILT Fig. 3 ->", pptx_to_pdf_and_png(out))


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
