"""Helpers for native PowerPoint primitives and publication export."""

from __future__ import annotations

import re
from pathlib import Path

from coguard_jsa_style import (
    PALETTE,
    TEXT_FAMILY,
    hex_to_rgb_tuple,
)
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

FIG_DIR = Path(__file__).resolve().parent


def rgb(hex_col: str) -> RGBColor:
    return RGBColor(*hex_to_rgb_tuple(hex_col))


def clear_shadow(shape):
    """Explicitly attach empty <a:effectLst/> so LibreOffice renders flat, shadow-free publication shapes."""
    shape.shadow.inherit = False
    for ref in shape._element.xpath(".//a:effectRef"):
        ref.set("idx", "0")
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
    x: float,
    y: float,
    w: float,
    h: float,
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


def add_oval(
    slide,
    cx: float,
    cy: float,
    r: float,
    fill_hex: str,
    border_hex: str | None = None,
    border_pt: float = 0.7,
):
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
            run_sz = (
                sz  # LibreOffice scales baseline sub/sup visually cleanly when set via baseline
            )
            # Keep single-letter index subscripts italic, descriptive multi-letter upright
            if len(content) == 1 and content.isalpha() or content in ("ri", "t'"):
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
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.04,
    margin_pt: float = 1.0,
):
    tb = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    _populate_tf(tb.text_frame, lines, align, valign, line_spacing, margin_pt)
    return tb


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color_hex: str = PALETTE["ink"],
    width_pt: float = 0.95,
    dash: str | None = None,
    arrow_tail: str | None = None,
    arrow_head: str | None = None,
    arrow_size: str = "med",
):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
    clear_shadow(conn)
    conn.line.color.rgb = rgb(color_hex)
    conn.line.width = Pt(width_pt)
    set_dash(conn.line, dash)
    set_arrow_ends(conn.line, tail=arrow_tail, head=arrow_head, size=arrow_size)
    return conn
