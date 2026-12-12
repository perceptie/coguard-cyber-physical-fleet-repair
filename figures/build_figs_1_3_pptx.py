"""Build editable comparison, architecture and protocol figures."""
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
    for ref in shape._element.xpath(".//a:effectRef"):
        ref.set("idx","0")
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


# The three figures follow comparison, process-boundary and sequence diagrams.
# Coordinates are points on the printed page. Only the factory rendering is raster.
INK, BLUE, GREEN, RED, GREY, LINE = [PALETTE[k] for k in
    ("ink","steel","teal","crimson","slate","border")]
WHITE = "#FFFFFF"

class Drawing:
    def __init__(self,h):
        self.prs,self.s=new_slide(520,h)
        self.links=[]
        self.ports={}
    def t(self,x,y,w,title,sz=8.6,c=INK,b=False,left=False,h=13):
        return add_text(self.s,x,y,w,h,[(title,sz+.2,b,False,c)],
                        PP_ALIGN.LEFT if left else PP_ALIGN.CENTER,MSO_ANCHOR.MIDDLE,1,0)
    def line(self,x,y,x1,y1,c=GREY,width=.85,arrow=False,dash=False):
        connector = add_line(self.s,x,y,x1,y1,c,width,"dash" if dash else None,
                             "triangle" if arrow else None)
        if arrow:
            self.links.append((connector,(x,y),(x1,y1)))
    def rect(self,x,y,w,h,fill=WHITE,c=None,weight=.7,dash=False):
        return add_rect(self.s,x,y,w,h,fill,c,weight,"dash" if dash else None,False)
    def node(self,x,y,w,label,desc,c=INK,h=34):
        box = self.rect(x,y,w,h,tint(c,.065),c)
        for port,point in enumerate([(x+w/2,y),(x,y+h/2),(x+w/2,y+h),(x+w,y+h/2)]):
            self.ports[point]=box,port
        self.t(x,y+4,w,label,9.1,c,True)
        self.t(x,y+17,w,desc,8.1)
    def save(self,name):
        # Bind the diagram arrows to their module ports in PowerPoint.
        for connector,start,end in self.links:
            if start in self.ports:
                connector.begin_connect(*self.ports[start])
            if end in self.ports:
                connector.end_connect(*self.ports[end])
        f=FIG_DIR/(name+".pptx")
        self.prs.core_properties.author="CoGuard"
        self.prs.core_properties.title=name
        # Explicitly remove theme effects as well as per-object shadows.
        from lxml import etree
        for part in self.prs.part.package.iter_parts():
            if part.partname.startswith("/ppt/theme/") and part.partname.endswith(".xml"):
                root=etree.fromstring(part.blob)
                for effect in root.findall(".//{*}effectLst"):
                    effect.clear()
                part.blob=etree.tostring(root,encoding="utf-8",xml_declaration=True)
        self.prs.save(f)
        pptx_to_pdf_and_png(f)

def scene():
    d=Drawing(160)
    d.t(1,0,175,"(a)  Two changes to one plan",10.1,INK,True,True)
    d.s.shapes.add_picture(str(FIG_DIR/"fig1a_scene_3d.png"),Pt(0),Pt(8),width=Pt(164))
    d.t(2,16,76,"Remote cell",8.7,BLUE,True,True)
    d.line(60,23,122,36,BLUE,.7)
    d.t(125,106,42,"Hub",8.7,RED,True)
    d.line(145,105,136,93,RED,.7)
    d.t(1,129,166,"Hub    Promote the urgent job",8.3,GREEN,True,True)
    d.t(1,143,166,"Remote    Reassign a later job",8.3,BLUE,True,True)
    d.line(172,3,172,156,LINE)
    d.t(180,0,338,"(b)  Which work must wait for the repair?",10.1,INK,True,True)
    for x,name in [(294,"Observe"),(380,"Commit"),(471,"Remote bound")]:
        d.t(x-37,15,74,name,8.2,GREY)
        d.line(x,29,x,157,GREY,.65,False,True)
    def bar(x,y,end,label,c,hollow=False):
        box=d.rect(x,y,end-x,15,tint(c,.10) if hollow else c,c,.65)
        d.ports[(end,y+7.5)]=box,3
        d.t(x,y,end-x,label,8.1,c if hollow else WHITE,True,h=15)
    for i,mode in enumerate(["No guard","Full cover","Frontier"]):
        y=34+i*44
        d.t(179,y+9,68,mode,9,GREEN if i==2 else INK,True,True)
        for dy,name in [(0,"Hub"),(18,"Remote")]:
            d.t(243,y+dy,44,name,8.1,GREY)
            d.line(294,y+dy+7.5,518,y+dy+7.5,LINE,.65)
        if i==0:
            bar(315,y,452,"Long job starts first",RED)
            bar(454,y,514,"Urgent",GREEN)
        else:
            bar(302,y,380,"Hold",RED,True)
            bar(380,y,440,"Urgent",GREEN)
            bar(442,y,506,"Long job",RED)
            d.line(506,y+7.5,518,y+7.5,RED,2,True)
        if i==1:
            bar(302,y+18,380,"Hold",RED,True)
            bar(380,y+18,461,"Other work",BLUE)
        else:
            bar(309,y+18,390,"Other work",BLUE)
        if i<2: d.line(180,y+38,517,y+38,LINE,.45)
    d.save("fig1_scenario_jsa")

def architecture():
    d=Drawing(171)
    d.rect(1,3,227,165,WHITE,GREY,.8,True)
    d.rect(294,3,225,165,WHITE,GREY,.8,True)
    d.t(8,7,207,"Coordinator    /    proposal plane",10,GREEN,True,True)
    d.t(301,7,210,"Executor    /    execution plane",10,BLUE,True,True)
    d.node(10,33,89,"Encode","Zones or full graph",GREEN)
    d.node(122,33,97,"Decode","Teams and priorities",GREEN)
    d.line(99,50,122,50,GREEN,1.1,True)
    d.node(303,33,89,"Public cut","Plan, starts, poses",BLUE)
    d.node(411,33,99,"Dispatch","Travel and service",BLUE)
    d.line(411,50,392,50,BLUE,1.1,True)
    d.line(304,39,228,39,BLUE,1.0)
    d.t(228,24,66,"Snapshot",8.3,BLUE,True)
    d.line(228,39,223,39,BLUE)
    d.line(223,39,223,26,BLUE)
    d.line(223,26,54.5,26,BLUE)
    d.line(54.5,26,54.5,33,BLUE,.85,True)
    d.line(170.5,67,170,80,GREEN,.95,True)
    d.t(9,72,100,"CPU or GPU batch",8.2,GREY,False,True)
    d.t(9,85,103,"Optional C++ search",8.2,GREY,False,True)
    candidate=d.rect(122,80,97,18,tint(GREEN,.06),GREEN)
    d.ports[170,80]=candidate,0
    d.ports[170,98]=candidate,2
    d.t(122,80,97,"Candidate B",8.9,GREEN,True,h=18)
    d.rect(5,107,510,56,"#EFF3F7")
    d.t(10,110,110,"Admission plane",9,INK,True,True)
    d.t(10,126,110,"Shared rules, one",8.2,GREY,False,True)
    d.t(10,138,110,"publication point",8.2,GREY,False,True)
    d.node(122,118,97,"Select guards","Old resource edges",GREEN)
    d.line(170,98,170.5,118,GREEN,.95,True)
    d.line(219,135,303,135,GREEN,1.2,True)
    d.t(224,116,72,"INSTALL",8.5,GREEN,True)
    d.t(222,138,76,"Proposal + guards",8,GREY)
    d.node(303,118,89,"Reconcile","All zones, live cut",BLUE)
    d.line(392,135,411,135,INK,1,True)
    d.node(411,118,99,"Commit","Check and publish",INK)
    d.line(460.5,118,460.5,67,BLUE,1.1,True)
    d.t(301,79,140,"Serialize starts and commits",8.7,BLUE,True)
    d.t(300,92,142,"Check epoch, gates and arrivals",8.1,GREY)
    d.t(231,69,60,"IPC",9,GREY,True)
    d.save("fig2_architecture_jsa")

def protocol():
    d=Drawing(160)
    d.t(1,0,518,"(a)  A start before coverage leaves a smaller repair",10.1,INK,True,True)
    for x,name in [(106,"Observe"),(194,"Acquire"),(287,"Prepare"),(397,"Commit"),(482,"Cutoff")]:
        d.line(x,30,x,102 if x==194 else 34,GREY,.55,False,True)
        d.t(x-34,15,68,name,8.4,INK if x<482 else RED,True)
    for y,title in [(43,"Hub job"),(66,"Selected"),(90,"Participants")]:
        d.t(1,y-7,81,title,8.6,INK,True,True)
        d.line(75,y,516,y,LINE,.8,True)
    def span(x,y,end,s,c):
        d.rect(x,y-8,end-x,16,tint(c,.1),c)
        d.t(x,y-8,end-x,s,8.4,c,True,h=16)
    span(141,43,265,"Long job in service",BLUE)
    span(194,66,423,"Selected hold   /   no new starts on this resource",GREEN)
    span(287,90,423,"Remote suffix fenced",GREEN)
    d.t(85,49,108,"No coverage yet",8.1,RED)
    d.rect(268,36,183,13,WHITE)
    d.t(265,35,101,"Restore history",8.2,BLUE,True)
    d.t(362,35,100,"Recheck suffix",8.2,BLUE,True)
    d.line(287,51,287,55,BLUE,.85,True)
    d.line(397,51,397,55,BLUE,.85,True)
    d.t(424,76,48,"Release",8.2,GREY)
    d.line(482,29,482,102,RED,.8,False,True)
    d.line(1,104,518,104,LINE,.65)
    d.t(1,107,514,"(b)  A lost acknowledgment leaves no new plan",10.1,INK,True,True)
    d.t(1,135,84,"One hold",8.6,INK,True,True)
    d.line(75,142,516,142,LINE,.85,True)
    span(194,142,490,"",RED)
    d.t(195,133,91,"Acquire",8.2,RED,True,h=17)
    d.t(286,133,140,"No commit",8.2,RED,True,h=17)
    d.t(408,133,80,"Expire",8.2,RED,True,h=17)
    d.t(207,119,158,"PREPARE_ACK lost",8.2,RED)
    d.line(283,139,291,146,RED,1.6)
    d.line(291,139,283,146,RED,1.6)
    d.save("fig3_protocol_jsa")

if __name__=="__main__":
    scene()
    architecture()
    protocol()
