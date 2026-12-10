"""Unified Elsevier JSA visual identity, PPTX/LibreOffice & Matplotlib exporters."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

# Native elsarticle [final,5p,times,twocolumn] geometry measured directly from TeX Live 2026
DOUBLE_COL_PT = 522.0
SINGLE_COL_PT = 252.0
DOUBLE_COL_IN = 7.222914
SINGLE_COL_IN = 3.486924
DOUBLE_COL_BP = 520.049813
SINGLE_COL_BP = 251.058531
MIN_FONT_PT = 7.8

TEXT_FAMILY = "Times New Roman"
MATH_FAMILY = "STIXGeneral"

# Approved unified JSA palette across Blender 3D, Native PPTX, and Matplotlib
PALETTE = {
    "steel": "#2B5B84",     # Published / Authoritative Execution / CoGuard-2-G / Locked Base
    "teal": "#1F7A6E",      # Candidate / Search / CoGuard-2-S / Anytime / Redirected Horizon
    "ochre": "#B87A28",     # Lease / Waiting / Time Bounds / Fixed-Lease / Doorways
    "crimson": "#B03A2E",   # Packet Loss / Expiry / Deadlock / Conflict / Negative Margin
    "purple": "#6B5B8A",    # Global Verification / Cross-Zone / ATC-Rec & LNS-Rec
    "ink": "#1F2933",       # Primary text / axes
    "slate": "#5C6773",     # Secondary labels / baselines
    "surface": "#F3F5F7",   # Subtle panel / container background
    "border": "#D4DBE2",    # Borders / dotted grids
    "white": "#FFFFFF",
}

def hex_to_rgb_tuple(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def tint(hex_str: str, strength: float) -> str:
    r, g, b = hex_to_rgb_tuple(hex_str)
    return "#{:02X}{:02X}{:02X}".format(
        round(255 + (r - 255) * strength),
        round(255 + (g - 255) * strength),
        round(255 + (b - 255) * strength),
    )

METHOD_STYLES = {
    "CoGuard-2-G":      dict(color=PALETTE["steel"],   marker="o", ls="-",  hatch=""),
    "CoGuard-2-S":      dict(color=PALETTE["teal"],    marker="s", ls="-",  hatch="//"),
    "CoGuard-2-Anytime":dict(color=PALETTE["teal"],    marker="^", ls="--", hatch="oo"),
    "CoGuard-2-Zone-G": dict(color=PALETTE["steel"],   marker="D", ls="-",  hatch=""),
    "CoGuard-2-Zone-S": dict(color=PALETTE["teal"],    marker="D", ls="--", hatch="//"),
    "CoGuard-2-Full":   dict(color=PALETTE["teal"],    marker="o", ls="-",  hatch="//"),
    "CoGuard-2-NoRedir":dict(color=PALETTE["steel"],   marker="s", ls="--", hatch=""),
    "Lease-Opt":        dict(color=PALETTE["teal"],    marker="o", ls="-",  hatch=""),
    "Lease-Adapt":      dict(color=PALETTE["steel"],   marker="D", ls="-",  hatch=""),
    "Fixed 1.5m":       dict(color=PALETTE["slate"],   marker="^", ls="--", hatch=""),
    "Fixed 2.5m":       dict(color=PALETTE["purple"],  marker="s", ls="-.", hatch=""),
    "Fixed 4.0m":       dict(color=PALETTE["ochre"],   marker="p", ls=":",  hatch=""),
    "Naive-Unbounded":  dict(color=PALETTE["crimson"], marker="X", ls="-.", hatch="xx"),
    "ATC-Rec":          dict(color=PALETTE["purple"],  marker="h", ls="-.", hatch=".."),
    "LNS-Rec":          dict(color=PALETTE["purple"],  marker="*", ls=":",  hatch="**"),
    "Greedy-Rec":       dict(color=PALETTE["slate"],   marker="v", ls="-",  hatch="--"),
    "Rollout-MPC":      dict(color=PALETTE["ink"],     marker="<", ls="--", hatch="\\\\"),
    "Static-D":         dict(color=PALETTE["crimson"], marker="P", ls=":",  hatch="xx"),
    "OCC-Retry":        dict(color=PALETTE["ink"],     marker="X", ls="--", hatch="++"),
    "RESCUE-Pause":     dict(color=PALETTE["ochre"],   marker="s", ls="--", hatch="//"),
    "Direct-Atomic":    dict(color=PALETTE["ink"],     marker=">", ls="-.", hatch="||"),
    "No-Update":        dict(color=PALETTE["slate"],   marker="o", ls=":",  hatch=".."),
}


def apply_jsa_matplotlib_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": TEXT_FAMILY,
        "font.serif": [TEXT_FAMILY],
        "font.size": 8.5,
        "mathtext.fontset": "stix",
        "mathtext.default": "it",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": PALETTE["border"],
        "grid.linewidth": 0.40,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.4,
        "hatch.linewidth": 0.50,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    })


def pptx_to_pdf_and_png(pptx_path: Path, pdf_path: Path | None = None, png_path: Path | None = None, dpi: int = 300):
    """Export a single-slide native PPTX via LibreOffice headless to vector PDF and 300 dpi PNG."""
    pptx_path = Path(pptx_path).resolve()
    pdf_path = Path(pdf_path).resolve() if pdf_path else pptx_path.with_suffix(".pdf")
    png_path = Path(png_path).resolve() if png_path else pptx_path.with_suffix(".png")

    with tempfile.TemporaryDirectory(prefix="lo-export-") as tmpdir:
        tmp = Path(tmpdir)
        profile = tmp / "lo_profile"
        cmd = [
            "/opt/homebrew/bin/soffice",
            f"-env:UserInstallation=file://{profile}",
            "--headless",
            "--nologo",
            "--nofirststartwizard",
            "--convert-to", "pdf",
            "--outdir", str(tmp),
            str(pptx_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        gen_pdf = tmp / (pptx_path.stem + ".pdf")
        if not gen_pdf.exists():
            raise RuntimeError(f"LibreOffice failed to generate PDF for {pptx_path}")
        os.replace(gen_pdf, pdf_path)

        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
            check=True,
        )
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    dims = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    return dims


def save_mpl_pdf_and_png(fig, pdf_path: Path, png_path: Path | None = None, dpi: int = 300):
    """Save Matplotlib figure at exact fixed physical size (NO bbox_inches='tight') and rasterize."""
    pdf_path = Path(pdf_path).resolve()
    png_path = Path(png_path).resolve() if png_path else pdf_path.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", facecolor="white")
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
        check=True,
    )
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
