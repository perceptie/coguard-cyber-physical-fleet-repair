"""Unified Elsevier JSA visual identity, PPTX/LibreOffice & Matplotlib exporters."""
from __future__ import annotations

import shutil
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

# Shared palette across Blender 3D, Native PPTX, and Matplotlib
PALETTE = {
    "steel": "#285E9E",     # Published / Authoritative Execution / CoGuard-2-G / Locked Base
    "teal": "#00766D",      # Candidate / Search / CoGuard-2-S / Anytime / Redirected Horizon
    "ochre": "#B87A28",     # Lease / Waiting / Time Bounds / Fixed-Lease / Doorways
    "crimson": "#B84526",   # Packet Loss / Expiry / Deadlock / Conflict / Negative Margin
    "purple": "#6B5B8A",    # Global Verification / Cross-Zone / ATC-Rec & LNS-Rec
    "ink": "#1C3046",       # Primary text / axes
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


def pptx_to_pdf_and_png(pptx_path: Path, pdf_path: Path | None = None, png_path: Path | None = None, dpi: int = 300):
    """Export a single-slide native PPTX via LibreOffice headless to vector PDF and 300 dpi PNG."""
    pptx_path = Path(pptx_path).resolve()
    pdf_path = Path(pdf_path).resolve() if pdf_path else pptx_path.with_suffix(".pdf")
    png_path = Path(png_path).resolve() if png_path else pptx_path.with_suffix(".png")

    with tempfile.TemporaryDirectory(prefix="lo-export-") as tmpdir:
        tmp = Path(tmpdir)
        profile = tmp / "lo_profile"
        cmd = [
            "soffice",
            f"-env:UserInstallation=file://{profile}",
            "--headless",
            "--nologo",
            "--nofirststartwizard",
            "--convert-to", 'pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
            "--outdir", str(tmp),
            str(pptx_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        gen_pdf = tmp / (pptx_path.stem + ".pdf")
        if not gen_pdf.exists():
            raise RuntimeError(f"LibreOffice failed to generate PDF for {pptx_path}")
        shutil.copyfile(gen_pdf, pdf_path)

        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
            check=True,
        )
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    dims = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    return dims
