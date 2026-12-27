"""Unified Elsevier JSA visual identity, PPTX/LibreOffice & Matplotlib exporters."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# Native elsarticle [final,5p,times,twocolumn] geometry measured directly from TeX Live 2026
DOUBLE_COL_PT = 522.0
SINGLE_COL_PT = 252.0
DOUBLE_COL_IN = 7.222914
SINGLE_COL_IN = 3.486924
DOUBLE_COL_BP = 520.049813
SINGLE_COL_BP = 251.058531
MIN_FONT_PT = 7.8

TEXT_FAMILY = "Liberation Serif"
MATH_FAMILY = "STIXGeneral"

# Shared palette across Blender 3D, Native PPTX, and Matplotlib
PALETTE = {
    "ink": "#192A40",
    "steel": "#345C9E",  # installed state or first condition
    "teal": "#007E73",  # candidate or second condition
    "ochre": "#CB7718",  # guards and time limits
    "crimson": "#C54637",  # loss, exclusion or withdrawn work
    "purple": "#7865AB",
    "slate": "#566880",
    "surface": "#F3F6FA",
    "border": "#CAD4E0",
    "white": "#FFFFFF",
}


def hex_to_rgb_tuple(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def tint(hex_str: str, strength: float) -> str:
    r, g, b = hex_to_rgb_tuple(hex_str)
    return f"#{round(255 + (r - 255) * strength):02X}{round(255 + (g - 255) * strength):02X}{round(255 + (b - 255) * strength):02X}"


def pptx_to_pdf_and_png(
    pptx_path: Path, pdf_path: Path | None = None, png_path: Path | None = None, dpi: int = 300
):
    """Export a single-slide native PPTX via LibreOffice headless to vector PDF and 300 dpi PNG."""
    pptx_path = Path(pptx_path).resolve()
    pdf_path = Path(pdf_path).resolve() if pdf_path else pptx_path.with_suffix(".pdf")
    png_path = Path(png_path).resolve() if png_path else pptx_path.with_suffix(".png")

    with tempfile.TemporaryDirectory(prefix="lo-export-") as tmpdir:
        tmp = Path(tmpdir)
        profile = tmp / "lo_profile"
        cmd = [
            "soffice",
            f"-env:UserInstallation={profile.resolve().as_uri()}",
            "--headless",
            "--nologo",
            "--nofirststartwizard",
            "--convert-to",
            'pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
            "--outdir",
            str(tmp),
            str(pptx_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        gen_pdf = tmp / (pptx_path.stem + ".pdf")
        if not gen_pdf.exists():
            raise RuntimeError(f"LibreOffice failed to generate PDF for {pptx_path}")
        shutil.copyfile(gen_pdf, pdf_path)

        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                str(dpi),
                "-singlefile",
                str(pdf_path),
                str(png_path.with_suffix("")),
            ],
            check=True,
        )
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    dims = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    return dims
