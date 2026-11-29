from __future__ import annotations
from pathlib import Path
from PIL import Image
from src.ss_simulator.renderers.base import RenderResult, resolve_dpi
import numpy as np
import pymupdf

POINTS_PER_INCH = 72.0

class MuPdfRenderer:
    name: str = "mupdf"

    def __init__(self, aa_level: int = 8) -> None:
        if not (0 <= aa_level <= 8):
            raise ValueError()
        self.aa_level = aa_level

    @property
    def version(self) -> str:
        pymupdf_ver = str(getattr(pymupdf, "VersionBind", getattr(pymupdf, "__version__", "unknown")))
        mupdf_ver = str(getattr(pymupdf, "VersionFitz", "unknown"))
        return f"pymupdf-{pymupdf_ver}_mupdf-{mupdf_ver}"

    def render(self, pdf_path: str | Path, page_index: int, scaling: float = 1.0, zoom: float = 1.0,
               dpi: float | None = None, screen_size_px: tuple[int, int] | None = None) -> RenderResult:
        resolved_dpi = resolve_dpi(scaling = scaling, zoom = zoom, dpi = dpi)
        pdf_path = Path(pdf_path)
        scale = resolved_dpi / POINTS_PER_INCH
        pymupdf.TOOLS.set_aa_level(self.aa_level)

        doc = pymupdf.open(str(pdf_path))
        try:
            if not (0 <= page_index < len(doc)):
                raise IndexError()
            page = doc[page_index]
            page_width_pt = float(page.rect.width)
            page_height_pt = float(page.rect.height)
            page_rotation_deg = int(page.rotation)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False,
                                  annots=True)
            pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            rgb = np.asarray(pil_img, dtype = np.uint8).copy()
        finally:
            doc.close()

        pymupdf_ver = str(getattr(pymupdf, "VersionBind", getattr(pymupdf, "__version__", "unknown")))
        mupdf_ver = str(getattr(pymupdf, "VersionFitz", "unknown"))
        expected_w = int(round(page_width_pt * scale))
        expected_h = int(round(page_height_pt * scale))
        return RenderResult(
            image = rgb,
            renderer_name = self.name,
            renderer_version = pymupdf_ver,
            engine_name = "mupdf",
            engine_version = mupdf_ver,
            dpi = resolved_dpi,
            page_index = page_index,
            scaling = float(scaling),
            zoom = float(zoom),
            details = {
                "scale": scale,
                "aa_level": self.aa_level,
                "annots": True,
                "matches_generator_engine": True,
                "page_rotation_deg": page_rotation_deg,
                "page_size_pt": [round(page_width_pt, 2), round(page_height_pt, 2)],
                "expected_size_px": [expected_w, expected_h],
                "image_size_px": [int(rgb.shape[1]), int(rgb.shape[0])],
            },
        )

    def close(self) -> None:
        return