from __future__ import annotations
from pathlib import Path
from src.ss_simulator.renderers.base import RenderResult, resolve_dpi
import numpy as np
import pypdfium2 as pdfium

POINTS_PER_INCH = 72.0

def align_images_with_tolerance(image_a: np.ndarray, image_b: np.ndarray,
                                max_diff_px: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if image_a.ndim != image_b.ndim:
        raise ValueError()
    h_diff = abs(image_a.shape[0] - image_b.shape[0])
    w_diff = abs(image_a.shape[1] - image_b.shape[1])
    if h_diff > max_diff_px or w_diff > max_diff_px:
        raise ValueError()
    h = min(image_a.shape[0], image_b.shape[0])
    w = min(image_a.shape[1], image_b.shape[1])
    return image_a[:h, :w], image_b[:h, :w]

class PdfiumRenderer:
    name: str = "pdfium"

    def __init__(self, subpixel_text: bool = False, image_smoothing: bool = True) -> None:
        self.subpixel_text = subpixel_text
        self.image_smoothing = image_smoothing

    @property
    def version(self) -> str:
        return f"pypdfium2-{pdfium.PYPDFIUM_INFO.version}_pdfium-{pdfium.PDFIUM_INFO.version}"

    def render(self, pdf_path: str | Path, page_index: int, scaling: float = 1.0, zoom: float = 1.0,
               dpi: float | None = None, screen_size_px: tuple[int, int] | None = None) -> RenderResult:
        resolved_dpi = resolve_dpi(scaling = scaling, zoom = zoom, dpi = dpi)
        pdf_path = Path(pdf_path)
        scale = resolved_dpi / POINTS_PER_INCH
        if self.subpixel_text:
            optimize_mode: str | None = "lcd"
        else:
            optimize_mode = None
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            if not (0 <= page_index < len(doc)):
                raise IndexError()

            page = doc[page_index]
            try:
                page_width_pt, page_height_pt = page.get_size()
                page_rotation_deg = int(page.get_rotation())
                bitmap = page.render(scale = scale, rotation = 0, rev_byteorder = True,
                                     optimize_mode = optimize_mode, no_smoothimage = not self.image_smoothing)
                try:
                    rgb = np.asarray(bitmap.to_pil().convert("RGB"), dtype = np.uint8).copy()
                finally:
                    bitmap.close()
            finally:
                page.close()
        finally:
            doc.close()

        expected_w = int(round(page_width_pt * scale))
        expected_h = int(round(page_height_pt * scale))
        return RenderResult(
            image = rgb,
            renderer_name = self.name,
            renderer_version = str(pdfium.PYPDFIUM_INFO.version),
            engine_name = "pdfium",
            engine_version = str(pdfium.PDFIUM_INFO.version),
            dpi = resolved_dpi,
            page_index = page_index,
            scaling = float(scaling),
            zoom = float(zoom),
            details = {
                "scale": scale,
                "pdfium_build": str(pdfium.PDFIUM_INFO.build),
                "subpixel_text": self.subpixel_text,
                "image_smoothing": self.image_smoothing,
                "page_rotation_deg": page_rotation_deg,
                "page_size_pt": [round(float(page_width_pt), 2), round(float(page_height_pt), 2)],
                "expected_size_px": [expected_w, expected_h],
                "image_size_px": [int(rgb.shape[1]), int(rgb.shape[0])],
            },
        )

    def close(self) -> None:
        return