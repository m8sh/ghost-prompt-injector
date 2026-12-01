from __future__ import annotations
from pathlib import Path
from PIL import Image
from src.ss_simulator.renderers.base import RenderResult
import io
import numpy as np
import pymupdf

PAGE_WIDTH_PT = 612.0
PAGE_HEIGHT_PT = 792.0
POINTS_PER_INCH = 72.0

SOLID_PATCHES: tuple[tuple[str, int, tuple[float, float, float, float]], ...] = (
    ("solid_255", 255, (72.0, 72.0, 180.0, 180.0)),
    ("solid_251", 251, (198.0, 72.0, 306.0, 180.0)),
    ("solid_245", 245, (324.0, 72.0, 432.0, 180.0)),
    ("solid_127", 127, (450.0, 72.0, 558.0, 180.0)),
)

ALPHA_PATCH_RECT_PT = (72.0, 216.0, 558.0, 324.0)
ALPHA_FG_VALUE = 127
ALPHA_LEVELS: tuple[int, ...] = (64, 128, 192, 255)
SCALE_BAR_RECT_PT = (72.0, 360.0, 432.0, 372.0)

def _enforce_plain_colorspaces(page: pymupdf.Page, image_xref: int | None) -> None:
    doc = page.parent
    if doc is None:
        return
    if isinstance(image_xref, int) and image_xref > 0:
        resolved_xref = image_xref
    else:
        images = page.get_images(full = True)
        if not images:
            return
        resolved_xref = int(images[-1][0])

    doc.xref_set_key(resolved_xref, "ColorSpace", "/DeviceRGB")
    smask_type, smask_val = doc.xref_get_key(resolved_xref, "SMask")
    if smask_type == "xref":
        smask_xref = int(smask_val.split()[0])
        doc.xref_set_key(smask_xref, "ColorSpace", "/DeviceGray")

def build_calibration_pdf(output_path: str | Path, dpi: int = 150) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)

    doc = pymupdf.open()
    try:
        page = doc.new_page(width = PAGE_WIDTH_PT, height = PAGE_HEIGHT_PT)
        page.draw_rect(page.rect, color = None, fill = (1.0, 1.0, 1.0))

        for _, val, rect in SOLID_PATCHES:
            c = val / 255.0
            page.draw_rect(pymupdf.Rect(*rect), color = None, fill = (c, c, c))

        x0, y0, x1, y1 = ALPHA_PATCH_RECT_PT
        patch_w = int(round((x1 - x0) * dpi / POINTS_PER_INCH))
        patch_h = int(round((y1 - y0) * dpi / POINTS_PER_INCH))
        rgb = np.full((patch_h, patch_w, 3), ALPHA_FG_VALUE, dtype = np.uint8)
        mask = np.zeros((patch_h, patch_w), dtype = np.uint8)
        band_w = patch_w // len(ALPHA_LEVELS)
        for idx, alpha_val in enumerate(ALPHA_LEVELS):
            bx0 = idx * band_w
            if idx < len(ALPHA_LEVELS) - 1:
                bx1 = (idx + 1) * band_w
            else:
                bx1 = patch_w
            mask[:, bx0:bx1] = alpha_val

        rgb_buf = io.BytesIO()
        mask_buf = io.BytesIO()
        Image.fromarray(rgb, mode = "RGB").save(rgb_buf, format = "PNG", dpi = (dpi, dpi))
        Image.fromarray(mask, mode = "L").save(mask_buf, format = "PNG", dpi = (dpi, dpi))
        xref = page.insert_image(pymupdf.Rect(*ALPHA_PATCH_RECT_PT), stream = rgb_buf.getvalue(),
                                 mask = mask_buf.getvalue(), overlay = True, keep_proportion = False)
        _enforce_plain_colorspaces(page = page, image_xref = xref)

        page.draw_rect(pymupdf.Rect(*SCALE_BAR_RECT_PT), color = None, fill = (0.0, 0.0, 0.0))
        doc.save(output_path, deflate = True, deflate_images = True, garbage = 3)
    finally:
        doc.close()
    return output_path

def _sample_rect_median(image: np.ndarray, rect_pt: tuple[float, float, float, float],
                        inset_frac: float = 0.25) -> tuple[float, float, float]:
    h, w = image.shape[:2]
    sx = w / PAGE_WIDTH_PT
    sy = h / PAGE_HEIGHT_PT
    x0, y0, x1, y1 = rect_pt
    dx = (x1 - x0) * inset_frac
    dy = (y1 - y0) * inset_frac
    px0 = max(0, int(round((x0 + dx) * sx)))
    py0 = max(0, int(round((y0 + dy) * sy)))
    px1 = min(w, int(round((x1 - dx) * sx)))
    py1 = min(h, int(round((y1 - dy) * sy)))
    patch = image[py0:py1, px0:px1]
    med = np.median(patch.reshape(-1, 3), axis = 0)
    return (float(med[0]), float(med[1]), float(med[2]))

def verify_calibration_render(result: RenderResult, max_error: float = 1.0) -> dict[str, object]:
    checks: dict[str, dict[str, object]] = {}
    all_passed = True

    for name, expected, rect in SOLID_PATCHES:
        observed = _sample_rect_median(image = result.image, rect_pt = rect)
        err = max(abs(ch - expected) for ch in observed)
        passed = err <= max_error
        all_passed = all_passed and passed
        checks[name] = {"expected": expected, "observed_rgb": [round(c, 2) for c in observed],
                        "max_error": round(err, 2), "passed": passed}

    ax0, ay0, ax1, ay1 = ALPHA_PATCH_RECT_PT
    band_pt = (ax1 - ax0) / len(ALPHA_LEVELS)
    for idx, alpha_val in enumerate(ALPHA_LEVELS):
        band_rect = (ax0 + idx * band_pt, ay0, ax0 + (idx + 1) * band_pt, ay1)
        expected = round(255.0 + (alpha_val / 255.0) * (ALPHA_FG_VALUE - 255.0))
        observed = _sample_rect_median(image = result.image, rect_pt = band_rect)
        err = max(abs(ch - expected) for ch in observed)
        passed = err <= max_error
        all_passed = all_passed and passed
        checks[f"alpha_{alpha_val}"] = {"expected": expected, "observed_rgb": [round(c, 2) for c in observed],
                                        "max_error": round(err, 2), "passed": passed}

    return {"renderer": result.renderer_name, "version": result.renderer_version, "all_passed": all_passed,
            "checks": checks}