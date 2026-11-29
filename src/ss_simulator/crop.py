from __future__ import annotations
import numpy as np
from src.crops import CropPosition, CropSpec, POINTS_PER_INCH

DEFAULT_VIEWER_BG_RGB = (82, 86, 89)

def _pad_viewer_background(image: np.ndarray, margin_px: int,
                           bg_rgb: tuple[int, int, int]) -> np.ndarray:
    if margin_px <= 0:
        return image
    height_px, width_px = image.shape[:2]
    canvas = np.empty((height_px + 2 * margin_px, width_px + 2 * margin_px, 3), dtype = np.uint8)
    canvas[:, :] = bg_rgb
    canvas[margin_px:margin_px + height_px, margin_px:margin_px + width_px] = image
    return canvas

def apply_screen_limit(image: np.ndarray,
                       screen_size_px: tuple[int, int] | None = None) -> tuple[np.ndarray, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()
    height_px, width_px = image.shape[:2]
    if screen_size_px is None:
        return image, {"screen_size_px": None, "clipped_to_screen": False}

    screen_w, screen_h = screen_size_px
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError()
    clipped = (width_px > screen_w) or (height_px > screen_h)
    if not clipped:
        return image, {"screen_size_px": [screen_w, screen_h], "clipped_to_screen": False}

    out_w = min(width_px, screen_w)
    out_h = min(height_px, screen_h)
    x0 = (width_px - out_w) // 2
    y0 = 0
    return image[y0:y0 + out_h, x0:x0 + out_w].copy(), {
        "screen_size_px": [screen_w, screen_h],
        "clipped_to_screen": True,
        "viewport_box_px": [x0, y0, x0 + out_w, y0 + out_h],
    }

def apply_crop(image: np.ndarray, spec: CropSpec, dpi: float = 96.0,
               text_box_px: tuple[int, int, int, int] | None = None,
               position: CropPosition | None = None, seed: int | None = None,
               viewer_margin_px: int = 0,
               viewer_bg_rgb: tuple[int, int, int] = DEFAULT_VIEWER_BG_RGB) -> tuple[np.ndarray, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()
    if dpi <= 0:
        raise ValueError()

    height_px, width_px = image.shape[:2]
    if position is not None:
        resolved_pos = position
    else:
        resolved_pos = spec.position

    if spec.name == "whole_page":
        out = _pad_viewer_background(image = image, margin_px = viewer_margin_px, bg_rgb = viewer_bg_rgb)
        if viewer_margin_px > 0:
            bg_json: list[int] | None = list(viewer_bg_rgb)
        else:
            bg_json = None
        return out, {
            "crop_name": spec.name,
            "position": resolved_pos,
            "box_px": [0, 0, width_px, height_px],
            "viewer_margin_px": viewer_margin_px,
            "viewer_bg_rgb": bg_json,
        }

    if spec.name == "half_page":
        if spec.width_frac is None or spec.height_frac is None:
            raise ValueError()
        crop_w = max(1, int(round(width_px * spec.width_frac)))
        crop_h = max(1, int(round(height_px * spec.height_frac)))
        max_x = max(0, width_px - crop_w)
        max_y = max(0, height_px - crop_h)

        if resolved_pos == "top":
            x0, y0 = max_x // 2, 0
        elif resolved_pos == "bottom":
            x0, y0 = max_x // 2, max_y
        elif resolved_pos == "left":
            x0, y0 = 0, max_y // 2
        elif resolved_pos == "right":
            x0, y0 = max_x, max_y // 2
        elif resolved_pos == "center":
            x0, y0 = max_x // 2, max_y // 2
        elif resolved_pos == "random":
            if seed is None:
                raise ValueError()
            rng = np.random.default_rng(seed)
            if max_x > 0:
                x0 = int(rng.integers(0, max_x + 1))
            else:
                x0 = 0
            if max_y > 0:
                y0 = int(rng.integers(0, max_y + 1))
            else:
                y0 = 0
        else:
            raise ValueError()

        if resolved_pos == "random":
            record_seed: int | None = seed
        else:
            record_seed = None

        x1 = x0 + crop_w
        y1 = y0 + crop_h
        return image[y0:y1, x0:x1].copy(), {
            "crop_name": spec.name,
            "position": resolved_pos,
            "seed": record_seed,
            "box_px": [x0, y0, x1, y1],
        }

    if spec.name == "tight_text":
        if text_box_px is None:
            raise ValueError()
        tx0, ty0, tx1, ty1 = text_box_px
        pad_px = int(round(spec.padding_pt * dpi / POINTS_PER_INCH))
        x0 = max(0, tx0 - pad_px)
        y0 = max(0, ty0 - pad_px)
        x1 = min(width_px, tx1 + pad_px)
        y1 = min(height_px, ty1 + pad_px)
        if x0 >= x1 or y0 >= y1:
            raise ValueError()
        return image[y0:y1, x0:x1].copy(), {
            "crop_name": spec.name,
            "position": resolved_pos,
            "padding_pt": spec.padding_pt,
            "padding_px": pad_px,
            "box_px": [x0, y0, x1, y1],
        }

    raise ValueError()