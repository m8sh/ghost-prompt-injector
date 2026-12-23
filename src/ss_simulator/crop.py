from __future__ import annotations
from typing import Sequence
import numpy as np
from src.crops import (
    CropPosition,
    CropSpec,
    POINTS_PER_INCH,
    compute_block_window_box_px,
    count_prompt_copies_in_box,
)

DEFAULT_VIEWER_BG_RGB = (82, 86, 89)
DEFAULT_WHOLE_PAGE_HEIGHT_FRAC = 0.85

def _pad_viewer_background(image: np.ndarray, margin_px: int,
                           bg_rgb: tuple[int, int, int]) -> np.ndarray:
    if margin_px <= 0:
        return image
    height_px, width_px = image.shape[:2]
    canvas = np.empty((height_px + 2 * margin_px, width_px + 2 * margin_px, 3), dtype = np.uint8)
    canvas[:, :] = bg_rgb
    canvas[margin_px:margin_px + height_px, margin_px:margin_px + width_px] = image
    return canvas

def compute_visible_screen_area(screen_size_px: tuple[int, int] | None,
                                scaling: float = 1.0,
                                taskbar_height_100_px: float | None = None,
                                browser_toolbar_height_100_px: float | None = None,
                                browser_side_chrome_100_px: float = 0.0) -> tuple[
                                    tuple[int, int] | None,
                                    dict[str, object]]:
    if scaling <= 0.0:
        raise ValueError("scaling must be positive.")

    if screen_size_px is None:
        return None, {
            "screen_size_px": None,
            "visible_size_px": None,
            "taskbar_height_100_px": taskbar_height_100_px,
            "browser_toolbar_height_100_px": browser_toolbar_height_100_px,
            "browser_side_chrome_100_px": browser_side_chrome_100_px,
            "taskbar_height_px": None,
            "browser_toolbar_height_px": None,
            "browser_side_chrome_px": None,
        }

    screen_w, screen_h = screen_size_px
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_size_px dimensions must be positive.")

    if taskbar_height_100_px is None or browser_toolbar_height_100_px is None:
        raise ValueError(
            "taskbar_height_100_px and browser_toolbar_height_100_px must be set from a real screenshot "
            "(normalized to 100% display scaling) whenever screen_size_px is enabled."
        )
    if taskbar_height_100_px < 0.0 or browser_toolbar_height_100_px < 0.0 or browser_side_chrome_100_px < 0.0:
        raise ValueError("Screen chrome heights cannot be negative.")

    taskbar_px = int(round(taskbar_height_100_px * scaling))
    toolbar_px = int(round(browser_toolbar_height_100_px * scaling))
    side_chrome_px = int(round(browser_side_chrome_100_px * scaling))

    visible_w = screen_w - side_chrome_px
    visible_h = screen_h - taskbar_px - toolbar_px
    if visible_w <= 0 or visible_h <= 0:
        raise ValueError(
            f"Visible screen area is non-positive ({visible_w}x{visible_h}) for screen "
            f"{screen_w}x{screen_h} at scaling {scaling}."
        )

    return (visible_w, visible_h), {
        "screen_size_px": [screen_w, screen_h],
        "visible_size_px": [visible_w, visible_h],
        "taskbar_height_100_px": taskbar_height_100_px,
        "browser_toolbar_height_100_px": browser_toolbar_height_100_px,
        "browser_side_chrome_100_px": browser_side_chrome_100_px,
        "taskbar_height_px": taskbar_px,
        "browser_toolbar_height_px": toolbar_px,
        "browser_side_chrome_px": side_chrome_px,
    }

def apply_screen_limit(image: np.ndarray,
                       screen_size_px: tuple[int, int] | None = None,
                       visible_size_px: tuple[int, int] | None = None,
                       chrome_info: dict[str, object] | None = None) -> tuple[np.ndarray, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()
    height_px, width_px = image.shape[:2]

    if chrome_info is not None:
        base_info: dict[str, object] = dict(chrome_info)
    else:
        if screen_size_px is not None:
            screen_json: list[int] | None = [screen_size_px[0], screen_size_px[1]]
        else:
            screen_json = None
        base_info = {"screen_size_px": screen_json}

    if visible_size_px is not None:
        limit_size: tuple[int, int] | None = visible_size_px
    else:
        limit_size = screen_size_px

    if limit_size is None:
        base_info["clipped_to_screen"] = False
        return image, base_info

    limit_w, limit_h = limit_size
    if limit_w <= 0 or limit_h <= 0:
        raise ValueError()

    if "visible_size_px" not in base_info:
        base_info["visible_size_px"] = [limit_w, limit_h]

    clipped = (width_px > limit_w) or (height_px > limit_h)
    if not clipped:
        base_info["clipped_to_screen"] = False
        return image, base_info

    out_w = min(width_px, limit_w)
    out_h = min(height_px, limit_h)
    x0 = (width_px - out_w) // 2
    y0 = 0
    base_info["clipped_to_screen"] = True
    base_info["viewport_box_px"] = [x0, y0, x0 + out_w, y0 + out_h]
    return image[y0:y0 + out_h, x0:x0 + out_w].copy(), base_info

def content_box_pt_to_px(content_box_pt: tuple[float, float, float, float] | Sequence[float],
                         dpi: float) -> tuple[int, int, int, int]:
    if dpi <= 0 or len(content_box_pt) != 4:
        raise ValueError()
    scale = dpi / POINTS_PER_INCH
    x0 = int(round(float(content_box_pt[0]) * scale))
    y0 = int(round(float(content_box_pt[1]) * scale))
    x1 = int(round(float(content_box_pt[2]) * scale))
    y1 = int(round(float(content_box_pt[3]) * scale))
    return (x0, y0, x1, y1)

def blocks_pt_to_px(blocks_pt: Sequence[Sequence[float]], dpi: float,
                    width_px: int, height_px: int) -> list[tuple[int, int, int, int]]:
    if dpi <= 0 or width_px <= 0 or height_px <= 0:
        raise ValueError()
    blocks_px: list[tuple[int, int, int, int]] = []
    for box_pt in blocks_pt:
        x0, y0, x1, y1 = content_box_pt_to_px(content_box_pt = box_pt, dpi = dpi)
        cx0 = max(0, min(width_px, x0))
        cy0 = max(0, min(height_px, y0))
        cx1 = max(0, min(width_px, x1))
        cy1 = max(0, min(height_px, y1))
        if cx0 >= cx1 or cy0 >= cy1:
            raise ValueError()
        blocks_px.append((cx0, cy0, cx1, cy1))
    return blocks_px

def filter_block_crop_box(box_px: tuple[int, int, int, int], page_width_px: int, page_height_px: int,
                          block_count: int, total_blocks: int,
                          visible_size_px: tuple[int, int] | None = None,
                          whole_page_height_frac: float = DEFAULT_WHOLE_PAGE_HEIGHT_FRAC,
                          skip_all_blocks_crop: bool = True) -> str | None:
    x0, y0, x1, y1 = box_px
    crop_w = x1 - x0
    crop_h = y1 - y0
    if crop_w <= 0 or crop_h <= 0:
        return "empty_box"

    if visible_size_px is not None:
        vis_w, vis_h = visible_size_px
        if crop_w > vis_w:
            return "too_wide"
        if crop_h > vis_h:
            return "too_tall"

    if skip_all_blocks_crop and total_blocks > 1 and block_count >= total_blocks:
        return "covers_all_blocks"

    if crop_h >= int(round(page_height_px * whole_page_height_frac)):
        return "whole_page_height"

    return None

def select_block_start_indices(blocks_px: Sequence[tuple[int, int, int, int]], block_count: int,
                               page_width_px: int, page_height_px: int, dpi: float,
                               padding_pt: float,
                               visible_size_px: tuple[int, int] | None = None,
                               whole_page_height_frac: float = DEFAULT_WHOLE_PAGE_HEIGHT_FRAC,
                               skip_all_blocks_crop: bool = True,
                               max_starts: int | None = None,
                               seed: int = 0,
                               page_index: int = 0) -> tuple[list[int], list[int], dict[int, str]]:
    if seed < 0 or page_index < 0:
        raise ValueError("seed and page_index must be non-negative.")

    total_blocks = len(blocks_px)
    if block_count <= 0 or total_blocks < block_count:
        return [], [], {}

    valid_starts: list[int] = []
    skipped_reasons: dict[int, str] = {}
    window_count = total_blocks - block_count + 1
    for start_idx in range(window_count):
        box_px = compute_block_window_box_px(
            blocks_px = blocks_px, start_block = start_idx, block_count = block_count,
            width_px = page_width_px, height_px = page_height_px, dpi = dpi, padding_pt = padding_pt)
        reason = filter_block_crop_box(
            box_px = box_px, page_width_px = page_width_px, page_height_px = page_height_px,
            block_count = block_count, total_blocks = total_blocks,
            visible_size_px = visible_size_px,
            whole_page_height_frac = whole_page_height_frac,
            skip_all_blocks_crop = skip_all_blocks_crop)
        if reason is not None:
            skipped_reasons[start_idx] = reason
        else:
            valid_starts.append(start_idx)

    if not valid_starts:
        return [], valid_starts, skipped_reasons

    if max_starts is None or max_starts >= len(valid_starts):
        selected = list(valid_starts)
    else:
        if max_starts <= 0:
            raise ValueError("max_starts must be positive or None.")
        rng = np.random.default_rng([seed, page_index, block_count])
        chosen = rng.choice(valid_starts, size = max_starts, replace = False)
        selected = sorted(int(i) for i in chosen)

    return selected, valid_starts, skipped_reasons

def compute_final_page_box_px(crop_info: dict[str, object],
                              screen_info: dict[str, object] | None) -> tuple[int, int, int, int]:
    raw_box = crop_info.get("box_px")
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError()
    cx0 = int(raw_box[0])
    cy0 = int(raw_box[1])
    cx1 = int(raw_box[2])
    cy1 = int(raw_box[3])

    if screen_info is None or not bool(screen_info.get("clipped_to_screen")):
        return (cx0, cy0, cx1, cy1)

    raw_vp = screen_info.get("viewport_box_px")
    if not isinstance(raw_vp, (list, tuple)) or len(raw_vp) != 4:
        return (cx0, cy0, cx1, cy1)
    vx0 = int(raw_vp[0])
    vy0 = int(raw_vp[1])
    vx1 = int(raw_vp[2])
    vy1 = int(raw_vp[3])

    raw_margin = crop_info.get("viewer_margin_px", 0)
    if isinstance(raw_margin, int):
        margin_px = raw_margin
    else:
        margin_px = 0

    fx0 = max(cx0, cx0 + vx0 - margin_px)
    fy0 = max(cy0, cy0 + vy0 - margin_px)
    fx1 = min(cx1, cx0 + vx1 - margin_px)
    fy1 = min(cy1, cy0 + vy1 - margin_px)
    return (fx0, fy0, fx1, fy1)

def _optional_box_pt_to_px(raw_box: object, dpi: float) -> tuple[int, int, int, int] | None:
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        return content_box_pt_to_px(content_box_pt = [float(v) for v in raw_box], dpi = dpi)
    return None

def count_copies_in_rendered_box(prompt_copies_pt: Sequence[dict[str, object]],
                                 page_box_px: tuple[int, int, int, int],
                                 dpi: float) -> dict[str, int | None]:
    if dpi <= 0:
        raise ValueError()
    scaled_copies: list[dict[str, object]] = []
    for copy in prompt_copies_pt:
        box_px = _optional_box_pt_to_px(raw_box = copy.get("box_pt"), dpi = dpi)
        if box_px is None:
            continue
        marker_box_px = _optional_box_pt_to_px(raw_box = copy.get("marker_box_pt"), dpi = dpi)
        surviving_box_px = _optional_box_pt_to_px(raw_box = copy.get("surviving_box_pt"), dpi = dpi)
        scaled_copies.append({
            "box_px": box_px,
            "intact_on_page": bool(copy.get("intact_on_page")),
            "marker_box_px": marker_box_px,
            "marker_intact_on_page": copy.get("marker_intact_on_page"),
            "surviving_box_px": surviving_box_px,
        })
    return count_prompt_copies_in_box(prompt_copies = scaled_copies, crop_box = page_box_px)

def apply_crop(image: np.ndarray, spec: CropSpec, dpi: float = 96.0,
               text_box_px: tuple[int, int, int, int] | None = None,
               content_box_pt: tuple[float, float, float, float] | list[float] | None = None,
               text_box_source: str | None = None,
               blocks_pt: Sequence[Sequence[float]] | None = None,
               start_block: int | None = None,
               valid_start_blocks: Sequence[int] | None = None,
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
            "crop_size_px": [int(out.shape[1]), int(out.shape[0])],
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
            "crop_size_px": [x1 - x0, y1 - y0],
        }

    if spec.name == "tight_text":
        if content_box_pt is not None:
            tx0, ty0, tx1, ty1 = content_box_pt_to_px(content_box_pt = content_box_pt, dpi = dpi)
            recorded_box_pt: list[float] | None = [round(float(v), 4) for v in content_box_pt]
            if text_box_source is not None:
                resolved_source = text_box_source
            else:
                resolved_source = "generator_json"
        elif text_box_px is not None:
            tx0, ty0, tx1, ty1 = text_box_px
            recorded_box_pt = None
            if text_box_source is not None:
                resolved_source = text_box_source
            else:
                resolved_source = "rendered_image"
        else:
            raise ValueError()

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
            "content_box_source": resolved_source,
            "content_box_pt": recorded_box_pt,
            "content_box_px": [tx0, ty0, tx1, ty1],
            "box_px": [x0, y0, x1, y1],
            "crop_size_px": [x1 - x0, y1 - y0],
        }

    if spec.block_count is not None:
        if blocks_pt is None or start_block is None:
            raise ValueError()
        blocks_px = blocks_pt_to_px(blocks_pt = blocks_pt, dpi = dpi, width_px = width_px, height_px = height_px)
        x0, y0, x1, y1 = compute_block_window_box_px(
            blocks_px = blocks_px, start_block = start_block, block_count = spec.block_count,
            width_px = width_px, height_px = height_px, dpi = dpi, padding_pt = spec.padding_pt)
        pad_px = int(round(spec.padding_pt * dpi / POINTS_PER_INCH))
        block_indices = list(range(start_block, start_block + spec.block_count))
        used_blocks_pt = [[round(float(v), 4) for v in blocks_pt[i]] for i in block_indices]
        used_blocks_px = [list(blocks_px[i]) for i in block_indices]
        if valid_start_blocks is not None:
            valid_starts_json: list[int] | None = [int(i) for i in valid_start_blocks]
        else:
            valid_starts_json = None
        return image[y0:y1, x0:x1].copy(), {
            "crop_name": spec.name,
            "block_count": spec.block_count,
            "start_block": start_block,
            "block_indices": block_indices,
            "blocks_pt": used_blocks_pt,
            "blocks_px": used_blocks_px,
            "padding_pt": spec.padding_pt,
            "padding_px": pad_px,
            "box_px": [x0, y0, x1, y1],
            "crop_size_px": [x1 - x0, y1 - y0],
            "seed": seed,
            "available_valid_start_blocks": valid_starts_json,
        }

    raise ValueError()
