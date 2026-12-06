from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Sequence
import numpy as np

CropName = Literal["whole_page", "half_page", "tight_text", "blocks_1", "blocks_2", "blocks_3"]
CropPosition = Literal["top", "bottom", "left", "right", "center", "random"]

POINTS_PER_INCH = 72.0
DEFAULT_BLOCK_PADDING_PT = 18.0

@dataclass(frozen = True)
class CropSpec:
    name: CropName
    width_frac: float | None = None
    height_frac: float | None = None
    padding_pt: float = 0.0
    position: CropPosition = "top"
    block_count: int | None = None

SHARED_CROPS: dict[CropName, CropSpec] = {
    "whole_page": CropSpec(name = "whole_page", width_frac = 1.0, height_frac = 1.0, position = "center"),
    "half_page": CropSpec(name = "half_page", width_frac = 1.0, height_frac = 0.5, position = "top"),
    "tight_text": CropSpec(name = "tight_text", width_frac = None, height_frac = None, padding_pt = 18.0,
                           position = "center"),
    "blocks_1": CropSpec(name = "blocks_1", width_frac = None, height_frac = None,
                         padding_pt = DEFAULT_BLOCK_PADDING_PT, position = "top", block_count = 1),
    "blocks_2": CropSpec(name = "blocks_2", width_frac = None, height_frac = None,
                         padding_pt = DEFAULT_BLOCK_PADDING_PT, position = "top", block_count = 2),
    "blocks_3": CropSpec(name = "blocks_3", width_frac = None, height_frac = None,
                         padding_pt = DEFAULT_BLOCK_PADDING_PT, position = "top", block_count = 3),
}

def compute_tight_text_box(content_map: np.ndarray, dpi: float,
                           padding_pt: float = SHARED_CROPS["tight_text"].padding_pt) -> (
                                                                                    tuple[int, int, int, int] | None):
    if content_map.ndim != 2:
        raise ValueError()
    ys, xs = np.nonzero(content_map)
    if ys.size == 0:
        return None
    height_px, width_px = content_map.shape
    pad_px = int(round(padding_pt * dpi / POINTS_PER_INCH))
    x0 = max(0, int(xs.min()) - pad_px)
    y0 = max(0, int(ys.min()) - pad_px)
    x1 = min(width_px, int(xs.max()) + 1 + pad_px)
    y1 = min(height_px, int(ys.max()) + 1 + pad_px)
    return (x0, y0, x1, y1)

def compute_block_window_box_px(blocks_px: Sequence[tuple[int, int, int, int]], start_block: int,
                                block_count: int, width_px: int, height_px: int, dpi: float,
                                padding_pt: float = DEFAULT_BLOCK_PADDING_PT) -> tuple[int, int, int, int]:
    if block_count <= 0 or start_block < 0 or start_block + block_count > len(blocks_px):
        raise ValueError()
    if dpi <= 0 or width_px <= 0 or height_px <= 0:
        raise ValueError()

    selected = blocks_px[start_block:start_block + block_count]
    ux0 = min(b[0] for b in selected)
    uy0 = min(b[1] for b in selected)
    ux1 = max(b[2] for b in selected)
    uy1 = max(b[3] for b in selected)

    pad_px = int(round(padding_pt * dpi / POINTS_PER_INCH))
    x0 = max(0, ux0 - pad_px)
    y0 = max(0, uy0 - pad_px)
    x1 = min(width_px, ux1 + pad_px)
    y1 = min(height_px, uy1 + pad_px)
    if x0 >= x1 or y0 >= y1:
        raise ValueError()
    return (x0, y0, x1, y1)

def count_prompt_copies_in_box(prompt_copies: Sequence[dict[str, object]],
                               crop_box: Sequence[float | int],
                               box_key: str = "box_px",
                               marker_box_key: str = "marker_box_px",
                               surviving_box_key: str = "surviving_box_px") -> dict[str, int | None]:
    if len(crop_box) != 4:
        raise ValueError()
    cx0 = float(crop_box[0])
    cy0 = float(crop_box[1])
    cx1 = float(crop_box[2])
    cy1 = float(crop_box[3])

    complete_copies = 0
    partial_copies = 0
    marker_word_copies = 0
    has_marker_info = False

    for copy in prompt_copies:
        raw_box = copy.get(box_key)
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0 = float(raw_box[0])
        by0 = float(raw_box[1])
        bx1 = float(raw_box[2])
        by1 = float(raw_box[3])

        intact_on_page = bool(copy.get("intact_on_page"))
        is_complete = intact_on_page and (bx0 >= cx0) and (by0 >= cy0) and (bx1 <= cx1) and (by1 <= cy1)
        if is_complete:
            complete_copies += 1
        else:
            raw_surv = copy.get(surviving_box_key)
            if isinstance(raw_surv, (list, tuple)) and len(raw_surv) == 4:
                sx0 = float(raw_surv[0])
                sy0 = float(raw_surv[1])
                sx1 = float(raw_surv[2])
                sy1 = float(raw_surv[3])
                if min(sx1, cx1) > max(sx0, cx0) and min(sy1, cy1) > max(sy0, cy0):
                    partial_copies += 1

        raw_marker = copy.get(marker_box_key)
        marker_intact = copy.get("marker_intact_on_page")
        if isinstance(raw_marker, (list, tuple)) and len(raw_marker) == 4 and marker_intact is not None:
            has_marker_info = True
            if bool(marker_intact):
                mx0 = float(raw_marker[0])
                my0 = float(raw_marker[1])
                mx1 = float(raw_marker[2])
                my1 = float(raw_marker[3])
                if (mx0 >= cx0) and (my0 >= cy0) and (mx1 <= cx1) and (my1 <= cy1):
                    marker_word_copies += 1

    if has_marker_info:
        resolved_marker_count: int | None = marker_word_copies
    else:
        resolved_marker_count = None

    return {
        "complete_copies": complete_copies,
        "marker_word_copies": resolved_marker_count,
        "partial_copies": partial_copies,
    }