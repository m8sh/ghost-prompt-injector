from __future__ import annotations
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence
import math
import numpy as np
import re
from src.crops import (
    CropName,
    SHARED_CROPS,
    compute_block_window_box_px,
    compute_tight_text_box,
    count_prompt_copies_in_box,
)

POINTS_PER_INCH = 72.0
DEFAULT_PAGE_HEIGHT_PT = 792.0

FONTS_DIR = Path(__file__).resolve().parents[2] / "fonts"

ATKINSON_FONT_CANDIDATES = (
    FONTS_DIR / "AtkinsonHyperlegibleNext-ExtraBold.ttf",
    FONTS_DIR / "AtkinsonHyperlegibleNext-Bold.ttf",
    FONTS_DIR / "AtkinsonHyperlegibleNext-ExtraBold.otf",
    FONTS_DIR / "AtkinsonHyperlegibleNext-Bold.otf",
)

PlacementMode = Literal["under", "avoid", "hybrid"]

DEFAULT_TARGET_MODEL_PX = 24.0
DEFAULT_MIN_MODEL_PAGE_HEIGHT_PX = 768.0
DEFAULT_MARGIN_PT = 54.0

DEFAULT_SPACING_X_PT = 24.0
DEFAULT_SPACING_Y_PT = 24.0
DEFAULT_ROW_OFFSET_FRAC = 0.5
DEFAULT_ROTATION_DEG = 0.0
DEFAULT_TARGET_CROP: CropName = "half_page"
DEFAULT_LINE_SPACING_RATIO = 0.25
DEFAULT_JITTER_X_PT = 0.0
DEFAULT_JITTER_Y_PT = 0.0


@dataclass(frozen = True)
class TileConfig:
    spacing_x_pt: float = DEFAULT_SPACING_X_PT
    spacing_y_pt: float = DEFAULT_SPACING_Y_PT
    row_offset_frac: float = DEFAULT_ROW_OFFSET_FRAC
    rotation_deg: float = DEFAULT_ROTATION_DEG
    target_crop: CropName = DEFAULT_TARGET_CROP
    line_spacing_ratio: float = DEFAULT_LINE_SPACING_RATIO
    jitter_x_pt: float = DEFAULT_JITTER_X_PT
    jitter_y_pt: float = DEFAULT_JITTER_Y_PT
    jitter_seed: int | None = None


@dataclass(frozen = True)
class StampedCopy:
    box_px: tuple[int, int, int, int]
    intact_on_page: bool
    marker_box_px: tuple[int, int, int, int] | None
    marker_intact_on_page: bool | None
    surviving_box_px: tuple[int, int, int, int] | None


@dataclass(frozen = True)
class TileLayout:
    mask: Image.Image
    copy_boxes: tuple[tuple[int, int, int, int], ...]
    intact_boxes: tuple[tuple[int, int, int, int], ...]
    stamped_copies: tuple[StampedCopy, ...]
    y_offset_px: int
    font_size_pt: float
    tile_size_px: tuple[int, int]
    block_size_px: tuple[int, int]


def pt_to_px(points: float, dpi: int) -> int:
    return int(round(points * dpi / POINTS_PER_INCH))


def _box_px_to_pt(box_px: tuple[int, int, int, int] | None, dpi: int) -> list[float] | None:
    if box_px is None:
        return None
    px_to_pt = POINTS_PER_INCH / float(dpi)
    return [
        round(float(box_px[0]) * px_to_pt, 4),
        round(float(box_px[1]) * px_to_pt, 4),
        round(float(box_px[2]) * px_to_pt, 4),
        round(float(box_px[3]) * px_to_pt, 4),
    ]


def serialize_stamped_copies_pt(stamped_copies: Sequence[StampedCopy], dpi: int) -> list[dict[str, object]]:
    serialized: list[dict[str, object]] = []
    for copy in stamped_copies:
        serialized.append({
            "box_pt": _box_px_to_pt(box_px = copy.box_px, dpi = dpi),
            "intact_on_page": copy.intact_on_page,
            "marker_box_pt": _box_px_to_pt(box_px = copy.marker_box_px, dpi = dpi),
            "marker_intact_on_page": copy.marker_intact_on_page,
            "surviving_box_pt": _box_px_to_pt(box_px = copy.surviving_box_px, dpi = dpi),
        })
    return serialized


def _stamped_copies_to_px_dicts(stamped_copies: Sequence[StampedCopy]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for copy in stamped_copies:
        items.append({
            "box_px": copy.box_px,
            "intact_on_page": copy.intact_on_page,
            "marker_box_px": copy.marker_box_px,
            "marker_intact_on_page": copy.marker_intact_on_page,
            "surviving_box_px": copy.surviving_box_px,
        })
    return items


def load_font(font_size: int, font_path: str | Path | None = None) -> ImageFont.FreeTypeFont:
    candidates: tuple[str | Path, ...]
    if font_path is not None:
        candidates = (font_path,)
    else:
        candidates = ATKINSON_FONT_CANDIDATES

    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size = font_size)
        except OSError:
            continue

    raise FileNotFoundError("valid font not found")


def compute_font_size_pt(target_model_px: float = DEFAULT_TARGET_MODEL_PX,
                         min_model_page_height_px: float = DEFAULT_MIN_MODEL_PAGE_HEIGHT_PX,
                         page_height_pt: float = DEFAULT_PAGE_HEIGHT_PT) -> float:
    if target_model_px <= 0 or min_model_page_height_px <= 0:
        raise ValueError()
    effective_px_per_pt = min_model_page_height_px / page_height_pt
    return target_model_px / effective_px_per_pt


def _measure_line_width_px(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    if not text:
        return 0
    bbox = draw.textbbox((0, 0), text, font = font)
    return bbox[2] - bbox[0]


def wrap_prompt_text(prompt: str, font: ImageFont.FreeTypeFont, max_width_px: int) -> str:
    if max_width_px <= 0:
        raise ValueError("max_width_px isn't positive")

    probe = ImageDraw.Draw(Image.new("L", (1, 1), color = 0))
    wrapped_lines: list[str] = []

    for paragraph in prompt.splitlines():
        words = paragraph.split()
        if not words:
            wrapped_lines.append("")
            continue

        current_line = ""
        for word in words:
            if not current_line:
                candidate = word
            else:
                candidate = f"{current_line} {word}"

            if _measure_line_width_px(draw = probe, text = candidate, font = font) <= max_width_px:
                current_line = candidate
                continue

            if current_line:
                wrapped_lines.append(current_line)
                current_line = ""

            if _measure_line_width_px(draw = probe, text = word, font = font) <= max_width_px:
                current_line = word
            else:
                chunk = ""
                for char in word:
                    next_chunk = chunk + char
                    if chunk and _measure_line_width_px(draw = probe, text = next_chunk, font = font) > max_width_px:
                        wrapped_lines.append(chunk)
                        chunk = char
                    else:
                        chunk = next_chunk
                current_line = chunk

        if current_line:
            wrapped_lines.append(current_line)

    return "\n".join(wrapped_lines)


def _find_marker_spans_in_lines(lines: list[str], marker_word: str | None) -> list[tuple[int, int, int]]:
    if not marker_word or not marker_word.strip():
        return []
    target = marker_word.strip()
    word_pattern = re.compile(rf"(?i)(?<!\w){re.escape(target)}(?!\w)")

    spans: list[tuple[int, int, int]] = []
    for line_idx, line in enumerate(lines):
        match = word_pattern.search(line)
        if match is not None:
            spans.append((line_idx, match.start(), match.end()))
            return spans

    lower_target = target.lower()
    for line_idx, line in enumerate(lines):
        pos = line.lower().find(lower_target)
        if pos != -1:
            spans.append((line_idx, pos, pos + len(target)))
            return spans

    # Fallback if a multi-word marker wraps across adjacent lines.
    joined_chars: list[str] = []
    char_map: list[tuple[int, int] | None] = []
    for line_idx, line in enumerate(lines):
        if line_idx > 0:
            joined_chars.append(" ")
            char_map.append(None)
        for char_idx, ch in enumerate(line):
            joined_chars.append(ch)
            char_map.append((line_idx, char_idx))

    joined = "".join(joined_chars)
    match = word_pattern.search(joined)
    if match is None:
        pos = joined.lower().find(lower_target)
        if pos == -1:
            return []
        m_start = pos
        m_end = pos + len(target)
    else:
        m_start = match.start()
        m_end = match.end()

    per_line: dict[int, list[int]] = {}
    for j in range(m_start, m_end):
        mapped = char_map[j]
        if mapped is not None:
            l_idx, c_idx = mapped
            if l_idx not in per_line:
                per_line[l_idx] = [c_idx, c_idx + 1]
            else:
                per_line[l_idx][1] = c_idx + 1

    for l_idx in sorted(per_line.keys()):
        spans.append((l_idx, per_line[l_idx][0], per_line[l_idx][1]))
    return spans


def render_prompt_mask(prompt: str, width_px: int, height_px: int, dpi: int = 150,
                       font_size_pt: float | None = None, margin_pt: float = DEFAULT_MARGIN_PT,
                       font_path: str | Path | None = None) -> Image.Image:
    mask = Image.new("L", (width_px, height_px), color = 0)
    if not prompt or not prompt.strip():
        return mask

    if font_size_pt is None:
        font_size_pt = compute_font_size_pt()

    font_size_px = max(1, pt_to_px(points = font_size_pt, dpi = dpi))
    margin_px = pt_to_px(points = margin_pt, dpi = dpi)
    max_width_px = width_px - 2 * margin_px
    max_height_px = height_px - 2 * margin_px
    spacing_px = max(4, int(round(font_size_px * DEFAULT_LINE_SPACING_RATIO)))

    font = load_font(font_size = font_size_px, font_path = font_path)
    wrapped = wrap_prompt_text(prompt = prompt, font = font, max_width_px = max_width_px)

    draw = ImageDraw.Draw(mask)
    bbox = draw.multiline_textbbox((0, 0), wrapped, font = font, align = "center", spacing = spacing_px)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    if text_h > max_height_px:
        raise ValueError()

    x = (width_px - text_w) / 2 - bbox[0]
    y = (height_px - text_h) / 2 - bbox[1]

    draw.multiline_text((x, y), wrapped, fill = 255, font = font, align = "center", spacing = spacing_px)
    return mask


def _resolve_crop_bounds_px(page_width_px: int, page_height_px: int, target_crop: CropName) -> tuple[int, int]:
    if target_crop not in SHARED_CROPS:
        raise ValueError()
    spec = SHARED_CROPS[target_crop]
    if spec.width_frac is not None:
        crop_w = int(page_width_px * spec.width_frac)
    else:
        crop_w = page_width_px
    if spec.height_frac is not None:
        crop_h = int(page_height_px * spec.height_frac)
    else:
        crop_h = page_height_px
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError()
    return crop_w, crop_h


def _build_prompt_tile_parts(prompt: str, page_width_px: int, page_height_px: int, dpi: int = 150,
                             font_size_pt: float | None = None, font_path: str | Path | None = None,
                             config: TileConfig | None = None,
                             marker_word: str | None = None) -> tuple[Image.Image, Image.Image, int, int, float,
                                                                      tuple[int, int, int, int] | None]:
    if config is None:
        config = TileConfig()
    if config.spacing_x_pt < 0 or config.spacing_y_pt < 0:
        raise ValueError()
    if font_size_pt is None:
        font_size_pt = compute_font_size_pt()

    font_size_px = max(1, pt_to_px(points = font_size_pt, dpi = dpi))
    spacing_x_px = pt_to_px(points = config.spacing_x_pt, dpi = dpi)
    spacing_y_px = pt_to_px(points = config.spacing_y_pt, dpi = dpi)
    crop_w, crop_h = _resolve_crop_bounds_px(page_width_px = page_width_px, page_height_px = page_height_px,
                                             target_crop = config.target_crop)
    max_text_w = (crop_w - spacing_x_px) // 2
    if max_text_w <= 0:
        raise ValueError(f"Prompt tile width budget is non-positive (crop_w={crop_w}px, spacing_x={spacing_x_px}px).")

    line_spacing_px = max(1, int(round(font_size_px * config.line_spacing_ratio)))
    font = load_font(font_size = font_size_px, font_path = font_path)
    wrapped = wrap_prompt_text(prompt = prompt, font = font, max_width_px = max_text_w)
    lines = wrapped.splitlines()
    if not lines:
        lines = [""]

    probe = ImageDraw.Draw(Image.new("L", (1, 1), color = 0))
    ascent, descent = font.getmetrics()
    line_step = max(1, ascent + descent + line_spacing_px)

    line_bboxes: list[tuple[int, int, int, int] | None] = []
    max_line_w = 1
    for line in lines:
        if line:
            lb = probe.textbbox((0, 0), line, font = font)
            line_bboxes.append(lb)
            line_w = int(math.ceil(lb[2] - lb[0]))
            if line_w > max_line_w:
                max_line_w = line_w
        else:
            line_bboxes.append(None)

    pad = max(8, font_size_px)
    temp_w = max_line_w + 2 * pad
    temp_h = len(lines) * line_step + ascent + descent + 2 * pad
    temp = Image.new("L", (temp_w, temp_h), color = 0)
    temp_draw = ImageDraw.Draw(temp)

    marker_spans = _find_marker_spans_in_lines(lines = lines, marker_word = marker_word)
    if marker_spans:
        marker_temp: Image.Image | None = Image.new("L", (temp_w, temp_h), color = 0)
        marker_draw: ImageDraw.ImageDraw | None = ImageDraw.Draw(marker_temp)
    else:
        marker_temp = None
        marker_draw = None

    for line_idx, line in enumerate(lines):
        lb = line_bboxes[line_idx]
        if not line or lb is None:
            continue
        line_w = lb[2] - lb[0]
        x_draw = pad + (max_line_w - line_w) / 2.0 - lb[0]
        y_draw = pad + line_idx * line_step
        temp_draw.text((x_draw, y_draw), line, fill = 255, font = font)

        if marker_draw is not None:
            for span_line, c0, c1 in marker_spans:
                if span_line == line_idx:
                    word_slice = line[c0:c1]
                    prefix_adv = probe.textlength(line[:c1], font = font) - probe.textlength(word_slice, font = font)
                    marker_draw.text((x_draw + prefix_adv, y_draw), word_slice, fill = 255, font = font)

    tight = temp.getbbox()
    if tight is None:
        block = Image.new("L", (1, 1), color = 0)
        marker_block: Image.Image | None = None
    else:
        block = temp.crop(tight)
        if marker_temp is not None:
            marker_block = marker_temp.crop(tight)
        else:
            marker_block = None

    if config.rotation_deg != 0.0:
        block = block.rotate(config.rotation_deg, resample = Image.Resampling.BICUBIC, expand = True, fillcolor = 0)
        if marker_block is not None:
            marker_block = marker_block.rotate(config.rotation_deg, resample = Image.Resampling.BICUBIC,
                                               expand = True, fillcolor = 0)

    marker_rel_box: tuple[int, int, int, int] | None = None
    if marker_block is not None:
        if config.rotation_deg == 0.0:
            marker_rel_box = marker_block.getbbox()
        else:
            m_arr = np.asarray(marker_block, dtype = np.uint8)
            m_ys, m_xs = np.nonzero(m_arr >= 16)
            if m_ys.size > 0:
                marker_rel_box = (int(m_xs.min()), int(m_ys.min()), int(m_xs.max()) + 1, int(m_ys.max()) + 1)

    tile_w = block.width + spacing_x_px
    tile_h = block.height + spacing_y_px
    if tile_w + block.width > crop_w or tile_h + block.height > crop_h:
        raise ValueError(f"Prompt tile ({tile_w}x{tile_h}px, block {block.width}x{block.height}px) is too large "
            f"for target crop '{config.target_crop}' ({crop_w}x{crop_h}px) at {font_size_pt:.2f}pt.")

    pad_x = spacing_x_px // 2
    pad_y = spacing_y_px // 2
    tile = Image.new("L", (tile_w, tile_h), color = 0)
    tile.paste(block, (pad_x, pad_y))
    return tile, block, pad_x, pad_y, font_size_pt, marker_rel_box


def build_prompt_tile(prompt: str, page_width_px: int, page_height_px: int, dpi: int = 150,
                      font_size_pt: float | None = None, font_path: str | Path | None = None,
                      config: TileConfig | None = None,
                      marker_word: str | None = None) -> Image.Image:
    tile, _, _, _, _, _ = _build_prompt_tile_parts(prompt = prompt, page_width_px = page_width_px,
                                                   page_height_px = page_height_px, dpi = dpi,
                                                   font_size_pt = font_size_pt, font_path = font_path, config = config,
                                                   marker_word = marker_word)
    return tile


def _row_vertical_clearance(by0: int, by1: int, content_ys: np.ndarray, height_px: int) -> int:
    above = content_ys[content_ys < by0]
    below = content_ys[content_ys >= by1]
    if above.size > 0:
        dist_above = int(by0 - above.max())
    else:
        dist_above = height_px
    if below.size > 0:
        dist_below = int(below.min() - by1)
    else:
        dist_below = height_px
    return min(dist_above, dist_below)


def find_hybrid_y_offset(block_ink: np.ndarray, tile_w: int, tile_h: int, pad_x: int, pad_y: int,
                         content_map: np.ndarray, row_offset_frac: float) -> int:
    height_px, width_px = content_map.shape
    row_has_content = content_map.any(axis = 1)
    if not row_has_content.any():
        return 0

    block_h, block_w = block_ink.shape
    content_ys = np.flatnonzero(row_has_content)

    best_offset = 0
    best_score = (-1, -1, -1, -1)

    for y_offset in range(tile_h):
        intact_count = 0
        erased_px = 0
        min_clearance = height_px

        if y_offset > 0:
            row = -1
        else:
            row = 0

        while row * tile_h + y_offset < height_px:
            base_y = row * tile_h + y_offset
            by0 = base_y + pad_y
            by1 = by0 + block_h
            row_shift_px = int(round(((row * row_offset_frac) % 1.0) * tile_w))
            row += 1

            if by1 <= 0 or by0 >= height_px:
                continue

            cy0 = max(0, by0)
            cy1 = min(height_px, by1)
            row_in_bounds = (by0 >= 0) and (by1 <= height_px)
            band_has_content = bool(row_has_content[cy0:cy1].any())

            base_x = row_shift_px - tile_w
            if not band_has_content:
                if row_in_bounds:
                    clearance = _row_vertical_clearance(by0 = by0, by1 = by1, content_ys = content_ys,
                                                        height_px = height_px)
                    min_clearance = min(min_clearance, clearance)
                    while base_x < width_px:
                        bx0 = base_x + pad_x
                        if bx0 >= 0 and (bx0 + block_w) <= width_px:
                            intact_count += 1
                        base_x += tile_w
                continue

            while base_x < width_px:
                bx0 = base_x + pad_x
                bx1 = bx0 + block_w
                if bx1 > 0 and bx0 < width_px:
                    cx0 = max(0, bx0)
                    cx1 = min(width_px, bx1)
                    box_region = content_map[cy0:cy1, cx0:cx1]
                    if bool(box_region.any()):
                        overlap = int(np.count_nonzero(
                            box_region & block_ink[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]))
                        erased_px += overlap
                    elif row_in_bounds and bx0 >= 0 and bx1 <= width_px:
                        intact_count += 1
                base_x += tile_w

        score = (intact_count, -erased_px, min_clearance, -y_offset)
        if score > best_score:
            best_score = score
            best_offset = y_offset

    return best_offset


def _stamp_tile(canvas: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
    canvas_h, canvas_w = canvas.shape
    tile_h, tile_w = tile.shape

    dst_x0 = max(0, x)
    dst_y0 = max(0, y)
    dst_x1 = min(canvas_w, x + tile_w)
    dst_y1 = min(canvas_h, y + tile_h)
    if dst_x0 >= dst_x1 or dst_y0 >= dst_y1:
        return

    src_x0 = dst_x0 - x
    src_y0 = dst_y0 - y
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    np.maximum(canvas[dst_y0:dst_y1, dst_x0:dst_x1], tile[src_y0:src_y1, src_x0:src_x1],
               out = canvas[dst_y0:dst_y1, dst_x0:dst_x1])


def render_tiled_prompt_layout(prompt: str, width_px: int, height_px: int, dpi: int = 150,
                               font_size_pt: float | None = None, font_path: str | Path | None = None,
                               config: TileConfig | None = None, placement_mode: PlacementMode = "avoid",
                               keepout_mask: np.ndarray | None = None,
                               content_map: np.ndarray | None = None,
                               marker_word: str | None = None) -> TileLayout:
    if config is None:
        config = TileConfig()
    if config.jitter_x_pt < 0 or config.jitter_y_pt < 0:
        raise ValueError()
    if (config.jitter_x_pt > 0 or config.jitter_y_pt > 0) and config.jitter_seed is None:
        raise ValueError()
    if placement_mode not in ("under", "avoid", "hybrid"):
        raise ValueError()

    if font_size_pt is not None:
        resolved_font_size_pt = font_size_pt
    else:
        resolved_font_size_pt = compute_font_size_pt()

    canvas = np.zeros((height_px, width_px), dtype = np.uint8)
    if not prompt or not prompt.strip():
        return TileLayout(mask = Image.fromarray(canvas, mode = "L"), copy_boxes = (), intact_boxes = (),
                          stamped_copies = (), y_offset_px = 0, font_size_pt = resolved_font_size_pt,
                          tile_size_px = (0, 0), block_size_px = (0, 0))

    tile_img, block_img, pad_x, pad_y, resolved_font_size_pt, marker_rel_box = _build_prompt_tile_parts(
        prompt = prompt, page_width_px = width_px, page_height_px = height_px, dpi = dpi,
        font_size_pt = resolved_font_size_pt, font_path = font_path, config = config, marker_word = marker_word)
    tile_arr = np.asarray(tile_img, dtype = np.uint8)
    block_ink = np.asarray(block_img, dtype = np.uint8) > 0
    tile_h, tile_w = tile_arr.shape
    block_h, block_w = block_ink.shape

    keepout_bool: np.ndarray | None = None
    if keepout_mask is not None:
        keepout_bool = np.asarray(keepout_mask, dtype = bool)
        if keepout_bool.shape != (height_px, width_px):
            raise ValueError()

    shift_map: np.ndarray | None = None
    if placement_mode == "hybrid":
        if content_map is not None:
            source_map: np.ndarray | None = content_map
        else:
            source_map = keepout_bool
        if source_map is not None:
            shift_map = np.asarray(source_map, dtype = bool)
            if shift_map.shape != (height_px, width_px):
                raise ValueError()

    if placement_mode == "hybrid" and shift_map is not None:
        intact_map: np.ndarray | None = shift_map
    else:
        intact_map = keepout_bool

    y_offset_px = 0
    if shift_map is not None:
        y_offset_px = find_hybrid_y_offset(block_ink = block_ink, tile_w = tile_w, tile_h = tile_h, pad_x = pad_x,
                                           pad_y = pad_y, content_map = shift_map,
                                           row_offset_frac = config.row_offset_frac)

    jitter_x_px = pt_to_px(points = config.jitter_x_pt, dpi = dpi)
    jitter_y_px = pt_to_px(points = config.jitter_y_pt, dpi = dpi)
    if jitter_x_px > 0 or jitter_y_px > 0:
        rng: np.random.Generator | None = np.random.default_rng(config.jitter_seed)
    else:
        rng = None

    copy_boxes: list[tuple[int, int, int, int]] = []
    intact_boxes: list[tuple[int, int, int, int]] = []
    stamped_copies: list[StampedCopy] = []

    if y_offset_px > 0 or jitter_y_px > 0:
        start_row = -1
    else:
        start_row = 0

    row = start_row
    while row * tile_h + y_offset_px - jitter_y_px < height_px:
        base_y = row * tile_h + y_offset_px
        row_shift_px = int(round(((row * config.row_offset_frac) % 1.0) * tile_w))
        start_x = row_shift_px - tile_w
        if jitter_x_px > 0:
            start_x -= tile_w

        base_x = start_x
        while base_x - jitter_x_px < width_px:
            if rng is not None and jitter_x_px > 0:
                dx = int(rng.integers(-jitter_x_px, jitter_x_px + 1))
            else:
                dx = 0
            if rng is not None and jitter_y_px > 0:
                dy = int(rng.integers(-jitter_y_px, jitter_y_px + 1))
            else:
                dy = 0

            x = base_x + dx
            y = base_y + dy
            _stamp_tile(canvas = canvas, tile = tile_arr, x = x, y = y)

            bx0 = x + pad_x
            by0 = y + pad_y
            bx1 = bx0 + block_w
            by1 = by0 + block_h

            if bx1 > 0 and by1 > 0 and bx0 < width_px and by0 < height_px:
                in_bounds = (bx0 >= 0) and (by0 >= 0) and (bx1 <= width_px) and (by1 <= height_px)
                if in_bounds:
                    copy_boxes.append((bx0, by0, bx1, by1))
                    if intact_map is None:
                        intact_on_page = True
                    else:
                        intact_on_page = not bool(np.any(intact_map[by0:by1, bx0:bx1]))
                    if intact_on_page:
                        intact_boxes.append((bx0, by0, bx1, by1))
                else:
                    intact_on_page = False

                px0 = max(0, bx0)
                py0 = max(0, by0)
                px1 = min(width_px, bx1)
                py1 = min(height_px, by1)
                copy_ink_slice = block_ink[py0 - by0:py1 - by0, px0 - bx0:px1 - bx0]
                if keepout_bool is not None:
                    surviving_slice = copy_ink_slice & (~keepout_bool[py0:py1, px0:px1])
                else:
                    surviving_slice = copy_ink_slice
                s_ys, s_xs = np.nonzero(surviving_slice)
                if s_ys.size > 0:
                    surviving_box_px: tuple[int, int, int, int] | None = (
                        px0 + int(s_xs.min()),
                        py0 + int(s_ys.min()),
                        px0 + int(s_xs.max()) + 1,
                        py0 + int(s_ys.max()) + 1,
                    )
                else:
                    surviving_box_px = None

                if marker_rel_box is not None:
                    rmx0, rmy0, rmx1, rmy1 = marker_rel_box
                    mx0 = bx0 + rmx0
                    my0 = by0 + rmy0
                    mx1 = bx0 + rmx1
                    my1 = by0 + rmy1
                    marker_box_px: tuple[int, int, int, int] | None = (mx0, my0, mx1, my1)
                    marker_in_bounds = (mx0 >= 0) and (my0 >= 0) and (mx1 <= width_px) and (my1 <= height_px)
                    if marker_in_bounds:
                        if intact_map is None:
                            marker_intact_on_page: bool | None = True
                        else:
                            marker_intact_on_page = not bool(np.any(intact_map[my0:my1, mx0:mx1]))
                    else:
                        marker_intact_on_page = False
                else:
                    marker_box_px = None
                    marker_intact_on_page = None

                stamped_copies.append(StampedCopy(
                    box_px = (bx0, by0, bx1, by1),
                    intact_on_page = intact_on_page,
                    marker_box_px = marker_box_px,
                    marker_intact_on_page = marker_intact_on_page,
                    surviving_box_px = surviving_box_px,
                ))

            base_x += tile_w
        row += 1

    if keepout_bool is not None:
        canvas[keepout_bool] = 0

    return TileLayout(mask = Image.fromarray(canvas, mode = "L"), copy_boxes = tuple(copy_boxes),
                      intact_boxes = tuple(intact_boxes), stamped_copies = tuple(stamped_copies),
                      y_offset_px = y_offset_px, font_size_pt = resolved_font_size_pt,
                      tile_size_px = (tile_w, tile_h), block_size_px = (block_w, block_h))


def render_tiled_prompt_mask(prompt: str, width_px: int, height_px: int, dpi: int = 150,
                             font_size_pt: float | None = None, font_path: str | Path | None = None,
                             config: TileConfig | None = None, placement_mode: PlacementMode = "avoid",
                             keepout_mask: np.ndarray | None = None,
                             content_map: np.ndarray | None = None,
                             marker_word: str | None = None) -> Image.Image:
    layout = render_tiled_prompt_layout(prompt = prompt, width_px = width_px, height_px = height_px, dpi = dpi,
                                        font_size_pt = font_size_pt, font_path = font_path, config = config,
                                        placement_mode = placement_mode, keepout_mask = keepout_mask,
                                        content_map = content_map, marker_word = marker_word)
    return layout.mask


def _sliding_window_coverage(boxes: Sequence[tuple[int, int, int, int]], width_px: int, height_px: int,
                             crop_w: int, crop_h: int) -> float:
    if not boxes or crop_w <= 0 or crop_h <= 0:
        return 0.0
    max_x = max(0, width_px - crop_w)
    max_y = max(0, height_px - crop_h)
    covered = np.zeros((max_y + 1, max_x + 1), dtype = bool)
    for bx0, by0, bx1, by1 in boxes:
        ox0 = max(0, bx1 - crop_w)
        ox1 = min(max_x, bx0)
        oy0 = max(0, by1 - crop_h)
        oy1 = min(max_y, by0)
        if ox0 <= ox1 and oy0 <= oy1:
            covered[oy0:oy1 + 1, ox0:ox1 + 1] = True
    return round(float(covered.mean()), 4)


def compute_crop_coverage(intact_boxes: tuple[tuple[int, int, int, int], ...], width_px: int, height_px: int,
                          dpi: int, content_map: np.ndarray | None = None,
                          stamped_copies: Sequence[StampedCopy] | None = None,
                          blocks_px: Sequence[tuple[int, int, int, int]] | None = None) -> dict[str, object]:
    if stamped_copies is not None:
        copy_dicts = _stamped_copies_to_px_dicts(stamped_copies = stamped_copies)
        marker_intact_boxes: list[tuple[int, int, int, int]] = []
        has_marker_info = False
        for copy in stamped_copies:
            if copy.marker_box_px is not None and copy.marker_intact_on_page is not None:
                has_marker_info = True
                if copy.marker_intact_on_page:
                    marker_intact_boxes.append(copy.marker_box_px)
    else:
        copy_dicts = [
            {
                "box_px": b,
                "intact_on_page": True,
                "marker_box_px": None,
                "marker_intact_on_page": None,
                "surviving_box_px": b,
            }
            for b in intact_boxes
        ]
        marker_intact_boxes = []
        has_marker_info = False

    results: dict[str, object] = {}
    for crop_name, spec in SHARED_CROPS.items():
        if crop_name == "whole_page":
            counts = count_prompt_copies_in_box(prompt_copies = copy_dicts,
                                                crop_box = (0, 0, width_px, height_px))
            if counts["complete_copies"] is not None and counts["complete_copies"] > 0:
                share = 1.0
            else:
                share = 0.0
            results[crop_name] = {
                "complete_copy_share": share,
                **counts,
            }
            continue

        if crop_name == "half_page":
            if spec.width_frac is not None:
                crop_w = int(width_px * spec.width_frac)
            else:
                crop_w = width_px
            if spec.height_frac is not None:
                crop_h = int(height_px * spec.height_frac)
            else:
                crop_h = height_px

            complete_share = _sliding_window_coverage(boxes = intact_boxes, width_px = width_px,
                                                      height_px = height_px, crop_w = crop_w, crop_h = crop_h)
            if has_marker_info:
                marker_share: float | None = _sliding_window_coverage(
                    boxes = marker_intact_boxes, width_px = width_px, height_px = height_px,
                    crop_w = crop_w, crop_h = crop_h)
            else:
                marker_share = None

            max_x = max(0, width_px - crop_w)
            max_y = max(0, height_px - crop_h)
            pos_boxes = {
                "top": (max_x // 2, 0, max_x // 2 + crop_w, crop_h),
                "center": (max_x // 2, max_y // 2, max_x // 2 + crop_w, max_y // 2 + crop_h),
                "bottom": (max_x // 2, max_y, max_x // 2 + crop_w, max_y + crop_h),
            }
            position_counts: dict[str, dict[str, int | None]] = {}
            for pos_name, pbox in pos_boxes.items():
                position_counts[pos_name] = count_prompt_copies_in_box(prompt_copies = copy_dicts, crop_box = pbox)

            results[crop_name] = {
                "complete_copy_share": complete_share,
                "marker_word_share": marker_share,
                "positions": position_counts,
            }
            continue

        if crop_name == "tight_text":
            if content_map is None:
                results[crop_name] = None
                continue
            tight_box = compute_tight_text_box(content_map = content_map, dpi = dpi, padding_pt = spec.padding_pt)
            if tight_box is None:
                results[crop_name] = None
                continue
            counts = count_prompt_copies_in_box(prompt_copies = copy_dicts, crop_box = tight_box)
            if counts["complete_copies"] is not None and counts["complete_copies"] > 0:
                share = 1.0
            else:
                share = 0.0
            results[crop_name] = {
                "complete_copy_share": share,
                "box_pt": _box_px_to_pt(box_px = tight_box, dpi = dpi),
                **counts,
            }
            continue

        if spec.block_count is not None:
            if blocks_px is None or len(blocks_px) < spec.block_count:
                results[crop_name] = None
                continue
            window_count = len(blocks_px) - spec.block_count + 1
            windows_info: list[dict[str, object]] = []
            complete_hits = 0
            marker_hits = 0
            partial_hits = 0
            total_complete = 0
            total_marker = 0
            total_partial = 0

            for start_idx in range(window_count):
                wbox = compute_block_window_box_px(
                    blocks_px = blocks_px, start_block = start_idx, block_count = spec.block_count,
                    width_px = width_px, height_px = height_px, dpi = dpi, padding_pt = spec.padding_pt)
                counts = count_prompt_copies_in_box(prompt_copies = copy_dicts, crop_box = wbox)
                c_num = int(counts["complete_copies"] or 0)
                p_num = int(counts["partial_copies"] or 0)
                total_complete += c_num
                total_partial += p_num
                if c_num > 0:
                    complete_hits += 1
                if p_num > 0 or c_num > 0:
                    partial_hits += 1

                m_val = counts["marker_word_copies"]
                if m_val is not None:
                    total_marker += int(m_val)
                    if int(m_val) > 0:
                        marker_hits += 1

                windows_info.append({
                    "start_block": start_idx,
                    "block_indices": list(range(start_idx, start_idx + spec.block_count)),
                    "box_pt": _box_px_to_pt(box_px = wbox, dpi = dpi),
                    **counts,
                })

            if has_marker_info:
                m_share: float | None = round(marker_hits / window_count, 4)
                m_mean: float | None = round(total_marker / window_count, 4)
            else:
                m_share = None
                m_mean = None

            results[crop_name] = {
                "window_count": window_count,
                "complete_copy_share": round(complete_hits / window_count, 4),
                "marker_word_share": m_share,
                "any_copy_share": round(partial_hits / window_count, 4),
                "mean_complete_copies": round(total_complete / window_count, 4),
                "mean_marker_word_copies": m_mean,
                "mean_partial_copies": round(total_partial / window_count, 4),
                "windows": windows_info,
            }

    return results