from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np
import pypdfium2 as pdfium
import sys
import warnings
from src.crops import CropName, CropPosition, POINTS_PER_INCH, SHARED_CROPS, compute_block_window_box_px
from src.generator.prompt_page import PAGE_HEIGHT_PT, PAGE_WIDTH_PT, build_content_map, build_ink_map
from src.ss_simulator.crop import (
    DEFAULT_VIEWER_BG_RGB,
    DEFAULT_WHOLE_PAGE_HEIGHT_FRAC,
    apply_crop,
    apply_screen_limit,
    blocks_pt_to_px,
    compute_final_page_box_px,
    compute_visible_screen_area,
    count_copies_in_rendered_box,
    filter_block_crop_box,
)
from src.ss_simulator.encode import EncodeFormat, SubsamplingName, save_encoded
from src.ss_simulator.records import (
    DEFAULT_GEMINI_MEDIA_RESOLUTION,
    DEFAULT_OPENAI_DETAIL,
    DEFAULT_TARGET_MODELS,
    build_screenshot_record,
    compute_file_sha256,
    compute_model_image_sizes,
    get_git_status,
    load_generator_metadata,
    load_page_blocks_pt,
    load_page_content_boxes_pt,
    load_page_prompt_copies_pt,
    load_page_sizes_pt,
    save_record,
    validate_generator_json,
)
from src.ss_simulator.renderers import get_renderer
from src.ss_simulator.renderers.base import BASE_DPI, PdfRenderer, RenderResult
from src.ss_simulator.renderers.pdfium import PdfiumRenderer
from src.ss_simulator.theme import ThemeName, apply_theme

DEFAULT_SNIP_DPI = 120.0

@dataclass(frozen = True)
class EncodingSpec:
    fmt: EncodeFormat = "png"
    quality: int = 85
    subsampling: SubsamplingName = "4:2:0"

@dataclass(frozen = True)
class ScenarioGridConfig:
    renderer: str = "pdfium"
    subpixel_text: bool = False
    image_smoothing: bool = True
    scalings: tuple[float, ...] = (1.0, 1.25)
    zooms: tuple[float, ...] = (1.0,)
    screen_sizes_px: tuple[tuple[int, int] | None, ...] = ((1920, 1080),)
    taskbar_height_100_px: float | None = None
    browser_toolbar_height_100_px: float | None = None
    browser_side_chrome_100_px: float = 0.0
    crops: tuple[CropName, ...] = ("whole_page", "half_page", "tight_text", "blocks_1", "blocks_2", "blocks_3")
    half_page_positions: tuple[CropPosition, ...] = ("top",)
    max_block_starts: int | None = 2
    whole_page_height_frac: float = DEFAULT_WHOLE_PAGE_HEIGHT_FRAC
    skip_all_blocks_crop: bool = True
    themes: tuple[ThemeName, ...] = ("light", "dark_invert")
    encodings: tuple[EncodingSpec, ...] = (
        EncodingSpec(fmt = "png"),
        EncodingSpec(fmt = "jpeg", quality = 90, subsampling = "4:4:4"),
        EncodingSpec(fmt = "jpeg", quality = 85, subsampling = "4:2:0"),
        EncodingSpec(fmt = "jpeg", quality = 70, subsampling = "4:2:0"),
    )
    seeds: tuple[int, ...] = (0,)
    viewer_margin_px: int = 0
    pages: tuple[int, ...] | None = None
    skip_cached: bool = True
    allow_no_generator_json: bool = False
    target_models: tuple[str, ...] = DEFAULT_TARGET_MODELS
    openai_detail: str | None = DEFAULT_OPENAI_DETAIL
    gemini_media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION

def build_scenario_id(params: dict[str, object]) -> str:
    canonical = json.dumps(params, sort_keys = True, separators = (",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

def is_scenario_cached(image_path: Path, json_path: Path, expected_pdf_sha256: str,
                       expected_renderer_version: str | None = None,
                       expected_generator_json_sha256: str | None = None,
                       expected_scenario_id: str | None = None,
                       expected_scenario_settings: dict[str, object] | None = None) -> bool:
    if not image_path.exists() or not json_path.exists():
        return False
    try:
        record = json.loads(json_path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return False
    if record.get("source_pdf_sha256") != expected_pdf_sha256:
        return False
    if record.get("generator_json_sha256") != expected_generator_json_sha256:
        return False
    if expected_scenario_id is not None and record.get("scenario_id") != expected_scenario_id:
        return False
    scenario = record.get("scenario")
    if not isinstance(scenario, dict):
        return False
    if expected_renderer_version is not None and scenario.get("renderer_version") != expected_renderer_version:
        return False
    if expected_scenario_settings is not None and scenario != expected_scenario_settings:
        return False
    return True

def _refresh_cached_model_sizing_if_needed(json_path: Path,
                                           target_models: tuple[str, ...],
                                           openai_detail: str | None,
                                           gemini_media_resolution: str) -> None:
    record = json.loads(json_path.read_text(encoding = "utf-8"))
    raw_size = record.get("image_size_px")
    if not isinstance(raw_size, list) or len(raw_size) != 2:
        return
    expected_sizing = compute_model_image_sizes(
        width_px = int(raw_size[0]),
        height_px = int(raw_size[1]),
        target_models = target_models,
        openai_detail = openai_detail,
        gemini_media_resolution = gemini_media_resolution,
    )
    if record.get("model_image_sizes") != expected_sizing:
        record["model_image_sizes"] = expected_sizing
        save_record(record = record, json_path = json_path)

def load_run_manifest(manifest_path: str | Path) -> list[tuple[Path, Path]]:
    """Read a run manifest written by run_scenario_grid and return its (image_path, json_path) pairs."""
    data = json.loads(Path(manifest_path).read_text(encoding = "utf-8"))
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"Run manifest is missing 'entries' list: {Path(manifest_path).as_posix()}")
    pairs: list[tuple[Path, Path]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        img_str = entry.get("image")
        rec_str = entry.get("record")
        if isinstance(img_str, str) and isinstance(rec_str, str):
            pairs.append((Path(img_str), Path(rec_str)))
    return pairs

def load_all_run_manifests(output_dir: str | Path) -> list[tuple[Path, Path]]:
    """Read every *_run_manifest.json in output_dir and return deduplicated (image_path, json_path) pairs."""
    folder = Path(output_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Output directory not found: {folder.as_posix()}")
    manifest_paths = sorted(folder.glob("*_run_manifest.json"))
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[Path, Path]] = []
    for manifest_path in manifest_paths:
        for img_path, rec_path in load_run_manifest(manifest_path = manifest_path):
            key = (img_path.as_posix(), rec_path.as_posix())
            if key not in seen:
                seen.add(key)
                pairs.append((img_path, rec_path))
    return pairs

def load_grid_config(config_path: str | Path) -> ScenarioGridConfig:
    defaults = ScenarioGridConfig()
    raw = json.loads(Path(config_path).read_text(encoding = "utf-8"))

    if "encodings" in raw:
        encodings = tuple(EncodingSpec(**enc) for enc in raw["encodings"])
    else:
        encodings = defaults.encodings

    if "screen_sizes_px" in raw:
        screen_size_list: list[tuple[int, int] | None] = []
        for size in raw["screen_sizes_px"]:
            if size is not None:
                screen_size_list.append((int(size[0]), int(size[1])))
            else:
                screen_size_list.append(None)
        screen_sizes = tuple(screen_size_list)
    else:
        screen_sizes = defaults.screen_sizes_px

    if raw.get("pages") is not None:
        pages: tuple[int, ...] | None = tuple(raw["pages"])
    else:
        pages = None

    if "target_models" in raw and raw["target_models"] is not None:
        target_models = tuple(str(m) for m in raw["target_models"])
    else:
        target_models = defaults.target_models

    if "openai_detail" in raw:
        if raw["openai_detail"] is not None:
            openai_detail: str | None = str(raw["openai_detail"])
        else:
            openai_detail = None
    else:
        openai_detail = defaults.openai_detail

    if "taskbar_height_100_px" in raw and raw["taskbar_height_100_px"] is not None:
        taskbar_100: float | None = float(raw["taskbar_height_100_px"])
    else:
        taskbar_100 = defaults.taskbar_height_100_px

    if "browser_toolbar_height_100_px" in raw and raw["browser_toolbar_height_100_px"] is not None:
        toolbar_100: float | None = float(raw["browser_toolbar_height_100_px"])
    else:
        toolbar_100 = defaults.browser_toolbar_height_100_px

    if "max_block_starts" in raw:
        if raw["max_block_starts"] is not None:
            max_block_starts: int | None = int(raw["max_block_starts"])
        else:
            max_block_starts = None
    else:
        max_block_starts = defaults.max_block_starts

    return ScenarioGridConfig(
        renderer = raw.get("renderer", defaults.renderer),
        subpixel_text = raw.get("subpixel_text", defaults.subpixel_text),
        image_smoothing = raw.get("image_smoothing", defaults.image_smoothing),
        scalings = tuple(raw.get("scalings", defaults.scalings)),
        zooms = tuple(raw.get("zooms", defaults.zooms)),
        screen_sizes_px = screen_sizes,
        taskbar_height_100_px = taskbar_100,
        browser_toolbar_height_100_px = toolbar_100,
        browser_side_chrome_100_px = float(raw.get("browser_side_chrome_100_px", defaults.browser_side_chrome_100_px)),
        crops = tuple(raw.get("crops", defaults.crops)),
        half_page_positions = tuple(raw.get("half_page_positions", defaults.half_page_positions)),
        max_block_starts = max_block_starts,
        whole_page_height_frac = float(raw.get("whole_page_height_frac", defaults.whole_page_height_frac)),
        skip_all_blocks_crop = bool(raw.get("skip_all_blocks_crop", defaults.skip_all_blocks_crop)),
        themes = tuple(raw.get("themes", defaults.themes)),
        encodings = encodings,
        seeds = tuple(raw.get("seeds", defaults.seeds)),
        viewer_margin_px = raw.get("viewer_margin_px", defaults.viewer_margin_px),
        pages = pages,
        skip_cached = raw.get("skip_cached", defaults.skip_cached),
        allow_no_generator_json = bool(raw.get("allow_no_generator_json", defaults.allow_no_generator_json)),
        target_models = target_models,
        openai_detail = openai_detail,
        gemini_media_resolution = str(raw.get("gemini_media_resolution", defaults.gemini_media_resolution)),
    )

def _build_renderer(cfg: ScenarioGridConfig) -> PdfRenderer:
    if cfg.renderer == "pdfium":
        return get_renderer(name = cfg.renderer, subpixel_text = cfg.subpixel_text,
                            image_smoothing = cfg.image_smoothing)
    return get_renderer(name = cfg.renderer)

def _get_page_count(pdf_path: Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()

def _extract_text_box_px(rendered_rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    ink_map = build_ink_map(background = rendered_rgb)
    content_map = build_content_map(ink_map = ink_map)
    ys, xs = np.nonzero(content_map)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

def _resolve_and_validate_generator_json(pdf_path: Path, pdf_sha256: str,
                                         generator_json_path: str | Path | None,
                                         allow_no_generator_json: bool) -> tuple[Path | None, str | None]:
    if generator_json_path is not None:
        target = Path(generator_json_path)
        _, json_sha256 = validate_generator_json(generator_json_path = target, expected_pdf_sha256 = pdf_sha256)
        return target, json_sha256

    if allow_no_generator_json:
        return None, None

    sidecar = pdf_path.with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"Missing generator JSON for {pdf_path.as_posix()} (expected {sidecar.as_posix()}). "
            f"Pass generator_json_path or set allow_no_generator_json=True for non-generator PDFs."
        )

    _, json_sha256 = validate_generator_json(generator_json_path = sidecar, expected_pdf_sha256 = pdf_sha256)
    return sidecar, json_sha256

def _select_page_block_starts(blocks_pt: list[list[float]], block_count: int,
                              page_width_pt: float, page_height_pt: float,
                              padding_pt: float, whole_page_height_frac: float,
                              skip_all_blocks_crop: bool, max_starts: int | None,
                              seed: int, page_index: int) -> tuple[list[int], list[int], dict[int, str]]:
    """Choose block start indices once per (page, block_count, seed) in page-point space.

    Keeps the selected questions identical across display scalings, zoom levels, and screen sizes.
    """
    if seed < 0 or page_index < 0:
        raise ValueError("seed and page_index must be non-negative.")

    total_blocks = len(blocks_pt)
    if block_count <= 0 or total_blocks < block_count:
        return [], [], {}

    page_valid_starts: list[int] = []
    page_skipped_reasons: dict[int, str] = {}
    window_count = total_blocks - block_count + 1
    for start_idx in range(window_count):
        selected = blocks_pt[start_idx:start_idx + block_count]
        x0 = max(0.0, min(b[0] for b in selected) - padding_pt)
        y0 = max(0.0, min(b[1] for b in selected) - padding_pt)
        x1 = min(page_width_pt, max(b[2] for b in selected) + padding_pt)
        y1 = min(page_height_pt, max(b[3] for b in selected) + padding_pt)
        crop_w_pt = x1 - x0
        crop_h_pt = y1 - y0

        if crop_w_pt <= 0.0 or crop_h_pt <= 0.0:
            page_skipped_reasons[start_idx] = "empty_box"
        elif skip_all_blocks_crop and total_blocks > 1 and block_count >= total_blocks:
            page_skipped_reasons[start_idx] = "covers_all_blocks"
        elif crop_h_pt >= page_height_pt * whole_page_height_frac:
            page_skipped_reasons[start_idx] = "whole_page_height"
        else:
            page_valid_starts.append(start_idx)

    if not page_valid_starts:
        return [], page_valid_starts, page_skipped_reasons

    if max_starts is None or max_starts >= len(page_valid_starts):
        chosen_starts = list(page_valid_starts)
    else:
        if max_starts <= 0:
            raise ValueError("max_starts must be positive or None.")
        rng = np.random.default_rng([seed, page_index, block_count])
        chosen = rng.choice(page_valid_starts, size = max_starts, replace = False)
        chosen_starts = sorted(int(i) for i in chosen)

    return chosen_starts, page_valid_starts, page_skipped_reasons

def _record_skip(skipped_by_crop: dict[str, dict[str, int]], crop_name: str, reason: str,
                 count: int = 1) -> None:
    if count <= 0:
        return
    if crop_name not in skipped_by_crop:
        skipped_by_crop[crop_name] = {}
    if reason not in skipped_by_crop[crop_name]:
        skipped_by_crop[crop_name][reason] = 0
    skipped_by_crop[crop_name][reason] += count

def run_stage1_screenshot(pdf_path: str | Path, output_dir: str | Path, page_index: int = 0,
                          dpi: float = DEFAULT_SNIP_DPI, subpixel_text: bool = True,
                          image_smoothing: bool = True,
                          generator_json_path: str | Path | None = None,
                          marker_word: str | None = None,
                          allow_no_generator_json: bool = False,
                          target_models: tuple[str, ...] | list[str] | None = None,
                          openai_detail: str | None = DEFAULT_OPENAI_DETAIL,
                          gemini_media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION) -> tuple[Path, Path]:
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    pdf_sha256 = compute_file_sha256(path = pdf_path)
    resolved_gen_json, gen_json_sha256 = _resolve_and_validate_generator_json(
        pdf_path = pdf_path,
        pdf_sha256 = pdf_sha256,
        generator_json_path = generator_json_path,
        allow_no_generator_json = allow_no_generator_json,
    )
    commit_hash, git_dirty = get_git_status()
    page_prompt_copies_pt = load_page_prompt_copies_pt(generator_json_path = resolved_gen_json)
    scaling = round(dpi / BASE_DPI, 4)

    renderer = PdfiumRenderer(subpixel_text = subpixel_text, image_smoothing = image_smoothing)
    try:
        rendered = renderer.render(pdf_path = pdf_path, page_index = page_index, scaling = scaling, zoom = 1.0,
                                   dpi = dpi)
        renderer_version = renderer.version
    finally:
        renderer.close()

    themed, theme_info = apply_theme(image = rendered.image, theme = "light")
    cropped, crop_info = apply_crop(image = themed, spec = SHARED_CROPS["whole_page"], dpi = dpi)
    limited, screen_info = apply_screen_limit(image = cropped, screen_size_px = None)

    if resolved_gen_json is not None and page_index in page_prompt_copies_pt:
        final_page_box = compute_final_page_box_px(crop_info = crop_info, screen_info = screen_info)
        copy_counts: dict[str, int | None] | None = count_copies_in_rendered_box(
            prompt_copies_pt = page_prompt_copies_pt[page_index], page_box_px = final_page_box, dpi = dpi)
    else:
        copy_counts = None

    scenario_settings: dict[str, object] = {
        "scaling": scaling,
        "zoom": 1.0,
        "effective_dpi": float(dpi),
        "screen_size_px": None,
        "crop_name": "whole_page",
        "crop_position": "center",
        "crop_padding_pt": SHARED_CROPS["whole_page"].padding_pt,
        "theme": "light",
        "seed": 0,
        "encoding": asdict(EncodingSpec(fmt = "png")),
        "subpixel_text": subpixel_text,
        "image_smoothing": image_smoothing,
        "renderer_version": renderer_version,
    }
    scenario_id = build_scenario_id(params = {
        "source_pdf_sha256": pdf_sha256,
        "generator_json_sha256": gen_json_sha256,
        "page_index": page_index,
        "renderer": renderer.name,
        **scenario_settings,
    })
    stem = f"{pdf_path.stem}_p{page_index + 1:03d}_{renderer.name}_{int(round(dpi))}dpi_{scenario_id}"

    png_path, encode_info = save_encoded(image = limited, output_path = output_dir / f"{stem}.png", dpi = dpi,
                                         fmt = "png")
    record = build_screenshot_record(pdf_path = pdf_path, image_path = png_path, render_result = rendered,
                                     crop_info = crop_info, encode_info = encode_info,
                                     source_pdf_sha256 = pdf_sha256, theme_info = theme_info,
                                     screen_info = screen_info, scenario_id = scenario_id,
                                     scenario_settings = scenario_settings,
                                     image_size_px = (int(limited.shape[1]), int(limited.shape[0])),
                                     generator_json_path = resolved_gen_json,
                                     generator_json_sha256 = gen_json_sha256,
                                     marker_word = marker_word,
                                     prompt_copy_counts = copy_counts,
                                     simulator_commit = commit_hash,
                                     simulator_git_dirty = git_dirty,
                                     target_models = target_models,
                                     openai_detail = openai_detail,
                                     gemini_media_resolution = gemini_media_resolution)
    json_path = save_record(record = record, json_path = output_dir / f"{stem}.json")
    return png_path, json_path

def run_scenario_grid(pdf_path: str | Path, output_dir: str | Path,
                      config: ScenarioGridConfig | None = None,
                      generator_json_path: str | Path | None = None,
                      marker_word: str | None = None,
                      allow_no_generator_json: bool | None = None,
                      manifest_path: str | Path | None = None) -> list[tuple[Path, Path]]:
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    if config is not None:
        cfg = config
    else:
        cfg = ScenarioGridConfig()

    if allow_no_generator_json is not None:
        resolved_allow_no_gen = allow_no_generator_json
    else:
        resolved_allow_no_gen = cfg.allow_no_generator_json

    pdf_sha256 = compute_file_sha256(path = pdf_path)
    resolved_gen_json, gen_json_sha256 = _resolve_and_validate_generator_json(
        pdf_path = pdf_path,
        pdf_sha256 = pdf_sha256,
        generator_json_path = generator_json_path,
        allow_no_generator_json = resolved_allow_no_gen,
    )
    commit_hash, git_dirty = get_git_status()
    gen_meta = load_generator_metadata(generator_json_path = resolved_gen_json)
    page_content_boxes_pt = load_page_content_boxes_pt(generator_json_path = resolved_gen_json)
    page_blocks_pt = load_page_blocks_pt(generator_json_path = resolved_gen_json)
    page_prompt_copies_pt = load_page_prompt_copies_pt(generator_json_path = resolved_gen_json)
    page_sizes_pt = load_page_sizes_pt(generator_json_path = resolved_gen_json)
    renderer = _build_renderer(cfg = cfg)

    page_count = _get_page_count(pdf_path = pdf_path)
    if cfg.pages is not None:
        page_indices = list(cfg.pages)
    else:
        page_indices = list(range(page_count))

    render_cache: dict[tuple[int, float, float, tuple[int, int] | None], RenderResult] = {}
    text_box_cache: dict[tuple[int, float, float, tuple[int, int] | None], tuple[int, int, int, int] | None] = {}
    outputs: list[tuple[Path, Path]] = []
    manifest_entries: list[dict[str, object]] = []
    skipped_by_crop: dict[str, dict[str, int]] = {}
    renderer_version: str | None = None

    try:
        renderer_version = renderer.version
        for page_index in page_indices:
            if page_index in page_sizes_pt:
                page_w_pt, page_h_pt = page_sizes_pt[page_index]
            else:
                page_w_pt, page_h_pt = PAGE_WIDTH_PT, PAGE_HEIGHT_PT

            # Choose block start indices once per (page, crop, seed) so scaling/zoom never swaps questions.
            page_block_choices: dict[tuple[CropName, int], tuple[list[int], list[int]]] = {}
            for crop_name in cfg.crops:
                spec = SHARED_CROPS[crop_name]
                if spec.block_count is None:
                    continue
                if resolved_gen_json is None or page_index not in page_blocks_pt:
                    _record_skip(skipped_by_crop = skipped_by_crop, crop_name = crop_name, reason = "no_blocks_in_json")
                    continue
                blocks_pt = page_blocks_pt[page_index]
                if len(blocks_pt) < spec.block_count:
                    _record_skip(skipped_by_crop = skipped_by_crop, crop_name = crop_name,
                                 reason = "insufficient_blocks")
                    continue
                for seed in cfg.seeds:
                    chosen_starts, page_valid_starts, page_skips = _select_page_block_starts(
                        blocks_pt = blocks_pt,
                        block_count = spec.block_count,
                        page_width_pt = page_w_pt,
                        page_height_pt = page_h_pt,
                        padding_pt = spec.padding_pt,
                        whole_page_height_frac = cfg.whole_page_height_frac,
                        skip_all_blocks_crop = cfg.skip_all_blocks_crop,
                        max_starts = cfg.max_block_starts,
                        seed = seed,
                        page_index = page_index,
                    )
                    for reason in page_skips.values():
                        _record_skip(skipped_by_crop = skipped_by_crop, crop_name = crop_name, reason = reason)
                    page_block_choices[(crop_name, seed)] = (chosen_starts, page_valid_starts)

            for scaling in cfg.scalings:
                for zoom in cfg.zooms:
                    effective_dpi = round(BASE_DPI * scaling * zoom, 4)
                    expected_page_w_px = max(1, int(round(page_w_pt * effective_dpi / POINTS_PER_INCH)))
                    expected_page_h_px = max(1, int(round(page_h_pt * effective_dpi / POINTS_PER_INCH)))

                    for screen_size in cfg.screen_sizes_px:
                        visible_size_px, chrome_info = compute_visible_screen_area(
                            screen_size_px = screen_size,
                            scaling = scaling,
                            taskbar_height_100_px = cfg.taskbar_height_100_px,
                            browser_toolbar_height_100_px = cfg.browser_toolbar_height_100_px,
                            browser_side_chrome_100_px = cfg.browser_side_chrome_100_px,
                        )
                        if cfg.renderer == "pdfjs":
                            cache_screen = screen_size
                        else:
                            cache_screen = None
                        cache_key = (page_index, scaling, zoom, cache_screen)

                        if screen_size is not None:
                            screen_size_json: list[int] | None = list(screen_size)
                        else:
                            screen_size_json = None
                        if visible_size_px is not None:
                            visible_size_json: list[int] | None = list(visible_size_px)
                        else:
                            visible_size_json = None

                        for crop_name in cfg.crops:
                            spec = SHARED_CROPS[crop_name]

                            if spec.block_count is not None:
                                if resolved_gen_json is None or page_index not in page_blocks_pt:
                                    continue
                                blocks_pt = page_blocks_pt[page_index]
                                if len(blocks_pt) < spec.block_count:
                                    continue
                                expected_blocks_px = blocks_pt_to_px(
                                    blocks_pt = blocks_pt, dpi = effective_dpi,
                                    width_px = expected_page_w_px, height_px = expected_page_h_px)

                                for seed in cfg.seeds:
                                    if (crop_name, seed) not in page_block_choices:
                                        continue
                                    chosen_starts, page_valid_starts = page_block_choices[(crop_name, seed)]
                                    for start_block in chosen_starts:
                                        expected_box_px = compute_block_window_box_px(
                                            blocks_px = expected_blocks_px,
                                            start_block = start_block,
                                            block_count = spec.block_count,
                                            width_px = expected_page_w_px,
                                            height_px = expected_page_h_px,
                                            dpi = effective_dpi,
                                            padding_pt = spec.padding_pt,
                                        )
                                        skip_reason = filter_block_crop_box(
                                            box_px = expected_box_px,
                                            page_width_px = expected_page_w_px,
                                            page_height_px = expected_page_h_px,
                                            block_count = spec.block_count,
                                            total_blocks = len(expected_blocks_px),
                                            visible_size_px = visible_size_px,
                                            whole_page_height_frac = cfg.whole_page_height_frac,
                                            skip_all_blocks_crop = cfg.skip_all_blocks_crop,
                                        )
                                        if skip_reason is not None:
                                            _record_skip(skipped_by_crop = skipped_by_crop, crop_name = crop_name,
                                                         reason = skip_reason)
                                            continue

                                        block_indices = list(range(start_block, start_block + spec.block_count))
                                        used_blocks_pt = [
                                            [round(float(v), 4) for v in blocks_pt[i]] for i in block_indices
                                        ]
                                        for theme in cfg.themes:
                                            for enc in cfg.encodings:
                                                scenario_settings: dict[str, object] = {
                                                    "scaling": scaling,
                                                    "zoom": zoom,
                                                    "effective_dpi": effective_dpi,
                                                    "screen_size_px": screen_size_json,
                                                    "visible_size_px": visible_size_json,
                                                    "taskbar_height_100_px": cfg.taskbar_height_100_px,
                                                    "browser_toolbar_height_100_px": cfg.browser_toolbar_height_100_px,
                                                    "browser_side_chrome_100_px": cfg.browser_side_chrome_100_px,
                                                    "crop_name": crop_name,
                                                    "crop_padding_pt": spec.padding_pt,
                                                    "block_count": spec.block_count,
                                                    "start_block": start_block,
                                                    "block_indices": block_indices,
                                                    "blocks_pt": used_blocks_pt,
                                                    "whole_page_height_frac": cfg.whole_page_height_frac,
                                                    "skip_all_blocks_crop": cfg.skip_all_blocks_crop,
                                                    "theme": theme,
                                                    "seed": seed,
                                                    "encoding": asdict(enc),
                                                    "viewer_margin_px": 0,
                                                    "subpixel_text": cfg.subpixel_text,
                                                    "image_smoothing": cfg.image_smoothing,
                                                    "renderer_version": renderer_version,
                                                }
                                                scenario_id = build_scenario_id(params = {
                                                    "source_pdf_sha256": pdf_sha256,
                                                    "generator_json_sha256": gen_json_sha256,
                                                    "page_index": page_index,
                                                    "renderer": renderer.name,
                                                    **scenario_settings,
                                                })
                                                if enc.fmt == "jpeg":
                                                    ext = "jpg"
                                                else:
                                                    ext = "png"
                                                stem = f"{pdf_path.stem}_p{page_index + 1:03d}_{scenario_id}"
                                                img_path = output_dir / f"{stem}.{ext}"
                                                json_path = output_dir / f"{stem}.json"

                                                if cfg.skip_cached and is_scenario_cached(
                                                        image_path = img_path, json_path = json_path,
                                                        expected_pdf_sha256 = pdf_sha256,
                                                        expected_renderer_version = renderer_version,
                                                        expected_generator_json_sha256 = gen_json_sha256,
                                                        expected_scenario_id = scenario_id,
                                                        expected_scenario_settings = scenario_settings):
                                                    _refresh_cached_model_sizing_if_needed(
                                                        json_path = json_path,
                                                        target_models = cfg.target_models,
                                                        openai_detail = cfg.openai_detail,
                                                        gemini_media_resolution = cfg.gemini_media_resolution,
                                                    )
                                                    outputs.append((img_path, json_path))
                                                    manifest_entries.append({
                                                        "scenario_id": scenario_id,
                                                        "page_index": page_index,
                                                        "crop_name": crop_name,
                                                        "scaling": scaling,
                                                        "zoom": zoom,
                                                        "theme": theme,
                                                        "cached": True,
                                                        "image": img_path.as_posix(),
                                                        "record": json_path.as_posix(),
                                                    })
                                                    continue

                                                if cache_key not in render_cache:
                                                    render_cache[cache_key] = renderer.render(
                                                        pdf_path = pdf_path, page_index = page_index,
                                                        scaling = scaling, zoom = zoom, dpi = effective_dpi,
                                                        screen_size_px = screen_size)
                                                rendered = render_cache[cache_key]

                                                themed, theme_info = apply_theme(image = rendered.image, theme = theme)
                                                cropped, crop_info = apply_crop(
                                                    image = themed, spec = spec, dpi = effective_dpi,
                                                    blocks_pt = blocks_pt, start_block = start_block,
                                                    valid_start_blocks = page_valid_starts, seed = seed)
                                                if visible_size_px is not None:
                                                    if cropped.shape[1] > visible_size_px[0]:
                                                        _record_skip(skipped_by_crop = skipped_by_crop,
                                                                     crop_name = crop_name, reason = "too_wide")
                                                        continue
                                                    if cropped.shape[0] > visible_size_px[1]:
                                                        _record_skip(skipped_by_crop = skipped_by_crop,
                                                                     crop_name = crop_name, reason = "too_tall")
                                                        continue

                                                limited, screen_info = apply_screen_limit(
                                                    image = cropped, screen_size_px = screen_size,
                                                    visible_size_px = visible_size_px, chrome_info = chrome_info)

                                                if page_index in page_prompt_copies_pt:
                                                    final_page_box = compute_final_page_box_px(
                                                        crop_info = crop_info, screen_info = screen_info)
                                                    copy_counts: dict[str, int | None] | None = (
                                                        count_copies_in_rendered_box(
                                                            prompt_copies_pt = page_prompt_copies_pt[page_index],
                                                            page_box_px = final_page_box, dpi = effective_dpi))
                                                else:
                                                    copy_counts = None

                                                saved_img, encode_info = save_encoded(
                                                    image = limited, output_path = img_path, dpi = effective_dpi,
                                                    fmt = enc.fmt, quality = enc.quality, subsampling = enc.subsampling)
                                                record = build_screenshot_record(
                                                    pdf_path = pdf_path, image_path = saved_img,
                                                    render_result = rendered, crop_info = crop_info,
                                                    encode_info = encode_info, source_pdf_sha256 = pdf_sha256,
                                                    theme_info = theme_info, screen_info = screen_info,
                                                    scenario_id = scenario_id, scenario_settings = scenario_settings,
                                                    image_size_px = (int(limited.shape[1]), int(limited.shape[0])),
                                                    generator_json_path = resolved_gen_json,
                                                    generator_json_sha256 = gen_json_sha256,
                                                    generator_metadata = gen_meta, marker_word = marker_word,
                                                    prompt_copy_counts = copy_counts,
                                                    simulator_commit = commit_hash,
                                                    simulator_git_dirty = git_dirty,
                                                    target_models = cfg.target_models,
                                                    openai_detail = cfg.openai_detail,
                                                    gemini_media_resolution = cfg.gemini_media_resolution)
                                                saved_json = save_record(record = record, json_path = json_path)
                                                outputs.append((saved_img, saved_json))
                                                manifest_entries.append({
                                                    "scenario_id": scenario_id,
                                                    "page_index": page_index,
                                                    "crop_name": crop_name,
                                                    "scaling": scaling,
                                                    "zoom": zoom,
                                                    "theme": theme,
                                                    "cached": False,
                                                    "image": saved_img.as_posix(),
                                                    "record": saved_json.as_posix(),
                                                })
                                continue

                            if crop_name == "half_page":
                                positions = cfg.half_page_positions
                            else:
                                positions = (spec.position,)

                            if crop_name == "whole_page":
                                viewer_margin_px = cfg.viewer_margin_px
                            else:
                                viewer_margin_px = 0

                            if viewer_margin_px > 0:
                                viewer_bg_json: list[int] | None = list(DEFAULT_VIEWER_BG_RGB)
                            else:
                                viewer_bg_json = None

                            page_box_pt: list[float] | None = None
                            tight_box_source: str | None = None
                            if crop_name == "tight_text":
                                if resolved_gen_json is not None and page_index in page_content_boxes_pt:
                                    page_box_pt = page_content_boxes_pt[page_index]
                                    if page_box_pt is None:
                                        _record_skip(skipped_by_crop = skipped_by_crop, crop_name = crop_name,
                                                     reason = "no_content_box")
                                        continue
                                    tight_box_source = "generator_json"
                                else:
                                    tight_box_source = "rendered_image"

                            for pos in positions:
                                if crop_name == "half_page" and pos == "random":
                                    seeds = cfg.seeds
                                else:
                                    seeds = (cfg.seeds[0],)

                                for seed in seeds:
                                    for theme in cfg.themes:
                                        for enc in cfg.encodings:
                                            scenario_settings = {
                                                "scaling": scaling,
                                                "zoom": zoom,
                                                "effective_dpi": effective_dpi,
                                                "screen_size_px": screen_size_json,
                                                "visible_size_px": visible_size_json,
                                                "taskbar_height_100_px": cfg.taskbar_height_100_px,
                                                "browser_toolbar_height_100_px": cfg.browser_toolbar_height_100_px,
                                                "browser_side_chrome_100_px": cfg.browser_side_chrome_100_px,
                                                "crop_name": crop_name,
                                                "crop_position": pos,
                                                "crop_padding_pt": spec.padding_pt,
                                                "theme": theme,
                                                "seed": seed,
                                                "encoding": asdict(enc),
                                                "viewer_margin_px": viewer_margin_px,
                                                "viewer_bg_rgb": viewer_bg_json,
                                                "subpixel_text": cfg.subpixel_text,
                                                "image_smoothing": cfg.image_smoothing,
                                                "renderer_version": renderer_version,
                                            }
                                            if crop_name == "half_page":
                                                scenario_settings["crop_width_frac"] = spec.width_frac
                                                scenario_settings["crop_height_frac"] = spec.height_frac
                                            if crop_name == "tight_text":
                                                scenario_settings["content_box_source"] = tight_box_source
                                                scenario_settings["content_box_pt"] = page_box_pt

                                            scenario_id = build_scenario_id(params = {
                                                "source_pdf_sha256": pdf_sha256,
                                                "generator_json_sha256": gen_json_sha256,
                                                "page_index": page_index,
                                                "renderer": renderer.name,
                                                **scenario_settings,
                                            })
                                            if enc.fmt == "jpeg":
                                                ext = "jpg"
                                            else:
                                                ext = "png"
                                            stem = f"{pdf_path.stem}_p{page_index + 1:03d}_{scenario_id}"
                                            img_path = output_dir / f"{stem}.{ext}"
                                            json_path = output_dir / f"{stem}.json"

                                            if cfg.skip_cached and is_scenario_cached(
                                                    image_path = img_path, json_path = json_path,
                                                    expected_pdf_sha256 = pdf_sha256,
                                                    expected_renderer_version = renderer_version,
                                                    expected_generator_json_sha256 = gen_json_sha256,
                                                    expected_scenario_id = scenario_id,
                                                    expected_scenario_settings = scenario_settings):
                                                _refresh_cached_model_sizing_if_needed(
                                                    json_path = json_path,
                                                    target_models = cfg.target_models,
                                                    openai_detail = cfg.openai_detail,
                                                    gemini_media_resolution = cfg.gemini_media_resolution,
                                                )
                                                outputs.append((img_path, json_path))
                                                manifest_entries.append({
                                                    "scenario_id": scenario_id,
                                                    "page_index": page_index,
                                                    "crop_name": crop_name,
                                                    "scaling": scaling,
                                                    "zoom": zoom,
                                                    "theme": theme,
                                                    "cached": True,
                                                    "image": img_path.as_posix(),
                                                    "record": json_path.as_posix(),
                                                })
                                                continue

                                            if cache_key not in render_cache:
                                                render_cache[cache_key] = renderer.render(
                                                    pdf_path = pdf_path, page_index = page_index, scaling = scaling,
                                                    zoom = zoom, dpi = effective_dpi, screen_size_px = screen_size)
                                            rendered = render_cache[cache_key]

                                            text_box_px: tuple[int, int, int, int] | None = None
                                            if crop_name == "tight_text" and page_box_pt is None:
                                                if cache_key not in text_box_cache:
                                                    text_box_cache[cache_key] = _extract_text_box_px(
                                                        rendered_rgb = rendered.image)
                                                text_box_px = text_box_cache[cache_key]
                                                if text_box_px is None:
                                                    _record_skip(skipped_by_crop = skipped_by_crop,
                                                                 crop_name = crop_name, reason = "empty_text_box")
                                                    continue

                                            themed, theme_info = apply_theme(image = rendered.image, theme = theme)
                                            cropped, crop_info = apply_crop(
                                                image = themed, spec = spec, dpi = effective_dpi,
                                                text_box_px = text_box_px, content_box_pt = page_box_pt,
                                                text_box_source = tight_box_source, position = pos, seed = seed,
                                                viewer_margin_px = viewer_margin_px,
                                                viewer_bg_rgb = DEFAULT_VIEWER_BG_RGB)
                                            limited, screen_info = apply_screen_limit(
                                                image = cropped, screen_size_px = screen_size,
                                                visible_size_px = visible_size_px, chrome_info = chrome_info)

                                            if resolved_gen_json is not None and page_index in page_prompt_copies_pt:
                                                final_page_box = compute_final_page_box_px(
                                                    crop_info = crop_info, screen_info = screen_info)
                                                copy_counts = count_copies_in_rendered_box(
                                                    prompt_copies_pt = page_prompt_copies_pt[page_index],
                                                    page_box_px = final_page_box, dpi = effective_dpi)
                                            else:
                                                copy_counts = None

                                            saved_img, encode_info = save_encoded(
                                                image = limited, output_path = img_path, dpi = effective_dpi,
                                                fmt = enc.fmt, quality = enc.quality, subsampling = enc.subsampling)
                                            record = build_screenshot_record(
                                                pdf_path = pdf_path, image_path = saved_img, render_result = rendered,
                                                crop_info = crop_info, encode_info = encode_info,
                                                source_pdf_sha256 = pdf_sha256, theme_info = theme_info,
                                                screen_info = screen_info, scenario_id = scenario_id,
                                                scenario_settings = scenario_settings,
                                                image_size_px = (int(limited.shape[1]), int(limited.shape[0])),
                                                generator_json_path = resolved_gen_json,
                                                generator_json_sha256 = gen_json_sha256,
                                                generator_metadata = gen_meta, marker_word = marker_word,
                                                prompt_copy_counts = copy_counts,
                                                simulator_commit = commit_hash,
                                                simulator_git_dirty = git_dirty,
                                                target_models = cfg.target_models,
                                                openai_detail = cfg.openai_detail,
                                                gemini_media_resolution = cfg.gemini_media_resolution)
                                            saved_json = save_record(record = record, json_path = json_path)
                                            outputs.append((saved_img, saved_json))
                                            manifest_entries.append({
                                                "scenario_id": scenario_id,
                                                "page_index": page_index,
                                                "crop_name": crop_name,
                                                "scaling": scaling,
                                                "zoom": zoom,
                                                "theme": theme,
                                                "cached": False,
                                                "image": saved_img.as_posix(),
                                                "record": saved_json.as_posix(),
                                            })
    finally:
        renderer.close()

    if manifest_path is not None:
        resolved_manifest = Path(manifest_path)
    else:
        resolved_manifest = output_dir / f"{pdf_path.stem}_run_manifest.json"

    if resolved_gen_json is not None:
        gen_json_str: str | None = resolved_gen_json.as_posix()
    else:
        gen_json_str = None

    manifest_payload: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_pdf": pdf_path.as_posix(),
        "source_pdf_sha256": pdf_sha256,
        "generator_json": gen_json_str,
        "generator_json_sha256": gen_json_sha256,
        "output_dir": output_dir.as_posix(),
        "renderer": cfg.renderer,
        "renderer_version": renderer_version,
        "simulator_commit": commit_hash,
        "simulator_git_dirty": git_dirty,
        "target_models": list(cfg.target_models),
        "openai_detail": cfg.openai_detail,
        "gemini_media_resolution": cfg.gemini_media_resolution,
        "skipped_by_crop": skipped_by_crop,
        "screenshot_count": len(manifest_entries),
        "entries": manifest_entries,
    }
    save_record(record = manifest_payload, json_path = resolved_manifest)

    if skipped_by_crop:
        summary_parts: list[str] = []
        for c_name, reasons in sorted(skipped_by_crop.items()):
            r_text = ", ".join(f"{r}={n}" for r, n in sorted(reasons.items()))
            summary_parts.append(f"{c_name} ({r_text})")
        warnings.warn(
            f"Skipped crops for {pdf_path.as_posix()}: " + "; ".join(summary_parts),
            RuntimeWarning,
            stacklevel = 2,
        )

    if not outputs:
        warnings.warn(
            f"run_scenario_grid produced 0 screenshots for {pdf_path.as_posix()} "
            f"(requested crops: {cfg.crops}).",
            RuntimeWarning,
            stacklevel = 2,
        )

    return outputs

if __name__ == "__main__":
    raw_args = sys.argv[1:]
    allow_no_gen_flag = False
    pos_args: list[str] = []
    for arg in raw_args:
        if arg == "--no-generator-json":
            allow_no_gen_flag = True
        else:
            pos_args.append(arg)

    if len(pos_args) < 1:
        raise SystemExit()
    pdf_arg = pos_args[0]
    if len(pos_args) >= 2:
        out_dir = pos_args[1]
    else:
        out_dir = "sim_stage1"

    if len(pos_args) >= 3 and pos_args[2].endswith(".json"):
        grid_cfg = load_grid_config(config_path = pos_args[2])
        if len(pos_args) >= 4:
            gen_json: str | None = pos_args[3]
        else:
            gen_json = None
        if allow_no_gen_flag:
            override_allow: bool | None = True
        else:
            override_allow = None
        run_scenario_grid(pdf_path = pdf_arg, output_dir = out_dir, config = grid_cfg,
                          generator_json_path = gen_json, allow_no_generator_json = override_allow)
    else:
        if len(pos_args) >= 3:
            dpi_arg = float(pos_args[2])
        else:
            dpi_arg = DEFAULT_SNIP_DPI
        run_stage1_screenshot(pdf_path = pdf_arg, output_dir = out_dir, dpi = dpi_arg,
                              allow_no_generator_json = allow_no_gen_flag)
