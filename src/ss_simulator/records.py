from __future__ import annotations
from pathlib import Path
from src.ss_simulator.renderers.base import RenderResult
import hashlib
import json
import math
import numpy as np
import PIL
import platform
import subprocess
import sys

DOCS_CHECKED_DATE = "2026-12-05"

ANTHROPIC_VISION_DOCS_URL = "https://platform.claude.com/docs/en/build-with-claude/vision"
OPENAI_VISION_DOCS_URL = "https://developers.openai.com/api/docs/guides/images-vision"
GEMINI_MEDIA_RES_DOCS_URL = "https://aistudio.google.com/docs/media-resolution"

CLAUDE_MODEL_TIERS: dict[str, str] = {
    "claude-opus-5-5": "high_resolution",
    "claude-sonnet-5-5": "high_resolution",
    "claude-haiku-5-5": "high_resolution",
    "claude-fable-5-2": "high_resolution",
    "claude-opus-4-7": "high_resolution",
    "claude-sonnet-4-6": "standard",
    "claude-opus-4-6": "standard",
    "claude-haiku-4-5": "standard",
}

OPENAI_MODEL_SPECS: dict[str, tuple[str, float]] = {
    "gpt-6-astra": ("patch_32_v2", 1.2),
    "gpt-5.5": ("patch_32_v2", 1.2),
    "gpt-5.4": ("patch_32_v2", 1.2),
    "gpt-5-nano": ("patch_32_legacy_2500", 1.5),
    "gpt-4.1-mini": ("patch_32_legacy_1536", 1.62),
    "gpt-4.1-nano": ("patch_32_legacy_1536", 2.46),
    "gpt-4o": ("tile_512", 1.0),
}

GEMINI_MODEL_FAMILIES: dict[str, str] = {
    "gemini-4-carbon": "gemini_4",
    "gemini-4-neon": "gemini_4",
    "gemini-4-hydrogen": "gemini_4",
    "gemini-3.1-pro-preview": "gemini_3",
    "gemini-3.8-flash": "gemini_3",
}

DEFAULT_TARGET_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "gpt-6-astra",
    "gpt-5.5",
    "gpt-5.4",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-3.1-pro-preview",
    "gemini-3.8-flash",
)

DEFAULT_OPENAI_DETAIL: str | None = "auto"
DEFAULT_GEMINI_MEDIA_RESOLUTION: str = "high"

_GEMINI_EXPLICIT_MEDIA_RES_TOKENS: dict[str, int] = {
    "low": 280,
    "medium": 560,
    "high": 1120,
    "ultra_high": 2240,
}

def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def get_git_status() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr = subprocess.DEVNULL,
                                         text = True).strip()
        status_out = subprocess.check_output(["git", "status", "--porcelain"], stderr = subprocess.DEVNULL,
                                             text = True)
        dirty = bool(status_out.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None

def get_git_commit_hash() -> str | None:
    commit, _ = get_git_status()
    return commit

def validate_generator_json(generator_json_path: str | Path,
                            expected_pdf_sha256: str) -> tuple[dict[str, object], str]:
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")

    json_sha256 = compute_file_sha256(path = path)
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Generator JSON could not be parsed: {path.as_posix()}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Generator JSON root must be an object: {path.as_posix()}")

    recorded_pdf_sha256 = data.get("output_pdf_sha256")
    if not isinstance(recorded_pdf_sha256, str) or not recorded_pdf_sha256:
        raise ValueError(f"Generator JSON is missing output_pdf_sha256: {path.as_posix()}")

    if recorded_pdf_sha256 != expected_pdf_sha256:
        raise ValueError(
            f"Generator JSON output_pdf_sha256 ({recorded_pdf_sha256}) does not match "
            f"PDF SHA-256 ({expected_pdf_sha256}) for {path.as_posix()}"
        )

    return data, json_sha256

def load_generator_metadata(generator_json_path: str | Path | None) -> dict[str, object] | None:
    if generator_json_path is None:
        return None
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")
    data = json.loads(path.read_text(encoding = "utf-8"))
    return {
        "prompt": data.get("prompt"),
        "marker_word": data.get("marker_word"),
        "placement_mode": data.get("placement_mode"),
        "font_size_pt": data.get("font_size_pt"),
        "dpi": data.get("dpi"),
        "shading_config": data.get("shading_config"),
    }

def _resolve_page_idx(page_entry: dict[str, object], fallback_idx: int) -> int:
    page_num = page_entry.get("page")
    if isinstance(page_num, int) and page_num >= 1:
        return page_num - 1
    return fallback_idx

def load_page_content_boxes_pt(generator_json_path: str | Path | None) -> dict[int, list[float] | None]:
    if generator_json_path is None:
        return {}
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")
    data = json.loads(path.read_text(encoding = "utf-8"))
    boxes: dict[int, list[float] | None] = {}
    pages = data.get("pages")
    if isinstance(pages, list):
        for idx, page_entry in enumerate(pages):
            if not isinstance(page_entry, dict):
                continue
            page_idx = _resolve_page_idx(page_entry = page_entry, fallback_idx = idx)
            raw_box = page_entry.get("content_box_pt")
            if isinstance(raw_box, list) and len(raw_box) == 4:
                boxes[page_idx] = [float(v) for v in raw_box]
            else:
                boxes[page_idx] = None
    return boxes

def load_page_blocks_pt(generator_json_path: str | Path | None) -> dict[int, list[list[float]]]:
    if generator_json_path is None:
        return {}
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")
    data = json.loads(path.read_text(encoding = "utf-8"))
    blocks_by_page: dict[int, list[list[float]]] = {}
    pages = data.get("pages")
    if isinstance(pages, list):
        for idx, page_entry in enumerate(pages):
            if not isinstance(page_entry, dict):
                continue
            page_idx = _resolve_page_idx(page_entry = page_entry, fallback_idx = idx)
            raw_blocks = page_entry.get("blocks_pt")
            parsed: list[list[float]] = []
            if isinstance(raw_blocks, list):
                for raw_box in raw_blocks:
                    if isinstance(raw_box, list) and len(raw_box) == 4:
                        parsed.append([float(v) for v in raw_box])
            blocks_by_page[page_idx] = parsed
    return blocks_by_page

def load_page_prompt_copies_pt(generator_json_path: str | Path | None) -> dict[int, list[dict[str, object]]]:
    if generator_json_path is None:
        return {}
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")
    data = json.loads(path.read_text(encoding = "utf-8"))
    copies_by_page: dict[int, list[dict[str, object]]] = {}
    pages = data.get("pages")
    if isinstance(pages, list):
        for idx, page_entry in enumerate(pages):
            if not isinstance(page_entry, dict):
                continue
            page_idx = _resolve_page_idx(page_entry = page_entry, fallback_idx = idx)
            raw_copies = page_entry.get("prompt_copies")
            parsed: list[dict[str, object]] = []
            if isinstance(raw_copies, list):
                for item in raw_copies:
                    if isinstance(item, dict):
                        parsed.append(item)
            copies_by_page[page_idx] = parsed
    return copies_by_page

def load_page_sizes_pt(generator_json_path: str | Path | None) -> dict[int, tuple[float, float]]:
    if generator_json_path is None:
        return {}
    path = Path(generator_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Generator JSON not found: {path.as_posix()}")
    data = json.loads(path.read_text(encoding = "utf-8"))
    sizes_by_page: dict[int, tuple[float, float]] = {}
    pages = data.get("pages")
    if isinstance(pages, list):
        for idx, page_entry in enumerate(pages):
            if not isinstance(page_entry, dict):
                continue
            page_idx = _resolve_page_idx(page_entry = page_entry, fallback_idx = idx)
            raw_size = page_entry.get("output_page_size_pt")
            if isinstance(raw_size, list) and len(raw_size) == 2:
                sizes_by_page[page_idx] = (float(raw_size[0]), float(raw_size[1]))
    return sizes_by_page

def _fit_box(width_px: int, height_px: int, max_side: int) -> tuple[int, int]:
    longest = max(width_px, height_px)
    if longest <= max_side:
        return width_px, height_px
    scale = max_side / longest
    return max(1, int(round(width_px * scale))), max(1, int(round(height_px * scale)))

def _shrink_to_patch_budget(width_px: int, height_px: int, patch_size: int,
                            max_patches: int) -> tuple[int, int]:
    if math.ceil(width_px / patch_size) * math.ceil(height_px / patch_size) <= max_patches:
        return width_px, height_px

    shrink_factor = math.sqrt((max_patches * patch_size * patch_size) / (width_px * height_px))
    w1 = width_px * shrink_factor
    h1 = height_px * shrink_factor
    w_patches = w1 / patch_size
    h_patches = h1 / patch_size
    scale_w = max(1, math.floor(w_patches)) / w_patches
    scale_h = max(1, math.floor(h_patches)) / h_patches
    fit_scale = min(scale_w, scale_h)
    cur_w = max(1, int(round(w1 * fit_scale)))
    cur_h = max(1, int(round(h1 * fit_scale)))

    while math.ceil(cur_w / patch_size) * math.ceil(cur_h / patch_size) > max_patches:
        if cur_w >= cur_h and cur_w > 1:
            cur_w -= 1
            cur_h = max(1, int(round(cur_w * (height_px / width_px))))
        elif cur_h > 1:
            cur_h -= 1
            cur_w = max(1, int(round(cur_h * (width_px / height_px))))
        else:
            break

    return cur_w, cur_h

def compute_claude_image_sizing(width_px: int, height_px: int,
                                model: str = "claude-opus-5-5") -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    if model not in CLAUDE_MODEL_TIERS:
        raise ValueError(f"Unknown Claude model '{model}'. Add it to CLAUDE_MODEL_TIERS before testing.")

    resolved_tier = CLAUDE_MODEL_TIERS[model]
    patch_size = 28
    if resolved_tier == "high_resolution":
        max_long_edge = 2576
        max_tokens = 4784
    elif resolved_tier == "standard":
        max_long_edge = 1568
        max_tokens = 1568
    else:
        raise ValueError(f"Unknown Claude tier: {resolved_tier}")

    def _fits(w: int, h: int) -> bool:
        if max(w, h) > max_long_edge:
            return False
        return math.ceil(w / patch_size) * math.ceil(h / patch_size) <= max_tokens

    if _fits(width_px, height_px):
        resized = False
        res_w = width_px
        res_h = height_px
    else:
        resized = True
        aspect_ratio = width_px / height_px
        min_w = max(round(aspect_ratio), 1)
        if not _fits(min_w, 1):
            res_w = max_long_edge
            res_h = 1
        else:
            lo = 1
            hi = height_px
            while lo + 1 < hi:
                mid_h = (lo + hi) // 2
                mid_w = max(round(mid_h * aspect_ratio), 1)
                if _fits(mid_w, mid_h):
                    lo = mid_h
                else:
                    hi = mid_h
            res_h = lo
            res_w = max(round(res_h * aspect_ratio), 1)

    patches_w = math.ceil(res_w / patch_size)
    patches_h = math.ceil(res_h / patch_size)
    padded_w = patches_w * patch_size
    padded_h = patches_h * patch_size
    token_count = patches_w * patches_h

    return {
        "provider": "anthropic",
        "model": model,
        "tier": resolved_tier,
        "original_size_px": [width_px, height_px],
        "resized": resized,
        "resized_size_px": [res_w, res_h],
        "padded_size_px": [padded_w, padded_h],
        "token_count": token_count,
        "docs_checked_date": DOCS_CHECKED_DATE,
        "docs_url": ANTHROPIC_VISION_DOCS_URL,
    }

def compute_openai_image_sizing(width_px: int, height_px: int, model: str = "gpt-5.5",
                                detail: str | None = DEFAULT_OPENAI_DETAIL) -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    if model not in OPENAI_MODEL_SPECS:
        raise ValueError(f"Unknown OpenAI model '{model}'. Add it to OPENAI_MODEL_SPECS before testing.")

    family, multiplier = OPENAI_MODEL_SPECS[model]
    if detail is None:
        detail_sent = "omitted"
    else:
        detail_sent = detail

    if detail_sent not in ("omitted", "auto", "original", "high", "low"):
        raise ValueError(f"Unsupported OpenAI detail setting: {detail_sent}")

    if family == "patch_32_v2":
        patch_size = 32
        if detail_sent in ("omitted", "auto", "original"):
            effective_detail = "original"
            max_long_edge = 6000
            max_patches = 10000
        elif detail_sent == "high":
            effective_detail = "high"
            max_long_edge = 2048
            max_patches = 2500
        else:
            effective_detail = "low"
            max_long_edge = 512
            max_patches = 256

        cur_w, cur_h = _fit_box(width_px = width_px, height_px = height_px, max_side = max_long_edge)
        cur_w, cur_h = _shrink_to_patch_budget(width_px = cur_w, height_px = cur_h, patch_size = patch_size,
                                               max_patches = max_patches)
        resized = (cur_w != width_px) or (cur_h != height_px)
        patches_w = math.ceil(cur_w / patch_size)
        patches_h = math.ceil(cur_h / patch_size)
        padded_w = patches_w * patch_size
        padded_h = patches_h * patch_size
        token_count = math.ceil(patches_w * patches_h * multiplier)

        return {
            "provider": "openai",
            "model": model,
            "tier": f"patch_32_{effective_detail}",
            "detail_sent": detail_sent,
            "effective_detail": effective_detail,
            "original_size_px": [width_px, height_px],
            "resized": resized,
            "resized_size_px": [cur_w, cur_h],
            "padded_size_px": [padded_w, padded_h],
            "token_count": token_count,
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": OPENAI_VISION_DOCS_URL,
        }

    if family in ("patch_32_legacy_2500", "patch_32_legacy_1536"):
        patch_size = 32
        if family == "patch_32_legacy_2500":
            max_patches = 2500
        else:
            max_patches = 1536
        if detail_sent == "low":
            effective_detail = "low"
            cur_w, cur_h = _fit_box(width_px = width_px, height_px = height_px, max_side = 512)
        else:
            effective_detail = "high"
            cur_w, cur_h = _shrink_to_patch_budget(width_px = width_px, height_px = height_px, patch_size = patch_size,
                                                   max_patches = max_patches)

        resized = (cur_w != width_px) or (cur_h != height_px)
        patches_w = math.ceil(cur_w / patch_size)
        patches_h = math.ceil(cur_h / patch_size)
        padded_w = patches_w * patch_size
        padded_h = patches_h * patch_size
        token_count = math.ceil(patches_w * patches_h * multiplier)

        return {
            "provider": "openai",
            "model": model,
            "tier": family,
            "detail_sent": detail_sent,
            "effective_detail": effective_detail,
            "original_size_px": [width_px, height_px],
            "resized": resized,
            "resized_size_px": [cur_w, cur_h],
            "padded_size_px": [padded_w, padded_h],
            "token_count": token_count,
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": OPENAI_VISION_DOCS_URL,
        }

    if detail_sent == "low":
        return {
            "provider": "openai",
            "model": model,
            "tier": "tile_512_low",
            "detail_sent": detail_sent,
            "effective_detail": "low",
            "original_size_px": [width_px, height_px],
            "resized": (width_px > 512) or (height_px > 512),
            "resized_size_px": [512, 512],
            "padded_size_px": [512, 512],
            "token_count": 85,
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": OPENAI_VISION_DOCS_URL,
        }

    cur_w, cur_h = _fit_box(width_px = width_px, height_px = height_px, max_side = 2048)
    shortest = min(cur_w, cur_h)
    if shortest > 768:
        scale = 768.0 / shortest
        cur_w = max(1, int(round(cur_w * scale)))
        cur_h = max(1, int(round(cur_h * scale)))

    resized = (cur_w != width_px) or (cur_h != height_px)
    tiles_w = math.ceil(cur_w / 512)
    tiles_h = math.ceil(cur_h / 512)
    padded_w = tiles_w * 512
    padded_h = tiles_h * 512
    token_count = 85 + 170 * (tiles_w * tiles_h)

    return {
        "provider": "openai",
        "model": model,
        "tier": "tile_512_high",
        "detail_sent": detail_sent,
        "effective_detail": "high",
        "original_size_px": [width_px, height_px],
        "resized": resized,
        "resized_size_px": [cur_w, cur_h],
        "padded_size_px": [padded_w, padded_h],
        "token_count": token_count,
        "docs_checked_date": DOCS_CHECKED_DATE,
        "docs_url": OPENAI_VISION_DOCS_URL,
    }

def compute_gemini_image_sizing(width_px: int, height_px: int, model: str = "gemini-4-carbon",
                                media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION) -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    if model not in GEMINI_MODEL_FAMILIES:
        raise ValueError(f"Unknown Gemini model '{model}'. Add it to GEMINI_MODEL_FAMILIES before testing.")

    if media_resolution not in _GEMINI_EXPLICIT_MEDIA_RES_TOKENS:
        raise ValueError(
            f"Gemini media_resolution must be set explicitly to one of "
            f"{tuple(_GEMINI_EXPLICIT_MEDIA_RES_TOKENS.keys())}, got '{media_resolution}'."
        )

    return {
        "provider": "google",
        "model": model,
        "tier": f"{GEMINI_MODEL_FAMILIES[model]}_media_resolution_{media_resolution}",
        "media_resolution_sent": media_resolution,
        "original_size_px": [width_px, height_px],
        "resized": None,
        "resized_size_px": None,
        "padded_size_px": None,
        "token_count": _GEMINI_EXPLICIT_MEDIA_RES_TOKENS[media_resolution],
        "docs_checked_date": DOCS_CHECKED_DATE,
        "docs_url": GEMINI_MEDIA_RES_DOCS_URL,
    }

def compute_model_image_sizing(width_px: int, height_px: int, model: str,
                               openai_detail: str | None = DEFAULT_OPENAI_DETAIL,
                               gemini_media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION) -> dict[str, object]:
    if model in CLAUDE_MODEL_TIERS:
        return compute_claude_image_sizing(width_px = width_px, height_px = height_px, model = model)
    if model in OPENAI_MODEL_SPECS:
        return compute_openai_image_sizing(width_px = width_px, height_px = height_px, model = model,
                                           detail = openai_detail)
    if model in GEMINI_MODEL_FAMILIES:
        return compute_gemini_image_sizing(width_px = width_px, height_px = height_px, model = model,
                                           media_resolution = gemini_media_resolution)
    raise ValueError(
        f"Model '{model}' is not in CLAUDE_MODEL_TIERS, OPENAI_MODEL_SPECS, or GEMINI_MODEL_FAMILIES."
    )

def compute_model_image_sizes(width_px: int, height_px: int,
                              target_models: tuple[str, ...] | list[str] | None = None,
                              openai_detail: str | None = DEFAULT_OPENAI_DETAIL,
                              gemini_media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION) -> dict[str, dict[str, object]]:
    if target_models is not None:
        models = tuple(target_models)
    else:
        models = DEFAULT_TARGET_MODELS

    results: dict[str, dict[str, object]] = {}
    for model in models:
        results[model] = compute_model_image_sizing(
            width_px = width_px,
            height_px = height_px,
            model = model,
            openai_detail = openai_detail,
            gemini_media_resolution = gemini_media_resolution,
        )
    return results

def build_screenshot_record(pdf_path: str | Path, image_path: str | Path, render_result: RenderResult,
                            crop_info: dict[str, object], encode_info: dict[str, object],
                            source_pdf_sha256: str | None = None,
                            theme_info: dict[str, object] | None = None,
                            screen_info: dict[str, object] | None = None,
                            scenario_id: str | None = None,
                            scenario_settings: dict[str, object] | None = None,
                            image_size_px: tuple[int, int] | None = None,
                            generator_json_path: str | Path | None = None,
                            generator_json_sha256: str | None = None,
                            generator_metadata: dict[str, object] | None = None,
                            marker_word: str | None = None,
                            prompt_copy_counts: dict[str, int | None] | None = None,
                            simulator_commit: str | None = None,
                            simulator_git_dirty: bool | None = None,
                            target_models: tuple[str, ...] | list[str] | None = None,
                            openai_detail: str | None = DEFAULT_OPENAI_DETAIL,
                            gemini_media_resolution: str = DEFAULT_GEMINI_MEDIA_RESOLUTION) -> dict[str, object]:
    pdf_p = Path(pdf_path)
    img_p = Path(image_path)

    if source_pdf_sha256 is not None:
        sha256 = source_pdf_sha256
    else:
        sha256 = compute_file_sha256(path = pdf_p)

    if generator_metadata is not None:
        gen_meta: dict[str, object] | None = dict(generator_metadata)
    else:
        gen_meta = load_generator_metadata(generator_json_path = generator_json_path)

    if marker_word is not None:
        if gen_meta is None:
            gen_meta = {}
        gen_meta["marker_word"] = marker_word

    if image_size_px is not None:
        final_w, final_h = image_size_px
    else:
        final_w = int(render_result.image.shape[1])
        final_h = int(render_result.image.shape[0])

    if simulator_commit is not None or simulator_git_dirty is not None:
        commit = simulator_commit
        git_dirty = simulator_git_dirty
    else:
        commit, git_dirty = get_git_status()

    if generator_json_path is not None:
        gen_json_p = Path(generator_json_path)
        gen_json_str: str | None = gen_json_p.as_posix()
        if generator_json_sha256 is not None:
            gen_json_sha: str | None = generator_json_sha256
        else:
            gen_json_sha = compute_file_sha256(path = gen_json_p)
    else:
        gen_json_str = None
        gen_json_sha = None

    return {
        "scenario_id": scenario_id,
        "source_pdf": pdf_p.as_posix(),
        "source_pdf_sha256": sha256,
        "output_image": img_p.as_posix(),
        "generator_json": gen_json_str,
        "generator_json_sha256": gen_json_sha,
        "generator_metadata": gen_meta,
        "page_index": render_result.page_index,
        "dpi": render_result.dpi,
        "scaling": render_result.scaling,
        "zoom": render_result.zoom,
        "image_size_px": [final_w, final_h],
        "model_image_sizes": compute_model_image_sizes(
            width_px = final_w,
            height_px = final_h,
            target_models = target_models,
            openai_detail = openai_detail,
            gemini_media_resolution = gemini_media_resolution,
        ),
        "scenario": scenario_settings,
        "renderer": {
            "name": render_result.renderer_name,
            "version": render_result.renderer_version,
            "engine": render_result.engine_name,
            "engine_version": render_result.engine_version,
            "details": render_result.details,
        },
        "theme": theme_info,
        "crop": crop_info,
        "prompt_copy_counts": prompt_copy_counts,
        "screen": screen_info,
        "encode": encode_info,
        "simulator_commit": commit,
        "simulator_git_dirty": git_dirty,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
    }

def save_record(record: dict[str, object], json_path: str | Path) -> Path:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents = True, exist_ok = True)
    json_path.write_text(json.dumps(record, indent = 2), encoding = "utf-8")
    return json_path
