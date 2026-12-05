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

DOCS_CHECKED_DATE = "2026-12-04"

ANTHROPIC_VISION_DOCS_URL = "https://platform.claude.com/docs/en/build-with-claude/vision"
OPENAI_VISION_DOCS_URL = "https://developers.openai.com/api/docs/guides/images-vision"
GEMINI_MEDIA_RES_DOCS_URL = "https://aistudio.google.com/docs/media-resolution"
GEMINI_IMAGE_DOCS_URL = "https://aistudio.google.com/docs/image-understanding"

DEFAULT_TARGET_MODELS: tuple[str, ...] = (
    "claude-opus-4-7",
    "claude-sonnet-4-6",
    "gpt-5.4",
    "gpt-4o",
    "gemini-3-pro",
    "gemini-2.5-pro",
)

_GEMINI_MEDIA_RES_TOKENS: dict[str, int] = {
    "low": 280,
    "medium": 560,
    "high": 1120,
    "unspecified": 1120,
    "ultra_high": 2240,
}

def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def get_git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr = subprocess.DEVNULL, text = True)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None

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
            page_num = page_entry.get("page")
            if isinstance(page_num, int) and page_num >= 1:
                page_idx = page_num - 1
            else:
                page_idx = idx
            raw_box = page_entry.get("content_box_pt")
            if isinstance(raw_box, list) and len(raw_box) == 4:
                boxes[page_idx] = [float(v) for v in raw_box]
            else:
                boxes[page_idx] = None
    return boxes

def _fit_box(width_px: int, height_px: int, max_side: int) -> tuple[int, int]:
    longest = max(width_px, height_px)
    if longest <= max_side:
        return width_px, height_px
    scale = max_side / longest
    return max(1, int(round(width_px * scale))), max(1, int(round(height_px * scale)))

def _resolve_claude_tier(model: str) -> str:
    lower = model.strip().lower()
    if "high" in lower:
        return "high_resolution"
    if "standard" in lower:
        return "standard"
    for marker in ("4-7", "4.7", "4-8", "4.8", "4-9", "4.9", "claude-5", "claude-opus-5", "claude-sonnet-5",
                   "claude-haiku-5"):
        if marker in lower:
            return "high_resolution"
    return "standard"

def compute_claude_image_sizing(width_px: int, height_px: int, model: str = "claude-opus-4-7",
                                tier: str | None = None) -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    if tier is not None:
        resolved_tier = tier
    else:
        resolved_tier = _resolve_claude_tier(model = model)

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
        if width_px >= height_px:
            long_in = width_px
            short_in = height_px
        else:
            long_in = height_px
            short_in = width_px

        aspect_ratio = long_in / short_in
        lo = 1
        hi = long_in
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            mid_short = max(round(mid / aspect_ratio), 1)
            if _fits(mid, mid_short):
                lo = mid
            else:
                hi = mid

        best_long = lo
        best_short = max(round(best_long / aspect_ratio), 1)
        if width_px >= height_px:
            res_w = best_long
            res_h = best_short
        else:
            res_w = best_short
            res_h = best_long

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

def _resolve_openai_spec(model: str) -> tuple[str, int, int, float]:
    lower = model.strip().lower()
    if "gpt-4.1-mini" in lower:
        return ("patch_32_1536", 1536, 65535, 1.62)
    if "gpt-4.1-nano" in lower:
        return ("patch_32_1536", 1536, 65535, 2.46)
    if "gpt-5-nano" in lower:
        return ("patch_32_2500", 2500, 65535, 1.5)
    if "gpt-5.4" in lower or "gpt-5-mini" in lower or lower == "gpt-5":
        return ("patch_32_2500", 2500, 65535, 1.2)
    return ("tile_512_high", 0, 2048, 1.0)

def compute_openai_image_sizing(width_px: int, height_px: int, model: str = "gpt-5.4",
                                detail: str = "high") -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    tier, max_patches, max_long_edge, multiplier = _resolve_openai_spec(model = model)

    if tier.startswith("patch_32"):
        patch_size = 32
        cur_w, cur_h = _fit_box(width_px = width_px, height_px = height_px, max_side = max_long_edge)
        resized = (cur_w != width_px) or (cur_h != height_px)

        if math.ceil(cur_w / patch_size) * math.ceil(cur_h / patch_size) > max_patches:
            resized = True
            shrink_factor = math.sqrt((max_patches * patch_size * patch_size) / (cur_w * cur_h))
            w1 = cur_w * shrink_factor
            h1 = cur_h * shrink_factor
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

        patches_w = math.ceil(cur_w / patch_size)
        patches_h = math.ceil(cur_h / patch_size)
        padded_w = patches_w * patch_size
        padded_h = patches_h * patch_size
        token_count = math.ceil(patches_w * patches_h * multiplier)

        return {
            "provider": "openai",
            "model": model,
            "tier": tier,
            "detail": detail,
            "original_size_px": [width_px, height_px],
            "resized": resized,
            "resized_size_px": [cur_w, cur_h],
            "padded_size_px": [padded_w, padded_h],
            "token_count": token_count,
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": OPENAI_VISION_DOCS_URL,
        }

    if detail == "low":
        return {
            "provider": "openai",
            "model": model,
            "tier": "tile_512_low",
            "detail": detail,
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
        "tier": tier,
        "detail": detail,
        "original_size_px": [width_px, height_px],
        "resized": resized,
        "resized_size_px": [cur_w, cur_h],
        "padded_size_px": [padded_w, padded_h],
        "token_count": token_count,
        "docs_checked_date": DOCS_CHECKED_DATE,
        "docs_url": OPENAI_VISION_DOCS_URL,
    }

def compute_gemini_image_sizing(width_px: int, height_px: int, model: str = "gemini-3-pro",
                                media_resolution: str = "high") -> dict[str, object]:
    if width_px <= 0 or height_px <= 0:
        raise ValueError()

    base_model = model
    resolved_res = media_resolution
    if ":" in model:
        parts = model.split(":", 1)
        base_model = parts[0]
        resolved_res = parts[1]

    lower = base_model.strip().lower()
    is_legacy_tile = ("gemini-1.5" in lower) or ("gemini-2.0" in lower) or ("gemini-2.5" in lower)

    if not is_legacy_tile:
        if resolved_res not in _GEMINI_MEDIA_RES_TOKENS:
            raise ValueError(f"Unknown Gemini media_resolution: {resolved_res}")
        return {
            "provider": "google",
            "model": base_model,
            "tier": f"media_resolution_{resolved_res}",
            "original_size_px": [width_px, height_px],
            "resized": None,
            "resized_size_px": None,
            "padded_size_px": None,
            "token_count": _GEMINI_MEDIA_RES_TOKENS[resolved_res],
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": GEMINI_MEDIA_RES_DOCS_URL,
        }

    if width_px <= 384 and height_px <= 384:
        return {
            "provider": "google",
            "model": base_model,
            "tier": "tile_768_single",
            "original_size_px": [width_px, height_px],
            "resized": False,
            "resized_size_px": [width_px, height_px],
            "padded_size_px": None,
            "token_count": 258,
            "docs_checked_date": DOCS_CHECKED_DATE,
            "docs_url": GEMINI_IMAGE_DOCS_URL,
        }

    crop_unit = max(256, min(768, math.floor(min(width_px, height_px) / 1.5)))
    tiles_w = math.ceil(width_px / crop_unit)
    tiles_h = math.ceil(height_px / crop_unit)
    tile_grid_w = tiles_w * 768
    tile_grid_h = tiles_h * 768
    token_count = tiles_w * tiles_h * 258

    return {
        "provider": "google",
        "model": base_model,
        "tier": "tile_768",
        "original_size_px": [width_px, height_px],
        "resized": True,
        "resized_size_px": [tile_grid_w, tile_grid_h],
        "padded_size_px": [tile_grid_w, tile_grid_h],
        "token_count": token_count,
        "docs_checked_date": DOCS_CHECKED_DATE,
        "docs_url": GEMINI_IMAGE_DOCS_URL,
    }

def compute_model_image_sizing(width_px: int, height_px: int, model: str) -> dict[str, object]:
    lower = model.strip().lower()
    if lower.startswith("claude"):
        return compute_claude_image_sizing(width_px = width_px, height_px = height_px, model = model)
    if lower.startswith("gpt") or lower.startswith("o1") or lower.startswith("o3") or lower.startswith("o4") or lower.startswith("openai"):
        return compute_openai_image_sizing(width_px = width_px, height_px = height_px, model = model)
    if lower.startswith("gemini"):
        return compute_gemini_image_sizing(width_px = width_px, height_px = height_px, model = model)
    raise ValueError(f"Unsupported model for image sizing: {model}")

def compute_model_image_sizes(width_px: int, height_px: int,
                              target_models: tuple[str, ...] | list[str] | None = None) -> dict[str, dict[str, object]]:
    if target_models is not None:
        models = tuple(target_models)
    else:
        models = DEFAULT_TARGET_MODELS

    results: dict[str, dict[str, object]] = {}
    for model in models:
        results[model] = compute_model_image_sizing(width_px = width_px, height_px = height_px, model = model)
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
                            simulator_commit: str | None = None,
                            target_models: tuple[str, ...] | list[str] | None = None) -> dict[str, object]:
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

    if simulator_commit is not None:
        commit = simulator_commit
    else:
        commit = get_git_commit_hash()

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
        "model_image_sizes": compute_model_image_sizes(width_px = final_w, height_px = final_h,
                                                       target_models = target_models),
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
        "screen": screen_info,
        "encode": encode_info,
        "simulator_commit": commit,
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