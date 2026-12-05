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

def compute_model_image_sizes(width_px: int, height_px: int) -> dict[str, list[int]]:
    oa_w, oa_h = _fit_box(width_px = width_px, height_px = height_px, max_side = 2048)
    shortest = min(oa_w, oa_h)
    if shortest > 768:
        scale = 768 / shortest
        oa_w = max(1, int(round(oa_w * scale)))
        oa_h = max(1, int(round(oa_h * scale)))

    cl_w, cl_h = _fit_box(width_px = width_px, height_px = height_px, max_side = 1568)
    max_pixels = 1_150_000
    if cl_w * cl_h > max_pixels:
        scale = math.sqrt(max_pixels / (cl_w * cl_h))
        cl_w = max(1, int(round(cl_w * scale)))
        cl_h = max(1, int(round(cl_h * scale)))

    gm_w, gm_h = _fit_box(width_px = width_px, height_px = height_px, max_side = 3072)

    return {
        "openai_high": [oa_w, oa_h],
        "claude": [cl_w, cl_h],
        "gemini": [gm_w, gm_h],
    }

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
                            simulator_commit: str | None = None) -> dict[str, object]:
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
        "model_image_sizes": compute_model_image_sizes(width_px = final_w, height_px = final_h),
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