from __future__ import annotations
from PIL import Image
from pathlib import Path
from typing import Literal
import numpy as np

EncodeFormat = Literal["png", "jpeg"]
SubsamplingName = Literal["4:4:4", "4:2:2", "4:2:0"]

_SUBSAMPLING_TO_CODE: dict[str, int] = {
    "4:4:4": 0,
    "4:2:2": 1,
    "4:2:0": 2,
}
_CODE_TO_SUBSAMPLING: dict[int, SubsamplingName] = {
    0: "4:4:4",
    1: "4:2:2",
    2: "4:2:0",
}

def _resolve_subsampling(subsampling: int | str) -> tuple[int, SubsamplingName]:
    if isinstance(subsampling, int):
        if subsampling not in _CODE_TO_SUBSAMPLING:
            raise ValueError()
        return subsampling, _CODE_TO_SUBSAMPLING[subsampling]
    if subsampling not in _SUBSAMPLING_TO_CODE:
        raise ValueError()
    code = _SUBSAMPLING_TO_CODE[subsampling]
    return code, _CODE_TO_SUBSAMPLING[code]

def save_png(image: np.ndarray, output_path: str | Path, dpi: float) -> tuple[Path, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    Image.fromarray(image, mode = "RGB").save(output_path, format = "PNG", dpi = (dpi, dpi))
    return output_path, {
        "format": "PNG",
        "lossless": True,
        "quality": None,
        "chroma_subsampling": None,
        "size_bytes": output_path.stat().st_size,
    }

def save_jpeg(image: np.ndarray, output_path: str | Path, dpi: float, quality: int = 85,
              subsampling: int | str = "4:2:0") -> tuple[Path, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()
    if not (1 <= quality <= 100):
        raise ValueError()

    subsampling_code, subsampling_label = _resolve_subsampling(subsampling = subsampling)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    Image.fromarray(image, mode = "RGB").save(output_path, format = "JPEG", quality = quality,
                                              subsampling = subsampling_code,
                                              dpi = (int(round(dpi)), int(round(dpi))))
    return output_path, {
        "format": "JPEG",
        "lossless": False,
        "quality": quality,
        "chroma_subsampling": subsampling_label,
        "subsampling_code": subsampling_code,
        "size_bytes": output_path.stat().st_size,
    }

def save_encoded(image: np.ndarray, output_path: str | Path, dpi: float, fmt: EncodeFormat = "png",
                 quality: int = 85, subsampling: int | str = "4:2:0") -> tuple[Path, dict[str, object]]:
    if fmt == "png":
        return save_png(image = image, output_path = output_path, dpi = dpi)
    if fmt == "jpeg":
        return save_jpeg(image = image, output_path = output_path, dpi = dpi, quality = quality,
                         subsampling = subsampling)
    raise ValueError()