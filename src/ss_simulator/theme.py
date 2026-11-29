from __future__ import annotations
from typing import Literal
import numpy as np

ThemeName = Literal["light", "dark_invert"]

def apply_theme(image: np.ndarray, theme: ThemeName = "light") -> tuple[np.ndarray, dict[str, object]]:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError()

    if theme == "light":
        return image, {"theme": theme, "inverted": False}
    if theme == "dark_invert":
        return (255 - image).astype(np.uint8), {"theme": theme, "inverted": True}
    raise ValueError()