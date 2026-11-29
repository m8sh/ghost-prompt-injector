from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
import numpy as np

BASE_DPI = 96.0

def resolve_dpi(scaling: float, zoom: float, dpi: float | None = None) -> float:
    if scaling <= 0 or zoom <= 0:
        raise ValueError()
    if dpi is not None:
        resolved = float(dpi)
    else:
        resolved = float(BASE_DPI * scaling * zoom)
    if resolved <= 0:
        raise ValueError()
    return resolved

@dataclass(frozen = True)
class RenderResult:
    image: np.ndarray
    renderer_name: str
    renderer_version: str
    engine_name: str
    engine_version: str
    dpi: float
    page_index: int
    scaling: float = 1.0
    zoom: float = 1.0
    details: dict[str, object] = field(default_factory = dict)

class PdfRenderer(Protocol):
    name: str

    @property
    def version(self) -> str:
        pass

    def render(self, pdf_path: str | Path, page_index: int, scaling: float = 1.0, zoom: float = 1.0,
               dpi: float | None = None, screen_size_px: tuple[int, int] | None = None) -> RenderResult:
        pass

    def close(self) -> None:
        pass