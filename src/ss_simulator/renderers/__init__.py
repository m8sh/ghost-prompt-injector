from __future__ import annotations
from src.ss_simulator.renderers.base import PdfRenderer, RenderResult
from src.ss_simulator.renderers.mupdf import MuPdfRenderer
from src.ss_simulator.renderers.pdfium import PdfiumRenderer
from src.ss_simulator.renderers.pdfjs import PdfjsRenderer
from src.ss_simulator.renderers.poppler import PopplerCairoRenderer, PopplerSplashRenderer

RENDERER_REGISTRY: dict[str, type] = {
    "pdfium": PdfiumRenderer,
    "mupdf": MuPdfRenderer,
    "poppler": PopplerSplashRenderer,
    "poppler_splash": PopplerSplashRenderer,
    "poppler_cairo": PopplerCairoRenderer,
    "pdfjs": PdfjsRenderer,
}

def get_renderer(name: str, **kwargs: object) -> PdfRenderer:
    if name not in RENDERER_REGISTRY:
        raise ValueError()
    return RENDERER_REGISTRY[name](**kwargs)