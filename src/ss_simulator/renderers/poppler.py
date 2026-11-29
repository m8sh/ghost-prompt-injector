from __future__ import annotations
from pathlib import Path
from PIL import Image
from typing import Literal
from src.ss_simulator.renderers.base import RenderResult, resolve_dpi
import numpy as np
import os
import re
import shutil
import subprocess
import tempfile

PopplerEngine = Literal["splash", "cairo"]
CairoAntialias = Literal["default", "none", "gray", "subpixel", "fast", "good", "best"]

class _PopplerBaseRenderer:
    name: str = "poppler"
    engine: PopplerEngine = "splash"
    binary_name: str = "pdftoppm"

    def __init__(self, bin_dir: str | Path | None = None, timeout_s: float = 60.0) -> None:
        if timeout_s <= 0:
            raise ValueError()
        self.bin_dir = Path(bin_dir) if bin_dir is not None else (
            Path(os.environ["POPPLER_PATH"]) if "POPPLER_PATH" in os.environ and os.environ["POPPLER_PATH"] else None)
        self.timeout_s = float(timeout_s)
        self._cached_version: str | None = None

    def _resolve_binary(self) -> str:
        if self.bin_dir is not None:
            for candidate in (self.bin_dir / f"{self.binary_name}.exe", self.bin_dir / self.binary_name):
                if candidate.exists():
                    return str(candidate)
            raise FileNotFoundError()
        found = shutil.which(self.binary_name)
        if found is None:
            raise FileNotFoundError()
        return found

    def _query_version(self) -> str:
        if self._cached_version is not None:
            return self._cached_version
        exe = self._resolve_binary()
        proc = subprocess.run([exe, "-v"], capture_output = True, text = True, timeout = min(self.timeout_s, 15.0),
                              check = False)
        output = (proc.stderr or proc.stdout or "").strip()
        match = re.search(r"version\s+([0-9][0-9.\-a-zA-Z]*)", output)
        self._cached_version = match.group(1) if match else (output.splitlines()[0] if output else "unknown")
        return self._cached_version

    @property
    def version(self) -> str:
        return f"poppler-{self.engine}-{self._query_version()}"

    def _aa_args_and_details(self) -> tuple[list[str], dict[str, object]]:
        raise NotImplementedError()

    def render(self, pdf_path: str | Path, page_index: int, scaling: float = 1.0, zoom: float = 1.0,
               dpi: float | None = None, screen_size_px: tuple[int, int] | None = None) -> RenderResult:
        if page_index < 0:
            raise IndexError()
        resolved_dpi = resolve_dpi(scaling = scaling, zoom = zoom, dpi = dpi)
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError()

        exe = self._resolve_binary()
        poppler_ver = self._query_version()
        poppler_page = page_index + 1
        aa_args, aa_details = self._aa_args_and_details()

        with tempfile.TemporaryDirectory() as tmp_dir:
            prefix = Path(tmp_dir) / "page"
            cmd = [exe, "-png", "-r", f"{resolved_dpi:.6g}", "-f", str(poppler_page), "-l", str(poppler_page),
                   "-singlefile", *aa_args, str(pdf_path), str(prefix)]
            proc = subprocess.run(cmd, capture_output = True, text = True, timeout = self.timeout_s, check = False)
            if proc.returncode != 0:
                raise RuntimeError()

            out_png = prefix.with_suffix(".png")
            if not out_png.exists():
                raise FileNotFoundError()
            with Image.open(out_png) as img:
                rgb = np.asarray(img.convert("RGB"), dtype = np.uint8).copy()

        return RenderResult(
            image = rgb,
            renderer_name = self.name,
            renderer_version = poppler_ver,
            engine_name = f"poppler_{self.engine}",
            engine_version = poppler_ver,
            dpi = resolved_dpi,
            page_index = page_index,
            scaling = float(scaling),
            zoom = float(zoom),
            details = {
                "binary": self.binary_name,
                "poppler_page_number": poppler_page,
                "timeout_s": self.timeout_s,
                **aa_details,
                "image_size_px": [int(rgb.shape[1]), int(rgb.shape[0])],
            },
        )

    def close(self) -> None:
        return

class PopplerSplashRenderer(_PopplerBaseRenderer):
    name: str = "poppler_splash"
    engine: PopplerEngine = "splash"
    binary_name: str = "pdftoppm"

    def __init__(self, aa: bool = True, aa_vector: bool = True, bin_dir: str | Path | None = None,
                 timeout_s: float = 60.0) -> None:
        super().__init__(bin_dir = bin_dir, timeout_s = timeout_s)
        self.aa = aa
        self.aa_vector = aa_vector

    def _aa_args_and_details(self) -> tuple[list[str], dict[str, object]]:
        aa_flag = "yes" if self.aa else "no"
        aa_vec_flag = "yes" if self.aa_vector else "no"
        return ["-aa", aa_flag, "-aaVector", aa_vec_flag], {"aa": aa_flag, "aa_vector": aa_vec_flag}

class PopplerCairoRenderer(_PopplerBaseRenderer):
    name: str = "poppler_cairo"
    engine: PopplerEngine = "cairo"
    binary_name: str = "pdftocairo"

    def __init__(self, antialias: CairoAntialias = "default", bin_dir: str | Path | None = None,
                 timeout_s: float = 60.0) -> None:
        super().__init__(bin_dir = bin_dir, timeout_s = timeout_s)
        self.antialias = antialias

    def _aa_args_and_details(self) -> tuple[list[str], dict[str, object]]:
        return ["-antialias", self.antialias], {"antialias": self.antialias}