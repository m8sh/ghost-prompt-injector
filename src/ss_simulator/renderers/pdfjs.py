from __future__ import annotations
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from PIL import Image
from src.ss_simulator.renderers.base import RenderResult, resolve_dpi
import hashlib
import io
import json
import mimetypes
import numpy as np
import threading

DEFAULT_VENDOR_PDFJS_DIR = Path(__file__).resolve().parents[3] / "vendor" / "pdfjs"
DEFAULT_SCREEN_SIZE_PX = (1920, 1080)
POINTS_PER_INCH = 72.0

class _PdfjsLocalServer:
    def __init__(self, viewer_dir: Path) -> None:
        self.viewer_dir = viewer_dir.resolve()
        self._pdf_map: dict[str, Path] = {}
        self._lock = threading.Lock()
        server_ref = self

        class _Handler(SimpleHTTPRequestHandler):
            def do_GET(self) -> None:
                req_path = self.path.split("?", 1)[0]
                if req_path.startswith("/pdfs/"):
                    token = req_path[len("/pdfs/"):]
                    pdf_file = server_ref.resolve_pdf(token = token)
                    if pdf_file is None or not pdf_file.exists():
                        self.send_error(404)
                        return
                    data = pdf_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/pdf")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if req_path.startswith("/viewer/"):
                    rel = req_path[len("/viewer/"):].lstrip("/")
                    target = (server_ref.viewer_dir / rel).resolve()
                    try:
                        target.relative_to(server_ref.viewer_dir)
                    except ValueError:
                        self.send_error(403)
                        return
                    if not target.is_file():
                        self.send_error(404)
                        return
                    ctype, _ = mimetypes.guess_type(str(target))
                    if target.suffix == ".mjs":
                        ctype = "application/javascript"
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self.send_error(404)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target = self._httpd.serve_forever, daemon = True)
        self._thread.start()

    def register_pdf(self, pdf_path: Path) -> str:
        resolved = pdf_path.resolve()
        token = f"{hashlib.sha256(str(resolved).encode('utf-8')).hexdigest()[:16]}.pdf"
        with self._lock:
            self._pdf_map[token] = resolved
        return token

    def resolve_pdf(self, token: str) -> Path | None:
        with self._lock:
            return self._pdf_map.get(token)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

class PdfjsRenderer:
    name: str = "pdfjs"

    def __init__(self, viewer_dir: str | Path | None = None,
                 default_screen_size_px: tuple[int, int] = DEFAULT_SCREEN_SIZE_PX,
                 timeout_ms: int = 30000) -> None:
        self.viewer_dir = Path(viewer_dir) if viewer_dir is not None else DEFAULT_VENDOR_PDFJS_DIR
        self.default_screen_size_px = default_screen_size_px
        self.timeout_ms = timeout_ms
        self._server: _PdfjsLocalServer | None = None
        self._playwright = None
        self._browser = None
        self._contexts: dict[tuple[float, int, int], object] = {}
        self._pdfjs_version: str | None = None

    def _read_pdfjs_version(self) -> str:
        if self._pdfjs_version is not None:
            return self._pdfjs_version
        pkg = self.viewer_dir / "package.json"
        if pkg.exists():
            data = json.loads(pkg.read_text(encoding = "utf-8"))
            self._pdfjs_version = str(data.get("version", "unknown"))
            return self._pdfjs_version
        ver_file = self.viewer_dir / "VERSION"
        if ver_file.exists():
            self._pdfjs_version = ver_file.read_text(encoding = "utf-8").strip()
            return self._pdfjs_version
        self._pdfjs_version = "unknown"
        return self._pdfjs_version

    def _ensure_started(self) -> None:
        if not (self.viewer_dir / "web" / "viewer.html").exists():
            raise FileNotFoundError()
        if self._server is None:
            self._server = _PdfjsLocalServer(viewer_dir = self.viewer_dir)
        if self._browser is None:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.firefox.launch(headless = True)

    def _get_context(self, scaling: float, screen_size_px: tuple[int, int]):
        vw = max(1, int(round(screen_size_px[0] / scaling)))
        vh = max(1, int(round(screen_size_px[1] / scaling)))
        key = (round(float(scaling), 4), vw, vh)
        if key not in self._contexts:
            self._contexts[key] = self._browser.new_context(viewport = {"width": vw, "height": vh},
                                                            device_scale_factor = float(scaling))
        return self._contexts[key], (vw, vh)

    @property
    def version(self) -> str:
        pdfjs_ver = self._read_pdfjs_version()
        browser_ver = self._browser.version if self._browser is not None else "firefox"
        return f"pdfjs-{pdfjs_ver}_firefox-{browser_ver}"

    def render(self, pdf_path: str | Path, page_index: int, scaling: float = 1.0, zoom: float = 1.0,
               dpi: float | None = None, screen_size_px: tuple[int, int] | None = None) -> RenderResult:
        if page_index < 0:
            raise IndexError()
        resolved_dpi = resolve_dpi(scaling = scaling, zoom = zoom, dpi = dpi)
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError()

        self._ensure_started()
        assert self._server is not None and self._browser is not None

        screen = screen_size_px if screen_size_px is not None else self.default_screen_size_px
        context, viewport_css = self._get_context(scaling = scaling, screen_size_px = screen)
        token = self._server.register_pdf(pdf_path = pdf_path)
        page_num = page_index + 1
        zoom_pct = round(zoom * 100.0, 2)
        url = (f"http://127.0.0.1:{self._server.port}"
               f"/viewer/web/viewer.html?file=/pdfs/{token}#page={page_num}&zoom={zoom_pct}")

        page = context.new_page()
        try:
            page.goto(url, wait_until = "domcontentloaded", timeout = self.timeout_ms)
            page.wait_for_function(
                """(idx) => {
                    const app = window.PDFViewerApplication;
                    if (!app || !app.pdfViewer) return false;
                    const view = app.pdfViewer.getPageView(idx);
                    if (!view || view.renderingState !== 3) return false;
                    if (document.fonts && document.fonts.status !== 'loaded') return false;
                    const el = document.querySelector(`.page[data-page-number="${idx + 1}"] canvas`);
                    return Boolean(el && el.width > 0 && el.height > 0);
                }""",
                arg = page_index,
                timeout = self.timeout_ms,
            )

            meta = page.evaluate(
                """(idx) => {
                    const app = window.PDFViewerApplication;
                    const view = app.pdfViewer.getPageView(idx);
                    const canvas = document.querySelector(`.page[data-page-number="${idx + 1}"] canvas`);
                    const vp = view.viewport;
                    return {
                        canvas_w: canvas ? canvas.width : 0,
                        canvas_h: canvas ? canvas.height : 0,
                        css_w: vp ? vp.width : 0,
                        css_h: vp ? vp.height : 0,
                        raw_w_pt: vp ? vp.rawDims.pageWidth : 0,
                        raw_h_pt: vp ? vp.rawDims.pageHeight : 0,
                        rotation: vp ? vp.rotation : 0,
                        max_canvas_pixels: app.pdfViewer.maxCanvasPixels ?? null,
                        pdfjs_lib_version: window.pdfjsLib ? window.pdfjsLib.version : null,
                    };
                }""",
                page_index,
            )

            locator = page.locator(f'.page[data-page-number="{page_num}"]')
            png_bytes = locator.screenshot(type = "png", timeout = self.timeout_ms)
            with Image.open(io.BytesIO(png_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype = np.uint8).copy()
        finally:
            page.close()

        expected_w = int(round(float(meta["raw_w_pt"]) * resolved_dpi / POINTS_PER_INCH))
        expected_h = int(round(float(meta["raw_h_pt"]) * resolved_dpi / POINTS_PER_INCH))
        drawn_w = int(meta["canvas_w"])
        drawn_h = int(meta["canvas_h"])
        canvas_capped = (expected_w > 0 and drawn_w < expected_w - 2) or (expected_h > 0 and drawn_h < expected_h - 2)
        pdfjs_ver = str(meta.get("pdfjs_lib_version") or self._read_pdfjs_version())
        browser_ver = str(self._browser.version)

        return RenderResult(
            image = rgb,
            renderer_name = self.name,
            renderer_version = pdfjs_ver,
            engine_name = "firefox_pdfjs",
            engine_version = browser_ver,
            dpi = resolved_dpi,
            page_index = page_index,
            scaling = float(scaling),
            zoom = float(zoom),
            details = {
                "pdfjs_version": pdfjs_ver,
                "browser_name": "firefox",
                "browser_version": browser_ver,
                "device_scale_factor": float(scaling),
                "viewport_css_px": list(viewport_css),
                "screen_size_px": list(screen),
                "max_canvas_pixels": meta.get("max_canvas_pixels"),
                "drawn_canvas_px": [drawn_w, drawn_h],
                "expected_size_px": [expected_w, expected_h],
                "canvas_capped": canvas_capped,
                "page_rotation_deg": int(meta.get("rotation", 0)),
                "image_size_px": [int(rgb.shape[1]), int(rgb.shape[0])],
            },
        )

    def close(self) -> None:
        for ctx in self._contexts.values():
            ctx.close()
        self._contexts.clear()
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None
        if self._server is not None:
            self._server.close()
            self._server = None

    def __enter__(self) -> PdfjsRenderer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()