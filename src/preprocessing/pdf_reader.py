"""PDF / image loading.

Every input (PDF, PNG, JPEG, TIFF) is converted into a sequence of
:class:`PageImage` objects holding an 8-bit **BGR** NumPy array (OpenCV
convention). The pixel grid of that array is the *original page-image
coordinate system* used for every box reported by this project.

Default path: each PDF page is rendered with PyMuPDF at ``dpi`` (300 by default).
Optional path: if a page is a single full-page raster scan, the embedded image
can be extracted directly (``use_embedded=True``). Its pixel grid is then the
reference system; it is never used unless requested, and rendering is always the
fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.utils.common import IMAGE_EXTENSIONS, PDF_EXTENSIONS, ProjectError

try:  # PyMuPDF >= 1.24 exposes `pymupdf`; older releases only expose `fitz`.
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

DEFAULT_DPI = 300
MAX_PIXELS = 250_000_000  # safety net against absurd page sizes


@dataclass
class PageImage:
    """One page as an image, plus provenance."""

    image: np.ndarray  # HxWx3 uint8 BGR
    source: str  # input file path
    page_number: int  # 1-based
    page_count: int
    origin: str  # "image" | "pdf_render" | "pdf_embedded"
    dpi: int | None = None
    meta: dict = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


# --------------------------------------------------------------------------- #
# Array helpers
# --------------------------------------------------------------------------- #


def to_bgr_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalise any grayscale / BGR / BGRA, 8- or 16-bit array to HxWx3 uint8 BGR."""
    if arr is None or arr.size == 0:
        raise ProjectError("Empty image array.")
    if arr.dtype != np.uint8:
        if arr.dtype == np.uint16:
            arr = (arr / 257.0).round().astype(np.uint8)
        else:
            arr = cv2.normalize(arr.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        rgb = arr[:, :, :3].astype(np.float32)
        return (rgb * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)  # flatten on white
    raise ProjectError(f"Unsupported image shape: {arr.shape}")


# --------------------------------------------------------------------------- #
# Raster images
# --------------------------------------------------------------------------- #


def load_image_pages(path: str | Path) -> list[np.ndarray]:
    """Read a raster file; multi-page TIFFs return one array per page.

    ``cv2.imread``-style decoding is used (as Ultralytics does) so that pixels,
    including EXIF orientation handling, match the training pipeline.
    Unicode paths work through ``np.fromfile``.
    """
    p = Path(path)
    if not p.is_file():
        raise ProjectError(f"Input file not found: {p}")
    suffix = p.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        ok, pages = cv2.imreadmulti(str(p), flags=cv2.IMREAD_UNCHANGED)
        if not ok or not pages:
            # imreadmulti cannot open some paths (e.g. non-ASCII on Windows): fall back to Pillow.
            pages = _read_tiff_with_pillow(p)
        return [to_bgr_uint8(pg) for pg in pages]
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED if suffix == ".png" else cv2.IMREAD_COLOR)
    if img is None:
        raise ProjectError(f"Unreadable or corrupt image: {p}")
    return [to_bgr_uint8(img)]


def _read_tiff_with_pillow(path: Path) -> list[np.ndarray]:
    from PIL import Image, ImageSequence

    out: list[np.ndarray] = []
    try:
        with Image.open(path) as im:
            for frame in ImageSequence.Iterator(im):
                f = frame.convert("RGB") if frame.mode not in ("L", "I;16") else frame.copy()
                arr = np.array(f)
                if arr.ndim == 3:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                out.append(arr)
    except Exception as exc:  # noqa: BLE001
        raise ProjectError(f"Unreadable or corrupt TIFF: {path} ({exc})") from exc
    if not out:
        raise ProjectError(f"TIFF contains no pages: {path}")
    return out


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def render_pdf_page(page: "pymupdf.Page", dpi: int = DEFAULT_DPI) -> np.ndarray:
    """Render a single PDF page to an HxWx3 uint8 BGR array (white background, no alpha)."""
    if dpi <= 0:
        raise ProjectError(f"dpi must be positive, got {dpi}")
    scale = dpi / 72.0
    rect = page.rect
    if rect.width * scale * rect.height * scale > MAX_PIXELS:
        raise ProjectError(
            f"Page would render to more than {MAX_PIXELS:,} pixels at {dpi} DPI; lower the DPI."
        )
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def extract_embedded_page_image(
    doc: "pymupdf.Document", page: "pymupdf.Page", min_coverage: float = 0.9
) -> np.ndarray | None:
    """Return the embedded raster if the page is essentially one upright full-page image.

    Returns ``None`` whenever direct extraction would not be faithful to what the
    page displays (several images, partial coverage, rotated page/image, masks,
    errors, ...). Callers must then fall back to :func:`render_pdf_page`.
    """
    try:
        if page.rotation != 0:
            return None
        infos = page.get_images(full=True)
        if len(infos) != 1:
            return None
        xref = infos[0][0]
        if infos[0][1]:  # has a soft mask (transparency): rendering is more faithful
            return None
        rects = page.get_image_rects(xref, transform=True)
        if len(rects) != 1:
            return None
        rect, matrix = rects[0]
        page_area = page.rect.get_area()
        if page_area <= 0 or (rect & page.rect).get_area() / page_area < min_coverage:
            return None
        # Only accept an axis-aligned, non-flipped placement.
        if abs(matrix.b) > 1e-3 or abs(matrix.c) > 1e-3 or matrix.a <= 0 or matrix.d <= 0:
            return None
        pix = pymupdf.Pixmap(doc, xref)
        if pix.colorspace is None or pix.colorspace.n not in (1, 3) or pix.alpha:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix) if pix.colorspace is not None else None
        if pix is None:
            return None
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return to_bgr_uint8(arr)
    except Exception as exc:  # noqa: BLE001 - extraction is best-effort
        logger.debug("Embedded image extraction failed (%s); falling back to rendering.", exc)
        return None


def iter_pdf_pages(
    path: str | Path,
    dpi: int = DEFAULT_DPI,
    pages: list[int] | None = None,
    use_embedded: bool = False,
) -> Iterator[PageImage]:
    """Yield every (or the selected 1-based) page of a PDF as a :class:`PageImage`."""
    p = Path(path)
    if not p.is_file():
        raise ProjectError(f"Input file not found: {p}")
    try:
        doc = pymupdf.open(str(p))
    except Exception as exc:  # noqa: BLE001
        raise ProjectError(f"Cannot open PDF {p}: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise ProjectError(f"PDF is password protected: {p}")
        count = doc.page_count
        wanted = list(range(1, count + 1)) if pages is None else pages
        for num in wanted:
            if not 1 <= num <= count:
                raise ProjectError(f"Page {num} out of range for {p} ({count} pages).")
            page = doc[num - 1]
            image, origin, eff_dpi = None, "pdf_render", dpi
            if use_embedded:
                image = extract_embedded_page_image(doc, page)
                if image is not None:
                    origin, eff_dpi = "pdf_embedded", None
                    logger.info("%s page %d: using embedded image (%dx%d)", p.name, num, image.shape[1], image.shape[0])
            if image is None:
                image = render_pdf_page(page, dpi)
            yield PageImage(image, str(p), num, count, origin, eff_dpi)


def iter_document_pages(
    path: str | Path,
    dpi: int = DEFAULT_DPI,
    pages: list[int] | None = None,
    use_embedded: bool = False,
) -> Iterator[PageImage]:
    """Dispatch on file extension: PDF -> rendered pages, raster -> one page per frame."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        yield from iter_pdf_pages(p, dpi=dpi, pages=pages, use_embedded=use_embedded)
    elif suffix in IMAGE_EXTENSIONS:
        frames = load_image_pages(p)
        for i, frame in enumerate(frames, start=1):
            if pages is not None and i not in pages:
                continue
            yield PageImage(frame, str(p), i, len(frames), "image")
    else:
        raise ProjectError(
            f"Unsupported file type '{suffix}' for {p}. Supported: PDF, PNG, JPEG, TIFF."
        )
