"""PDF rendering and input loading."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.preprocessing.pdf_reader import (
    iter_document_pages,
    iter_pdf_pages,
    load_image_pages,
    to_bgr_uint8,
)
from src.utils.common import ProjectError
from tests.conftest import make_page_image, write_png


def test_render_all_pages_default_dpi(sample_pdf):
    pages = list(iter_pdf_pages(sample_pdf))
    assert [p.page_number for p in pages] == [1, 2]
    assert all(p.page_count == 2 and p.origin == "pdf_render" and p.dpi == 300 for p in pages)
    # 300x400 pt at 300 DPI -> 1250 x 1667 px
    assert (pages[0].width, pages[0].height) == (1250, 1667)
    assert pages[0].image.dtype == np.uint8 and pages[0].image.shape[2] == 3


@pytest.mark.parametrize("dpi", [72, 150])
def test_dpi_controls_size(sample_pdf, dpi):
    page = next(iter_pdf_pages(sample_pdf, dpi=dpi, pages=[1]))
    assert abs(page.width - 300 * dpi / 72) <= 1  # PyMuPDF rounds the pixmap up to cover the page
    assert abs(page.height - 400 * dpi / 72) <= 1


def test_rendered_content_is_correct(sample_pdf):
    page = next(iter_pdf_pages(sample_pdf, dpi=72, pages=[2]))
    assert page.image[150, 150].tolist() == [0, 0, 0]  # inside the square (BGR black)
    assert page.image[10, 10].tolist() == [255, 255, 255]  # white background


def test_page_selection_and_range_error(sample_pdf):
    assert [p.page_number for p in iter_pdf_pages(sample_pdf, dpi=50, pages=[2])] == [2]
    with pytest.raises(ProjectError):
        list(iter_pdf_pages(sample_pdf, dpi=50, pages=[3]))


def test_invalid_dpi_and_missing_file(sample_pdf, tmp_path):
    with pytest.raises(ProjectError):
        list(iter_pdf_pages(sample_pdf, dpi=0))
    with pytest.raises(ProjectError):
        list(iter_pdf_pages(tmp_path / "nope.pdf"))


def test_embedded_extraction_and_fallback(scan_pdf, sample_pdf):
    scan = next(iter_pdf_pages(scan_pdf, use_embedded=True))
    assert scan.origin == "pdf_embedded" and (scan.width, scan.height) == (600, 800)
    rendered = next(iter_pdf_pages(scan_pdf, use_embedded=False))
    assert rendered.origin == "pdf_render"
    # A text PDF has no embedded image -> rendering is used even when extraction is requested.
    text = next(iter_pdf_pages(sample_pdf, dpi=72, pages=[1], use_embedded=True))
    assert text.origin == "pdf_render"


def test_dispatch_on_extension_and_unsupported(tmp_path, sample_pdf):
    write_png(tmp_path / "a.png", make_page_image())
    pages = list(iter_document_pages(tmp_path / "a.png"))
    assert len(pages) == 1 and pages[0].origin == "image" and pages[0].page_number == 1
    assert len(list(iter_document_pages(sample_pdf, dpi=50))) == 2
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(ProjectError):
        list(iter_document_pages(tmp_path / "x.txt"))


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif"])
def test_raster_formats_round_trip_shape(tmp_path, ext):
    img = make_page_image(120, 90)
    p = tmp_path / f"img{ext}"
    assert cv2.imwrite(str(p), img)
    (loaded,) = load_image_pages(p)
    assert loaded.shape == (90, 120, 3) and loaded.dtype == np.uint8


def test_multipage_tiff(tmp_path):
    p = tmp_path / "multi.tif"
    assert cv2.imwritemulti(str(p), [make_page_image(80, 60, 1), make_page_image(80, 60, 2)])
    assert len(load_image_pages(p)) == 2


def test_grayscale_and_16bit_and_alpha_normalised():
    gray = np.full((10, 12), 128, np.uint8)
    assert to_bgr_uint8(gray).shape == (10, 12, 3)
    g16 = np.full((10, 12), 65535, np.uint16)
    assert to_bgr_uint8(g16).max() == 255 and to_bgr_uint8(g16).dtype == np.uint8
    bgra = np.zeros((4, 4, 4), np.uint8)  # fully transparent -> white
    assert to_bgr_uint8(bgra).min() == 255


def test_corrupt_image_raises(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ProjectError):
        load_image_pages(bad)
