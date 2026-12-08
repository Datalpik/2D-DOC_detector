"""Render PDFs / images to page images for annotation and dataset building.

    python scripts/pdf_to_images.py --input scans/ --output dataset/images/train --dpi 300
    python scripts/pdf_to_images.py --input doc.pdf --output pages/ --use-embedded-images

Output names: ``<input_stem>_p<NNN>.png``. Uses the same renderer as inference, so training and
deployment pixel statistics match.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predict import collect_inputs  # noqa: E402
from src.preprocessing.pdf_reader import DEFAULT_DPI, iter_document_pages  # noqa: E402
from src.utils.common import ProjectError, setup_logging  # noqa: E402
from src.utils.visualization import save_image  # noqa: E402

logger = logging.getLogger("pdf_to_images")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "-i", nargs="+", required=True, help="PDF/image files or directories.")
    ap.add_argument("--output", "-o", required=True, help="Output directory.")
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    ap.add_argument("--format", choices=["png", "jpg"], default="png", help="png (lossless, default) or jpg.")
    ap.add_argument("--use-embedded-images", action="store_true",
                    help="Use the embedded raster of single-image scanned PDF pages instead of rendering.")
    args = ap.parse_args()
    setup_logging()
    out = Path(args.output)
    try:
        n = 0
        for f in collect_inputs(args.input):
            for page in iter_document_pages(f, dpi=args.dpi, use_embedded=args.use_embedded_images):
                dest = out / f"{f.stem}_p{page.page_number:03d}.{args.format}"
                save_image(dest, page.image)
                n += 1
                logger.info("%s -> %s (%dx%d, %s)", f.name, dest.name, page.width, page.height, page.origin)
        logger.info("Wrote %d page image(s) to %s", n, out)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
