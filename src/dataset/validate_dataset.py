"""Dataset validation for a YOLO-format 2D-DOC detection dataset.

Checks (see README):
    * every image has a label file (empty label files are valid negatives);
    * orphan label files without an image;
    * five numeric values per label line, valid class ids, coordinates in [0, 1],
      strictly positive width/height, box fully inside the image;
    * unreadable / corrupt images;
    * exact duplicate images (SHA-256) and near duplicates (difference hash)
      within a split and **across splits** (train/val/test leakage).

Usage:
    python -m src.dataset.validate_dataset --config configs/dataset.yaml
    python -m src.dataset.validate_dataset --dataset-dir dataset --no-near-duplicates
Exit code: 0 if no error, 1 if errors were found, 2 on configuration problems.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.utils.common import IMAGE_EXTENSIONS, ProjectError, load_yaml, resolve_path, setup_logging

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
EPS = 1e-6


# --------------------------------------------------------------------------- #
# Dataset configuration
# --------------------------------------------------------------------------- #


@dataclass
class DatasetSpec:
    root: Path
    splits: dict[str, Path]  # split name -> image directory
    names: dict[int, str]
    yaml_path: Path | None = None

    @property
    def num_classes(self) -> int:
        return len(self.names)


def load_dataset_spec(config_path: str | Path) -> DatasetSpec:
    """Parse an Ultralytics dataset YAML; ``path`` is resolved relative to the YAML file."""
    cfg_path = resolve_path(config_path)
    cfg = load_yaml(cfg_path)
    root = Path(str(cfg.get("path", "."))).expanduser()
    if not root.is_absolute():
        root = (cfg_path.parent / root).resolve()
    splits: dict[str, Path] = {}
    for split in SPLITS:
        if cfg.get(split):
            entry = cfg[split]
            if isinstance(entry, (list, tuple)):
                raise ProjectError("List-valued split entries are not supported; use one directory per split.")
            p = Path(str(entry))
            splits[split] = p if p.is_absolute() else (root / p)
    names = cfg.get("names")
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    if not names:
        raise ProjectError(f"'names' is missing in {cfg_path}")
    return DatasetSpec(root, splits, {int(k): str(v) for k, v in names.items()}, cfg_path)


def spec_from_dir(dataset_dir: str | Path, names: dict[int, str] | None = None) -> DatasetSpec:
    root = resolve_path(dataset_dir)
    splits = {s: root / "images" / s for s in SPLITS if (root / "images" / s).exists()}
    return DatasetSpec(root, splits, names or {0: "2d_doc"})


def label_path_for(image_path: Path) -> Path:
    """Ultralytics convention: replace the last ``images`` path component by ``labels``."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


# --------------------------------------------------------------------------- #
# Label parsing
# --------------------------------------------------------------------------- #


@dataclass
class LabelBox:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float


def read_labels(path: Path) -> list[LabelBox]:
    """Parse a label file (raises ``ValueError`` on malformed lines) — used by evaluation too."""
    boxes: list[LabelBox] = []
    text = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"line {lineno}: expected 5 values, found {len(parts)}")
        cls = float(parts[0])
        if cls != int(cls):
            raise ValueError(f"line {lineno}: class id '{parts[0]}' is not an integer")
        boxes.append(LabelBox(int(cls), *(float(v) for v in parts[1:])))
    return boxes


def check_label_file(path: Path, num_classes: int) -> tuple[list[str], list[str], int]:
    """Return ``(errors, warnings, n_boxes)`` for one label file."""
    errors: list[str] = []
    warnings: list[str] = []
    n_boxes = 0
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{path}: cannot read label file ({exc})"], warnings, 0
    seen: set[tuple[str, ...]] = set()
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        loc = f"{path}:{lineno}"
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{loc}: expected 5 values per line, found {len(parts)}")
            continue
        try:
            cls_f = float(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"{loc}: non-numeric value in '{line.strip()}'")
            continue
        if not all(np.isfinite([cls_f, xc, yc, w, h])):
            errors.append(f"{loc}: NaN or infinite value")
            continue
        n_boxes += 1
        if cls_f != int(cls_f) or not (0 <= int(cls_f) < num_classes):
            errors.append(f"{loc}: invalid class id '{parts[0]}' (valid: 0..{num_classes - 1})")
        for label, v in (("x_center", xc), ("y_center", yc), ("width", w), ("height", h)):
            if not (0.0 <= v <= 1.0):
                errors.append(f"{loc}: {label}={v} outside [0, 1]")
        if w <= 0 or h <= 0:
            errors.append(f"{loc}: width/height must be > 0 (got {w}, {h})")
        elif all(0.0 <= v <= 1.0 for v in (xc, yc)):
            if xc - w / 2 < -EPS or xc + w / 2 > 1 + EPS or yc - h / 2 < -EPS or yc + h / 2 > 1 + EPS:
                errors.append(f"{loc}: box extends outside the image (xc={xc}, yc={yc}, w={w}, h={h})")
        key = tuple(parts)
        if key in seen:
            warnings.append(f"{loc}: duplicate box line")
        seen.add(key)
        if 0 < w < 0.003 or 0 < h < 0.003:
            warnings.append(f"{loc}: very small box (w={w}, h={h}); check the annotation")
    return errors, warnings, n_boxes


# --------------------------------------------------------------------------- #
# Image checks and hashing
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image_gray(path: Path) -> np.ndarray | None:
    """Decode an image as grayscale; ``None`` if corrupt. Unicode-safe."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except OSError:
        return None


def dhash(gray: np.ndarray, size: int = 16) -> int:
    """Difference hash (size*size bits), robust to rescaling and mild compression."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, dict[str, int]] = field(default_factory=dict)
    duplicates: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "stats": self.stats,
            "duplicates": self.duplicates,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_dataset(
    spec: DatasetSpec,
    check_duplicates: bool = True,
    near_duplicates: bool = True,
    near_threshold: int = 4,
    max_dhash_images: int = 20000,
) -> ValidationReport:
    """Run all checks and return a :class:`ValidationReport`."""
    report = ValidationReport()
    exact: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    hashes: list[tuple[int, str, Path]] = []

    if not spec.splits:
        report.errors.append(f"No split directory configured/found under {spec.root}")
        return report

    for split, img_dir in spec.splits.items():
        stats = {"images": 0, "positive": 0, "negative": 0, "boxes": 0, "corrupt": 0, "missing_labels": 0}
        report.stats[split] = stats
        if not img_dir.is_dir():
            report.errors.append(f"[{split}] image directory not found: {img_dir}")
            continue
        images = list_images(img_dir)
        if not images:
            report.warnings.append(f"[{split}] no images found in {img_dir}")
        image_label_paths: set[Path] = set()
        for img in images:
            stats["images"] += 1
            lbl = label_path_for(img)
            image_label_paths.add(lbl)
            gray = read_image_gray(img)
            if gray is None:
                stats["corrupt"] += 1
                report.errors.append(f"[{split}] corrupt or unreadable image: {img}")
            else:
                if min(gray.shape) < 32:
                    report.warnings.append(f"[{split}] tiny image {gray.shape[::-1]}: {img}")
                if check_duplicates:
                    exact[sha256_file(img)].append((split, img))
                    if near_duplicates and len(hashes) < max_dhash_images:
                        hashes.append((dhash(gray), split, img))
            if not lbl.is_file():
                stats["missing_labels"] += 1
                report.errors.append(
                    f"[{split}] missing label file for {img.name} (expected {lbl}); "
                    "create an EMPTY .txt file if the page has no 2D-DOC"
                )
                continue
            errs, warns, n = check_label_file(lbl, spec.num_classes)
            report.errors.extend(f"[{split}] {e}" for e in errs)
            report.warnings.extend(f"[{split}] {w}" for w in warns)
            stats["boxes"] += n
            stats["positive" if n else "negative"] += 1
        # labels without images
        lbl_dir = label_path_for(img_dir / "x.jpg").parent
        if lbl_dir.is_dir():
            for lbl in sorted(lbl_dir.rglob("*.txt")):
                if lbl not in image_label_paths:
                    report.warnings.append(f"[{split}] orphan label file without image: {lbl}")
        else:
            report.errors.append(f"[{split}] label directory not found: {lbl_dir}")

    if check_duplicates:
        _report_duplicates(report, exact, hashes, near_duplicates, near_threshold)

    for split, st in report.stats.items():
        if st["images"] and st["negative"] == 0:
            report.warnings.append(
                f"[{split}] no negative (empty-label) pages: false positives cannot be assessed/controlled"
            )
        if st["images"] and st["positive"] == 0:
            report.warnings.append(f"[{split}] no positive pages")
    return report


def _report_duplicates(
    report: ValidationReport,
    exact: dict[str, list[tuple[str, Path]]],
    hashes: list[tuple[int, str, Path]],
    near: bool,
    threshold: int,
) -> None:
    exact_pairs: set[frozenset[Path]] = set()
    for digest, items in exact.items():
        if len(items) < 2:
            continue
        splits = sorted({s for s, _ in items})
        leak = len(splits) > 1
        report.duplicates.append(
            {"type": "exact", "leakage": leak, "splits": splits, "files": [str(p) for _, p in items]}
        )
        msg = f"exact duplicate images ({', '.join(str(p) for _, p in items)})"
        if leak:
            report.errors.append(f"LEAKAGE across splits {splits}: {msg}")
        else:
            report.warnings.append(f"duplicate within split {splits[0]}: {msg}")
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                exact_pairs.add(frozenset((items[i][1], items[j][1])))
    if not near or len(hashes) < 2:
        return
    # Pairwise Hamming distance on the 256-bit hashes (vectorised per row).
    bits = np.array([[(h >> k) & 1 for k in range(256)] for h, _, _ in hashes], dtype=np.uint8)
    for i in range(len(hashes) - 1):
        dist = (bits[i + 1 :] != bits[i]).sum(axis=1)
        for off in np.nonzero(dist <= threshold)[0]:
            j = i + 1 + int(off)
            pair = frozenset((hashes[i][2], hashes[j][2]))
            if pair in exact_pairs:
                continue
            si, sj = hashes[i][1], hashes[j][1]
            leak = si != sj
            report.duplicates.append(
                {
                    "type": "near",
                    "leakage": leak,
                    "splits": sorted({si, sj}),
                    "hamming": int(dist[off]),
                    "files": [str(hashes[i][2]), str(hashes[j][2])],
                }
            )
            text = f"near-duplicate images (dHash distance {int(dist[off])}): {hashes[i][2]} <-> {hashes[j][2]}"
            (report.warnings).append(("POTENTIAL LEAKAGE: " if leak else "") + f"[{si}/{sj}] {text}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def print_report(report: ValidationReport, max_items: int = 50) -> None:
    logger.info("=== Dataset validation report ===")
    for split, st in report.stats.items():
        logger.info(
            "[%s] images=%d positive=%d negative=%d boxes=%d corrupt=%d missing_labels=%d",
            split, st["images"], st["positive"], st["negative"], st["boxes"], st["corrupt"], st["missing_labels"],
        )
    for title, items, log in (("ERRORS", report.errors, logger.error), ("WARNINGS", report.warnings, logger.warning)):
        if items:
            log("%s: %d", title, len(items))
            for it in items[:max_items]:
                log("  - %s", it)
            if len(items) > max_items:
                log("  ... and %d more (use --json-report for the full list)", len(items) - max_items)
    logger.info("Result: %s", "PASSED" if report.ok else "FAILED")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate a YOLO-format 2D-DOC dataset.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--config", default="configs/dataset.yaml", help="Ultralytics dataset YAML.")
    g.add_argument("--dataset-dir", help="Dataset root (images/{train,val,test}); alternative to --config.")
    p.add_argument("--no-duplicates", action="store_true", help="Skip duplicate / leakage detection.")
    p.add_argument("--no-near-duplicates", action="store_true", help="Only look for exact duplicates.")
    p.add_argument("--near-threshold", type=int, default=4, help="Max dHash Hamming distance (of 256) for near duplicates.")
    p.add_argument("--json-report", help="Write the full report to this JSON file.")
    p.add_argument("--strict", action="store_true", help="Treat warnings as errors (exit code 1).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        spec = spec_from_dir(args.dataset_dir) if args.dataset_dir else load_dataset_spec(args.config)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    report = validate_dataset(
        spec,
        check_duplicates=not args.no_duplicates,
        near_duplicates=not args.no_near_duplicates,
        near_threshold=args.near_threshold,
    )
    print_report(report)
    if args.json_report:
        Path(args.json_report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_report).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Full report written to %s", args.json_report)
    failed = (not report.ok) or (args.strict and report.warnings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
