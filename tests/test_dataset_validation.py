"""Dataset label validation, corrupt images, duplicates and leakage."""

from __future__ import annotations

import shutil

import pytest

from src.dataset.validate_dataset import (
    check_label_file,
    label_path_for,
    load_dataset_spec,
    main,
    read_labels,
    spec_from_dir,
    validate_dataset,
)
from tests.conftest import make_page_image, write_png


def write_label(tmp_path, text, name="l.txt"):
    p = tmp_path / name
    p.write_text(text)
    return p


@pytest.mark.parametrize(
    "line",
    ["0 0.5 0.5 0.2 0.2", "0 0.1 0.1 0.2 0.2", "0 0.5 0.5 1.0 1.0", "  0   0.5 0.5 0.2 0.2  "],
)
def test_valid_label_lines(tmp_path, line):
    errors, _, n = check_label_file(write_label(tmp_path, line + "\n"), 1)
    assert errors == [] and n == 1


def test_empty_label_file_is_valid_negative(tmp_path):
    errors, warnings, n = check_label_file(write_label(tmp_path, ""), 1)
    assert (errors, warnings, n) == ([], [], 0)


@pytest.mark.parametrize(
    "line, fragment",
    [
        ("0 0.5 0.5 0.2", "expected 5 values"),
        ("0 0.5 0.5 0.2 0.2 0.9", "expected 5 values"),
        ("1 0.5 0.5 0.2 0.2", "invalid class id"),
        ("-1 0.5 0.5 0.2 0.2", "invalid class id"),
        ("0.5 0.5 0.5 0.2 0.2", "invalid class id"),
        ("0 1.5 0.5 0.2 0.2", "outside [0, 1]"),
        ("0 0.5 -0.1 0.2 0.2", "outside [0, 1]"),
        ("0 0.5 0.5 0 0.2", "must be > 0"),
        ("0 0.5 0.5 1.2 0.2", "outside [0, 1]"),
        ("0 0.95 0.5 0.2 0.2", "extends outside"),
        ("0 a 0.5 0.2 0.2", "non-numeric"),
        ("0 nan 0.5 0.2 0.2", "NaN"),
    ],
)
def test_invalid_label_lines(tmp_path, line, fragment):
    errors, _, _ = check_label_file(write_label(tmp_path, line + "\n"), 1)
    assert errors and any(fragment in e for e in errors), errors


def test_duplicate_line_and_tiny_box_warn(tmp_path):
    _, warnings, _ = check_label_file(write_label(tmp_path, "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n"), 1)
    assert any("duplicate box" in w for w in warnings)
    _, warnings, _ = check_label_file(write_label(tmp_path, "0 0.5 0.5 0.001 0.2\n"), 1)
    assert any("very small" in w for w in warnings)


def test_read_labels_parses_and_rejects(tmp_path):
    boxes = read_labels(write_label(tmp_path, "0 0.5 0.5 0.2 0.1\n"))
    assert (boxes[0].class_id, boxes[0].w, boxes[0].h) == (0, 0.2, 0.1)
    with pytest.raises(ValueError):
        read_labels(write_label(tmp_path, "0 0.5 0.5\n", "bad.txt"))
    assert read_labels(tmp_path / "missing.txt") == []


def test_label_path_for_replaces_images_component(tmp_path):
    p = tmp_path / "dataset" / "images" / "train" / "a.png"
    assert label_path_for(p) == tmp_path / "dataset" / "labels" / "train" / "a.txt"


def test_valid_dataset_passes(mini_dataset):
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert report.ok, report.errors
    assert report.stats["train"] == {"images": 2, "positive": 1, "negative": 1, "boxes": 1, "corrupt": 0,
                                     "missing_labels": 0}


def test_missing_label_corrupt_image_and_orphan(mini_dataset):
    (mini_dataset / "labels" / "train" / "train_0.txt").unlink()
    (mini_dataset / "images" / "val" / "broken.png").write_bytes(b"garbage")
    (mini_dataset / "labels" / "val" / "broken.txt").write_text("")
    (mini_dataset / "labels" / "test" / "orphan.txt").write_text("")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert not report.ok
    assert any("missing label file" in e and "train_0" in e for e in report.errors)
    assert any("corrupt or unreadable image" in e and "broken" in e for e in report.errors)
    assert any("orphan label" in w for w in report.warnings)
    assert report.stats["val"]["corrupt"] == 1 and report.stats["train"]["missing_labels"] == 1


def test_invalid_label_reported_with_location(mini_dataset):
    (mini_dataset / "labels" / "train" / "train_1.txt").write_text("0 0.5 0.5 0.2\n")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert any("train_1.txt:1" in e for e in report.errors)


def test_exact_duplicate_across_splits_is_leakage_error(mini_dataset):
    shutil.copy(mini_dataset / "images" / "train" / "train_0.png", mini_dataset / "images" / "test" / "copy.png")
    (mini_dataset / "labels" / "test" / "copy.txt").write_text("")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert any(d["type"] == "exact" and d["leakage"] for d in report.duplicates)
    assert any("LEAKAGE" in e for e in report.errors)


def test_exact_duplicate_within_split_is_warning(mini_dataset):
    shutil.copy(mini_dataset / "images" / "train" / "train_0.png", mini_dataset / "images" / "train" / "copy.png")
    (mini_dataset / "labels" / "train" / "copy.txt").write_text("")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert report.ok
    assert any("duplicate within split" in w for w in report.warnings)


def test_near_duplicate_detected_across_splits(mini_dataset):
    import cv2

    src = cv2.imread(str(mini_dataset / "images" / "train" / "train_0.png"))
    write_png(mini_dataset / "images" / "val" / "near.jpg", src)  # same content, other codec
    cv2.imwrite(str(mini_dataset / "images" / "val" / "near.jpg"), src, [cv2.IMWRITE_JPEG_QUALITY, 60])
    (mini_dataset / "labels" / "val" / "near.txt").write_text("")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=True)
    assert any(d["type"] == "near" and d["leakage"] for d in report.duplicates)
    assert any("POTENTIAL LEAKAGE" in w for w in report.warnings)


def test_all_positive_split_warns_about_negatives(mini_dataset):
    (mini_dataset / "labels" / "val" / "val_1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    report = validate_dataset(spec_from_dir(mini_dataset), near_duplicates=False)
    assert any("no negative" in w and "[val]" in w for w in report.warnings)


def test_dataset_yaml_path_relative_to_yaml(tmp_path, mini_dataset):
    cfg = tmp_path / "cfg" / "dataset.yaml"
    cfg.parent.mkdir()
    cfg.write_text(f"path: ../dataset\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: 2d_doc\n")
    spec = load_dataset_spec(cfg)
    assert spec.root == (tmp_path / "dataset").resolve()
    assert spec.splits["val"] == spec.root / "images" / "val" and spec.names == {0: "2d_doc"}


def test_cli_exit_codes(mini_dataset, tmp_path):
    assert main(["--dataset-dir", str(mini_dataset), "--no-near-duplicates"]) == 0
    (mini_dataset / "labels" / "train" / "train_1.txt").write_text("9 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "r.json"
    assert main(["--dataset-dir", str(mini_dataset), "--json-report", str(out)]) == 1
    assert out.is_file()
    assert main(["--config", str(tmp_path / "nope.yaml")]) == 2


def test_missing_split_directory_reported(tmp_path):
    spec = spec_from_dir(tmp_path)  # no images dir at all
    assert not validate_dataset(spec).ok
