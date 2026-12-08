"""Training configuration, checkpoint verification, augmentation and evaluation aggregation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluation.evaluate import (
    PageEval,
    aggregate_metrics,
    apply_operating_point,
    blockiness_ratio,
    recall_by_tag,
    threshold_sweep,
)
from src.training.augmentations import (
    PhotometricAugment,
    PhotometricConfig,
    _inject,
    add_gaussian_noise,
    jpeg_compress,
    resolution_degrade,
    ultralytics_augmentation_args,
)
from src.training.train import build_train_args, load_config, resolved_dataset_yaml
from src.utils.common import ProjectError, deep_get, deep_set
from src.utils.model_io import inspect_checkpoint

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------ checkpoints ------------------------------ #


def test_missing_checkpoint_is_clear_error(tmp_path):
    with pytest.raises(ProjectError, match=r"(?s)not found.*never downloads"):
        inspect_checkpoint(tmp_path / "weights" / "yolo26n.pt")


def test_empty_and_corrupt_checkpoint_rejected(tmp_path):
    empty = tmp_path / "empty.pt"
    empty.write_bytes(b"")
    with pytest.raises(ProjectError, match="empty"):
        inspect_checkpoint(empty)
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"this is not a torch checkpoint" * 10)
    with pytest.raises(ProjectError, match="corrupt or incompatible"):
        inspect_checkpoint(corrupt)


def test_wrong_extension_and_directory_rejected(tmp_path):
    f = tmp_path / "model.onnx"
    f.write_bytes(b"x")
    with pytest.raises(ProjectError, match=".pt"):
        inspect_checkpoint(f)
    d = tmp_path / "dir.pt"
    d.mkdir()
    with pytest.raises(ProjectError, match="not a file"):
        inspect_checkpoint(d)


def test_valid_local_checkpoint_is_inspected(tmp_path):
    """Build an untrained YOLO26n from YAML (no download) and save it as a .pt checkpoint."""
    from ultralytics.nn.tasks import DetectionModel
    import torch

    model = DetectionModel("yolo26n.yaml", nc=1, verbose=False)
    model.names = {0: "2d_doc"}
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": model, "train_args": {}, "date": "2026-01-01", "version": "test"}, ckpt)
    info = inspect_checkpoint(ckpt)
    assert info.task == "detect" and info.num_classes == 1 and info.names == {0: "2d_doc"}
    from src.utils.model_io import check_finetuned_checkpoint

    assert check_finetuned_checkpoint(ckpt).path == ckpt.resolve()


def test_pretrained_coco_checkpoint_is_not_accepted_as_finetuned(tmp_path):
    from ultralytics.nn.tasks import DetectionModel
    import torch

    from src.utils.model_io import check_finetuned_checkpoint

    model = DetectionModel("yolo26n.yaml", nc=80, verbose=False)
    model.names = {i: f"c{i}" for i in range(80)}
    ckpt = tmp_path / "coco.pt"
    torch.save({"model": model}, ckpt)
    with pytest.raises(ProjectError, match="fine-tuned 2D-DOC"):
        check_finetuned_checkpoint(ckpt)


# ------------------------------ train config ------------------------------ #


def test_project_training_yaml_has_required_fields():
    cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    assert cfg["model"]["weights"] == "weights/yolo26n.pt" and cfg["model"]["image_size"] == 1024
    assert cfg["training"]["patience"] == 20 and cfg["dataset"]["config"].endswith("dataset.yaml")


def test_build_train_args_and_cli_override():
    cfg = load_config(ROOT / "configs" / "training.yaml", {"training.epochs": 3, "training.batch_size": None})
    args = build_train_args(cfg, Path("data.yaml"), "cpu", Path("runs/x"))
    assert args["epochs"] == 3 and args["batch"] == 8 and args["imgsz"] == 1024 and args["amp"] is False
    assert args["optimizer"] == "AdamW" and args["device"] == "cpu" and args["patience"] == 20
    assert args["degrees"] == 5.0 and args["perspective"] == 0.0 and args["fliplr"] == 0.0
    assert args["pretrained"] is True


def test_augmentation_can_be_disabled():
    cfg = load_config(ROOT / "configs" / "training.yaml")
    deep_set(cfg, "augmentation.enabled", False)
    args = build_train_args(cfg, Path("d.yaml"), "cpu", Path("r"))
    for k in ("degrees", "translate", "scale", "mosaic", "hsv_v", "fliplr", "erasing", "mixup"):
        assert args[k] == 0.0
    assert ultralytics_augmentation_args({"enabled": False})["mosaic"] == 0.0


def test_resolved_dataset_yaml_is_absolute(mini_dataset, tmp_path):
    cfg = tmp_path / "ds.yaml"
    cfg.write_text(f"path: {mini_dataset.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: 2d_doc\n")
    out = resolved_dataset_yaml(cfg, tmp_path / "run")
    data = yaml.safe_load(out.read_text())
    assert Path(data["path"]).is_absolute() and data["names"] == {0: "2d_doc"}


def test_deep_get_set():
    cfg: dict = {}
    deep_set(cfg, "a.b.c", 1)
    assert deep_get(cfg, "a.b.c") == 1 and deep_get(cfg, "a.x", "d") == "d"


# ------------------------------ augmentation ------------------------------ #


def test_photometric_ops_preserve_shape_and_dtype():
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for out in (add_gaussian_noise(img, 5.0), jpeg_compress(img, 50), resolution_degrade(img, 0.6)):
        assert out.shape == img.shape and out.dtype == np.uint8


def test_photometric_pipeline_never_moves_content_geometry():
    img = np.random.default_rng(1).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    aug = PhotometricAugment(PhotometricConfig(probability=1.0, blur_prob=1, jpeg_prob=1, noise_prob=1, downscale_prob=1))
    random.seed(0)
    np.random.seed(0)
    labels = {"img": img, "instances": object()}
    out = aug(labels)
    assert out["img"].shape == img.shape and out["instances"] is labels["instances"]  # boxes untouched
    assert not np.array_equal(out["img"], img)


def test_photometric_disabled_is_identity():
    img = np.zeros((10, 10, 3), np.uint8)
    assert PhotometricAugment(PhotometricConfig(enabled=False)).apply(img) is img
    assert PhotometricAugment(PhotometricConfig(probability=0.0)).apply(img) is img


def test_photometric_config_validation():
    with pytest.raises(ValueError):
        PhotometricConfig.from_dict({"blur_kernels": [4]})
    with pytest.raises(ValueError):
        PhotometricConfig.from_dict({"jpeg_prob": 1.5})
    cfg = PhotometricConfig.from_dict(yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())["augmentation"]["photometric"])
    assert cfg.blur_kernels == (3,)


def test_inject_before_format_is_idempotent():
    class Format: ...

    class Other: ...

    class Compose:
        def __init__(self, t):
            self.transforms = t

    ds = type("DS", (), {})()
    ds.transforms = Compose([Other(), Format()])
    aug = PhotometricAugment()
    assert _inject(ds, aug) and _inject(ds, aug)
    assert [type(t).__name__ for t in ds.transforms.transforms] == ["Other", "PhotometricAugment", "Format"]


# ------------------------------ evaluation ------------------------------- #


def page(gt, boxes, scores, tags=(), t=0.1):
    return PageEval(Path("p.png"), 100, 100, np.array(gt, float).reshape(-1, 4), np.array(boxes, float).reshape(-1, 4),
                    np.array(scores, float), t, list(tags))


def test_aggregate_metrics_counts_and_rates():
    pages = [
        page([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9]),  # TP
        page([[0, 0, 10, 10]], [], []),  # FN
        page([], [[5, 5, 15, 15]], [0.8]),  # FP on negative page
        page([], [], []),  # clean negative
    ]
    apply_operating_point(pages, conf=0.25, match_iou=0.5)
    m = aggregate_metrics(pages, 0.25, 0.5)
    assert (m["true_positives"], m["false_positives"], m["false_negatives"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["false_positives_per_page"] == 0.25 and m["false_negatives_per_page"] == 0.25
    assert m["pages_positive"] == 2 and m["pages_negative"] == 2 and m["negative_pages_with_false_alarm"] == 1
    assert 0.0 < m["mAP50"] < 1.0 and m["mAP50_95"] <= m["mAP50"]
    assert m["inference_time_per_page_s"]["mean"] == pytest.approx(0.1)


def test_confidence_threshold_changes_operating_point_but_not_map():
    pages = [page([[0, 0, 10, 10]], [[0, 0, 10, 10], [50, 50, 60, 60]], [0.4, 0.3])]
    apply_operating_point(pages, 0.5, 0.5)
    low = aggregate_metrics(pages, 0.5, 0.5)
    apply_operating_point(pages, 0.2, 0.5)
    high = aggregate_metrics(pages, 0.2, 0.5)
    assert low["recall"] == 0.0 and high["recall"] == 1.0 and high["false_positives"] == 1
    assert low["mAP50"] == high["mAP50"]


def test_recall_by_tag_and_sweep():
    pages = [page([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9], ["faint"]), page([[0, 0, 10, 10]], [], [], ["faint", "rotated"])]
    apply_operating_point(pages, 0.25, 0.5)
    r = recall_by_tag(pages)
    assert r["faint"]["recall"] == 0.5 and r["rotated"]["recall"] == 0.0 and r["compressed"]["recall"] is None
    sweep = threshold_sweep(pages, 0.5)
    assert [s["conf"] for s in sweep] == [0.05, 0.1, 0.25, 0.5] and sweep[0]["recall"] == 0.5


def test_blockiness_detects_jpeg_blocks():
    rng = np.random.default_rng(0)
    smooth = np.kron(rng.integers(0, 255, (16, 16)), np.ones((8, 8))).astype(np.uint8)  # 8x8 constant blocks
    assert blockiness_ratio(smooth) > 3
    noise = rng.integers(0, 255, (128, 128), dtype=np.uint8)
    assert blockiness_ratio(noise) == pytest.approx(1.0, abs=0.1)


def test_resume_rejects_completed_training_checkpoint(tmp_path):
    """A finished run's last.pt has no optimizer state: Ultralytics would silently start a new run on coco8."""
    from ultralytics.nn.tasks import DetectionModel
    import torch

    from src.utils.model_io import check_resumable_checkpoint

    model = DetectionModel("yolo26n.yaml", nc=1, verbose=False)
    model.names = {0: "2d_doc"}
    done = tmp_path / "last.pt"
    torch.save({"model": model, "epoch": -1, "optimizer": None}, done)
    with pytest.raises(ProjectError, match="not resumable"):
        check_resumable_checkpoint(done)
    interrupted = tmp_path / "interrupted.pt"
    torch.save({"model": model, "epoch": 3, "optimizer": {"state": {}}}, interrupted)
    assert check_resumable_checkpoint(interrupted) == interrupted.resolve()
