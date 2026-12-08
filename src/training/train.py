"""Fine-tune a LOCAL pretrained Ultralytics YOLO detection checkpoint on the 2D-DOC dataset.

    python -m src.training.train --config configs/training.yaml
    python -m src.training.train --config configs/training.yaml --epochs 50 --batch-size 4 --device cpu
    python -m src.training.train --config configs/training.yaml --resume          # resume last run
    python -m src.training.train --config configs/training.yaml --dry-run         # checks only

Guarantees:
    * the pretrained checkpoint must exist locally, be readable and loadable; otherwise the
      run stops with an explanatory error (nothing is downloaded or substituted);
    * Ultralytics runs in offline mode (``YOLO_OFFLINE=1``);
    * the test split is never used here: validation (``val``) drives checkpoint selection and
      early stopping.
"""

from __future__ import annotations

import src.utils.model_io  # noqa: F401  (sets YOLO_OFFLINE before ultralytics is imported)

import argparse
import copy
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import yaml

from src.dataset.validate_dataset import list_images, load_dataset_spec
from src.training.augmentations import (
    PhotometricAugment,
    PhotometricConfig,
    install_photometric_augmentation,
    ultralytics_augmentation_args,
)
from src.utils.common import (
    PROJECT_ROOT,
    ProjectError,
    deep_get,
    deep_set,
    load_yaml,
    resolve_device,
    resolve_path,
    setup_logging,
    software_versions,
)
from src.utils.model_io import check_resumable_checkpoint, inspect_checkpoint

logger = logging.getLogger(__name__)

# CLI flag -> dotted config key
CLI_OVERRIDES: dict[str, str] = {
    "weights": "model.weights",
    "imgsz": "model.image_size",
    "epochs": "training.epochs",
    "batch_size": "training.batch_size",
    "patience": "training.patience",
    "device": "training.device",
    "workers": "training.workers",
    "seed": "training.seed",
    "optimizer": "training.optimizer",
    "lr0": "training.lr0",
    "lrf": "training.lrf",
    "data": "dataset.config",
    "project": "output.project",
    "name": "output.name",
}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = load_yaml(resolve_path(path))
    for dotted, value in (overrides or {}).items():
        if value is not None:
            deep_set(cfg, dotted, value)
    return cfg


def resolved_dataset_yaml(dataset_cfg: str | Path, out_dir: Path) -> Path:
    """Write a copy of the dataset YAML with an absolute ``path`` and return its location.

    Ultralytics does not resolve a relative ``path`` against the YAML location, so this
    makes the configuration independent of the current working directory.
    """
    spec = load_dataset_spec(dataset_cfg)
    raw = load_yaml(spec.yaml_path)  # type: ignore[arg-type]
    raw["path"] = str(spec.root)
    raw["names"] = spec.names
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "data_resolved.yaml"
    out.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return out


def check_dataset_ready(dataset_cfg: str | Path) -> None:
    """Fail early if train/val image folders are missing or empty."""
    spec = load_dataset_spec(dataset_cfg)
    for split in ("train", "val"):
        d = spec.splits.get(split)
        if d is None:
            raise ProjectError(f"Dataset config {spec.yaml_path} defines no '{split}' split.")
        if not d.is_dir():
            raise ProjectError(
                f"'{split}' image directory not found: {d}\nSee dataset/README.md for the expected layout."
            )
        if not list_images(d):
            raise ProjectError(f"'{split}' image directory contains no images: {d}")
    logger.info("Dataset OK: %s", {k: str(v) for k, v in spec.splits.items()})
    logger.info("Tip: run `python -m src.dataset.validate_dataset` before training.")


def build_train_args(cfg: dict[str, Any], data_yaml: Path, device: str, project: Path) -> dict[str, Any]:
    """Map the YAML config to ``YOLO.train`` keyword arguments (pure function, unit-tested)."""
    t = cfg.get("training", {}) or {}
    out = cfg.get("output", {}) or {}
    args: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": int(deep_get(cfg, "model.image_size", 1024)),
        "epochs": int(t.get("epochs", 100)),
        "batch": t.get("batch_size", 8),
        "patience": int(t.get("patience", 20)),
        "device": device,
        "workers": int(t.get("workers", 4)),
        "seed": int(t.get("seed", 42)),
        "deterministic": bool(t.get("deterministic", True)),
        "optimizer": str(t.get("optimizer", "AdamW")),
        "lr0": float(t.get("lr0", 0.001)),
        "lrf": float(t.get("lrf", 0.01)),
        "weight_decay": float(t.get("weight_decay", 0.0005)),
        "cos_lr": bool(t.get("cos_lr", False)),
        "amp": bool(t.get("amp", True)) and device != "cpu",
        "close_mosaic": int(t.get("close_mosaic", 10)),
        "save_period": int(t.get("save_period", -1)),
        "project": str(project),
        "name": str(out.get("name", "fine_tuning")),
        "exist_ok": bool(out.get("exist_ok", False)),
        "pretrained": True,
        "plots": bool(t.get("plots", True)),
        "val": True,
    }
    args.update(ultralytics_augmentation_args(cfg.get("augmentation")))
    return args


# --------------------------------------------------------------------------- #
# Run bookkeeping
# --------------------------------------------------------------------------- #


def record_run(save_dir: Path, cfg: dict[str, Any], train_args: dict[str, Any], weights_info: Any) -> None:
    """Persist the effective configuration and software versions next to the checkpoints."""
    save_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "config": cfg,
        "ultralytics_train_args": train_args,
        "pretrained_checkpoint": {
            "path": str(weights_info.path),
            "size_mb": weights_info.size_mb,
            "classes": weights_info.names,
            "saved_with_ultralytics": weights_info.ultralytics_version,
        },
        "software": software_versions(),
    }
    (save_dir / "training_config.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    file_handler = logging.FileHandler(save_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    logging.getLogger().addHandler(file_handler)
    logger.info("Run directory: %s", save_dir)


def find_resume_checkpoint(cfg: dict[str, Any], explicit: str | None) -> Path:
    if explicit and explicit != "auto":
        return resolve_path(explicit)
    project = resolve_path(deep_get(cfg, "output.project", "runs/2d_doc"), PROJECT_ROOT)
    name = deep_get(cfg, "output.name", "fine_tuning")
    candidates = list(project.glob(f"{name}*/weights/last.pt"))
    if not candidates:
        raise ProjectError(f"No last.pt found under {project}/{name}*/weights/ to resume from.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_results(save_dir: Path) -> dict[str, Any]:
    """Collect best/last checkpoint paths and the best validation metrics from results.csv."""
    summary: dict[str, Any] = {
        "best": str(save_dir / "weights" / "best.pt"),
        "last": str(save_dir / "weights" / "last.pt"),
    }
    csv_path = save_dir / "results.csv"
    if csv_path.is_file():
        import csv

        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
        if rows:
            key = "metrics/mAP50-95(B)"
            best = max(rows, key=lambda r: float(r.get(key) or 0.0))
            summary["epochs_run"] = len(rows)
            summary["best_epoch"] = int(float(best.get("epoch", 0)))
            summary["best_val_metrics"] = {k: v for k, v in best.items() if k.startswith("metrics/")}
    (save_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def train(cfg: dict[str, Any], resume: str | None = None, dry_run: bool = False) -> Path | None:
    """Run fine-tuning; returns the run directory (``None`` for ``dry_run``)."""
    t_cfg = cfg.get("training", {}) or {}
    resume = resume if resume is not None else t_cfg.get("resume")
    device = resolve_device(t_cfg.get("device", "auto"))
    project = resolve_path(deep_get(cfg, "output.project", "runs/2d_doc"), PROJECT_ROOT)

    weights_path: Path | None = None
    resume_path: Path | None = None
    if resume:
        resume_path = find_resume_checkpoint(cfg, str(resume))
        check_resumable_checkpoint(resume_path)

        weights_info = inspect_checkpoint(resume_path)
        logger.info("Resuming from %s", resume_path)
    else:
        weights_cfg = deep_get(cfg, "model.weights")
        if not weights_cfg:
            raise ProjectError("`model.weights` is not set: provide the path of the local pretrained checkpoint.")
        weights_info = inspect_checkpoint(weights_cfg)
        weights_path = weights_info.path
        import ultralytics

        logger.info(
            "Pretrained checkpoint OK: %s (%.1f MB, task=%s, classes=%d, saved with ultralytics %s; "
            "installed ultralytics %s)",
            weights_info.path, weights_info.size_mb, weights_info.task, weights_info.num_classes,
            weights_info.ultralytics_version, ultralytics.__version__,
        )

    dataset_cfg = deep_get(cfg, "dataset.config", "configs/dataset.yaml")
    check_dataset_ready(dataset_cfg)
    data_yaml = resolved_dataset_yaml(dataset_cfg, project)
    train_args = build_train_args(cfg, data_yaml, device, project)
    logger.info(
        "Device: %s | image size: %d | epochs: %d | batch: %s | optimizer: %s | lr0: %s",
        device, train_args["imgsz"], train_args["epochs"], train_args["batch"],
        train_args["optimizer"], train_args["lr0"],
    )
    if dry_run:
        logger.info(
            "Dry run: configuration, checkpoint and dataset are valid. Effective Ultralytics arguments:\n%s",
            json.dumps(train_args, indent=2),
        )
        return None

    seed_everything(train_args["seed"])
    from ultralytics import YOLO

    model = YOLO(str(resume_path or weights_path))  # exact local path; no name resolution/download

    photo = PhotometricConfig.from_dict(deep_get(cfg, "augmentation.photometric", {}))
    photo.enabled = bool(deep_get(cfg, "augmentation.enabled", True)) and photo.enabled

    run_info: dict[str, Path] = {}

    def on_start(trainer: Any) -> None:
        run_info["dir"] = Path(trainer.save_dir)
        record_run(Path(trainer.save_dir), cfg, train_args, weights_info)

    def on_ready(trainer: Any) -> None:
        if photo.enabled:
            install_photometric_augmentation(trainer, PhotometricAugment(copy.deepcopy(photo)))
        else:
            logger.info("Photometric augmentation disabled.")

    model.add_callback("on_pretrain_routine_start", on_start)
    model.add_callback("on_pretrain_routine_end", on_ready)

    if resume_path:
        model.train(resume=True)
    else:
        model.train(**train_args)

    save_dir = run_info.get("dir") or Path(model.trainer.save_dir)
    for ckpt in ("best.pt", "last.pt"):
        if not (save_dir / "weights" / ckpt).is_file():
            logger.warning("Expected checkpoint not found: %s", save_dir / "weights" / ckpt)
    summary = summarize_results(save_dir)
    logger.info("Training finished. best=%s last=%s", summary["best"], summary["last"])
    logger.info(
        "Model selection used the validation set only. Evaluate on the held-out test set with "
        "`python -m src.evaluation.evaluate --checkpoint %s`", summary["best"],
    )
    return save_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune a local pretrained YOLO checkpoint for 2D-DOC detection.")
    p.add_argument("--config", default="configs/training.yaml")
    p.add_argument("--weights", help="Local pretrained checkpoint (overrides model.weights).")
    p.add_argument("--data", help="Dataset YAML (overrides dataset.config).")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", dest="batch_size", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--device", help="auto | cpu | 0 | 0,1")
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--optimizer")
    p.add_argument("--lr0", type=float)
    p.add_argument("--lrf", type=float)
    p.add_argument("--project")
    p.add_argument("--name")
    p.add_argument("--exist-ok", action="store_true", help="Reuse the output directory instead of creating name2, name3...")
    p.add_argument("--no-augmentation", action="store_true", help="Disable ALL augmentation (controlled experiments).")
    p.add_argument("--resume", nargs="?", const="auto", help="Resume an interrupted run (optional path to last.pt).")
    p.add_argument("--dry-run", action="store_true", help="Validate checkpoint, dataset and config, then exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    overrides = {dotted: getattr(args, flag) for flag, dotted in CLI_OVERRIDES.items()}
    try:
        cfg = load_config(args.config, overrides)
        if args.no_augmentation:
            deep_set(cfg, "augmentation.enabled", False)
        if args.exist_ok:
            deep_set(cfg, "output.exist_ok", True)
        train(cfg, resume=args.resume, dry_run=args.dry_run)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
