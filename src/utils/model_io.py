"""Local-only checkpoint handling.

The project never downloads weights. Importing this module sets ``YOLO_OFFLINE=1``
(before Ultralytics is imported) so Ultralytics skips its online checks, and every
checkpoint is verified locally and loaded **from the exact path given**.
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_OFFLINE", "1")

import logging  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from src.utils.common import ProjectError, resolve_path  # noqa: E402

logger = logging.getLogger(__name__)

CHECKPOINT_SUFFIXES = {".pt"}


@dataclass
class CheckpointInfo:
    path: Path
    task: str
    num_classes: int
    names: dict[int, str]
    architecture: str | None
    ultralytics_version: str | None
    date: str | None
    size_mb: float


def _ultralytics_version() -> str:
    import ultralytics

    return ultralytics.__version__


def inspect_checkpoint(path: str | Path, base: str | Path | None = None) -> CheckpointInfo:
    """Verify that ``path`` is an existing, readable and loadable Ultralytics *detection* checkpoint.

    Raises :class:`ProjectError` with an actionable message otherwise. Never downloads anything.
    """
    p = resolve_path(path, base)
    if not str(path).strip():
        raise ProjectError("No checkpoint path was provided.")
    if p.suffix.lower() not in CHECKPOINT_SUFFIXES:
        raise ProjectError(f"Checkpoint must be a PyTorch '.pt' file, got '{p.suffix}': {p}")
    if not p.exists():
        raise ProjectError(
            f"Checkpoint not found: {p}\n"
            "This project never downloads weights. Download the file manually, place it at that\n"
            "location (or change the path in the YAML configuration / command line) and retry."
        )
    if not p.is_file():
        raise ProjectError(f"Checkpoint path is not a file: {p}")
    if p.stat().st_size == 0:
        raise ProjectError(f"Checkpoint file is empty (interrupted download?): {p}")
    try:
        with p.open("rb") as fh:
            fh.read(16)
    except OSError as exc:
        raise ProjectError(f"Checkpoint is not readable: {p} ({exc})") from exc

    try:
        from ultralytics.nn.tasks import load_checkpoint

        model, ckpt = load_checkpoint(str(p))
    except Exception as exc:  # noqa: BLE001 - surface any loader failure as one clear message
        raise ProjectError(
            f"Checkpoint is corrupt or incompatible with the installed Ultralytics "
            f"{_ultralytics_version()}: {p}\n  Reason: {type(exc).__name__}: {exc}\n"
            "Make sure the file is a complete Ultralytics detection checkpoint and that your\n"
            "Ultralytics release supports its architecture (e.g. YOLO26 needs a recent release:\n"
            "`pip install -U ultralytics`). No other model is substituted automatically."
        ) from exc

    task = getattr(model, "task", "unknown")
    if task != "detect":
        raise ProjectError(f"Checkpoint {p} is a '{task}' model; an object *detection* model is required.")
    names = {int(k): str(v) for k, v in dict(getattr(model, "names", {})).items()}
    train_args = ckpt.get("train_args", {}) if isinstance(ckpt, dict) else {}
    arch = None
    yaml_cfg: Any = getattr(model, "yaml", None)
    if isinstance(yaml_cfg, dict):
        arch = yaml_cfg.get("yaml_file") or yaml_cfg.get("scale")
    return CheckpointInfo(
        path=p,
        task=task,
        num_classes=len(names),
        names=names,
        architecture=str(arch) if arch else (str(train_args.get("model")) if train_args.get("model") else None),
        ultralytics_version=str(ckpt.get("version")) if isinstance(ckpt, dict) and ckpt.get("version") else None,
        date=str(ckpt.get("date")) if isinstance(ckpt, dict) and ckpt.get("date") else None,
        size_mb=round(p.stat().st_size / 1e6, 2),
    )


def check_resumable_checkpoint(path: str | Path) -> Path:
    """Ensure ``path`` is an *interrupted-training* checkpoint (contains epoch + optimizer state).

    Ultralytics silently starts a brand-new run on its default dataset (``coco8``, which it downloads)
    when asked to resume from a checkpoint that is not resumable, e.g. the ``last.pt`` of a run that
    finished normally. That is never what this project wants, so it is rejected here.
    """
    info = inspect_checkpoint(path)
    from ultralytics.utils.patches import torch_load

    ckpt = torch_load(str(info.path), map_location="cpu")
    epoch = ckpt.get("epoch", -1) if isinstance(ckpt, dict) else -1
    if not isinstance(ckpt, dict) or epoch is None or epoch < 0 or ckpt.get("optimizer") is None:
        raise ProjectError(
            f"{info.path} is not resumable: it holds no optimizer/epoch state, which means that training "
            "completed (or finished early-stopping) and the optimizer was stripped.\n"
            "Resume only works for an interrupted run. To continue training from these weights, start a new "
            f"fine-tuning run with `--weights {info.path}`."
        )
    return info.path


def check_finetuned_checkpoint(path: str | Path, expected_class: str = "2d_doc") -> CheckpointInfo:
    """Like :func:`inspect_checkpoint`, plus: the checkpoint must be a fine-tuned 2D-DOC detector."""
    info = inspect_checkpoint(path)
    if info.num_classes != 1 or expected_class not in info.names.values():
        raise ProjectError(
            f"Checkpoint {info.path} does not look like a fine-tuned 2D-DOC detector "
            f"(classes: {info.names}; expected exactly one class named '{expected_class}').\n"
            "Pass the best.pt / last.pt produced by src.training.train, not the pretrained weights."
        )
    return info


def load_yolo(path: str | Path):
    """Load an Ultralytics YOLO model from the exact local path (after verification)."""
    info = inspect_checkpoint(path)
    from ultralytics import YOLO

    return YOLO(str(info.path))
