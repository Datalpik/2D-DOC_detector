"""Shared helpers: logging, YAML configuration, path resolution, device handling."""

from __future__ import annotations

import logging
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAME = "2d_doc"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PDF_EXTENSIONS = {".pdf"}


class ProjectError(RuntimeError):
    """Raised for user-facing errors (missing checkpoint, bad config, ...)."""


def setup_logging(level: int | str = logging.INFO, log_file: str | Path | None = None) -> None:
    """Configure root logging once (console, optionally a file)."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, raising a clear error if it is missing or malformed."""
    p = Path(path)
    if not p.is_file():
        raise ProjectError(f"Configuration file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ProjectError(f"Configuration file must contain a YAML mapping: {p}")
    return data


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Resolve ``path``: absolute paths are kept, relative ones are tried against
    ``base`` (default: the current directory) and then the project root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    candidates = [Path(base) / p] if base is not None else [Path.cwd() / p]
    candidates.append(PROJECT_ROOT / p)
    for c in candidates:
        if c.exists():
            return c.resolve()
    return candidates[0].resolve()


def deep_get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """``deep_get(cfg, 'a.b.c')`` -> ``cfg['a']['b']['c']`` or ``default``."""
    cur: Any = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def deep_set(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    cur = cfg
    keys = dotted.split(".")
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def resolve_device(device: str | int | None) -> str:
    """Translate ``auto`` into ``0`` (first CUDA GPU) or ``cpu``."""
    if device is None or str(device).lower() == "auto":
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    return str(device)


def software_versions() -> dict[str, str]:
    """Versions of the key libraries, for experiment records."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for module, label in (
        ("ultralytics", "ultralytics"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("cv2", "opencv"),
        ("pymupdf", "pymupdf"),
        ("numpy", "numpy"),
        ("PIL", "pillow"),
        ("yaml", "pyyaml"),
        ("matplotlib", "matplotlib"),
    ):
        try:
            mod = __import__(module)
            versions[label] = str(getattr(mod, "__version__", getattr(mod, "VersionBind", "unknown")))
        except Exception:  # noqa: BLE001 - version reporting must never fail
            versions[label] = "not installed"
    try:
        import torch

        versions["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return versions
