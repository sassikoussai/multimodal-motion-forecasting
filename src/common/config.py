"""Load and validate configs/params.yaml."""
from pathlib import Path

import yaml

from .logging import get_logger

LOGGER = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "params.yaml"

REQUIRED_KEYS = [
    "HZ", "HIST_S", "FUT_S", "FRAME_STRIDE", "MAX_GAP_S", "MAX_SPEED",
    "MAX_ACC", "ALMOST_STATIONARY_M", "CAMERA", "VAL_SCENES", "SENSOR_COLS",
]


def load_config(path=None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    unconfirmed = [k for k in REQUIRED_KEYS if cfg.get(k) == "TO CONFIRM"]
    if missing or unconfirmed:
        raise ValueError(
            f"Invalid config {cfg_path}: missing={missing}, to_confirm={unconfirmed}"
        )

    for key in ("VAL_SCENES", "SENSOR_COLS"):
        if isinstance(cfg[key], str):
            cfg[key] = [s.strip() for s in cfg[key].split(",")]
    LOGGER.info(f"Config loaded from {cfg_path}")
    return cfg

