# src/pipeline.py
"""High-level pipeline that reproduces the notebook processing.

All imports use the ``src`` package (the repository root is added to ``PYTHONPATH``
via the pytest ``pythonpath = ["."]`` setting).  The function ``run_pipeline``
returns the tensors and statistics needed by the regression test.

Can also be invoked from the command line by DVC:
    python -m src.pipeline --stage extract
    python -m src.pipeline --stage windowing
"""

import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np

from src.common.config import load_config
from src.ingestion.nuscenes import (
    extract_nuscenes,
    setup_can_bus_link,
    load_nuscenes,
    list_camera_frames,
    load_can_bus,
)
from src.alignment.windowing import make_windows


# ── Étape 1 : extraction ────────────────────────────────────────────────────

def stage_extract():
    """DVC stage 1 — Extract the raw NuScenes archive."""
    raw_root = Path("data/raw")
    interim_root = Path("data/interim")
    extracted_dir = extract_nuscenes(str(raw_root), str(interim_root))
    dataroot = extracted_dir.parent
    setup_can_bus_link(str(raw_root), str(dataroot))
    print(f"Extraction done -> {dataroot}")


# ── Étape 2 : fenêtrage ──────────────────────────────────────────────────────

def stage_windowing():
    """DVC stage 2 — Build past/future windows and save tensors."""
    cfg = load_config()
    interim_root = Path("data/interim")
    processed_root = Path("data/processed")
    processed_root.mkdir(parents=True, exist_ok=True)

    dataroot = interim_root / "nusc_data"
    nusc, can_bus = load_nuscenes(str(dataroot))

    sens_all, fut_all = [], []
    stats = Counter()

    for scene in nusc.scene:
        scene_name = scene["name"]
        try:
            can_data = load_can_bus(can_bus, scene_name)
        except Exception:
            stats["scene without CAN bus"] += 1
            continue
        cam_frames = list_camera_frames(nusc, scene_name)
        sens, fut, stats = make_windows(scene_name, cam_frames, can_data, stats)
        if sens.shape[0] > 0:
            sens_all.append(sens)
            fut_all.append(fut)

    if sens_all:
        sens_arr = np.concatenate(sens_all, axis=0)
        fut_arr = np.concatenate(fut_all, axis=0)
    else:
        H = int(cfg["HIST_S"] * cfg["HZ"])
        F = int(cfg["FUT_S"] * cfg["HZ"])
        sens_arr = np.empty((0, H, 7))
        fut_arr = np.empty((0, F, 2))

    # Train/val split
    val_scenes = set(cfg["VAL_SCENES"])
    train_mask = []
    for scene in nusc.scene:
        name = scene["name"]
        cam_frames = list_camera_frames(nusc, name)
        try:
            can_data = load_can_bus(can_bus, name)
        except Exception:
            continue
        _, _, sc_stats = make_windows(name, cam_frames, can_data, Counter())
        n = sc_stats["kept"]
        train_mask.extend([name not in val_scenes] * n)
    train_mask = np.array(train_mask, dtype=bool)

    # Normalisation stats (computed on training set only)
    if sens_arr.shape[0] > 0:
        cols = cfg["SENSOR_COLS"]
        flattened = sens_arr[train_mask].reshape(-1, len(cols))
        norm = {
            "mean": flattened.mean(axis=0).tolist(),
            "std": (flattened.std(axis=0) + 1e-6).tolist(),
            "cols": cols,
        }
    else:
        norm = {}

    # Save outputs
    np.save(processed_root / "sens.npy", sens_arr)
    np.save(processed_root / "fut.npy", fut_arr)
    np.save(processed_root / "train_mask.npy", train_mask)
    (processed_root / "norm.json").write_text(json.dumps(norm, indent=2))
    (processed_root / "stats.json").write_text(json.dumps(dict(stats), indent=2))

    print(f"Windowing done -> {sens_arr.shape[0]} windows saved to {processed_root}")


# ── Fonction principale (utilisée par les tests) ─────────────────────────────

def run_pipeline():
    """Execute the full NuScenes preprocessing pipeline.

    Returns:
        dict with keys:
            - ``sens``: (N, 20, 7) array of sensor past windows
            - ``fut``: (N, 30, 2) array of future positions
            - ``stats``: Counter with cleaning statistics
            - ``train_mask``: boolean array indicating training samples
            - ``norm``: normalisation statistics
    """
    cfg = load_config()

    raw_root = Path("data/raw")
    interim_root = Path("data/interim")

    # 1. Extract dataset (no-op if already extracted)
    extracted_dir = extract_nuscenes(str(raw_root), str(interim_root))
    dataroot = extracted_dir.parent

    # 2. Ensure CAN-bus folder is linked / copied
    setup_can_bus_link(str(raw_root), str(dataroot))

    # 3. Load devkit objects
    nusc, can_bus = load_nuscenes(str(dataroot))

    sens_all = []
    fut_all = []
    stats = Counter()

    for scene in nusc.scene:
        scene_name = scene["name"]
        try:
            can_data = load_can_bus(can_bus, scene_name)
        except Exception:
            stats["scene without CAN bus"] += 1
            continue
        cam_frames = list_camera_frames(nusc, scene_name)
        sens, fut, stats = make_windows(scene_name, cam_frames, can_data, stats)
        if sens.shape[0] > 0:
            sens_all.append(sens)
            fut_all.append(fut)

    if sens_all:
        sens_arr = np.concatenate(sens_all, axis=0)
        fut_arr = np.concatenate(fut_all, axis=0)
    else:
        sens_arr = np.empty((0, int(cfg["HIST_S"] * cfg["HZ"]), 7))
        fut_arr = np.empty((0, int(cfg["FUT_S"] * cfg["HZ"]), 2))

    # Validation split
    val_scenes = set(cfg["VAL_SCENES"])
    train_mask = []
    for scene in nusc.scene:
        name = scene["name"]
        cam_frames = list_camera_frames(nusc, name)
        try:
            can_data = load_can_bus(can_bus, name)
        except Exception:
            continue
        _, _, scene_stats = make_windows(name, cam_frames, can_data, Counter())
        n_windows = scene_stats["kept"]
        mask = [False] * n_windows if name in val_scenes else [True] * n_windows
        train_mask.extend(mask)

    train_mask = np.array(train_mask, dtype=bool)

    # Normalisation statistics
    if sens_arr.shape[0] > 0:
        train_sens = sens_arr[train_mask]
        cols = cfg["SENSOR_COLS"]
        flattened = train_sens.reshape(-1, len(cols))
        norm = {
            "mean": flattened.mean(axis=0).tolist(),
            "std": (flattened.std(axis=0) + 1e-6).tolist(),
            "cols": cols,
        }
    else:
        norm = {}

    return {
        "sens": sens_arr,
        "fut": fut_arr,
        "stats": stats,
        "train_mask": train_mask,
        "norm": norm,
    }


# ── Point d'entrée CLI (pour dvc repro) ──────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NuScenes pipeline stages")
    parser.add_argument(
        "--stage",
        choices=["extract", "windowing"],
        required=True,
        help="Pipeline stage to run",
    )
    args = parser.parse_args()

    if args.stage == "extract":
        stage_extract()
    elif args.stage == "windowing":
        stage_windowing()
