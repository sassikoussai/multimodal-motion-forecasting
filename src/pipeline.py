# src/pipeline.py
"""High‑level pipeline that reproduces the notebook processing.

All imports use the ``src`` package (the repository root is added to ``PYTHONPATH``
via the pytest ``pythonpath = ["."]`` setting).  The function ``run_pipeline``
returns the tensors and statistics needed by the regression test.
"""

from pathlib import Path
from collections import Counter
import numpy as np

# Import modules from the ``src`` package
from src.common.config import load_config
from src.ingestion.nuscenes import (
    extract_nuscenes,
    setup_can_bus_link,
    load_nuscenes,
    list_camera_frames,
    load_can_bus,
)
from src.alignment.windowing import make_windows


def run_pipeline():
    """Execute the full NuScenes preprocessing pipeline.

    Returns:
        dict with keys:
            - ``sens``: (N, 20, 7) array of sensor past windows
            - ``fut``: (N, 30, 2) array of future positions
            - ``stats``: Counter with cleaning statistics
            - ``train_mask``: boolean array indicating training samples
    """
    cfg = load_config()

    raw_root = Path("data/raw")
    interim_root = Path("data/interim")

    # 1. Extract dataset (no‑op if already extracted)
    extracted_dir = extract_nuscenes(str(raw_root), str(interim_root))
    # ``extracted_dir`` points to .../data/interim/nusc_data/v1.0-mini
    dataroot = extracted_dir.parent  # .../data/interim/nusc_data

    # 2. Ensure CAN‑bus folder is linked / copied
    setup_can_bus_link(str(raw_root), str(dataroot))

    # 3. Load devkit objects
    nusc, can_bus = load_nuscenes(str(dataroot))

    # Global containers
    sens_all = []
    fut_all = []
    stats = Counter()

    for scene in nusc.scene:
        scene_name = scene["name"]
        try:
            can_data = load_can_bus(can_bus, scene_name)
        except Exception:
            # If the CAN data is missing we simply skip the scene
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

    # Validation split based on scene names
    val_scenes = set(cfg["VAL_SCENES"])
    # We need the scene name for each sample – reconstruct from the order of windows
    # The ``make_windows`` function does not return scene tokens, so we rebuild the mask
    # by iterating again and marking windows belonging to validation scenes.
    train_mask = []
    for scene in nusc.scene:
        name = scene["name"]
        cam_frames = list_camera_frames(nusc, name)
        # Count how many windows this scene contributed (after cleaning)
        _, _, scene_stats = make_windows(name, cam_frames, load_can_bus(can_bus, name), Counter())
        n_windows = scene_stats["kept"]
        mask = [False] * n_windows if name in val_scenes else [True] * n_windows
        train_mask.extend(mask)

    train_mask = np.array(train_mask, dtype=bool)

    # Normalisation statistics (computed on training set only)
    if sens_arr.shape[0] > 0:
        train_sens = sens_arr[train_mask]
        cols = cfg["SENSOR_COLS"]
        flattened = train_sens.reshape(-1, len(cols))
        norm = {
            "mean": flattened.mean(axis=0).tolist(),
            "std": (flattened.std(axis=0) + 1e-6).tolist(),
            "cols": cols,
        }
        # Normalisation is not needed for the regression test but we compute it for completeness.
    else:
        norm = {}

    return {
        "sens": sens_arr,
        "fut": fut_arr,
        "stats": stats,
        "train_mask": train_mask,
        "norm": norm,
    }
