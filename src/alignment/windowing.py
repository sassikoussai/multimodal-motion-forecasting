# src/alignment/windowing.py
"""Alignment utilities – build past/future windows from camera timestamps.

The implementation follows the notebook cell titled *"Cleaning/windowing/alignment"*.
All thresholds and parameters are read from ``src.common.config.load_config``.
No hard‑coded paths or magic numbers appear; everything is driven by the config.
"""

from typing import List, Dict, Tuple
import numpy as np
from collections import Counter

from src.common.config import load_config
from src.preprocessing.utils import build_interpolators, vehicle_frame_transform, apply_cleaning_rules


def make_windows(
    scene_name: str,
    cam_frames: List[Dict[str, any]],
    can_data: Dict[str, any],
    stats: Counter,
) -> Tuple[np.ndarray, np.ndarray, Counter]:
    """Create past/future windows for a single scene.

    Args:
        scene_name: Name of the NuScenes scene (e.g. ``scene-0061``).
        cam_frames: List of dictionaries ``{"token", "timestamp", "filename"}`` as
            returned by ``list_camera_frames``.
        can_data: Dict containing CAN‑bus arrays (``t``, ``pos``, ``quat``, ``vel``,
            ``acc``, ``rot``) as returned by ``load_can_bus``.
        stats: Counter that will be updated in‑place.
    Returns:
        Tuple ``(sens, fut, stats)`` where ``sens`` has shape ``(N, 20, 7)`` and
        ``fut`` has shape ``(N, 30, 2)`` for this scene.
    """
    cfg = load_config()
    H = int(cfg["HIST_S"] * cfg["HZ"])      # 20
    F = int(cfg["FUT_S"] * cfg["HZ"])       # 30
    stride = cfg["FRAME_STRIDE"]
    max_gap = cfg["MAX_GAP_S"]
    max_speed = cfg["MAX_SPEED"]
    max_acc = cfg["MAX_ACC"]

    # Prepare CAN‑bus interpolators (remove duplicate timestamps as notebook does)
    t = can_data["t"]
    # Ensure unique timestamps, keep first index as in notebook
    uniq_t, uniq_idx = np.unique(t, return_index=True)
    pos = np.array([can_data["pos"][i] for i in uniq_idx])[:, :2]
    quat = np.array([can_data["quat"][i] for i in uniq_idx])
    vel = np.array([can_data["vel"][i] for i in uniq_idx])[:, :2]
    acc = np.array([can_data["acc"][i] for i in uniq_idx])[:, :2]
    rot_rate = np.array([can_data["rot"][i] for i in uniq_idx])  # assume shape (N, 3)
    yaw = np.unwrap(
        __import__("scipy").spatial.transform.Rotation.from_quat(
            quat[:, [1, 2, 3, 0]]
        ).as_euler("zyx")[:, 0]
    )

    interp = build_interpolators(uniq_t, pos, yaw, vel, acc, rot_rate)

    # Compute CAN gaps for later rule 2
    gaps = [(uniq_t[i], uniq_t[i + 1]) for i in np.where(np.diff(uniq_t) > max_gap)[0]]

    sens_list: List[np.ndarray] = []
    fut_list: List[np.ndarray] = []

    # Apply stride before any filtering, as notebook does
    for frame in cam_frames[::stride]:
        _tok, tc, _fn = frame["token"], frame["timestamp"], frame["filename"]
        # Past and future timestamps (seconds)
        th = tc + np.arange(-(H - 1), 1) / cfg["HZ"]
        tf = tc + np.arange(1, F + 1) / cfg["HZ"]

        # Rule 1 – window must be fully inside CAN range
        if th[0] < uniq_t[0] or tf[-1] > uniq_t[-1]:
            stats["outside CAN range"] += 1
            continue
        # Rule 2 – no large CAN gap intersecting the window
        if any(a < tf[-1] and b > th[0] for a, b in gaps):
            stats["CAN gap"] += 1
            continue

        # Interpolate needed signals
        p0 = interp["pos"](tc)
        a = float(interp["yaw"](tc))
        # Past and future positions in vehicle frame
        hist_xy = vehicle_frame_transform(interp["pos"](th), a, p0)
        fut_xy = vehicle_frame_transform(interp["pos"](tf), a, p0)
        # Velocity / acceleration at past timestamps (same length as hist)
        vel_hist = interp["vel"](th)
        acc_hist = interp["acc"](th)
        # rotation rate Z (as column vector)
        yr = interp["rot"](th).reshape(-1, 1)

        # Rule 3 – implausible speed / accel
        if not apply_cleaning_rules(vel_hist, acc_hist, max_speed, max_acc):
            stats["implausible value"] += 1
            continue

        # Assemble sensor tensor (20, 7)
        sens = np.hstack([hist_xy, vel_hist, acc_hist, yr])
        fut = fut_xy
        sens_list.append(sens)
        fut_list.append(fut)
        stats["kept"] += 1
        # "Almost stationary" info – last future point near origin
        if np.linalg.norm(fut[-1]) < 0.5:
            stats["(info) vehicle almost stationary"] += 1

    sens_arr = np.stack(sens_list) if sens_list else np.empty((0, H, 7))
    fut_arr = np.stack(fut_list) if fut_list else np.empty((0, F, 2))
    return sens_arr, fut_arr, stats

# The module does not perform any I/O; it is pure and suitable for unit tests.
