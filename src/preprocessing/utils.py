# src/preprocessing/utils.py
"""Utility functions for the nuScenes preprocessing step.

All functions are pure and driven exclusively by the parameters loaded from
``configs/params.yaml``.  The code mirrors the notebook implementation.
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R

def build_interpolators(t, pos, yaw, vel, acc, rot_rate):
    """Return interpolation callables for all CAN‑bus signals.

    Args:
        t: 1‑D array of timestamps (seconds).
        pos: Nx2 array of XY positions.
        yaw: 1‑D array of yaw angles (radians).
        vel: Nx2 array of velocities.
        acc: Nx2 array of accelerations.
        rot_rate: Nx3 array of rotation rates (rad/s).
    Returns:
        dict with keys ``pos``, ``yaw``, ``vel``, ``acc``, ``rot``.
    """
    # Handle both 1-D (yaw only) and 2-D (roll/pitch/yaw) rotation-rate arrays
    if rot_rate.ndim == 1:
        rot_z = rot_rate[:, None]
    else:
        rot_z = rot_rate[:, 2][:, None]

    return {
        "pos": interp1d(t, pos, axis=0, assume_sorted=True),
        "yaw": interp1d(t, yaw, assume_sorted=True),
        "vel": interp1d(t, vel, axis=0, assume_sorted=True),
        "acc": interp1d(t, acc, axis=0, assume_sorted=True),
        "rot": interp1d(t, rot_z, axis=0, assume_sorted=True),
    }

def vehicle_frame_transform(xy, yaw_angle, ref_xy):
    """Transform points ``xy`` into the vehicle frame at ``ref_xy``.

    The rotation aligns the X‑axis with ``-yaw_angle`` as in the notebook.
    """
    rot = np.array([[np.cos(-yaw_angle), -np.sin(-yaw_angle)],
                    [np.sin(-yaw_angle),  np.cos(-yaw_angle)]])
    return (xy - ref_xy) @ rot.T

def apply_cleaning_rules(vel, acc, max_speed, max_acc):
    """Return True if the window passes the implausible‑value rules.
    """
    if np.linalg.norm(vel, axis=1).max() > max_speed:
        return False
    if np.abs(acc).max() > max_acc:
        return False
    return True
