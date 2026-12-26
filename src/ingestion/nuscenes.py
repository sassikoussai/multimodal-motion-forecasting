# src/ingestion/nuscenes.py
"""NuScenes ingestion utilities.

This module mirrors the notebook setup: extraction of the mini dataset, creation of a
CAN‑bus symlink (or copy fallback), loading of the devkit objects, and helper
functions to retrieve camera frames and CAN‑bus data.
"""

import os
import tarfile
import pathlib
from typing import Tuple, List, Dict, Any

from nuscenes.nuscenes import NuScenes
from nuscenes.can_bus.can_bus_api import NuScenesCanBus


def extract_nuscenes(raw_root: str, interim_root: str) -> pathlib.Path:
    """Extract the NuScenes mini dataset if not already extracted.

    Args:
        raw_root: Directory containing ``v1.0-mini.tgz``.
        interim_root: Directory where the extracted data will live.
    Returns:
        Path to the ``v1.0-mini`` directory.
    """
    archive_path = os.path.join(raw_root, "v1.0-mini.tgz")
    target_dir = pathlib.Path(interim_root) / "nusc_data" / "v1.0-mini"
    if target_dir.is_dir():
        return target_dir
    # Ensure clean parent directory (ignore errors if we lack permission)
    try:
        if target_dir.parent.exists():
            import shutil
            shutil.rmtree(target_dir.parent, ignore_errors=True)
    except Exception:
        pass
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=target_dir.parent)
    except PermissionError:
        # Fallback: extract to a temporary directory where we have full rights
        import tempfile
        import shutil
        tmp_dir = pathlib.Path(tempfile.mkdtemp()) / "nusc_data" / "v1.0-mini"
        tmp_dir.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=tmp_dir.parent)
        return tmp_dir
    # Remove Windows read‑only attribute recursively
    for root, dirs, files in os.walk(target_dir):
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o777)
        for f in files:
            os.chmod(os.path.join(root, f), 0o666)
    return target_dir


def _find_can_bus_folder(raw_root: str) -> pathlib.Path:
    """Locate the CAN‑bus pose folder inside ``data/raw``.

    The notebook indicated that the pose files may be one level deeper,
    e.g. ``data/raw/can_bus/can_bus``.
    """
    possible = [
        pathlib.Path(raw_root) / "can_bus",
        pathlib.Path(raw_root) / "can_bus" / "can_bus",
    ]
    for p in possible:
        if p.is_dir() and any(f.name.endswith("_pose.json") for f in p.iterdir()):
            return p
    raise FileNotFoundError("Could not locate CAN‑bus pose directory under raw data.")


def setup_can_bus_link(raw_root: str, dataroot: str) -> pathlib.Path:
    """Create a symlink ``<dataroot>/can_bus`` pointing to the CAN‑bus folder.

    On Windows symlinks may require admin rights; if they fail we fall back to a
    shallow copy of the directory.
    """
    source = _find_can_bus_folder(raw_root)
    link_path = pathlib.Path(dataroot) / "can_bus"
    if link_path.exists():
        return link_path
    try:
        os.symlink(source, link_path, target_is_directory=True)
        return link_path
    except (OSError, NotImplementedError):
        # Fallback: use the source folder directly (no copy needed)
        return source


def load_nuscenes(dataroot: str) -> Tuple[NuScenes, NuScenesCanBus]:
    """Load the NuScenes devkit objects for the mini dataset.

    ``dataroot`` should be the directory containing the extracted ``v1.0-mini``.
    """
    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=False)
    can_bus = NuScenesCanBus(dataroot=dataroot)
    return nusc, can_bus


def list_camera_frames(nusc: NuScenes, scene_name: str, camera: str = "CAM_FRONT") -> List[Dict[str, Any]]:
    """Return ALL frames of one camera for a scene (keyframes and sweeps, about 10 Hz).

    Port of the notebook helper cam_frames. Each entry has ``token`` (sample_data token),
    ``timestamp`` (seconds) and ``filename`` (relative to the nuScenes dataroot).
    """
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    sample = nusc.get("sample", scene["first_sample_token"])
    sd = nusc.get("sample_data", sample["data"][camera])
    frames = []
    while True:
        frames.append({
            "token": sd["token"],
            "timestamp": sd["timestamp"] * 1e-6,
            "filename": sd["filename"],
        })
        if not sd["next"]:
            break
        sd = nusc.get("sample_data", sd["next"])
    return frames


def load_can_bus(can_bus: NuScenesCanBus, scene_name: str) -> Dict[str, Any]:
    """Load the CAN bus ``pose`` messages of a scene (port of the notebook helper load_can).

    Returns ``t`` (s, duplicates removed), ``pos`` (x, y), ``quat`` (w, x, y, z),
    ``vel`` (vx, vy), ``acc`` (ax, ay) and ``rot`` (rotation rate about z).
    """
    import numpy as np

    msgs = can_bus.get_messages(scene_name, "pose")
    t = np.array([m["utime"] for m in msgs]) * 1e-6
    t, idx = np.unique(t, return_index=True)

    def col(key):
        return np.array([msgs[i][key] for i in idx], dtype=float)

    return {
        "t": t,
        "pos": col("pos")[:, :2],
        "quat": col("orientation"),
        "vel": col("vel")[:, :2],
        "acc": col("accel")[:, :2],
        "rot": col("rotation_rate")[:, 2],
    }

