# tests/test_regression_nuscenes.py
"""Regression test reproducing the exact numbers from the original notebook.

The test is marked ``requires_data`` because it needs the raw NuScenes mini
archive (``data/raw/v1.0-mini.tgz``).  If the archive is missing the test is
skipped and a clear message is shown – the regression is **not** validated in
that case.
"""

import pathlib
import numpy as np
import pytest

from src.pipeline import run_pipeline

@pytest.mark.requires_data
def test_nuscenes_regression():
    # Verify the raw archive exists; otherwise skip.
    if not pathlib.Path("data/raw/v1.0-mini.tgz").is_file():
        pytest.skip("NuScenes mini dataset not found at data/raw/v1.0-mini.tgz")

    result = run_pipeline()

    stats = result["stats"]
    assert stats["kept"] == 296
    assert stats["outside CAN range"] == 98
    assert stats.get("CAN gap", 0) == 0
    assert stats.get("implausible value", 0) == 0
    assert stats.get("(info) vehicle almost stationary", 0) == 71

    sens = result["sens"]
    fut = result["fut"]
    assert sens.shape == (296, 20, 7)
    assert fut.shape == (296, 30, 2)

    # last past point (should be (0,0) in XY)
    assert np.abs(sens[:, -1, :2]).max().round(6) == 0.0

    # max future distance
    assert round(np.abs(fut).max(), 1) == 44.9

    # max speed (norm of velocity columns 2 and 3)
    speed = np.linalg.norm(sens[..., 2:4], axis=-1)
    assert round(speed.max(), 1) == 14.6

    # train/val split based on validation scenes
    train_mask = result["train_mask"]
    assert int(train_mask.sum()) == 236
    assert int((~train_mask).sum()) == 60
