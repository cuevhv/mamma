"""Regression tests for the per-camera Vicon undistortion cache."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from capture.calibration import Camera
from capture import undistort


def test_same_camera_after_recalibration():
    camera = Camera(
        name="cam01", width=4, height=3, intrinsics=np.eye(3),
        distortion_model="vicon_radial_2",
        distortion_coeffs=(0., 0., 0.01, 0., 0.),
        T_cam_world=np.eye(4), T_world_cam=np.eye(4),
    )
    updated = replace(camera, distortion_coeffs=(0., 0., 0.02, 0., 0.))
    with patch.object(undistort, "_CACHE", {}):
        initial = undistort.get_maps(camera)
        assert undistort.get_maps(camera) is initial
        current = undistort.get_maps(updated)
        # At (2, 0), r^2 = 4 and the corrected x is 2 * (1 + 4 * k1).
        np.testing.assert_allclose(initial[0][0, 2], 2.08)
        np.testing.assert_allclose(current[0][0, 2], 2.16)
        assert undistort.get_maps(updated) is current
        assert len(undistort._CACHE) == 1
