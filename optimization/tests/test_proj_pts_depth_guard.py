"""
A body point on a camera plane (depth 0) must not remove that camera from the fit.

Run from the optimization/ directory:  python -m pytest tests/test_proj_pts_depth_guard.py -q
"""

import os
import sys

import pytest
import torch

_OPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _OPT_DIR not in sys.path:
    sys.path.insert(0, _OPT_DIR)

from losses.losses import proj_pts_error, proj_pts_loss  # noqa: E402

K = [torch.tensor([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])[None]]
EXTR = [torch.eye(4)[None]]
# Point 0 sits on the camera plane: off the axis, on the axis, and with x = 0 only.
ON_PLANE = [[0.3, -0.2, 0.0], [0.0, 0.0, 0.0], [0.0, 0.2, 0.0]]


def _obs():
    return [torch.tensor([[[700.0, 400.0, 0.05], [650.0, 380.0, 0.05]]])]


@pytest.mark.parametrize("p0", ON_PLANE)
@pytest.mark.parametrize("loss", ["geman_mcclure", "huber", "tukey", "mse"])
def test_point_on_camera_plane_keeps_the_camera_term(p0, loss):
    pts = torch.tensor([[p0, [0.05, 0.02, 3.0]]], requires_grad=True)
    value = proj_pts_loss(_obs(), pts, K, EXTR, loss=loss)
    grad, = torch.autograd.grad(value, pts)
    assert torch.isfinite(value) and value > 0
    assert torch.isfinite(grad).all()
    # The point on the plane counts as not detected, nothing more.
    undetected = _obs()
    undetected[0][0, 0, :2] = 0.0
    in_front = torch.tensor([[[0.3, -0.2, 2.0], [0.05, 0.02, 3.0]]])
    assert torch.equal(value, proj_pts_loss(undetected, in_front, K, EXTR, loss=loss))


@pytest.mark.parametrize("p0", ON_PLANE)
def test_point_on_camera_plane_leaves_uncertainties_finite(p0):
    pts = torch.tensor([[p0, [0.05, 0.02, 3.0]]])
    errors, obs = proj_pts_error(_obs(), pts, K, EXTR, "mse", None, scale_uncertainties=True)
    assert torch.isfinite(errors[0]).all()
    assert torch.isfinite(obs[0]).all()
