"""Overlay rendering failure handling, with fake renderers (no GPU / EGL needed).

* ``visualization.overlay._create_offscreen_renderer`` -- the EGL device fallback
  reaches every enumerated device, not only ids 1..7 (on an 8-GPU node mesa's
  software renderer is id 8).
* ``visualization.pipeline.run_visualization`` -- requested overlays that all fail
  make the step fail instead of finishing with an empty ``overlay/``.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

overlay = pytest.importorskip("visualization.overlay")
pipeline = pytest.importorskip("visualization.pipeline")
from visualization.cameras import Camera, MultiViewCameras  # noqa: E402
from visualization.motion import PersonMotion  # noqa: E402


class _FakePyrender:
    """``OffscreenRenderer`` that only initialises on EGL device ``good`` (None: never)."""

    def __init__(self, good):
        self.good = good
        self.tried = []

    def OffscreenRenderer(self, **_):
        dev = int(os.environ.get("EGL_DEVICE_ID", "0"))
        self.tried.append(dev)
        if dev != self.good:
            raise RuntimeError(f"eglInitialize failed on device {dev}")
        return f"renderer@{dev}"


@pytest.fixture
def egl_env(monkeypatch):
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)


def test_fallback_reaches_device_past_seven(egl_env, monkeypatch):
    monkeypatch.setattr(overlay, "_egl_device_count", lambda: 9)  # 8 GPUs + llvmpipe
    fake = _FakePyrender(good=8)
    assert overlay._create_offscreen_renderer(fake, 64, 64) == "renderer@8"
    assert fake.tried == list(range(9))
    assert os.environ["EGL_DEVICE_ID"] == "8"


def test_fallback_raises_last_error_and_unpins_device(egl_env, monkeypatch):
    monkeypatch.setattr(overlay, "_egl_device_count", lambda: 3)
    fake = _FakePyrender(good=None)
    with pytest.raises(RuntimeError, match="device 2"):
        overlay._create_offscreen_renderer(fake, 64, 64)
    assert fake.tried == [0, 1, 2]
    assert "EGL_DEVICE_ID" not in os.environ


def test_single_device_reraises_original_error(egl_env, monkeypatch):
    monkeypatch.setattr(overlay, "_egl_device_count", lambda: 0)  # query unavailable
    fake = _FakePyrender(good=None)
    with pytest.raises(RuntimeError, match="device 0"):
        overlay._create_offscreen_renderer(fake, 64, 64)
    assert fake.tried == [0]


def test_pinned_device_is_not_probed(egl_env, monkeypatch):
    monkeypatch.setenv("EGL_DEVICE_ID", "0")
    monkeypatch.setattr(overlay, "_egl_device_count", lambda: 9)
    fake = _FakePyrender(good=8)
    with pytest.raises(RuntimeError):
        overlay._create_offscreen_renderer(fake, 64, 64)
    assert fake.tried == [0]


# --------------------------------------------------------------------------- #
# run_visualization with the scene logger and the overlay renderer stubbed out
# --------------------------------------------------------------------------- #
class _NullLogger:
    def __init__(self, rrd_path, **_):
        Path(rrd_path).write_bytes(b"")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, _name):
        return lambda *a, **k: None


def _run(tmp_path, monkeypatch, video_paths, **kwargs):
    calls = []

    def fake_render(*, cameras, out_dir, **_):
        calls.append([c.name for c in cameras])
        return [overlay.CameraOverlayResult(c.name, p, 1 if p else 0, 0.0)
                for c, p in zip(cameras, video_paths)]

    rng = np.random.default_rng(0)
    monkeypatch.setattr(pipeline, "RerunSceneLogger", _NullLogger)
    monkeypatch.setattr(pipeline, "load_predicted_vertices", lambda d: [
        PersonMotion(body_id=0, vertices=rng.normal(size=(3, 20, 3)).astype(np.float32))])
    monkeypatch.setattr(pipeline, "render_overlay_videos", fake_render)
    monkeypatch.setattr(pipeline, "make_preview_collage", lambda *a, **k: True)
    cams = MultiViewCameras(tuple(
        Camera(name=f"C{i}", intrinsics=np.eye(3), extrinsics=np.eye(4), width=64, height=48)
        for i in range(2)))
    rrd = pipeline.run_visualization(
        seq_name="seq", ma_3d_dir=tmp_path, out_path=tmp_path / "out", cameras=cams,
        rerun_light=True, rerun_images=False, rerun_video=False, **kwargs)
    return rrd, calls


def test_all_overlays_failing_fails_the_step(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="no video for any of the 2"):
        _run(tmp_path, monkeypatch, [None, None])
    assert (tmp_path / "out" / "seq" / "scene.rrd").exists()


def test_partial_overlays_pass(tmp_path, monkeypatch):
    rrd, calls = _run(tmp_path, monkeypatch, [tmp_path / "C0.mp4", None])
    assert rrd.name == "scene.rrd" and calls == [["C0", "C1"]]


def test_skip_overlay_does_not_fail(tmp_path, monkeypatch):
    rrd, calls = _run(tmp_path, monkeypatch, [None, None], skip_overlay=True)
    assert rrd.name == "scene.rrd" and calls == []
