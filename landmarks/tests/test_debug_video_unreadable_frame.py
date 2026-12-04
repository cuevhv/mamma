"""The debug video of ma_2d skips a frame image that cannot be read."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import post_video_from_imgs as pv  # noqa: E402


def _frames(body_dir, empty):
    body_dir.mkdir(parents=True)
    for n in range(4):
        path = body_dir / f"img_{n:04d}.jpg"
        if n in empty:
            path.write_bytes(b"")
        else:
            cv2.imwrite(str(path), np.full((48, 64, 3), 40 * n, np.uint8))


def _frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_empty_frame_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "_reencode_to_h264", lambda path: None)
    # The first frame is empty too: the video size comes from the first readable one.
    _frames(tmp_path / "IOI_04" / "body_01", empty={0, 2})

    pv.process_body_camera(tmp_path / "videos" / "body_01", "seq", "body_01",
                           tmp_path / "IOI_04", fps=3, overwrite=True, cleanup_frames=True)

    assert _frame_count(tmp_path / "videos" / "body_01" / "IOI_04.mp4") == 2
    assert not (tmp_path / "IOI_04" / "body_01").exists()


def test_no_readable_frame_makes_no_video(tmp_path):
    _frames(tmp_path / "IOI_04" / "body_01", empty={0, 1, 2, 3})

    pv.process_body_camera(tmp_path / "videos" / "body_01", "seq", "body_01",
                           tmp_path / "IOI_04", fps=3, overwrite=True, cleanup_frames=True)

    assert not (tmp_path / "videos" / "body_01" / "IOI_04.mp4").exists()
    assert (tmp_path / "IOI_04" / "body_01").exists()
