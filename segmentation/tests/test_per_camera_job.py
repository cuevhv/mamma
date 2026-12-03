"""``--per_camera_job``: one camera of a sequence split into one cluster job per
camera. Such a job leaves the identity repair and the collage to the last job
of the sequence, whatever the user chose for the repair."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_ma_masks  # noqa: E402


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(msg)


def test_per_camera_job_turns_the_repair_and_the_collage_off():
    args = argparse.Namespace(skip_collage=False)
    log = _Log()
    cfg = run_ma_masks._apply_per_camera_job(args, {"masks": {"identity_repair": "true", "export_png": True}}, log)
    assert cfg["masks"] == {"identity_repair": "false", "export_png": True}
    assert args.skip_collage is True
    assert "identity repair (true)" in log.lines[0]        # the log names what the last job will do


def test_per_camera_job_equals_the_two_flags_it_replaces():
    """Same settings as ``--identity_repair false --skip_collage`` gave."""
    args = argparse.Namespace(skip_collage=False)
    cfg = run_ma_masks._apply_per_camera_job(args, None, _Log())
    assert (cfg, args.skip_collage) == ({"masks": {"identity_repair": "false"}}, True)
