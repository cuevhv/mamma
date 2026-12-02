"""``<step script> --help`` must not need the pipeline packages.

The GUI's flags view runs it with the GUI's own Python, which in the GUI-only
install has none of them. These scripts parse their arguments before the
pipeline imports; ``python -S`` hides every third-party package to prove it.
"""
import os
import subprocess
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("script", [
    "segmentation/run_ma_masks.py",
    "landmarks/run_ma_2d.py",
    "optimization/run_ma_3d.py",
])
def test_help_needs_only_the_standard_library(script):
    path = os.path.join(_REPO, script)
    proc = subprocess.run([sys.executable, "-S", os.path.basename(path), "--help"],
                          cwd=os.path.dirname(path), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-600:]
    assert proc.stdout.startswith("usage:")
