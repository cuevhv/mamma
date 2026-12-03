"""The D-FINE detector's error for an environment without a usable
``transformers`` names the commands that fix the environment."""
import os
import sys

import pytest

pytest.importorskip("torch")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SEG = os.path.join(_REPO, "segmentation")
if _SEG not in sys.path:
    sys.path.insert(0, _SEG)

from core import person_detector as pd


def test_range_matches_the_requirements_file():
    lines = open(os.path.join(_REPO, "requirements", "requirements.txt")).read().splitlines()
    assert any(line.split(" #")[0].strip() == pd.TRANSFORMERS_RANGE for line in lines)


def test_missing_transformers_names_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)       # import transformers -> ImportError
    with pytest.raises(ImportError) as e:
        pd.DFineDetector(device="cpu")
    msg = str(e.value)
    assert "pip install -r requirements/requirements.txt -c requirements/constraints.txt" in msg
    assert f'pip install "{pd.TRANSFORMERS_RANGE}"' in msg


def test_transformers_that_refuses_torch_names_the_fix(monkeypatch):
    """A too-new transformers imports fine and raises ImportError when the model class is used."""
    import types
    fake = types.ModuleType("transformers")

    class DFineForObjectDetection:
        @classmethod
        def from_pretrained(cls, name):
            raise ImportError("DFineForObjectDetection requires PyTorch >= 2.6")
    fake.DFineForObjectDetection = DFineForObjectDetection
    utils = types.ModuleType("transformers.utils")
    utils.logging = types.SimpleNamespace(disable_progress_bar=lambda: None)
    fake.utils = utils
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    with pytest.raises(ImportError) as e:
        pd.DFineDetector(device="cpu")
    assert "requirements/constraints.txt" in str(e.value)
    assert "PyTorch >= 2.6" in str(e.value.__cause__)
