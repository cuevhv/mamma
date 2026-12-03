"""``python -m inference doctor`` checks the environment's Python packages.

An environment made for an older MAMMA version lacks packages the code now
needs (``transformers`` since the D-FINE person detector). doctor names them
and the command that updates the environment in place.
"""
import importlib.metadata
import importlib.util
import os
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from inference.cli import doctor


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A requirements folder and a fake set of installed packages.
    ``env(installed, modules)`` returns what doctor finds wrong."""
    (tmp_path / "requirements.txt").write_text(
        "numpy<2,>=1.26\n"
        "transformers>=4.52,<5.19  # D-FINE person detector\n"
        "rerun-sdk==0.23.1\n"
        "iopath>=0.1.10\n"
        "--extra-index-url https://example.invalid\n"
        "git+https://github.com/facebookresearch/sam2@2b90b9f5\n")
    (tmp_path / "requirements_no_build_isolation.txt").write_text(
        "git+https://github.com/facebookresearch/detectron2.git@b0fe2f0a\n")
    # iopath is deliberately not pinned: its validated version is outside the range.
    (tmp_path / "constraints.txt").write_text(
        "# header\nnumpy==1.26.4\ntransformers==5.18.0\nrerun-sdk==0.23.1\n")

    def check(installed, modules=("torch", "sam2", "detectron2")):
        def version(name):
            if name not in installed:
                raise importlib.metadata.PackageNotFoundError(name)
            return installed[name]
        monkeypatch.setattr(importlib.metadata, "version", version)
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name: object() if name in modules else None)
        return doctor._package_problems(tmp_path)
    return check


GOOD = {"numpy": "1.26.4", "transformers": "5.18.0", "rerun-sdk": "0.23.1", "iopath": "0.1.9"}


def test_validated_environment_has_no_problems(env):
    assert env(GOOD) == []          # iopath 0.1.9 is the validated version, not a problem


def test_v1_0_environment_lacks_transformers(env):
    old = {k: v for k, v in GOOD.items() if k != "transformers"}
    assert env(old) == [("requirements.txt", "transformers", "missing (needs >=4.52,<5.19)", True)]


def test_too_new_version_is_a_note_not_an_error(env):
    problems = env({**GOOD, "transformers": "5.25.1", "rerun-sdk": "0.31.4"})
    assert [(p[1], p[3]) for p in problems] == [("transformers", False), ("rerun-sdk", False)]
    assert problems[0][2] == "version 5.25.1, tested with >=4.52,<5.19"


def test_missing_git_package_names_its_requirements_file(env):
    problems = env(GOOD, modules=("torch", "sam2"))
    assert problems == [("requirements_no_build_isolation.txt", "detectron2", "missing", True)]


def test_gui_only_python_is_not_checked(env):
    assert env({}, modules=()) is None          # no torch: the steps run in another environment


def test_report_fails_only_on_missing_packages(env, monkeypatch, capsys):
    monkeypatch.setattr(doctor, "_package_problems", lambda req_dir: [
        ("requirements.txt", "transformers", "missing (needs >=4.52,<5.19)", True),
        ("requirements.txt", "rerun-sdk", "version 0.31.4, tested with ==0.23.1", False)])
    errors = doctor._print_packages()
    out = capsys.readouterr().out
    assert errors == ["Python packages missing: transformers (commands above)"]
    assert "pip install -r requirements/requirements.txt -c requirements/constraints.txt" in out
    assert "--no-build-isolation" not in out

    monkeypatch.setattr(doctor, "_package_problems", lambda req_dir: [
        ("requirements.txt", "rerun-sdk", "version 0.31.4, tested with ==0.23.1", False)])
    assert doctor._print_packages() == []


def test_real_requirement_files_parse():
    entries = doctor._requirement_entries(doctor.repo_root() / "requirements" / "requirements.txt")
    names = {e[0] for e in entries}
    assert {"transformers", "sam2", "sam3", "numpy"} <= names
    assert ("transformers", ">=4.52,<5.19", False) in entries
