"""A dataset folder under data/ that is a symlink to another place.

The downloader only writes inside data/. When a symlink is the reason for a
refusal, the error names the link and its target and says what to do. No
network here: the single-file download is replaced.
"""
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
for _p in (str(_BACKEND.parents[1]), str(_BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REL = "mamma_markerless_dance/seq_1/meta/global.npz"


@pytest.fixture
def downloader(app_module, tmp_path, monkeypatch):
    """``(dd, data, run)``: ``run(relpath)`` runs a one-file job and returns
    its record and the destinations the download was called with."""
    import dataset_downloader as dd
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(dd, "_DATA_DIR", data)
    called = []
    monkeypatch.setattr(dd, "_download_one_mpi",
                        lambda sfile, dest, form, job, label: (called.append(dest), "ok")[1])

    def run(relpath):
        job = dd._new_job("dance", 1)
        dd._run_job(job, type("Family", (), {"id": "dance"})(), [("remote/" + relpath, relpath)], b"")
        return dd._jobs[job], called
    return dd, data, run


def test_symlinked_dataset_folder_is_named_in_the_error(downloader, tmp_path):
    dd, data, run = downloader
    target = tmp_path / "other_disk" / "mamma_markerless_dance"
    target.mkdir(parents=True)
    (data / "mamma_markerless_dance").symlink_to(target)
    rec, called = run(REL)
    assert rec["state"] == "error" and called == []
    assert f"data/mamma_markerless_dance is a symlink to {target}" in rec["error"]
    assert "remove the link" in rec["error"]


def test_real_or_missing_folder_downloads(downloader):
    dd, data, run = downloader
    rec, called = run(REL)                                   # no folder yet
    assert rec.get("error") is None and called == [data / REL]
    (data / "mamma_markerless_dance").mkdir()
    rec, called = run(REL)                                   # a real folder
    assert rec.get("error") is None and len(called) == 2


def test_symlink_that_stays_inside_data_is_allowed(downloader):
    dd, data, run = downloader
    (data / "real").mkdir()
    (data / "mamma_markerless_dance").symlink_to(data / "real")
    rec, called = run(REL)
    assert rec.get("error") is None and len(called) == 1


def test_dotdot_path_keeps_the_plain_refusal(downloader):
    dd, data, run = downloader
    rec, called = run("../outside.npz")
    assert rec["state"] == "error" and called == []
    assert rec["error"].startswith("Refusing path outside data/")


def test_hugging_face_route_names_the_symlink_too(downloader, tmp_path):
    dd, data, run = downloader
    target = tmp_path / "other_disk" / "set_a"
    target.mkdir(parents=True)
    (data / "mammasyn").mkdir()
    (data / "mammasyn" / "set_a").symlink_to(target)
    out = dd._download_one_hf("MammaSyn-Singles/set_a/seq_1/000000.tar", None, "job", "label")
    assert out.startswith(f"fail:data/mammasyn/set_a is a symlink to {target}")
