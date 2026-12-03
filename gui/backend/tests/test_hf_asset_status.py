"""The data panel's Hugging Face rows (SAM 3): the sign-in and access check.

A model row has nothing to download by hand (a run fetches the model on first
use); the GUI only reports whether this user is signed in and has access, and
gives a login command that needs no environment activated. No network here:
Hugging Face is replaced by a fake.
"""
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
for _p in (str(_BACKEND.parents[1]), str(_BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

URL = "/api/datasets/hf-status"


@pytest.fixture
def hf(app_module, monkeypatch):
    """``(client, state)``: edit ``state`` to choose what Hugging Face answers."""
    import dataset_downloader as dd
    state = {"token": "tok", "user": "ada", "denied": set(), "checked": []}

    class Api:
        def whoami(self, token=None):
            return {"name": state["user"]}

    def auth_check(repo, repo_type=None, token=None):
        state["checked"].append((repo, repo_type))
        if repo in state["denied"]:
            raise dd.GatedRepoError.__new__(dd.GatedRepoError)

    monkeypatch.setattr(dd, "_HF_AVAILABLE", True)
    monkeypatch.setattr(dd, "get_token", lambda: state["token"], raising=False)
    monkeypatch.setattr(dd, "HfApi", Api, raising=False)
    monkeypatch.setattr(dd, "auth_check", auth_check, raising=False)
    return app_module.app.test_client(), state


def test_signed_in_with_access_to_the_model(hf):
    client, state = hf
    out = client.post(URL, json={"asset": "sam3"}).get_json()
    assert out["logged_in"] and out["access"] and out["user"] == "ada"
    assert state["checked"] == [("facebook/sam3", "model")]


def test_signed_in_without_access_points_at_the_model_page(hf):
    client, state = hf
    state["denied"] = {"facebook/sam3"}
    out = client.post(URL, json={"asset": "sam3"}).get_json()
    assert out["logged_in"] and out["access"] is False and out["gated"]
    assert "https://huggingface.co/facebook/sam3" in out["detail"]
    assert "MammaSyn" not in out["detail"]


def test_not_signed_in_gives_the_login_command(hf):
    client, state = hf
    state["token"] = None
    out = client.post(URL, json={"asset": "sam3"}).get_json()
    assert out["logged_in"] is False and "access" not in out
    assert out["login_command"].endswith("hf auth login")
    assert state["checked"] == []


def test_login_command_uses_the_hf_program_beside_the_gui_python(tmp_path, monkeypatch):
    import dataset_downloader as dd
    bindir = tmp_path / "env" / "bin"
    bindir.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(bindir / "python"))
    assert dd._hf_login_command() == "hf auth login"          # no hf there: the bare name
    (bindir / "hf").write_text("")
    assert dd._hf_login_command() == f"{bindir}/hf auth login"


def test_only_hugging_face_assets_are_accepted(hf):
    client, state = hf
    assert client.post(URL, json={"asset": "no_such_asset"}).status_code == 404
    assert client.post(URL, json={"asset": "sam2"}).status_code == 404   # a plain download
    assert state["checked"] == []


def test_without_an_asset_the_dataset_is_checked_as_before(hf):
    client, state = hf
    state["denied"] = {"Intelligent-Systems/MammaSyn"}
    out = client.post(URL, json={}).get_json()
    assert state["checked"] == [("Intelligent-Systems/MammaSyn", "dataset")]
    assert out["access"] is False and "MammaSyn" in out["detail"]


def test_a_public_model_needs_no_check(hf):
    client, state = hf
    assert client.post(URL, json={"asset": "person_detector"}).status_code == 404
    assert state["checked"] == []
