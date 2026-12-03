""""Save & test" on a cluster with no open login: the answer names the terminal
command, and ssh is never left to ask for a password."""
import os
import stat
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
_REPO = _BACKEND.parents[1]
for _p in (str(_REPO), str(_BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference.cluster import profile as profile_mod  # noqa: E402

_BANNER = "+------------------+\n| Welcome to login |\n+------------------+\n"


@pytest.fixture
def cluster(app_module, tmp_path, monkeypatch):
    """A profile, and a fake ssh that logs its arguments and answers ``reply``."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    profile_mod.ClusterProfile(name="c1", host="login.x", username="me",
                               workspace_root="/ws").save()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")

    def make(reply):
        ssh = bindir / "ssh"
        ssh.write_text(f'#!/bin/bash\necho "$*" >> {tmp_path}/ssh.log\n{reply}\n')
        ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
        res = app_module.app.test_client().post("/api/clusters/c1/test")
        return res.get_json(), (tmp_path / "ssh.log").read_text()
    return make


def test_no_login_gives_the_terminal_command(cluster):
    body, log = cluster(f'printf "{_BANNER}Permission denied (publickey,password).\\n" >&2; exit 255')
    assert body["ok"] is False
    assert body["connectCommand"] == "python -m inference cluster connect c1"
    assert "no open login to login.x" in body["checks"][0]["detail"]
    assert "BatchMode=yes" in log                       # ssh was told not to ask


def test_other_failure_shows_its_reason_not_the_welcome_text(cluster):
    body, _ = cluster(f'printf "{_BANNER}ssh: connect to host login.x port 22: Connection timed out\\n" >&2; exit 255')
    assert body["connectCommand"] is None
    assert body["checks"][0]["detail"] == "ssh: connect to host login.x port 22: Connection timed out"
