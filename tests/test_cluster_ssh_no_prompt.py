"""SSH calls of the cluster transport: no password prompt where nobody can
answer one (the GUI), and bounded waits."""
import os
import stat
import subprocess
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from inference.cluster.transport import NO_PROMPT_ENV, SshTransport


def _transport(tmp_path, **kw):
    return SshTransport(host="login.x", username="me", control_dir=str(tmp_path), **kw)


def test_prompts_are_off_only_where_asked(tmp_path, monkeypatch):
    monkeypatch.delenv(NO_PROMPT_ENV, raising=False)
    assert "BatchMode=yes" not in _transport(tmp_path)._ssh_opts()      # a terminal: ssh may ask
    monkeypatch.setenv(NO_PROMPT_ENV, "1")
    tr = _transport(tmp_path)
    assert "BatchMode=yes" in tr._ssh_opts()
    assert "BatchMode=yes" in tr._rsync_e()                             # file copies too


def test_login_command_still_prompts(tmp_path, monkeypatch):
    monkeypatch.setenv(NO_PROMPT_ENV, "1")
    argv = _transport(tmp_path).connect_argv()
    assert "BatchMode=yes" not in argv
    assert "ConnectTimeout=20" in argv


def test_profile_options_win_over_the_defaults(tmp_path):
    opts = _transport(tmp_path, ssh_opts=["-o", "ConnectTimeout=90"])._ssh_opts()
    assert opts.index("ConnectTimeout=90") < opts.index("ConnectTimeout=15")   # ssh keeps the first
    probe = _transport(tmp_path)._auth_probe_argv()
    assert probe.index("ConnectTimeout=6") < probe.index("ConnectTimeout=15")


def test_silent_check_gives_up(tmp_path, monkeypatch):
    def never_answers(*a, **kw):
        raise subprocess.TimeoutExpired(a[0], kw["timeout"])
    monkeypatch.setattr(subprocess, "run", never_answers)
    assert _transport(tmp_path).auth_ok() is False


def test_run_with_a_time_limit(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "ssh"
    fake.parent.mkdir()
    fake.write_text("#!/bin/bash\nsleep 5\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    tr = _transport(tmp_path)
    tr.timeout = 0.3
    res = tr.run(["echo", "ok"])
    assert not res.ok and "no answer from login.x within 0.3 s" in res.stderr
