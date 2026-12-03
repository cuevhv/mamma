"""Apptainer GPU binding: an automatically chosen ``--nvccli`` is checked on
the machine before a run and dropped when ``nvidia-container-cli`` is
installed but cannot start a container (``ldcache error`` on some HPC nodes)."""
import os
import stat
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from inference import engines


class _Builder:
    """Just the surface the apptainer branch touches."""
    step_name = "ma_masks"
    engine = "apptainer"
    sif_path = "/c/mamma.sif"

    def __init__(self, **submit_cfg):
        self.step_cfg = {"submit_cfg": submit_cfg}

    def build_argv(self, seq):
        return ["run_ma_masks.py", "--seq_name", seq]

    def binds(self):
        return ["/data"]

    def container_cwd(self):
        return "/repo/segmentation"


def _fake(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A PATH with a fake apptainer that logs every call, and the NVIDIA tool.

    ``host(broken=True)`` makes every ``--nvccli`` container start fail, the
    way the tool fails on a node where it is installed but unusable.
    """
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls.log"
    monkeypatch.setenv("PATH", str(bindir))        # the fakes only: no real tool leaks in
    monkeypatch.delenv("TMPDIR", raising=False)

    def make(broken=False, cli=True):
        fail = 'case " $* " in *" --nvccli "*) echo "ldcache error" >&2; exit 255;; esac\n'
        _fake(bindir / "apptainer", f'echo "$*" >> {calls}\n' + (fail if broken else ""))
        if cli:
            _fake(bindir / "nvidia-container-cli", "exit 0\n")

        def run(builder):
            out = tmp_path / "step.out"
            rc = engines._dispatch_run(builder, "seqA", str(out), str(tmp_path / "step.err"))
            lines = calls.read_text().splitlines() if calls.exists() else []
            return rc, lines, out.read_text()
        return run
    return make


def test_broken_tool_falls_back_to_nv(host):
    rc, calls, out = host(broken=True)(_Builder(gpus=1))
    assert rc == 0
    assert calls[0] == "exec --nv --nvccli /c/mamma.sif true"      # the check
    assert calls[1].startswith("run --nv --pwd ")                   # the step
    assert len(calls) == 2
    assert "nvidia-container-cli cannot start a container" in out
    assert "(ldcache error)" in out                                 # the reason apptainer gave
    assert "$ apptainer run --nv --pwd" in out


def test_working_tool_is_kept(host):
    rc, calls, out = host()(_Builder(gpus=1))
    assert rc == 0
    assert calls == ["exec --nv --nvccli /c/mamma.sif true",
                     "run --nv --nvccli --pwd /repo/segmentation --bind /data "
                     "/c/mamma.sif run_ma_masks.py --seq_name seqA"]
    assert "cannot start a container" not in out


def test_value_set_by_hand_is_not_checked(host):
    rc, calls, _ = host(broken=True)(_Builder(gpus=1, nvccli=True))
    assert rc == 255                                    # forced on: runs as asked
    assert len(calls) == 1 and calls[0].startswith("run --nv --nvccli ")

    rc, calls, _ = host(broken=True)(_Builder(gpus=1, nvccli=False))
    assert rc == 0
    assert len(calls) == 2 and calls[1].startswith("run --nv --pwd ")


def test_no_tool_or_no_gpu_means_no_check(host):
    rc, calls, _ = host(cli=False)(_Builder(gpus=1))
    assert rc == 0 and len(calls) == 1 and calls[0].startswith("run --nv --pwd ")

    rc, calls, _ = host()(_Builder(gpus=0))
    assert rc == 0 and len(calls) == 2 and calls[1].startswith("run --pwd ")


def test_preview_starts_no_container(host, tmp_path):
    host(broken=True)
    cmd, _ = engines.build_command(_Builder(gpus=1), "seqA")
    assert cmd[:4] == ["apptainer", "run", "--nv", "--nvccli"]
    assert not (tmp_path / "calls.log").exists()
