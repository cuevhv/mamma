"""Engine adapters: how to actually execute a step's python invocation.

Three engines, all with the same shape::

    run(builder, seq_name, out_path, err_path) -> int

The runner picks an engine per-step based on ``step_cfg["engine"]``
(default ``conda``).

Each engine spawns the child in its own process group so the runner can
kill the entire tree (engine wrapper + bash + python) on cancellation.

POSIX-only: relies on :func:`os.killpg` and ``start_new_session``.
"""
from __future__ import annotations

import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import threading
from pathlib import Path
from typing import List, Optional, Tuple

from .assets import HF_CACHE_DIR
from .env import repo_root
from .steps.base import StepBuilder

log = logging.getLogger(__name__)


# Tracks the currently-running engine subprocess so the runner's SIGTERM
# handler can kill it. Single-threaded by design: the runner is serial.
_current_lock = threading.Lock()
_current_proc: Optional[subprocess.Popen] = None


# Env-var prefixes that the runner translates into explicit --flag
# arguments at the subprocess boundary (see inference/steps/ma_3d.py).
# Stripping them here makes the contract one-way: subprocesses receive
# paths via argv, never via inherited environment. Prevents an inner
# module's stale os.environ.get(...) from silently picking up a value
# the user didn't intend.
_STRIPPED_PREFIXES = ("MAMMA_",)


def _repo_hf_cache() -> Optional[Path]:
    """The Hugging Face cache inside the repo (a cluster submit fills it).

    Only once it holds a model, so an empty folder never hides the user's
    own cache.
    """
    hub = repo_root() / HF_CACHE_DIR
    return hub if any(hub.glob("models--*")) else None


def _child_env() -> dict:
    """Return os.environ with the ``MAMMA_*`` keys removed.

    Also pins ``MPLBACKEND=Agg`` for every step. The pipeline is headless
    (GUI backend / cluster / CLI), but some steps import
    ``matplotlib.pyplot`` at module load before any backend is forced, so
    they inherit the interactive default (TkAgg). Tk's objects are then
    garbage-collected off the main thread during SAM2 propagation, which
    aborts the process with ``Tcl_AsyncDelete: async handler deleted by
    the wrong thread``. Forcing the non-interactive Agg backend here makes
    every step safe regardless of how it's launched. ``setdefault`` so an
    explicit caller override still wins.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(k.startswith(p) for p in _STRIPPED_PREFIXES)
    }
    env.setdefault("MPLBACKEND", "Agg")
    # Steps run with stdout/stderr captured to log files, where tqdm's \r
    # refreshes become one line each (~5k lines per SAM propagation pass in
    # the .err). TQDM_MININTERVAL (tqdm >= 4.66 env defaults) throttles every
    # bar, including ones inside sam2/sam3, to one line per interval: progress
    # and ETA stay visible, the spam does not. setdefault: callers can still
    # override, and TQDM_DISABLE=1 silences bars entirely if someone wants.
    env.setdefault("TQDM_MININTERVAL", "30")
    # The steps load their Hugging Face models from the repo's cache.
    hub = _repo_hf_cache()
    if hub:
        env.setdefault("HF_HUB_CACHE", str(hub))
        # The prefixed copy reaches an Apptainer container even where the
        # host environment is not passed in.
        env.setdefault("APPTAINERENV_HF_HUB_CACHE", env["HF_HUB_CACHE"])
    return env


def current_proc() -> Optional[subprocess.Popen]:
    return _current_proc


def kill_current(sig: int = signal.SIGTERM) -> bool:
    """Signal the entire process group of the currently-running engine child.

    Returns ``True`` if a signal was sent, ``False`` if no child was active.
    Safe to call from a signal handler.
    """
    proc = _current_proc
    if proc is None or proc.poll() is not None:
        return False
    try:
        os.killpg(os.getpgid(proc.pid), sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _ensure_log_dir(*paths: str) -> None:
    for p in paths:
        if p:
            Path(p).parent.mkdir(parents=True, exist_ok=True)


def _open_logs(out_path: str, err_path: str):
    """Open stdout/stderr file handles for the child."""
    _ensure_log_dir(out_path, err_path)
    out_f = open(out_path, "ab", buffering=0) if out_path else None
    err_f = open(err_path, "ab", buffering=0) if err_path else None
    return out_f, err_f


def _run(cmd: List[str], cwd: Optional[str], out_f, err_f) -> int:
    """Run cmd in its own process group, streaming output. Returns exit code."""
    global _current_proc
    quoted = " ".join(shlex.quote(c) for c in cmd)
    log.info("cwd=%s", cwd or os.getcwd())
    log.info("cmd=%s", quoted)
    # Also record the command at the top of the step's stdout log so it's
    # visible after the fact (the GUI's `.out` viewer). The log.info above is
    # dropped when the runner's root logging isn't configured (GUI runs), so
    # this is the durable copy. Best-effort: logging the command must never
    # break the run.
    if out_f is not None:
        try:
            out_f.write(f"$ cd {cwd or os.getcwd()}\n$ {quoted}\n\n".encode("utf-8", "replace"))
        except Exception:
            pass
    proc = subprocess.Popen(
        cmd,
        cwd=cwd or None,
        stdout=out_f or None,
        stderr=err_f or None,
        # Own session/process group so SIGTERM via os.killpg propagates
        # to every descendent (engine wrapper + bash + python).
        start_new_session=True,
        # Paths flow via argv only; MAMMA_* env keys do not leak to the
        # child. See _child_env() above for the rationale.
        env=_child_env(),
    )
    with _current_lock:
        _current_proc = proc
    try:
        return proc.wait()
    finally:
        with _current_lock:
            _current_proc = None


def build_command(builder: StepBuilder, seq_name: str) -> Tuple[List[str], Optional[str]]:
    """Return ``(cmd, cwd)``: the exact argv + working directory that
    :func:`dispatch` would ``Popen`` for this step, with **no side effects**
    (no log dirs created, no process spawned).

    Shared by the engine runners below and by the GUI's command-preview
    endpoint, so a previewed command is byte-identical to what actually runs
    (one exception: a run drops an automatic ``--nvccli`` that fails its
    check on the machine, see :func:`_usable_gpu_flags`).
    """
    engine = builder.engine
    if engine == "cluster":
        raise ValueError(
            f"Step {builder.step_name!r}: engine 'cluster' is a submission "
            "target, not a local engine. Submit via the GUI's cluster engine "
            "or 'python -m inference submit-remote --profile <name>'; on the "
            "cluster the steps run via the profile's container."
        )
    if engine not in ENGINES:
        raise ValueError(
            f"Unknown engine {engine!r} for step {builder.step_name!r}. "
            f"Supported: {sorted(ENGINES)}"
        )
    argv = builder.build_argv(seq_name)

    if engine == "conda":
        # conda run -n <env> --no-capture-output --live-stream python <argv>
        cmd = [
            "conda", "run", "-n", builder.conda_env,
            "--no-capture-output", "--live-stream", "python", *argv,
        ]
        return cmd, builder.host_cwd()

    if engine == "apptainer":
        # apptainer run [--nv] --bind <list> <sif> <argv>. ``--nv`` only when
        # the step asks for a GPU (``submit_cfg.gpus > 0``); passing it to a
        # CPU-only step injects the host GL libs and can fail on a glibc
        # mismatch when the container's glibc is older.
        sif = builder.sif_path
        if not sif:
            raise RuntimeError(
                f"Step {builder.step_name!r} engine=apptainer but sif_path is empty"
            )
        binds: List[str] = []
        for b in builder.binds():
            binds += ["--bind", b]
        # Per-step defaults fill in when the config carries no submit_cfg, so
        # a bare task file still gets --nv on GPU steps (an explicit gpus: 0
        # override is respected). Imported lazily: the cluster package init
        # pulls htcondor -> runner, which imports this module.
        from .cluster.resources import resolve_submit_cfg
        submit_cfg = resolve_submit_cfg(builder.step_name, builder.step_cfg)
        needs_gpu = int(submit_cfg.get("gpus", 0) or 0) > 0
        nv_flag: List[str] = []
        if needs_gpu:
            # Legacy --nv injects the host's full GL/glvnd stack, which
            # crashes containers whose glibc is older than the host's (cv2
            # import dies on GLIBC_x not found). --nvccli delegates to
            # nvidia-container-cli (same mechanism docker uses): only real
            # driver libs are injected and the container's own glvnd serves
            # GL. Auto-enabled when the CLI exists (a real run first checks
            # that it works here, see _usable_gpu_flags); override with
            # submit_cfg.nvccli: true|false.
            nvccli = submit_cfg.get("nvccli")
            if nvccli is None:
                nvccli = shutil.which("nvidia-container-cli") is not None
            nv_flag = ["--nv", "--nvccli"] if nvccli else ["--nv"]
        # HTCondor points TMPDIR at the job's request_disk-sized scratch dir,
        # but that path is not auto-bound inside the container, so Python's
        # tempfile silently falls back to the node's small shared /tmp, which
        # large temp spills (the ma_masks mask store) can fill. Bind the scratch
        # at the same path and pin TMPDIR explicitly so in-container temp
        # files land on the disk the job actually requested. /tmp and
        # /var/tmp are already apptainer default binds: nothing to do there.
        tmp_flags: List[str] = []
        tmpdir = os.environ.get("TMPDIR")
        if tmpdir and tmpdir not in ("/tmp", "/var/tmp") and os.path.isdir(tmpdir):
            tmp_flags = ["--bind", tmpdir, "--env", f"TMPDIR={tmpdir}"]
        # --pwd mirrors docker's -w: the step runs from its subdir under the
        # /repo (repo root) bind, same as the conda engine's cwd.
        return ["apptainer", "run", *nv_flag, *tmp_flags,
                "--pwd", builder.container_cwd(), *binds, sif, *argv], None

    # docker run --rm --gpus all --user <uid>:<gid> -w /repo -v <list> <image> python <argv>
    image = builder.docker_image
    if not image:
        raise RuntimeError(
            f"Step {builder.step_name!r} engine=docker but docker_image is empty"
        )
    volumes: List[str] = []
    for b in builder.binds():
        volumes += ["-v", b]
    # Run as the invoking user: docker defaults to root, which would leave
    # every output file root-owned on the host, breaking resume/DONE checks
    # and any later conda/GUI run over the same output tree. HOME=/tmp gives
    # tools that want a writable home (Hugging Face and torch caches) a
    # container-local scratch dir. (apptainer already runs as the caller.)
    user_flags: List[str] = []
    if hasattr(os, "getuid"):
        user_flags = ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    # Docker (unlike apptainer) does not inherit the client's environment, so
    # the headless pins from _child_env() must be forwarded explicitly.
    # ``-e VAR`` without a value copies it from the docker CLI's own env,
    # which is exactly _child_env() here.
    env_flags = ["-e", "MPLBACKEND", "-e", "TQDM_MININTERVAL"]
    # The repo's Hugging Face cache, by its path inside the container. The
    # host's own HF_HUB_CACHE is never forwarded: its path may not be mounted.
    if _repo_hf_cache() and f"{repo_root()}:/repo" in volumes:
        env_flags += ["-e", f"HF_HUB_CACHE=/repo/{HF_CACHE_DIR}"]
    cmd = [
        "docker", "run", "--rm", "--gpus", "all", *user_flags, *env_flags,
        "-w", builder.container_cwd(), *volumes, image, "python", *argv,
    ]
    return cmd, None


def _nvccli_failure(sif: str) -> Optional[str]:
    """Start an empty container with ``--nvccli``: None when it comes up, else
    the reason in a few words (the last line apptainer printed)."""
    try:
        res = subprocess.run(
            ["apptainer", "exec", "--nv", "--nvccli", sif, "true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=_child_env(), timeout=300,
        )
    except subprocess.TimeoutExpired:
        return "no answer within 300 s"
    except OSError as e:
        return str(e)
    if res.returncode == 0:
        return None
    lines = [ln.strip() for ln in res.stderr.decode("utf-8", "replace").splitlines() if ln.strip()]
    return (lines[-1] if lines else f"exit code {res.returncode}")[:300]


def _usable_gpu_flags(builder: StepBuilder, cmd: List[str], out_f) -> List[str]:
    """Drop an automatically chosen ``--nvccli`` that does not work here.

    ``nvidia-container-cli`` can be installed and still fail to start any
    container (seen on HPC nodes: ``ldcache error``), which would fail every
    GPU step. A value set by hand (``nvccli: true``) is taken as is.
    """
    if cmd[:4] != ["apptainer", "run", "--nv", "--nvccli"]:
        return cmd
    from .cluster.resources import resolve_submit_cfg
    if resolve_submit_cfg(builder.step_name, builder.step_cfg).get("nvccli") is not None:
        return cmd
    reason = _nvccli_failure(builder.sif_path)
    if reason is None:
        return cmd
    note = (f"nvidia-container-cli cannot start a container on {socket.gethostname()} "
            f"({reason}): running with --nv alone. Set nvccli: true or false (in the "
            "cluster profile's resources, or the step's submit_cfg) to skip this check.")
    log.warning(note)
    if out_f is not None:
        try:
            out_f.write(f"[mamma] {note}\n".encode("utf-8", "replace"))
        except Exception:
            pass
    return cmd[:3] + cmd[4:]


def _dispatch_run(builder: StepBuilder, seq_name: str, out_path: str, err_path: str) -> int:
    """Build this step's exact command and run it, streaming to the log files."""
    cmd, cwd = build_command(builder, seq_name)
    out_f, err_f = _open_logs(out_path, err_path)
    try:
        cmd = _usable_gpu_flags(builder, cmd, out_f)
        return _run(cmd, cwd, out_f, err_f)
    finally:
        if out_f:
            out_f.close()
        if err_f:
            err_f.close()


def run_conda(builder: StepBuilder, seq_name: str, out_path: str, err_path: str) -> int:
    """``conda run -n <env> --no-capture-output --live-stream python <argv>``."""
    return _dispatch_run(builder, seq_name, out_path, err_path)


def run_apptainer(builder: StepBuilder, seq_name: str, out_path: str, err_path: str) -> int:
    """``apptainer run [--nv] --bind <list> <sif> <argv>``."""
    return _dispatch_run(builder, seq_name, out_path, err_path)


def run_docker(builder: StepBuilder, seq_name: str, out_path: str, err_path: str) -> int:
    """``docker run --rm --gpus all --user <uid>:<gid> -v <list> -w /repo <image> python <argv>``."""
    return _dispatch_run(builder, seq_name, out_path, err_path)


ENGINES = {
    "conda": run_conda,
    "apptainer": run_apptainer,
    "docker": run_docker,
}


def dispatch(
    builder: StepBuilder,
    seq_name: str,
    out_path: str,
    err_path: str,
) -> int:
    """Look up the configured engine for ``builder`` and run it."""
    engine = builder.engine
    if engine == "cluster":
        raise ValueError(
            f"Step {builder.step_name!r}: engine 'cluster' is a submission "
            "target, not a local engine. Submit via the GUI's cluster engine "
            "or 'python -m inference submit-remote --profile <name>'."
        )
    if engine not in ENGINES:
        raise ValueError(
            f"Unknown engine {engine!r} for step {builder.step_name!r}. "
            f"Supported: {sorted(ENGINES)}"
        )
    return ENGINES[engine](builder, seq_name, out_path, err_path)
