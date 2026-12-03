"""Remote submission: sync code, upload the run-config, submit the DAG.

Ties a :class:`~inference.cluster.profile.ClusterProfile` to a
:class:`~inference.cluster.transport.Transport` and drives the login-node
``submit-cluster`` command remotely. The heavy lifting (DAG generation) stays
in :mod:`inference.cluster.htcondor`, invoked over the transport; this module
is just the client-side choreography.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import posixpath
import shlex
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..assets import ASSETS, HF_CACHE_DIR, REPO_DATA_FILES, HFHubSource
from ..env import bootstrap_env, repo_root
from .profile import ClusterProfile
from .resources import apply_resources
from .transport import LocalTransport, SshTransport, Transport


@dataclass
class RemoteHandle:
    """What the client keeps to track a submitted run."""

    profile_name: str
    dag_cluster_id: Optional[str]
    status_jsonl: str
    dag_path: str
    work_dir: str
    remote_task: str
    node_to_seq: Dict[str, str] = field(default_factory=dict)
    scheduler: str = "htcondor"        # adapter that submitted the run


def make_transport(profile: ClusterProfile) -> Transport:
    if profile.transport == "local":
        return LocalTransport()
    if profile.transport == "ssh":
        return SshTransport(
            host=profile.host,
            username=profile.username,
            port=profile.port,
            ssh_opts=profile.ssh_opts,
        )
    raise ValueError(f"unknown transport {profile.transport!r}")


def _itemized_changes(stdout: str) -> List[str]:
    """File-level changes from ``rsync --itemize-changes`` output.

    Directory-attribute and timestamp-only lines are skipped; what remains
    is content the sync transfers, creates, or deletes."""
    out = []
    for line in (stdout or "").splitlines():
        line = line.rstrip()
        if len(line) < 12 or " " not in line:
            continue
        code, path = line.split(None, 1)
        if code.startswith("*deleting"):
            out.append(path)
        elif code[0] in "<>c" and len(code) > 1 and code[1] == "f":
            out.append(path)
    return out


def sync_code(tr: Transport, profile: ClusterProfile,
              local_repo: Optional[str] = None,
              dry_run: bool = False) -> List[str]:
    """Sync the local tree to the cluster repo dir (or, with ``dry_run``,
    only compare). Returns the file paths that changed."""
    local_repo = local_repo or str(repo_root())
    res = tr.sync_dir(local_repo, profile.resolved_repo_dir(),
                      profile.sync_excludes, dry_run=dry_run)
    if not res.ok:
        raise RuntimeError(f"code sync failed: {res.stderr.strip() or res.returncode}")
    return _itemized_changes(res.stdout)


def sync_assets(tr: Transport, profile: ClusterProfile,
                local_repo: Optional[str] = None,
                dry_run: bool = False,
                hf_sources: Sequence[HFHubSource] = ()) -> List[str]:
    """Copy the model files found locally to the cluster repo (or, with
    ``dry_run``, only compare). Returns the file paths that changed.

    Covers the assets with a default location under ``data/`` and the
    Hugging Face models in ``hf_sources``, which go to ``HF_CACHE_DIR``. The
    local copy wins where a file differs; nothing is deleted on the cluster.
    Without ``local_repo`` the paths of this installation are used,
    ``.env.local`` overrides included.

    A Hugging Face model missing here and on the cluster is downloaded to
    this machine first; if that fails the call raises, since the run would
    fail on the cluster."""
    if local_repo is None:
        bootstrap_env()
    remote_repo = profile.resolved_repo_dir()
    changed: List[str] = []
    jobs = []                               # (label, local, remote, keep_links)
    for a in ASSETS:
        if not (a.env_key and a.default):
            continue
        local = (os.path.join(local_repo, a.default) if local_repo
                 else os.environ.get(a.env_key, ""))
        if os.path.exists(local):
            jobs.append((a.default, local, posixpath.join(remote_repo, a.default), False))
    for rel in REPO_DATA_FILES:
        local = os.path.join(local_repo or str(repo_root()), rel)
        if os.path.exists(local):
            jobs.append((rel, local, posixpath.join(remote_repo, rel), False))
    for src in hf_sources:
        folder = "models--" + src.model_id.replace("/", "--")
        label = posixpath.join(HF_CACHE_DIR, folder)
        local = os.path.join(_hf_hub_cache(), folder)
        remote = posixpath.join(remote_repo, label)
        if not all(glob.glob(os.path.join(local, "snapshots", "*", f)) for f in src.files):
            if _remote_has_hf_model(tr, remote, src):
                continue
            if dry_run:
                changed.append(f"{label} (downloaded to this machine first)")
                continue
            _download_hf_model(src)
        jobs.append((label, local, remote, True))
    for label, local, remote, keep_links in jobs:
        res = tr.sync_path(local, remote, dry_run=dry_run, keep_links=keep_links)
        if not res.ok:
            raise RuntimeError(f"model file sync failed ({label}): "
                               f"{res.stderr.strip() or res.returncode}")
        items = _itemized_changes(res.stdout)
        if os.path.isdir(local):
            changed += [posixpath.join(label, p) for p in items]
        elif items:
            changed.append(label)
    return changed


def _hf_hub_cache() -> str:
    """This machine's Hugging Face hub cache, as huggingface_hub resolves it."""
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface")
    return (os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
            or os.path.join(home, "hub"))


def _remote_has_hf_model(tr: Transport, remote_dir: str, src: HFHubSource) -> bool:
    paths = " ".join(f"{shlex.quote(remote_dir)}/snapshots/*/{shlex.quote(f)}"
                     for f in src.files)
    return tr.run(["bash", "-c", f"ls {paths} >/dev/null 2>&1"]).ok


def _download_hf_model(src: HFHubSource) -> None:
    print(f"[cluster] {src.model_id} is not on this machine: downloading it first",
          flush=True)
    try:
        from huggingface_hub import hf_hub_download
        for f in src.files:
            hf_hub_download(src.model_id, f, cache_dir=_hf_hub_cache())
    except Exception as e:  # noqa: BLE001 - no package, no network, no access
        fix = (f"request access at {src.register_url} and run `hf auth login`"
               if src.gated else f"run `hf download {src.model_id}`")
        reason = (str(e).splitlines() or [""])[0]
        raise RuntimeError(
            f"This run needs {src.model_id}, which is neither on this machine nor "
            f"on the cluster, and it could not be downloaded. To fix it, {fix}, "
            f"then submit again. ({type(e).__name__}: {reason})") from e


def _sample(paths: List[str]) -> str:
    return ", ".join(paths[:3]) + (", ..." if len(paths) > 3 else "")


def probe_runner_python(tr: Transport) -> Optional[str]:
    """Find the interpreter for MAMMA's job wrapper on the login node.

    Prefers ``python3``, falls back to ``python``; returns the bare command
    name, or None when neither exists (the preflight surfaces that)."""
    res = tr.run(["bash", "-lc", "command -v python3 || command -v python"])
    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    if res.ok and lines:
        return posixpath.basename(lines[-1])
    return None


def resolve_runner_python(tr: Transport, profile: ClusterProfile) -> str:
    """An explicit ``profile.python`` wins; empty means auto-detect."""
    return profile.python or probe_runner_python(tr) or "python3"


def build_remote_submit_argv(
    profile: ClusterProfile,
    remote_task: str,
    out_tag: str,
    log_tag: str,
    work_dir: str,
    status_jsonl: str,
    *,
    bid: Optional[int] = None,
    retries: Optional[int] = None,
    dry_run: bool = False,
    python: Optional[str] = None,
) -> List[str]:
    """The ``<python> -m inference submit-cluster ...`` argv to run on the login node."""
    py = python or profile.python or "python3"
    argv = [
        py, "-m", "inference", "submit-cluster",
        "--task", remote_task,
        "--out-tag", out_tag,
        "--log-tag", log_tag,
        "--work-dir", work_dir,
        "--repo-dir", profile.resolved_repo_dir(),
        "--activate", profile.activate,
        "--python", py,
        "--status-jsonl", status_jsonl,
        "--scheduler", profile.scheduler or "htcondor",
        "--flavor", profile.flavor,
        "--bid", str(bid if bid is not None else profile.bid_price),
        "--retries", str(retries if retries is not None else profile.retries),
    ]
    if dry_run:
        argv.append("--dry-run")
    return argv


def build_remote_submit_script(
    profile: ClusterProfile, submit_argv: List[str]
) -> str:
    """Wrap the submit argv in a login-shell snippet: activate + cd repo + submit."""
    lines: List[str] = ["set -e"]
    if profile.activate:
        lines.append(profile.activate)
    lines.append(f"cd {shlex.quote(profile.resolved_repo_dir())}")
    lines.append(shlex.join(submit_argv))
    return "\n".join(lines) + "\n"


def submit_remote(
    profile: ClusterProfile,
    task_path: str,
    *,
    out_tag: str,
    log_tag: Optional[str] = None,
    bid: Optional[int] = None,
    retries: Optional[int] = None,
    dry_run: bool = False,
    do_sync: bool = True,
    local_repo: Optional[str] = None,
    transport: Optional[Transport] = None,
) -> RemoteHandle:
    """Sync code and model files, upload the run-config, submit the DAG, and
    return a handle.

    ``transport`` may be injected (tests use a fake / LocalTransport); otherwise
    it is built from the profile.
    """
    log_tag = log_tag or out_tag
    tr = transport or make_transport(profile)

    ws = profile.workspace_root.rstrip("/")
    if not ws:
        raise ValueError("profile.workspace_root is required for remote submit")
    work_dir = posixpath.join(ws, "dag", log_tag)
    # Directory of per-cell status files (one writer each); a shared .jsonl
    # gets torn by concurrent appends from different nodes on NFS/Lustre.
    status_jsonl = posixpath.join(work_dir, "status")
    remote_task = posixpath.join(ws, "run_configs", f"{log_tag}.json")

    task_cfg = _load_task_config(task_path)
    if do_sync:
        changed = sync_code(tr, profile, local_repo)
        if changed:
            print(f"[cluster] code sync: {len(changed)} file(s) updated on "
                  f"'{profile.name}' ({_sample(changed)})", flush=True)
        else:
            print(f"[cluster] code sync: cluster copy already matches the "
                  f"local tree", flush=True)
        # Compare first, so a long upload is announced before it starts. A
        # dry run only builds the DAG, which needs no model files.
        hf = _hf_sources(task_cfg)
        pending = [] if dry_run else sync_assets(tr, profile, local_repo,
                                                 dry_run=True, hf_sources=hf)
        if pending:
            print(f"[cluster] model files: copying {len(pending)} file(s) to "
                  f"'{profile.name}', this can take a few minutes "
                  f"({_sample(pending)})", flush=True)
            sync_assets(tr, profile, local_repo, hf_sources=hf)
        elif not dry_run:
            print("[cluster] model files: nothing to copy", flush=True)

    tr.mkdirs(posixpath.dirname(remote_task))
    # The task and capture files name paths as this machine sees them.
    capture, capture_changed = _cluster_capture(task_cfg, profile, local_repo)
    checkpoint = _stage_checkpoint(tr, profile, task_cfg) if do_sync and not dry_run else None
    task_cfg = _map_strings(task_cfg, profile.to_cluster)
    if checkpoint:
        task_cfg["ma_2d"]["weights"] = checkpoint
    if capture is not None and not capture_changed:
        # A capture file that only this machine has (outside the repo, or in a
        # folder the code sync skips): the cluster needs a copy as well.
        named = task_cfg["global"]["capture_json"]
        capture_changed = not tr.exists(
            named if posixpath.isabs(named) else posixpath.join(profile.resolved_repo_dir(), named))
    if capture_changed:
        remote_capture = posixpath.join(ws, "run_configs", f"{log_tag}.capture.json")
        _put_json(tr, capture, remote_capture)
        task_cfg["global"]["capture_json"] = remote_capture
    if not dry_run:
        unseen = _unseen_inputs(tr, profile, task_cfg, capture)
        if unseen:
            raise RuntimeError(
                f"the cluster cannot see {', '.join(unseen)}. Footage and "
                "calibration must be on storage the cluster reads. If this "
                "machine mounts that storage under another path, add the "
                "folder pair to the cluster profile (Shared folders).")
    baked = _bake_task_config(task_cfg, profile)
    try:
        tr.put(baked, remote_task)
    finally:
        try:
            os.remove(baked)
        except OSError:
            pass

    submit_argv = build_remote_submit_argv(
        profile, remote_task, out_tag, log_tag, work_dir, status_jsonl,
        bid=bid, retries=retries, dry_run=dry_run,
        python=resolve_runner_python(tr, profile),
    )
    res = tr.run_script(build_remote_submit_script(profile, submit_argv))
    if not res.ok:
        raise RuntimeError(
            f"remote submit-cluster failed (exit {res.returncode}):\n"
            f"{res.stderr.strip()}\n{res.stdout.strip()}"
        )

    # submit-cluster writes handle.json in work_dir; fetch it (single source of
    # truth for the DAG id and node->seq map, computed on the cluster).
    handle = _fetch_handle(tr, work_dir)
    return RemoteHandle(
        profile_name=profile.name,
        dag_cluster_id=handle.get("dag_cluster_id"),
        status_jsonl=handle.get("status_jsonl", status_jsonl),
        dag_path=handle.get("dag_path", ""),
        work_dir=work_dir,
        remote_task=remote_task,
        node_to_seq=handle.get("node_to_seq", {}),
        scheduler=handle.get("scheduler") or profile.scheduler or "htcondor",
    )


def submit_progress(runner_log: str) -> Optional[str]:
    """What a submit still in progress last reported in the task's runner log.

    None when no submit is under way: none started, or the DAG is submitted.
    """
    try:
        with open(runner_log, "rb") as f:
            f.seek(0, os.SEEK_END)
            # shortcut: reads the last 4 MB only, a longer download log hides the note
            f.seek(max(0, f.tell() - 4_000_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    note = None
    for line in lines:
        if not line.startswith("[cluster] "):
            continue
        body = line[len("[cluster] "):]
        if body.startswith("submitting task "):
            note = body
        elif body.startswith("DAG "):
            note = None
        elif note is not None:
            note = body
    return note


def _load_task_config(task_path: str) -> dict:
    with open(task_path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml  # client-side dependency (profiles already require it)
        return yaml.safe_load(text)


def _hf_sources(task_cfg: dict) -> List[HFHubSource]:
    """The Hugging Face models the run's steps load (ma_masks is the only
    step that uses any)."""
    step = (task_cfg or {}).get("ma_masks") or {}
    if not step.get("enabled"):
        return []
    from ..steps.ma_masks import hf_sources
    flags = [t for f in step.get("flags") or [] for t in shlex.split(str(f))]
    return hf_sources(flags)


def _map_strings(node, fn):
    """``node`` with ``fn`` applied to every string value; keys stay."""
    if isinstance(node, dict):
        return {k: _map_strings(v, fn) for k, v in node.items()}
    if isinstance(node, list):
        return [_map_strings(v, fn) for v in node]
    return fn(node) if isinstance(node, str) else node


_CAPTURE_PATH_KEYS = ("capture_root", "ioi_root", "calib")


def _cluster_capture(task_cfg: dict, profile: ClusterProfile,
                     local_repo: Optional[str] = None):
    """The run's capture file as the cluster reads it: ``(capture, changed)``.

    Paths under a ``path_map`` folder are written as the cluster sees them and
    the relative ones are anchored to where the cluster finds the file.
    ``changed`` tells that the cluster needs this copy: the one the code sync
    delivers names paths the cluster cannot open. ``(None, False)`` when this
    machine cannot read the file.
    """
    capture_json = (task_cfg.get("global") or {}).get("capture_json") or ""
    in_repo = not os.path.isabs(capture_json)
    local = os.path.join(local_repo or str(repo_root()), capture_json) if in_repo else capture_json
    try:
        with open(local, "r", encoding="utf-8") as f:
            original = json.load(f)
    except (OSError, ValueError):
        return None, False
    if not isinstance(original, dict):
        return None, False
    capture = _map_strings(original, profile.to_cluster)
    changed = capture != original
    home = posixpath.dirname(posixpath.join(profile.resolved_repo_dir(), capture_json)
                             if in_repo else profile.to_cluster(capture_json))
    for key in _CAPTURE_PATH_KEYS:
        value = capture.get(key)
        if isinstance(value, str) and value and not posixpath.isabs(value):
            capture[key] = posixpath.normpath(posixpath.join(home, value))
    return capture, changed


CUSTOM_CHECKPOINT_DIR = "data/weights/ma_2d/custom"


def _stage_checkpoint(tr: Transport, profile: ClusterProfile, cfg: dict) -> Optional[str]:
    """Make a MammaNet checkpoint named by an absolute path readable on the
    cluster. Returns the path the run must name there, or None to keep the
    config value (a repo-relative checkpoint: the model file sync covers it).

    ``cfg`` holds paths as this machine names them. A file the cluster sees
    (shared storage, a Shared folder) is used where it is. Any other file is
    copied to the cluster repo: the copy is skipped while the file there has
    the same size and date, so only the first submit of a checkpoint
    transfers it."""
    step = cfg.get("ma_2d") or {}
    weights = step.get("weights")
    if not (step.get("enabled") and isinstance(weights, str) and weights):
        return None
    local = os.path.expanduser(os.path.expandvars(weights))
    if not os.path.isabs(local):
        return None
    seen_as = profile.to_cluster(local)
    if tr.exists(seen_as):
        return seen_as
    if not os.path.isfile(local):
        raise RuntimeError(
            f"the cluster cannot see the MammaNet checkpoint {seen_as}, and it "
            "is not a file on this machine either.")
    # The folder name keeps two checkpoints with one file name apart.
    key = hashlib.sha1(os.path.abspath(local).encode()).hexdigest()[:8]
    remote = posixpath.join(profile.resolved_repo_dir(), CUSTOM_CHECKPOINT_DIR, key,
                            os.path.basename(local))
    res = tr.sync_path(local, remote)
    if not res.ok:
        raise RuntimeError(f"checkpoint copy failed ({local}): "
                           f"{res.stderr.strip() or res.returncode}")
    done = "copied to" if _itemized_changes(res.stdout) else "already on"
    print(f"[cluster] MammaNet checkpoint: {done} '{profile.name}' ({remote})", flush=True)
    return remote


def _unseen_inputs(tr: Transport, profile: ClusterProfile, cfg: dict,
                   capture: Optional[dict]) -> List[str]:
    """Footage and calibration of the run that the cluster cannot see.

    ``cfg`` and ``capture`` hold paths as the cluster reads them. Checked only
    when the run starts at ma_cap, the step that opens them.
    """
    ma_cap = cfg.get("ma_cap") or {}
    if not ma_cap.get("enabled"):
        return []
    capture = capture or {}
    footage = (ma_cap.get("videos_dir") or ma_cap.get("images_root_dir")
               or capture.get("capture_root") or capture.get("ioi_root"))
    calibration = ma_cap.get("calibration") or capture.get("calib")
    unseen = []
    for what, path in (("the footage folder", footage), ("the calibration file", calibration)):
        if not isinstance(path, str) or not path or path[0] in "~$":
            continue
        path = path.split("{", 1)[0].rstrip("/")  # up to a {seq_name} placeholder
        path = posixpath.join(profile.resolved_repo_dir(), path)  # repo-relative ones
        if not tr.exists(path):
            unseen.append(f"{what} {path}")
    return unseen


def _put_json(tr: Transport, data: dict, remote_path: str) -> None:
    fd, local = tempfile.mkstemp(prefix="mamma_upload_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        tr.put(local, remote_path)
    finally:
        os.remove(local)


def _bake_task_config(cfg: dict, profile: ClusterProfile) -> str:
    """Resolve per-step scheduler resources into a temp copy of the run-config.

    The task file stays free of cluster concerns; the uploaded frozen copy
    carries an explicit ``submit_cfg`` per step (defaults <- profile.resources
    <- the task's own submit_cfg, see :mod:`inference.cluster.resources`), so
    the emitter and the execute-node ``--nv`` decision both see final values.
    Always writes JSON: the cluster side parses it with a bare stdlib python.
    """
    cfg = apply_resources(cfg, profile.resources)
    fd, path = tempfile.mkstemp(prefix="mamma_task_baked_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return path


def _fetch_handle(tr: Transport, work_dir: str) -> dict:
    remote_handle = posixpath.join(work_dir, "handle.json")
    fd, local = tempfile.mkstemp(prefix="mamma_handle_", suffix=".json")
    os.close(fd)
    try:
        tr.get(remote_handle, local)
        with open(local, "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        try:
            os.remove(local)
        except OSError:
            pass
