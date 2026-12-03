"""Dataset download orchestrator — companion to data_readiness.py.

Wraps the ``data/download_mamma_*.sh`` scripts behind a single GUI:

  /api/datasets/catalog       — family + option matrix (no creds)
  /api/datasets/plan          — file plan from a user selection (no creds)
  /api/datasets/start         — kick off a download job (creds in body, one
                                shot, never persisted; same contract as
                                data_readiness.py's MPI flow)
  /api/datasets/job/<id>      — progress for one job
  /api/datasets/job/<id>/cancel  — request cancellation

The sequence lists shipped by the bash scripts are the canonical
inventory; we parse them at runtime from ``data/download_mamma_*.sh`` so
adding a new sequence in the shell script automatically surfaces in the
widget. The actual downloads go through ``data_readiness._wget_post`` —
download.php serves the file body to wget but not to urllib, so we shell
out to wget; credentials are handed to it via a 0600 ``--post-file`` temp
file and never appear on the command line (no leak via
``/proc/<pid>/cmdline``).
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Callable, Optional

from flask import Flask, jsonify, request

# Reuse the same security-audited helpers and constants the readiness
# widget uses. _is_html_error and _safe_error in particular are the
# crucial bits — they ensure HTML "auth failed" pages are caught early
# and credentials never appear in any error string returned to the user.
from data_readiness import (
    _ALLOWED_HOSTS, _MPI_DOWNLOAD_URL, _DOWNLOAD_LIMIT_MSG,
    HFHubSource, _check_url, _find_asset, _is_html_error, _safe_error, _wget_post,
)

# huggingface_hub backs the (default) HF synthetic-training family. Import it
# lazily-but-eagerly: if the package is missing we still want this module to
# import so the MPI families keep working — only the HF family degrades. The
# error classes are always defined (real or stub) so ``except (GatedRepoError,
# RepositoryNotFoundError)`` never raises NameError on the MPI-only path.
try:
    from huggingface_hub import (  # noqa: F401
        list_repo_files, hf_hub_download, get_token, HfApi, auth_check,
    )
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    _HF_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only in minimal envs
    _HF_AVAILABLE = False

    class GatedRepoError(Exception):  # type: ignore[no-redef]
        pass

    class RepositoryNotFoundError(Exception):  # type: ignore[no-redef]
        pass

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "data"

# Same wire shape the bash scripts use:
#   POST https://download.is.tue.mpg.de/download.php?domain=mamma&resume=1&sfile=datasets/<rel>
#   body: username=<>&password=<>
_REMOTE_ROOT = "datasets"

# ─── Hugging Face (default synthetic-training source) ──────────────────────
# MammaSyn lives in a gated HF dataset repo, laid out as
#   MammaSyn-<Group>/<dataset>/<sequence>/000000.tar  (+ metadata.json,
#   tar_train_list.txt)
# `hf_hub_download` reproduces that repo path under its target dir and offers
# no way to strip the leading MammaSyn-<Group>/ component, so we download each
# file into a hidden, resumable staging dir and then *move* it to its flat
# home at data/mammasyn/<dataset>/<sequence>/000000.tar. The result is a real
# directory tree (no symlinks) whose layout is identical to the MPI script's,
# so training configs (label_path = ${dataset_path}/<dataset>) need no change.
# Staging sits beside data/mammasyn/ (not inside it) so data/mammasyn/ holds only
# real dataset dirs. The shard list (tar_train_list.txt) rides along with the
# rest of the files; it is read only later by the training loader, never here.
_HF_REPO = "Intelligent-Systems/MammaSyn"
_HF_STAGING = _DATA_DIR / ".mammasyn_hf"
_SYN_GROUP_TO_HFDIR = {
    "interactions": "MammaSyn-Interactions",
    "singles": "MammaSyn-Singles",
    "hands": "MammaSyn-Hands",
}
# Repo content is static; cache the one authenticated file listing for the
# process lifetime so the debounced plan-preview doesn't re-list on every keystroke.
_hf_files_cache: dict = {}


def _hf_access_msg() -> str:
    return (
        "No access to the MammaSyn dataset. Sign in with `hf auth login` (or "
        "paste a token), then accept the license at "
        f"https://huggingface.co/datasets/{_HF_REPO} to be granted access."
    )


def _hf_login_command() -> str:
    """``hf auth login``, with the full path of the ``hf`` program that sits
    beside the GUI's own Python, so it runs without activating any environment."""
    hf = Path(sys.executable).parent / "hf"
    return f"{hf} auth login" if hf.is_file() else "hf auth login"


# ─── bash-array parser ────────────────────────────────────────────────────

_ARRAY_BEGIN_RE = re.compile(r"^(?P<name>[A-Z_][A-Z0-9_]*)=\(\s*$", re.MULTILINE)
_ARRAY_END_RE   = re.compile(r"^\)\s*$", re.MULTILINE)


def _parse_bash_arrays(script_path: Path) -> dict:
    """Extract every ``VAR=( item1 item2 ... )`` array from a bash script.

    Tolerant of inline ``#`` comments and either quoted or unquoted items.
    Returns ``{name: tuple_of_strings}``. Items that look like
    ``"<int>:<path>"`` (used by the iphone script to embed person counts)
    are returned verbatim — the caller splits them."""
    if not script_path.is_file():
        return {}
    text = script_path.read_text()
    out: dict = {}
    for m in _ARRAY_BEGIN_RE.finditer(text):
        em = _ARRAY_END_RE.search(text, m.end())
        if not em:
            continue
        block = text[m.end():em.start()]
        items = []
        for line in block.splitlines():
            # Strip inline comment. All items in our scripts are simple
            # path-like strings without `#`, so this is safe.
            if '#' in line:
                line = line[:line.index('#')]
            line = line.strip()
            if not line:
                continue
            if (line.startswith('"') and line.endswith('"')) or \
               (line.startswith("'") and line.endswith("'")):
                line = line[1:-1]
            items.append(line)
        out[m.group('name')] = tuple(items)
    return out


_arrays_cache: dict[str, dict] = {}


def _arrays(script_name: str) -> dict:
    if script_name not in _arrays_cache:
        _arrays_cache[script_name] = _parse_bash_arrays(_DATA_DIR / script_name)
    return _arrays_cache[script_name]


def _resolve_list(sel: dict, key: str, default: list) -> list:
    """Return ``sel[key]`` when present (even if empty), else ``default``.

    Use this instead of ``sel.get(key) or default``: that pattern treats
    an explicitly-passed empty list as "I didn't specify" and silently
    falls back to defaults, which means a user un-checking every option
    accidentally triggers a download-everything plan."""
    if key not in sel:
        return list(default)
    val = sel[key]
    if not isinstance(val, list):
        return list(default)
    return list(val)


# ─── Camera presets ───────────────────────────────────────────────────────

CAM_IOI32 = tuple(f"IOI_{i:02d}" for i in range(1, 33))
CAM_IOI16 = tuple(f"IOI_{i:02d}" for i in range(1, 17))
CAM_IPHONE = ("A001", "B001", "C001", "D001")


# ─── Family catalog ───────────────────────────────────────────────────────

# A "family" is one of the five .sh scripts. Each lists the available
# content groups (dance styles, locations, etc.), asset types, and the
# video variants (which are mutually exclusive). The expand() callable
# turns a user selection into a flat list of (sfile, local_relpath)
# tuples, where sfile is the wire path under "datasets/" and
# local_relpath is the on-disk path under data/.

@dataclasses.dataclass(frozen=True)
class _Family:
    id: str
    label: str
    description: str
    script: str
    content_groups: tuple   # tuple of (id, label, count)
    asset_types: tuple      # tuple of (id, label, description)
    video_variants: tuple   # tuple of (id, label, description). Includes
                            # "none" as the first entry. Empty if family
                            # has no video options (syn_wd).
    camera_kind: str        # 'ioi32', 'ioi16-or-32', 'iphone4', 'none'
    expand: Callable        # selection dict -> list[(sfile, local_relpath)]
    notes: str = ""
    source_kind: str = "mpi"  # 'mpi' (download.php) or 'hf' (huggingface_hub).
                              # Discriminates auth requirements + which worker
                              # runs the job. Prefer this over `family.id`
                              # string checks in both backend and frontend.


# ── Markerless dance ────────────────────────────────────────────────

_DANCE_GROUPS = (
    ("westcoastswing", "West Coast Swing", "WESTCOASTSWING_SEQUENCES"),
    ("bachata",        "Bachata",          "BACHATA_SEQUENCES"),
    ("breakdance",     "Breakdance",       "BREAKDANCE_SEQUENCES"),
    ("ballroom",       "Ballroom",         "BALLROOM_SEQUENCES"),
)

def _dance_person_count(ds_seq: str) -> int:
    """Mirror of dance_person_count() in download_mamma_dance.sh."""
    seq_name = ds_seq.rsplit("/", 1)[-1]
    if "Breakdance" not in ds_seq:
        return 2
    if re.search(r"_\d{5}(_\d+){1,3}$", seq_name):
        return 1
    if re.search(r"_\d{5}_\d{5}(_\d+){1,3}$", seq_name):
        return 2
    return 2


def _expand_dance(sel: dict) -> list[tuple[str, str]]:
    arr = _arrays("download_mamma_dance.sh")
    groups = _resolve_list(sel, "groups", [g[0] for g in _DANCE_GROUPS])
    asset_types = set(_resolve_list(sel, "asset_types", ["meta", "pred"]))
    video_variant = sel.get("video_variant") or "videos_crf24"
    cameras = _resolve_list(sel, "cameras", list(CAM_IOI32))
    seq_filter = set(sel.get("sequences") or [])

    group_to_arr = {g[0]: g[2] for g in _DANCE_GROUPS}
    seqs: list[str] = []
    for g in groups:
        seqs.extend(arr.get(group_to_arr.get(g, ""), ()))
    if seq_filter:
        seqs = [s for s in seqs if s in seq_filter]

    files: list[tuple[str, str]] = []
    for ds in seqs:
        n_people = _dance_person_count(ds)
        if "meta" in asset_types:
            files.append((f"{ds}/meta/global.npz",) * 2)
            for cam in cameras:
                f = f"{ds}/meta/{cam}.npz"; files.append((f, f))
        if "pred" in asset_types:
            for i in range(n_people):
                f = f"{ds}/pred/params_{i:02d}.npz"; files.append((f, f))
        if "preview" in asset_types:
            f = f"{ds}/preview/overlay_grid.mp4"; files.append((f, f))
        if video_variant and video_variant != "none":
            for cam in cameras:
                f = f"{ds}/{video_variant}/{cam}.mp4"; files.append((f, f))
    return files


# ── Markerless multi-people ────────────────────────────────────────

_MULTI_GROUPS = (
    ("3p", "3 people", "SEQUENCES_3P", 3),
    ("4p", "4 people", "SEQUENCES_4P", 4),
    ("5p", "5 people", "SEQUENCES_5P", 5),
    ("6p", "6 people", "SEQUENCES_6P", 6),
)


def _expand_multi(sel: dict) -> list[tuple[str, str]]:
    arr = _arrays("download_mamma_multi_people.sh")
    groups = _resolve_list(sel, "groups", [g[0] for g in _MULTI_GROUPS])
    asset_types = set(_resolve_list(sel, "asset_types", ["meta", "pred"]))
    video_variant = sel.get("video_variant") or "videos_crf24"
    cameras = _resolve_list(sel, "cameras", list(CAM_IOI32))
    seq_filter = set(sel.get("sequences") or [])

    group_to_arr = {g[0]: (g[2], g[3]) for g in _MULTI_GROUPS}
    seqs: list[tuple[str, int]] = []
    for g in groups:
        if g not in group_to_arr:
            continue
        arr_name, n_people = group_to_arr[g]
        for s in arr.get(arr_name, ()):
            seqs.append((s, n_people))
    if seq_filter:
        seqs = [(s, n) for (s, n) in seqs if s in seq_filter]

    files: list[tuple[str, str]] = []
    for ds, n_people in seqs:
        if "meta" in asset_types:
            files.append((f"{ds}/meta/global.npz",) * 2)
            for cam in cameras:
                f = f"{ds}/meta/{cam}.npz"; files.append((f, f))
        if "pred" in asset_types:
            for i in range(n_people):
                f = f"{ds}/pred/params_{i:02d}.npz"; files.append((f, f))
        if "preview" in asset_types:
            f = f"{ds}/preview/overlay_grid.mp4"; files.append((f, f))
        if video_variant and video_variant != "none":
            for cam in cameras:
                f = f"{ds}/{video_variant}/{cam}.mp4"; files.append((f, f))
    return files


# ── Markerless iPhone ─────────────────────────────────────────────

_IPHONE_GROUPS = (
    ("indoors",  "Indoor (16)",  "INDOORS_SEQUENCES"),
    ("outdoors", "Outdoor (26)", "OUTDOORS_SEQUENCES"),
)


def _expand_iphone(sel: dict) -> list[tuple[str, str]]:
    arr = _arrays("download_mamma_iphone.sh")
    groups = _resolve_list(sel, "groups", [g[0] for g in _IPHONE_GROUPS])
    asset_types = set(_resolve_list(sel, "asset_types", ["meta", "pred"]))
    video_variant = sel.get("video_variant") or "videos_light"
    cameras = _resolve_list(sel, "cameras", list(CAM_IPHONE))
    seq_filter = set(sel.get("sequences") or [])

    group_to_arr = {g[0]: g[2] for g in _IPHONE_GROUPS}
    entries: list[tuple[str, int]] = []   # (sequence_path, person_count)
    for g in groups:
        for entry in arr.get(group_to_arr.get(g, ""), ()):
            # Each entry is "<n_people>:<path>"
            if ":" not in entry:
                continue
            n_str, path = entry.split(":", 1)
            try:
                entries.append((path, int(n_str)))
            except ValueError:
                continue
    if seq_filter:
        entries = [(p, n) for (p, n) in entries if p in seq_filter]

    files: list[tuple[str, str]] = []
    for ds, n_people in entries:
        if "meta" in asset_types:
            files.append((f"{ds}/meta/global.npz",) * 2)
            for cam in cameras:
                f = f"{ds}/meta/{cam}.npz"; files.append((f, f))
        if "pred" in asset_types:
            for i in range(n_people):
                f = f"{ds}/pred/params_{i:02d}.npz"; files.append((f, f))
        if "preview" in asset_types:
            f = f"{ds}/preview/overlay_grid.mp4"; files.append((f, f))
        if video_variant and video_variant != "none":
            for cam in cameras:
                f = f"{ds}/{video_variant}/{cam}.mp4"; files.append((f, f))
    return files


# ── MammaEval ─────────────────────────────────────────────────────

# Eval is a single SEQUENCES array spanning three sub-families with
# different camera counts: singles=16 cams, extra=16 cams, dance=32 cams.
# We surface the sub-families as "groups" for the user even though the
# shell script treats them as one list.

_EVAL_GROUPS = (
    ("eval_singles", "Singles (22 seq · 16 cams)", "mamma_eval_singles"),
    ("eval_extra",   "Extra (12 seq · 16 cams)",   "mamma_eval_extra"),
    ("eval_dance",   "Dance (18 seq · 32 cams)",   "mamma_eval_dance"),
)


def _expand_eval(sel: dict) -> list[tuple[str, str]]:
    arr = _arrays("download_mamma_eval.sh")
    groups = set(_resolve_list(sel, "groups", [g[0] for g in _EVAL_GROUPS]))
    asset_types = set(_resolve_list(sel, "asset_types", ["gt"]))
    video_variant = sel.get("video_variant") or "videos_crf24"
    # For eval, the user CAN pass an explicit camera subset; an empty
    # camera list means "use defaults" rather than "no cameras".
    cli_cams = _resolve_list(sel, "cameras", [])
    seq_filter = set(sel.get("sequences") or [])

    prefix_to_group = {p: gid for (gid, _, p) in _EVAL_GROUPS}
    seqs_with_cams: list[tuple[str, list[str]]] = []
    for ds_seq in arr.get("SEQUENCES", ()):
        prefix = ds_seq.split("/", 1)[0]
        gid = prefix_to_group.get(prefix)
        if gid not in groups:
            continue
        if seq_filter and ds_seq not in seq_filter:
            continue
        # singles + extra ship with 16 cams, dance with 32; user cli
        # override (when present) clips to that selection.
        if prefix in ("mamma_eval_singles", "mamma_eval_extra"):
            default_cams = list(CAM_IOI16)
        else:
            default_cams = list(CAM_IOI32)
        if cli_cams:
            cams = [c for c in cli_cams if c in default_cams]
        else:
            cams = default_cams
        seqs_with_cams.append((ds_seq, cams))

    files: list[tuple[str, str]] = []
    for ds_seq, cams in seqs_with_cams:
        if "gt" in asset_types:
            files.append((f"{ds_seq}/gt/global.npz",) * 2)
            for cam in cams:
                f = f"{ds_seq}/gt/{cam}.npz"; files.append((f, f))
        if "masks" in asset_types:
            for cam in cams:
                f = f"{ds_seq}/masks/{cam}_masks.tar"; files.append((f, f))
        if "markers" in asset_types and ds_seq.startswith("mamma_eval_extra/"):
            for fname in ("vicon_m37.npy", "baseline_m37.npy", "labels_m37.npy"):
                f = f"{ds_seq}/markers/{fname}"; files.append((f, f))
        if "preview" in asset_types:
            for fname in ("overlay_grid.mp4", "masks_grid.mp4"):
                f = f"{ds_seq}/preview/{fname}"; files.append((f, f))
        if video_variant and video_variant != "none":
            for cam in cams:
                f = f"{ds_seq}/{video_variant}/{cam}.mp4"; files.append((f, f))
    return files


# ── MammaSyn (training webdataset) ────────────────────────────────

_SYN_GROUPS = (
    ("interactions", "Interactions (Harmony4D, Hi4D, Inter-X, …)", "INTERACTIONS_DATASETS"),
    ("singles",      "Singles (BEDLAM, MoYo)",                     "SINGLES_DATASETS"),
    ("hands",        "Hands (InterHand, SignAvatars)",             "HANDS_DATASETS"),
)


def _expand_syn(sel: dict) -> list[tuple[str, str]]:
    """MPI (MAMMA-account) synthetic family — the *alternative* source.

    The .tar shards inside each dataset are listed in a remote
    ``tar_train_list.txt`` that needs MAMMA credentials to fetch, which
    aren't available at plan time. So the plan enqueues the per-dataset
    manifest files, and the worker (:func:`_run_job`) expands each
    downloaded ``tar_train_list.txt`` into that dataset's shard downloads
    on the fly, growing ``files_total`` as manifests arrive. The
    remote layout keeps the ``training_webdataset/`` segment; locally we
    land under ``data/mammasyn/<dataset>/`` to match the .sh and the HF
    family so all three are interchangeable."""
    arr = _arrays("download_mamma_syn_wd.sh")
    groups = _resolve_list(sel, "groups", [g[0] for g in _SYN_GROUPS])
    seq_filter = set(sel.get("sequences") or [])  # dataset-name filter
    group_to_arr = {g[0]: g[2] for g in _SYN_GROUPS}

    datasets: list[str] = []
    for g in groups:
        for ds in arr.get(group_to_arr.get(g, ""), ()):
            datasets.append(ds)
    if seq_filter:
        datasets = [d for d in datasets if d in seq_filter]

    files: list[tuple[str, str]] = []
    for ds in datasets:
        # sfile = remote path under datasets/ (the worker prepends "datasets/").
        # local = on-disk path under data/, mirroring the .sh's data/mammasyn/<ds>/.
        for manifest in ("tar_train_list.txt", "train_data.txt"):
            files.append((f"training_webdataset/{ds}/{manifest}", f"mammasyn/{ds}/{manifest}"))
    return files


def _hf_repo_files(token: Optional[str]) -> list[str]:
    """Return every file path in the MammaSyn HF repo (cached for the process
    lifetime — repo content is static). May raise ``GatedRepoError`` /
    ``RepositoryNotFoundError`` when the token lacks access; callers translate
    those into a 403 with :func:`_hf_access_msg`."""
    if "files" not in _hf_files_cache:
        _hf_files_cache["files"] = list_repo_files(
            _HF_REPO, repo_type="dataset", token=token or None,
        )
    return _hf_files_cache["files"]


def _expand_syn_hf(sel: dict) -> list[tuple[str, str]]:
    """HF synthetic family — the *default* source.

    Enumerates the real files in the gated HF repo and returns
    ``(hf_path, flat_local_relpath)`` tuples, where ``hf_path`` is the
    repo-relative path (``MammaSyn-<Group>/<dataset>/<seq>/000000.tar``)
    and ``flat_local_relpath`` is ``mammasyn/<dataset>/<seq>/000000.tar`` —
    the group prefix flattened away. The bytes are downloaded into the
    staging dir and then moved to that flat home (a real directory; see
    :func:`_download_one_hf`). Same 2-tuple shape as the MPI families so the
    plan preview works unchanged."""
    token = sel.get("hf_token") or get_token()
    groups = _resolve_list(sel, "groups", [g[0] for g in _SYN_GROUPS])
    want_dirs = {_SYN_GROUP_TO_HFDIR[g] for g in groups if g in _SYN_GROUP_TO_HFDIR}
    seq_filter = set(sel.get("sequences") or [])  # dataset-name filter

    out: list[tuple[str, str]] = []
    for f in _hf_repo_files(token):
        parts = f.split("/")
        if len(parts) < 2:            # README.md, .gitattributes — skip
            continue
        group_dir, dataset = parts[0], parts[1]
        if group_dir not in want_dirs:
            continue
        if seq_filter and dataset not in seq_filter:
            continue
        flat = "/".join(["mammasyn", dataset, *parts[2:]])
        out.append((f, flat))
    return out


# ── Catalog assembly ─────────────────────────────────────────────

def _gc(group_id: str, label: str, count: int) -> dict:
    return {"id": group_id, "label": label, "count": count}


def _at(at_id: str, label: str, desc: str) -> dict:
    return {"id": at_id, "label": label, "description": desc}


def _vv(vv_id: str, label: str, desc: str) -> dict:
    return {"id": vv_id, "label": label, "description": desc}


FAMILIES: dict[str, _Family] = {
    "dance": _Family(
        id="dance",
        label="Markerless Dance",
        description="Multi-view dance with 32 IOI cameras. 4 styles, 123 sequences.",
        script="download_mamma_dance.sh",
        content_groups=_DANCE_GROUPS,
        asset_types=(
            ("meta",    "Meta",         "Camera params + per-frame metadata"),
            ("pred",    "Predictions",  "MAMMA SMPL-X params, per person"),
            ("preview", "Preview",      "Overlay-grid preview video"),
        ),
        video_variants=(
            ("none",         "No videos",      "Skip videos (metadata only)"),
            ("videos_crf24", "Light · CRF24",  "H.264, smallest"),
            ("videos_crf16", "Lossy · CRF16",  "H.264, medium"),
            ("videos",       "Original · CRF5","H.264, near-lossless"),
        ),
        camera_kind="ioi32",
        expand=_expand_dance,
    ),
    "multi": _Family(
        id="multi",
        label="Markerless Multi-People",
        description="3–6 person interactions, 32 IOI cameras. 34 sequences.",
        script="download_mamma_multi_people.sh",
        content_groups=_MULTI_GROUPS,
        asset_types=(
            ("meta",    "Meta",         "Camera params + per-frame metadata"),
            ("pred",    "Predictions",  "MAMMA SMPL-X params, per person"),
            ("preview", "Preview",      "Overlay-grid preview video"),
        ),
        video_variants=(
            ("none",         "No videos",      "Skip videos (metadata only)"),
            ("videos_crf24", "Light · CRF24",  "H.264, smallest"),
            ("videos_crf16", "Lossy · CRF16",  "H.264, medium"),
            ("videos",       "Original · CRF5","H.264, near-lossless"),
        ),
        camera_kind="ioi32",
        expand=_expand_multi,
    ),
    "iphone": _Family(
        id="iphone",
        label="Markerless iPhone",
        description="4-iPhone capture, indoor + outdoor. 42 sequences.",
        script="download_mamma_iphone.sh",
        content_groups=_IPHONE_GROUPS,
        asset_types=(
            ("meta",    "Meta",         "Camera params + per-frame metadata"),
            ("pred",    "Predictions",  "MAMMA SMPL-X params, per person"),
            ("preview", "Preview",      "Overlay-grid preview video"),
        ),
        video_variants=(
            ("none",          "No videos",     "Skip videos (metadata only)"),
            ("videos_light",  "Light · CRF24", "H.265, smaller"),
            ("videos",        "Original · CRF16", "H.265, full quality"),
        ),
        camera_kind="iphone4",
        expand=_expand_iphone,
    ),
    "eval": _Family(
        id="eval",
        label="MammaEval",
        description="Evaluation set with GT MoSh++ SMPL-X. 52 sequences across 3 sub-families.",
        script="download_mamma_eval.sh",
        content_groups=_EVAL_GROUPS,
        asset_types=(
            ("gt",      "GT SMPL-X",   "MoSh++ ground truth"),
            ("masks",   "GT masks",    "Per-camera mask tarballs"),
            ("markers", "Markers",     "Marker traces (Extra only)"),
            ("preview", "Preview",     "Overlay + mask grid videos"),
        ),
        video_variants=(
            ("none",         "No videos",       "Skip videos"),
            ("videos_crf24", "Light · CRF24",   "H.264, smallest"),
            ("videos_crf16", "Lossy · CRF16",   "H.264, medium"),
            ("videos",       "Original · CRF5", "H.264, near-lossless"),
        ),
        camera_kind="ioi16-or-32",
        expand=_expand_eval,
        notes="Singles/Extra ship with 16 cameras (IOI_01–16); Dance uses 32. Camera picks above 16 are auto-clipped for Singles/Extra.",
    ),
    # Default synthetic source: Hugging Face (gated, fast xet transfers).
    "syn": _Family(
        id="syn",
        label="MammaSyn (Hugging Face)",
        description="Synthetic SMPL-X renders for landmark training, from the gated HF dataset.",
        script="download_mamma_syn_hf.sh",
        content_groups=_SYN_GROUPS,
        asset_types=(),                # only one asset kind (the WD shards)
        video_variants=(),             # no video variants
        camera_kind="none",
        expand=_expand_syn_hf,
        source_kind="hf",
        notes=("Gated: accept the license at huggingface.co/datasets/"
               "Intelligent-Systems/MammaSyn and sign in with `hf auth login` "
               "(or paste a token)."),
    ),
    # Alternative synthetic source: the original MAMMA-account download.
    "syn_mpi": _Family(
        id="syn_mpi",
        label="MammaSyn (MAMMA account)",
        description="Synthetic SMPL-X renders via the MAMMA download server (requires a MAMMA account).",
        script="download_mamma_syn_wd.sh",
        content_groups=_SYN_GROUPS,
        asset_types=(),
        video_variants=(),
        camera_kind="none",
        expand=_expand_syn,
        source_kind="mpi",
        notes=("Alternative to the Hugging Face default. Downloads each "
               "selected dataset's manifest and then all of its .tar shards "
               "(multi-TB for the big groups) -- equivalent to "
               "data/download_mamma_syn_wd.sh."),
    ),
}


def _bash_array_count(family: _Family, group_id: str) -> int:
    arr = _arrays(family.script)
    # Eval is special: all sequences live in one SEQUENCES array, grouped
    # by the leading path segment ("mamma_eval_singles/...", etc.).
    if family.id == "eval":
        for gid, _label, prefix in family.content_groups:
            if gid == group_id:
                return sum(
                    1 for s in arr.get("SEQUENCES", ())
                    if s.startswith(prefix + "/")
                )
        return 0
    for gid, _label, arr_name, *_rest in family.content_groups:
        if gid == group_id:
            return len(arr.get(arr_name, ()))
    return 0


def _family_record(family: _Family) -> dict:
    return {
        "id": family.id,
        "label": family.label,
        "description": family.description,
        "script": family.script,
        "content_groups": [
            _gc(g[0], g[1], _bash_array_count(family, g[0]))
            for g in family.content_groups
        ],
        "asset_types": [_at(at[0], at[1], at[2]) for at in family.asset_types],
        "video_variants": [_vv(v[0], v[1], v[2]) for v in family.video_variants],
        "camera_kind": family.camera_kind,
        "default_cameras":
            list(CAM_IOI32) if family.camera_kind in ("ioi32", "ioi16-or-32")
            else list(CAM_IPHONE) if family.camera_kind == "iphone4"
            else [],
        "max_ioi_cameras": 32 if family.camera_kind in ("ioi32", "ioi16-or-32") else 0,
        "notes": family.notes,
        "source_kind": family.source_kind,
    }


def _list_family_sequences(family: _Family) -> list[dict]:
    """All sequences across all content groups for the given family.
    Used by the frontend to render the optional per-sequence subset
    picker."""
    arr = _arrays(family.script)
    if family.id == "eval":
        prefix_to_group = {p: gid for (gid, _, p) in _EVAL_GROUPS}
        return [
            {"path": ds, "group": prefix_to_group.get(ds.split("/", 1)[0])}
            for ds in arr.get("SEQUENCES", ())
        ]
    if family.id == "iphone":
        # entries are "n:path" — split them
        out = []
        for gid, _label, arr_name in family.content_groups:
            for entry in arr.get(arr_name, ()):
                if ":" not in entry: continue
                _n, path = entry.split(":", 1)
                out.append({"path": path, "group": gid})
        return out
    # dance / multi / syn
    out = []
    for gid, _label, arr_name, *_rest in family.content_groups:
        for s in arr.get(arr_name, ()):
            out.append({"path": s, "group": gid})
    return out


# ─── Job table ────────────────────────────────────────────────────────────

# RLock (not Lock): _run_job acquires the lock to inspect cancel state,
# then calls _update_job (which also acquires) — a non-reentrant lock
# would deadlock here.
_jobs_lock = threading.RLock()
_jobs: dict = {}


def _new_job(family_id: str, files_total: int) -> str:
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id,
            "family": family_id,
            "state": "downloading",
            "files_total": files_total,
            "files_done": 0,
            "files_failed": 0,
            "current_label": None,
            "current_bytes": 0,
            "current_total": 0,
            "bytes_done_total": 0,
            "error": None,
            "started_at": time.time(),
            "_cancel": False,
        }
    return job_id


def _update_job(job_id: str, **kwargs) -> None:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is not None:
            rec.update(kwargs)


def _job_view(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


# ─── Worker ───────────────────────────────────────────────────────────────

def _syn_shards_from_manifest(manifest_path: Path, dataset: str) -> list[tuple[str, str]]:
    """Parse a downloaded ``tar_train_list.txt`` into (sfile, local) queue
    entries for the dataset's shards. Lines are ``<sequence>/<nnnnnn>.tar``
    relative paths; anything absolute or path-escaping is refused."""
    entries: list[tuple[str, str]] = []
    try:
        lines = manifest_path.read_text(errors="replace").splitlines()
    except OSError:
        return entries
    for line in lines:
        rel = line.strip()
        if not rel or rel.startswith("/") or ".." in rel.split("/"):
            continue
        entries.append((f"training_webdataset/{dataset}/{rel}",
                        f"mammasyn/{dataset}/{rel}"))
    return entries



def _download_one_mpi(sfile: str, dest_path: Path, form_template: bytes,
                       job_id: str, label: str) -> str:
    """Download a single file via the MPI auth flow.
    Returns "ok", "skip", or "fail:<reason>"."""
    # Resume-like behaviour: if the destination already exists with non-
    # zero size and isn't an HTML error page, skip. Mirrors the .sh
    # mamma_is_valid_download.
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        try:
            with open(dest_path, "rb") as f:
                head = f.read(256)
            if not _is_html_error(head):
                return "skip"
        except OSError:
            pass

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    url = f"{_MPI_DOWNLOAD_URL}?domain=mamma&resume=1&sfile={urllib.parse.quote(f'{_REMOTE_ROOT}/{sfile}', safe='/')}"
    try:
        _check_url(url)
        # wget, not urllib: download.php serves the file to wget but returns
        # its HTML login page to urllib (see data_readiness._wget_post).
        # current_total stays 0 — wget streams without a pre-known size here.
        _update_job(job_id, current_label=label, current_bytes=0,
                    current_total=0)
        _wget_post(
            url, form_template, tmp,
            on_bytes=lambda n: _update_job(job_id, current_bytes=n),
        )
        os.replace(tmp, dest_path)
        return "ok"
    except Exception as exc:  # noqa: BLE001
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        return f"fail:{_safe_error(exc)}"


def _outside_data_reason(dest: Path) -> str:
    """Why ``dest`` (a path under data/) is refused: names the symlink on the
    way that leads out of data/, with what to do about it."""
    rel = Path(os.path.relpath(dest, _DATA_DIR))
    here = _DATA_DIR
    for part in rel.parts:
        here = here / part
        if here.is_symlink():
            return (f"data/{here.relative_to(_DATA_DIR)} is a symlink to {os.path.realpath(here)}, "
                    "and the downloader only writes inside data/. If the dataset is already "
                    "there, nothing needs downloading. Otherwise remove the link (the folder "
                    "it points to stays untouched) and start the download again.")
    return f"Refusing path outside data/: {rel}"


def _run_job(job_id: str, family: _Family, plan: list[tuple[str, str]],
             form_template: bytes) -> None:
    """Iterate the plan, downloading each file. Honour cancellation."""
    bytes_total = 0
    # The plan can GROW while running: for the MAMMA-account MammaSyn family
    # the initial plan holds only the per-dataset manifests, and each
    # downloaded tar_train_list.txt appends that dataset's shards.
    queue = list(plan)
    seen = {sfile for sfile, _ in queue}
    i = -1
    while i + 1 < len(queue):
        i += 1
        sfile, local_relpath = queue[i]
        with _jobs_lock:
            rec = _jobs.get(job_id)
            if rec is None or rec.get("_cancel"):
                _update_job(job_id, state="cancelled")
                logger.info("Job %s cancelled at %d/%d", job_id, i, len(queue))
                return
        dest = (_DATA_DIR / local_relpath).resolve()
        # Defence in depth: refuse paths that escape the data directory.
        if not str(dest).startswith(str(_DATA_DIR.resolve()) + os.sep) and \
           str(dest) != str(_DATA_DIR.resolve()):
            _update_job(job_id, error=_outside_data_reason(_DATA_DIR / local_relpath))
            _update_job(job_id, state="error")
            return
        label = f"[{i + 1}/{len(queue)}] {sfile}"
        result = _download_one_mpi(sfile, dest, form_template, job_id, label)
        if (family.id == "syn_mpi" and result in ("ok", "skip")
                and local_relpath.endswith("tar_train_list.txt")):
            dataset = Path(local_relpath).parent.name
            fresh = [e for e in _syn_shards_from_manifest(dest, dataset)
                     if e[0] not in seen]
            if fresh:
                queue.extend(fresh)
                seen.update(e[0] for e in fresh)
                _update_job(job_id, files_total=len(queue))
        if result == "ok":
            try:
                bytes_total += dest.stat().st_size
            except OSError:
                pass
            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec is not None:
                    rec["files_done"] = rec.get("files_done", 0) + 1
                    rec["bytes_done_total"] = bytes_total
        elif result == "skip":
            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec is not None:
                    rec["files_done"] = rec.get("files_done", 0) + 1
        else:
            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec is not None:
                    rec["files_failed"] = rec.get("files_failed", 0) + 1
                    # Surface the first failure's reason as the job error
                    # so the UI can show what's wrong; we keep going so
                    # one transient blip doesn't kill a 1000-file run.
                    if rec.get("error") is None:
                        rec["error"] = result.split(":", 1)[1]
    # Final state
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            return
        if rec.get("_cancel"):
            rec["state"] = "cancelled"
        elif rec.get("files_failed", 0) > 0 and rec.get("files_done", 0) == 0:
            rec["state"] = "error"
        else:
            rec["state"] = "done"
        rec["current_label"] = None
        rec["current_bytes"] = 0
        rec["current_total"] = 0
    logger.info("Job %s finished: state=%s", job_id, _jobs[job_id]["state"])


# ─── Hugging Face worker ────────────────────────────────────────────────────

def _hf_flat_dest(hf_path: str) -> Path:
    """Map a repo path ``MammaSyn-<Group>/<dataset>/<rel>`` to its flat home
    ``data/mammasyn/<dataset>/<rel>`` (the group prefix stripped)."""
    parts = hf_path.split("/")
    return _DATA_DIR / "mammasyn" / Path(*parts[1:])


def _download_one_hf(hf_path: str, token: Optional[str],
                     job_id: str, label: str) -> str:
    """Download one file from the HF repo and move it to its flat home under
    ``data/mammasyn/<dataset>/``. Returns "ok", "skip", or "fail:<reason>". The
    token is used only here and never logged."""
    dest = _hf_flat_dest(hf_path)
    # Defence in depth: refuse anything that escapes data/mammasyn/ (the repo
    # file list is trusted, but a stray ".." must never write outside).
    mamma_root = (_DATA_DIR / "mammasyn").resolve()
    if not str(dest.resolve()).startswith(str(mamma_root) + os.sep):
        return f"fail:{_outside_data_reason(dest)}"
    # Resume/skip: a real file already in place means a prior run got it.
    if dest.is_file() and dest.stat().st_size > 0:
        return "skip"
    _update_job(job_id, current_label=label, current_bytes=0, current_total=0)
    try:
        # Download to the staging dir (real file; hf keeps resume metadata
        # there), then move it into place. os.replace is an atomic rename on
        # the same filesystem (data/.mammasyn_hf and data/mammasyn share one).
        local_path = hf_hub_download(
            _HF_REPO, filename=hf_path, repo_type="dataset",
            local_dir=str(_HF_STAGING), token=token or None,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(local_path, dest)
        return "ok"
    except (GatedRepoError, RepositoryNotFoundError):
        return f"fail:{_hf_access_msg()}"
    except Exception as exc:  # noqa: BLE001
        return f"fail:{_safe_error(exc)}"


def _run_job_hf(job_id: str, family: _Family, plan: list[tuple[str, str]],
                token: Optional[str]) -> None:
    """HF analogue of :func:`_run_job` — identical job-dict bookkeeping so the
    frontend ProgressPanel is unchanged. ``token`` is passed positionally and
    never written to the job dict or any log line."""
    bytes_total = 0
    for i, (hf_path, _local_relpath) in enumerate(plan):
        with _jobs_lock:
            rec = _jobs.get(job_id)
            if rec is None or rec.get("_cancel"):
                _update_job(job_id, state="cancelled")
                logger.info("Job %s cancelled at %d/%d", job_id, i, len(plan))
                return
        label = f"[{i + 1}/{len(plan)}] {hf_path}"
        result = _download_one_hf(hf_path, token, job_id, label)
        if result in ("ok", "skip"):
            try:
                bytes_total += _hf_flat_dest(hf_path).stat().st_size
            except OSError:
                pass
            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec is not None:
                    rec["files_done"] = rec.get("files_done", 0) + 1
                    rec["bytes_done_total"] = bytes_total
        else:
            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec is not None:
                    rec["files_failed"] = rec.get("files_failed", 0) + 1
                    if rec.get("error") is None:
                        rec["error"] = result.split(":", 1)[1]
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            return
        if rec.get("_cancel"):
            rec["state"] = "cancelled"
        elif rec.get("files_failed", 0) > 0 and rec.get("files_done", 0) == 0:
            rec["state"] = "error"
        else:
            rec["state"] = "done"
        rec["current_label"] = None
        rec["current_bytes"] = 0
        rec["current_total"] = 0
    logger.info("Job %s finished: state=%s", job_id, _jobs[job_id]["state"])


# ─── Flask wiring ─────────────────────────────────────────────────────────

def register_routes(app: Flask) -> None:

    @app.get("/api/datasets/catalog")
    def _datasets_catalog():
        out = {"families": [_family_record(f) for f in FAMILIES.values()]}
        return jsonify(out)

    @app.get("/api/datasets/<family_id>/sequences")
    def _datasets_sequences(family_id):
        family = FAMILIES.get(family_id)
        if family is None:
            return jsonify({"error": "unknown family"}), 404
        return jsonify({"sequences": _list_family_sequences(family)})

    @app.post("/api/datasets/plan")
    def _datasets_plan():
        body = request.get_json(silent=True) or {}
        family_id = body.get("family") or ""
        family = FAMILIES.get(family_id)
        if family is None:
            return jsonify({"error": "unknown family"}), 404
        try:
            files = family.expand(body)
        except (GatedRepoError, RepositoryNotFoundError):
            return jsonify({"error": _hf_access_msg()}), 403
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"plan failed: {type(exc).__name__}"}), 400
        return jsonify({
            "family": family_id,
            "files_total": len(files),
            "preview": [{"sfile": s, "local": p} for (s, p) in files[:6]],
        })

    @app.post("/api/datasets/start")
    def _datasets_start():
        body = request.get_json(silent=True) or {}
        family_id = body.get("family") or ""
        family = FAMILIES.get(family_id)
        if family is None:
            return jsonify({"error": "unknown family"}), 404

        # ── Hugging Face family: token-based, no MAMMA username/password ──
        if family.source_kind == "hf":
            if not _HF_AVAILABLE:
                return jsonify({"error": "huggingface_hub is not installed in this environment."}), 400
            token = str(body.get("hf_token") or "") or get_token()
            if not token:
                return jsonify({"error": "Sign in with `hf auth login` or paste a token."}), 400
            # Fail fast on no-access rather than queueing a job that fails
            # file-by-file. Mirrors the MPI verify-before-start posture.
            try:
                auth_check(_HF_REPO, repo_type="dataset", token=token)
            except (GatedRepoError, RepositoryNotFoundError):
                return jsonify({"error": _hf_access_msg()}), 403
            except Exception as exc:  # noqa: BLE001
                return jsonify({"error": _safe_error(exc)}), 400
            try:
                files = family.expand(body)
            except (GatedRepoError, RepositoryNotFoundError):
                return jsonify({"error": _hf_access_msg()}), 403
            except Exception as exc:  # noqa: BLE001
                return jsonify({"error": f"plan failed: {type(exc).__name__}"}), 400
            if not files:
                return jsonify({"error": "selection produced an empty plan"}), 400
            logger.info(
                "Dataset download starting: family=%s files=%d (HF)",
                family_id, len(files),
            )
            job_id = _new_job(family_id, len(files))
            # Token passed positionally so it can't surface in a kwargs repr.
            threading.Thread(
                target=_run_job_hf, args=(job_id, family, files, token),
                daemon=True,
            ).start()
            del token
            return jsonify({"job_id": job_id, "files_total": len(files)})

        # ── MPI families: MAMMA-account username/password ──
        username = str(body.get("username") or "")
        password = str(body.get("password") or "")
        if not username or not password:
            return jsonify({"error": "username and password are required"}), 400
        try:
            files = family.expand(body)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"plan failed: {type(exc).__name__}"}), 400
        if not files:
            return jsonify({"error": "selection produced an empty plan"}), 400

        # Same credential-lifetime contract as data_readiness.py: build
        # the form body once, drop the local creds, hand the bytes to
        # the worker.
        form_body = urllib.parse.urlencode({
            "username": username,
            "password": password,
        }).encode("utf-8")
        del username, password
        logger.info(
            "Dataset download starting: family=%s files=%d",
            family_id, len(files),
        )

        job_id = _new_job(family_id, len(files))
        threading.Thread(
            target=_run_job, args=(job_id, family, files, form_body),
            daemon=True,
        ).start()
        return jsonify({"job_id": job_id, "files_total": len(files)})

    @app.post("/api/datasets/hf-status")
    def _datasets_hf_status():
        """Report Hugging Face auth state for the synthetic-training panel
        and for the model rows of the data panel.

        Resolves the pasted token (if any) or the cached `hf auth login` /
        HF_TOKEN, returns whether the user is logged in and whether they have
        access to the gated MammaSyn repo, or with ``asset`` to that data
        panel asset's model repo. The token is never echoed or logged."""
        body = request.get_json(silent=True) or {}
        repo, repo_type, denied = _HF_REPO, "dataset", _hf_access_msg()
        if body.get("asset"):
            asset = _find_asset(str(body["asset"]))
            # Only a gated model needs a sign-in; a public one has nothing to check.
            if (asset is None or not isinstance(asset.source, HFHubSource)
                    or not asset.source.gated):
                return jsonify({"logged_in": False, "detail": "Not a gated Hugging Face asset."}), 404
            repo, repo_type = asset.source.model_id, "model"
            denied = (f"This account has no access to {repo} yet. Request it at "
                      f"{asset.source.register_url} and wait for approval.")
        login = {"login_command": _hf_login_command()}
        if not _HF_AVAILABLE:
            return jsonify({"logged_in": False, "detail": "huggingface_hub not installed.", **login})
        token = str(body.get("hf_token") or "") or get_token()
        if not token:
            return jsonify({"logged_in": False, **login})
        try:
            who = HfApi().whoami(token=token)
            user = who.get("name") if isinstance(who, dict) else None
        except Exception as exc:  # noqa: BLE001
            return jsonify({"logged_in": False, "detail": _safe_error(exc), **login})
        out = {"logged_in": True, "user": user, **login}
        try:
            auth_check(repo, repo_type=repo_type, token=token)
            out["access"] = True
        except (GatedRepoError, RepositoryNotFoundError):
            out["access"] = False
            out["gated"] = True
            out["detail"] = denied
        except Exception as exc:  # noqa: BLE001
            out["access"] = False
            out["detail"] = _safe_error(exc)
        finally:
            del token
        return jsonify(out)

    @app.get("/api/datasets/job/<job_id>")
    def _datasets_job(job_id):
        with _jobs_lock:
            rec = _jobs.get(job_id)
        if rec is None:
            return jsonify({"error": "unknown job"}), 404
        return jsonify(_job_view(rec))

    @app.post("/api/datasets/job/<job_id>/cancel")
    def _datasets_cancel(job_id):
        with _jobs_lock:
            rec = _jobs.get(job_id)
            if rec is None:
                return jsonify({"error": "unknown job"}), 404
            rec["_cancel"] = True
        return jsonify({"ok": True})
