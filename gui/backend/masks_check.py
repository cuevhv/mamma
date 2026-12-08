"""Check of a folder with existing masks before a run reads it (``/api/masks/check``).

A run that skips ma_masks points ma_2d at masks made earlier
(``ma_2d.ma_masks_dir``). ma_2d reads ``<folder>/<sequence>/<camera>/masks/``:
a ``masks.zip`` or loose ``mask_<frame>_<person>.png`` files (see
landmarks/utils/mask_archive.py). The new-task form calls this route to show,
per sequence, whether that layout is there.
"""
from __future__ import annotations

import io
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, request

from inference.steps.base import StepBuilder

_MASK_NAME = re.compile(r"mask_(\d+)_(\d+)\.png$")


def _mask_names(mask_dir: str) -> list:
    """Mask names of one camera. A zip wins over loose files, as in the reader."""
    archive = os.path.join(mask_dir, "masks.zip")
    try:
        if os.path.isfile(archive):
            with zipfile.ZipFile(archive) as z:
                return sorted(n for n in z.namelist() if _MASK_NAME.match(n))
        return sorted(n for n in os.listdir(mask_dir) if _MASK_NAME.match(n))
    except (OSError, zipfile.BadZipFile):
        return []


def _read_mask(mask_dir: str, name: str):
    """(width, height, largest pixel value) of one mask, or None when it cannot be read."""
    from PIL import Image  # deferred: only this check decodes a picture

    archive = os.path.join(mask_dir, "masks.zip")
    try:
        if os.path.isfile(archive):
            with zipfile.ZipFile(archive) as z:
                data = z.read(name)
        else:
            with open(os.path.join(mask_dir, name), "rb") as f:
                data = f.read()
        img = Image.open(io.BytesIO(data)).convert("L")
        return img.width, img.height, img.getextrema()[1]
    except (OSError, KeyError, SyntaxError, ValueError, zipfile.BadZipFile):
        return None


def check_sequence(root: str, seq: str, cameras: list) -> dict:
    """What ma_2d would find for one sequence under ``root``.

    ``cameras`` empty means every camera folder of the sequence. ``people`` is
    the largest person number and ``frames`` the largest frame number plus one.
    ``size`` and ``maxValue`` describe one sample mask.
    """
    seq_dir = os.path.join(root, seq)
    out = {"name": seq, "found": os.path.isdir(seq_dir), "missing": [], "cameras": 0,
           "people": 0, "frames": 0, "size": None, "maxValue": None}
    if not out["found"]:
        return out
    try:
        cams = cameras or sorted(d for d in os.listdir(seq_dir) if os.path.isdir(os.path.join(seq_dir, d, "masks")))
    except OSError:
        cams = []
    for cam in cams:
        mask_dir = os.path.join(seq_dir, cam, "masks")
        names = _mask_names(mask_dir)
        if not names:
            out["missing"].append(cam)
            continue
        ids = [_MASK_NAME.match(n).groups() for n in names]
        out["cameras"] += 1
        out["people"] = max(out["people"], max(int(p) for _, p in ids))
        out["frames"] = max(out["frames"], max(int(f) for f, _ in ids) + 1)
        if out["size"] is None:
            sample = _read_mask(mask_dir, names[len(names) // 2])
            if sample:
                out["size"], out["maxValue"] = [sample[0], sample[1]], sample[2]
    return out


def register_routes(app: Flask) -> None:
    """Install the mask-folder check route on the given Flask app."""

    @app.post("/api/masks/check")
    def _check():  # noqa: D401
        data = request.get_json(silent=True) or {}
        raw = str(data.get("dir") or "").strip()
        if not raw:
            return jsonify({"error": "dir is required"}), 400
        # Resolved like the ma_2d step builder does, so this reads the folder the run will read.
        root = StepBuilder._anchor(StepBuilder._expand(raw))
        seqs = [str(s) for s in data.get("seqNames") or []]
        cams = [str(c) for c in data.get("cameras") or []]
        exists = os.path.isdir(root)
        sequences = []
        if exists:
            with ThreadPoolExecutor(8) as pool:  # a network share answers slowly: one sequence per thread
                sequences = list(pool.map(lambda s: check_sequence(root, s, cams), seqs))
        return jsonify({"dir": root, "exists": exists, "sequences": sequences})
