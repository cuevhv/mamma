"""The check of a folder with existing masks (``/api/masks/check``).

    pytest gui/backend/tests/test_masks_check.py
"""
import io
import sys
import zipfile
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
for _p in (str(_BACKEND), str(_BACKEND.parents[1])):  # and the repo root, for ``inference``
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flask import Flask  # noqa: E402
from PIL import Image  # noqa: E402

import masks_check  # noqa: E402


def _png(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (8, 6), value).save(buf, "PNG")
    return buf.getvalue()


def _post(root: Path, seqs: list, cams: list) -> dict:
    app = Flask(__name__)
    masks_check.register_routes(app)
    res = app.test_client().post("/api/masks/check", json={"dir": str(root), "seqNames": seqs, "cameras": cams})
    assert res.status_code == 200
    return res.get_json()


def test_zip_and_loose_masks_are_found_and_gaps_are_named(tmp_path):
    zipped = tmp_path / "seqA" / "cam1" / "masks"
    zipped.mkdir(parents=True)
    with zipfile.ZipFile(zipped / "masks.zip", "w") as z:
        for frame in range(3):
            for person in (1, 2):
                z.writestr(f"mask_{frame:04d}_{person:02d}.png", _png(255))
    loose = tmp_path / "seqA" / "cam2" / "masks"
    loose.mkdir(parents=True)
    (loose / "mask_0000_01.png").write_bytes(_png(255))
    (loose / "notes.txt").write_text("not a mask")
    (tmp_path / "seqA" / "cam3" / "masks").mkdir(parents=True)  # a folder without masks

    out = _post(tmp_path, ["seqA", "seqB"], ["cam1", "cam2", "cam3"])
    assert out["exists"] is True
    a, b = out["sequences"]
    assert a == {"name": "seqA", "found": True, "missing": ["cam3"], "cameras": 2,
                 "people": 2, "frames": 3, "size": [8, 6], "maxValue": 255}
    assert b["found"] is False


def test_masks_with_values_0_and_1_are_reported(tmp_path):
    d = tmp_path / "seq" / "cam" / "masks"
    d.mkdir(parents=True)
    (d / "mask_0000_01.png").write_bytes(_png(1))
    seq = _post(tmp_path, ["seq"], [])["sequences"][0]  # no camera list: the folders that are there
    assert (seq["cameras"], seq["missing"], seq["maxValue"]) == (1, [], 1)


def test_a_folder_that_is_not_there(tmp_path):
    out = _post(tmp_path / "nope", ["seq"], ["cam"])
    assert out == {"dir": str(tmp_path / "nope"), "exists": False, "sequences": []}
