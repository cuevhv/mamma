"""Identity sync: synthetic five-camera rig (two people) with a known swap, the mask rewrite,
the lens models and the mode switch."""
import json
import os

import cv2
import numpy as np
import pytest

from core import identity_sync
from core.mask_archive import MaskArchiveReader, MaskArchiveWriter

W, H, F = 320, 240, 300.0
T, DS = 80, 4
N_CAMS, SWAP_CAM, SWAP_LO, SWAP_HI = 5, 2, 20, 59


# --------------------------------------------------------------------------
# synthetic rig
# --------------------------------------------------------------------------

def _lookat(eye, target):
    """World-to-camera (R, t) with z forward, x right, y down; world z-up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ eye


def _cylinder_points(radius=0.2, height=1.7, step=0.03):
    ax = np.arange(-radius, radius + 1e-9, step)
    xy = np.array([(x, y) for x in ax for y in ax if x * x + y * y <= radius ** 2])
    z = np.arange(0.0, height + 1e-9, step)
    return np.concatenate([np.c_[xy, np.full(len(xy), zz)] for zz in z])


def _centres(t):
    ang = 2 * np.pi * t / 400.0
    c = 0.7 * np.array([np.cos(ang), np.sin(ang)])
    return c, -c


def _render(cam, pts, t):
    """Both people's masks (uint8 0/255) at one frame, with occlusion."""
    depth = []
    for c in _centres(t):
        X = pts + np.array([c[0], c[1], 0.0])
        uv, z = cam.project(X)
        d = np.full((H, W), np.inf)
        ok = np.isfinite(uv).all(1) & (z > 0.1)
        u = np.round(uv[ok, 0]).astype(int)
        v = np.round(uv[ok, 1]).astype(int)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        np.minimum.at(d, (v[inside], u[inside]), z[ok][inside])
        depth.append(d)
    kernel = np.ones((5, 5), np.uint8)
    out = []
    for k in range(2):
        m = (np.isfinite(depth[k]) & (depth[k] < depth[1 - k])).astype(np.uint8) * 255
        out.append(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel))
    return out


@pytest.fixture(scope="module")
def rig():
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    cams = []
    for i in range(N_CAMS):
        a = 2 * np.pi * i / N_CAMS
        R, t = _lookat([4.0 * np.cos(a), 4.0 * np.sin(a), 1.5], [0.0, 0.0, 0.9])
        cams.append(identity_sync.RigCamera(f"cam{i:02d}", K, R, t, W, H))
    pts = _cylinder_points()
    return cams, [[_render(c, pts, t) for t in range(T)] for c in cams]  # [cam][t][pid-1]


def _to_camera_masks(frames):
    """Reduced-resolution masks exactly as ``load_camera_masks`` builds them."""
    gh, gw = round(H / DS), round(W / DS)
    planes = []
    for pair in frames:
        row = []
        for img in pair:
            small = cv2.resize((img > 127).astype(np.uint8) * 255, (gw, gh),
                               interpolation=cv2.INTER_AREA)
            row.append(np.flatnonzero(small >= identity_sync.MASK_COVER).astype(np.uint32))
        planes.append(row)
    return identity_sync.CameraMasks.from_planes((gh, gw), 2, planes)


def _write_rig(root, cams, per_cam, packed=True):
    for c, fm in zip(cams, per_cam):
        with MaskArchiveWriter(str(root / c.name / "masks"), packed=packed) as w:
            for t, pair in enumerate(fm):
                for k, img in enumerate(pair):
                    w.write(f"mask_{t:04d}_{k + 1:02d}.png", img)


def _cam_data(cams):
    out = {}
    for c in cams:
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = c.R, c.t
        out[c.name] = {"cam_int": c.K, "cam_ext": E, "cam_img_w": W, "cam_img_h": H}
    return out


def _compute(cams, per_cam):
    return identity_sync.compute(cams, [_to_camera_masks(fm) for fm in per_cam], T, log=lambda s: None)


def _with_swap(masks):
    return [[pair[::-1] if SWAP_LO <= t <= SWAP_HI else pair for t, pair in enumerate(fm)]
            if i == SWAP_CAM else fm for i, fm in enumerate(masks)]


# --------------------------------------------------------------------------
# decision
# --------------------------------------------------------------------------

def test_clean_rig_is_left_alone(rig):
    res = _compute(*rig)
    assert not res.skipped
    assert not res.states.any() and not res.dropped.any()


def test_swapped_camera_is_relabelled(rig):
    cams, masks = rig
    res = _compute(cams, _with_swap(masks))
    inner = np.arange(SWAP_LO + 2, SWAP_HI - 1)
    outer = np.r_[0:SWAP_LO - 2, SWAP_HI + 3:T]
    assert (res.states[SWAP_CAM, inner] != 0).all()
    assert not res.states[SWAP_CAM, outer].any()
    assert not np.delete(res.states, SWAP_CAM, axis=0).any()
    assert not res.dropped.any()


def test_rig_without_more_cameras_than_people_is_skipped(rig):
    cams, masks = rig
    res = _compute(cams[:2], masks[:2])
    assert res.skipped and not res.states.any()


# --------------------------------------------------------------------------
# mask rewrite
# --------------------------------------------------------------------------

def _dummy(seed):
    rng = np.random.default_rng(seed)
    return ((rng.random((24, 32)) > 0.5) * 255).astype(np.uint8)


def _write(d, packed, names):
    imgs = {n: _dummy(i) for i, n in enumerate(names)}
    with MaskArchiveWriter(str(d), packed=packed) as w:
        for n, img in imgs.items():
            w.write(n, img)
    return imgs


def _read_all(d):
    with MaskArchiveReader(str(d)) as r:
        return {n: r.read(n) for n in r.names()}


@pytest.mark.parametrize("packed", [True, False])
def test_rewrite_renames_and_drops(tmp_path, packed):
    d = tmp_path / "masks"
    orig = _write(d, packed, [f"mask_{f:04d}_{p:02d}.png" for f in range(3) for p in (1, 2)])
    # frame 1: ids exchanged; frame 2: original id 2 dropped (id 1 kept)
    renamed, removed = identity_sync.rewrite_mask_entries(str(d), {1: (1, 0)}, {(2, 1)})
    assert (renamed, removed) == (2, 1)
    got = _read_all(d)
    assert set(got) == set(orig) - {"mask_0002_02.png"}
    assert np.array_equal(got["mask_0001_01.png"], orig["mask_0001_02.png"])
    assert np.array_equal(got["mask_0001_02.png"], orig["mask_0001_01.png"])
    for n in ("mask_0000_01.png", "mask_0000_02.png", "mask_0002_01.png"):
        assert np.array_equal(got[n], orig[n])
    assert not [f for f in os.listdir(d) if "tmp" in f]


@pytest.mark.parametrize("packed", [True, False])
def test_rewrite_cycle_and_noop(tmp_path, packed):
    d = tmp_path / "masks"
    orig = _write(d, packed, [f"mask_0001_{k:02d}.png" for k in (1, 2, 3)])
    assert identity_sync.rewrite_mask_entries(str(d), {}) == (0, 0)
    assert identity_sync.rewrite_mask_entries(str(d), {99: (1, 0, 2)}) == (0, 0)
    assert _read_all(d).keys() == orig.keys()
    assert identity_sync.rewrite_mask_entries(str(d), {1: (1, 2, 0)}) == (3, 0)
    got = _read_all(d)
    assert np.array_equal(got["mask_0001_02.png"], orig["mask_0001_01.png"])
    assert np.array_equal(got["mask_0001_03.png"], orig["mask_0001_02.png"])
    assert np.array_equal(got["mask_0001_01.png"], orig["mask_0001_03.png"])


# --------------------------------------------------------------------------
# run_identity_sync
# --------------------------------------------------------------------------

def test_run_repairs_masks_once(tmp_path, rig):
    cams, masks = rig
    _write_rig(tmp_path, cams, _with_swap(masks))
    res = identity_sync.run_identity_sync(str(tmp_path), _cam_data(cams), log=lambda s: None)
    assert not res.skipped
    report = json.load(open(tmp_path / cams[SWAP_CAM].name / identity_sync.REPORT_NAME))
    assert report["relabeled"] and report["relabeled"][0]["new_ids"] == [2, 1]
    assert {c.name for c in cams if (tmp_path / c.name / identity_sync.REPORT_NAME).exists()} \
        == {cams[SWAP_CAM].name}
    with MaskArchiveReader(str(tmp_path / cams[SWAP_CAM].name / "masks")) as r:
        t = (SWAP_LO + SWAP_HI) // 2
        assert np.array_equal(r.read(f"mask_{t:04d}_01.png") > 127, masks[SWAP_CAM][t][0] > 127)
    summary = json.load(open(tmp_path / identity_sync.SUMMARY_NAME))
    assert list(summary["changed"]) == [cams[SWAP_CAM].name]
    again = identity_sync.run_identity_sync(str(tmp_path), _cam_data(cams), log=lambda s: None)
    assert again.skipped == "already applied to these masks"


@pytest.mark.parametrize("packed", [True, False])
def test_camera_tracked_again_is_repaired(tmp_path, rig, packed):
    """A camera tracked again with the same entry names (here: swapped again) is not taken for repaired."""
    cams, masks = rig
    swapped = _with_swap(masks)
    _write_rig(tmp_path, cams, swapped, packed=packed)
    identity_sync.run_identity_sync(str(tmp_path), _cam_data(cams), log=lambda s: None)
    cam = cams[SWAP_CAM].name
    for p in (tmp_path / cam / "masks").iterdir():
        p.unlink()
    _write_rig(tmp_path, [cams[SWAP_CAM]], [swapped[SWAP_CAM]], packed=packed)
    res = identity_sync.run_identity_sync(str(tmp_path), _cam_data(cams), log=lambda s: None)
    assert not res.skipped
    with MaskArchiveReader(str(tmp_path / cam / "masks")) as r:
        t = (SWAP_LO + SWAP_HI) // 2
        assert np.array_equal(r.read(f"mask_{t:04d}_01.png") > 127, masks[SWAP_CAM][t][0] > 127)


def test_too_many_people_skips_and_touches_nothing(tmp_path, rig):
    cams, masks = rig
    _write_rig(tmp_path, cams, masks)
    d = tmp_path / cams[0].name / "masks"
    items = _read_all(d)
    items["mask_0000_07.png"] = items["mask_0000_01.png"]   # more than MAX_SUBJECTS ids
    with MaskArchiveWriter(str(d)) as w:
        for n, img in items.items():
            w.write(n, img)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    res = identity_sync.run_identity_sync(str(tmp_path), _cam_data(cams), log=lambda s: None)
    assert res.skipped and "[1, 2, 7]" in res.skipped
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("value,n,min_n,expected", [
    ("auto", 4, 5, False),
    ("auto", 5, 5, True),
    (True, 4, 5, True),
    (True, 1, 5, False),
    ("true", 4, 5, True),
    ("false", 32, 5, False),
    (False, 32, 5, False),
])
def test_resolve_mode(value, n, min_n, expected):
    assert identity_sync.resolve_mode(value, n, min_n) is expected


# --------------------------------------------------------------------------
# lens models
# --------------------------------------------------------------------------

def _lens_points():
    rng = np.random.default_rng(1)
    return rng.uniform([-0.6, -0.4, 2.5], [0.6, 0.4, 4.0], (200, 3))


@pytest.mark.parametrize("undistort", [False, True])
def test_opencv_lens_matches_project_points(undistort):
    """Masks keep raw-frame geometry (SAM segments the raw frames, also with --undistort)."""
    K = np.array([[300.0, 0, 160], [0, 310.0, 120], [0, 0, 1]])
    dist = (-0.21, 0.05, 0.001, -0.002, 0.01)
    cam = identity_sync.camera_from_cam_data("c", {
        "cam_int": K, "cam_ext": np.eye(4), "cam_img_w": 320, "cam_img_h": 240,
        "distortion_model": "opencv_brown", "distortion_coeffs": np.array(dist), "_undistort": undistort})
    X = _lens_points()
    uv, _ = cam.project(X)
    ref, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, np.array(dist))
    ok = np.isfinite(uv).all(1)
    assert ok.mean() > 0.9
    assert np.abs(uv[ok] - ref.reshape(-1, 2)[ok]).max() < 1e-6


@pytest.mark.parametrize("phase", [1, 2])
def test_interrupted_loose_rename_is_recovered(tmp_path, monkeypatch, phase):
    """Killed while moving files aside: undone (masks as tracked); killed while moving them to their new
    names: finished (masks as repaired). No mask goes missing either way."""
    d = tmp_path / "masks"
    orig = _write(d, False, [f"mask_{f:04d}_{p:02d}.png" for f in range(3) for p in (1, 2)])
    perms = {f: (1, 0) for f in range(3)}
    swapped = {f"mask_{f:04d}_{3 - p:02d}.png": orig[f"mask_{f:04d}_{p:02d}.png"] for f in range(3) for p in (1, 2)}
    real, calls = os.replace, []
    # os.replace calls: 1 move list, 6 moves aside, 1 phase mark, 6 moves to the new names
    crash_at = 4 if phase == 1 else 11

    def replace(a, b):
        calls.append(a)
        if len(calls) == crash_at:
            raise KeyboardInterrupt
        real(a, b)

    monkeypatch.setattr(identity_sync.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        identity_sync.rewrite_mask_entries(str(d), perms)
    monkeypatch.setattr(identity_sync.os, "replace", real)
    assert len(identity_sync.list_mask_entries(str(d))) < 6          # masks missing until recovered
    assert identity_sync.finish_moves(str(d))
    got = _read_all(d)
    want = orig if phase == 1 else swapped
    assert got.keys() == want.keys() and all(np.array_equal(got[n], want[n]) for n in want)
    assert sorted(os.listdir(d)) == sorted(want)
    assert not identity_sync.finish_moves(str(d))
