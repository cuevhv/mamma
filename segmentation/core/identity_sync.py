"""Identity sync (post-process): the post-tracking identity repair of ma_masks.

Repairs per-camera identity errors on calibrated rigs (a camera that swaps two
people at a contact, or names someone differently from the rest of the rig)
without a rig-wide label vote, so it works from a few cameras to a dense rig.

  Evidence  Per frame, the label-free visual hull (voxels every camera that sees
            them shows as foreground) is labelled by each camera with its own
            mask ids. ``Cov[c, k, c2, j]`` is the share of camera c's id-k cells
            whose ray crosses voxels camera c2 sees as its id j: which ids of two
            cameras are the same body, with no majority and no rig-wide name.
  Decode    Each camera in turn is decoded (Viterbi over its label permutations)
            against the ids the other cameras give to the same voxels, until
            nothing changes. The cameras then agree frame by frame; which side of
            a disagreement got renamed is still arbitrary.
  Attribute The changes are grouped into events. Across an event every camera's
            own tracker says "the body I called k before is the body I call k
            after"; a candidate truth that declares a camera swapped costs one
            unit, less that camera's own swap sign (masks crossing over, a mask
            lost or reduced to a fragment). All events are decided jointly with
            a weak prior for the tracked labels, and only the cameras declared
            swapped are relabelled.
  Check     Every renamed group of ids (a cycle of the permutation) of every
            relabelled stretch must be backed by clear evidence. A group that is
            not loses its masks for that stretch: a wrongly named mask harms
            ma_2d and ma_3d more than a missing one.

Design constraints:
  * Standalone: reads the mask files and the calibration in ``cam_data``,
    renames and deletes mask entries; never touches the tracker or its caches.
  * 2 to MAX_SUBJECTS people, and more cameras with masks than people (with as
    many bodies as views, ghost intersections are consistent in every camera
    and mislead the evidence); other runs are skipped.
  * CPU-only: masks are read at reduced resolution through a precomputed
    voxel-to-cell lookup, so the per-frame work scales with the foreground.
  * Applied once: a rerun on output it already repaired is skipped.

Enabled by ``masks.identity_repair`` (``auto`` = on with at least
``identity_repair_min_cameras`` calibrated cameras / ``true`` / ``false``).
Runs once per sequence after all cameras complete (in the finalize cell on a
camera fan-out). Writes ``identity_repair_report.json`` per changed camera and
``identity_repair_summary.json`` per sequence.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
import time
import warnings
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_dilation

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from capture.frame_source import _camera_from_cam_data  # noqa: E402
from capture.undistort import _radial_correction  # noqa: E402

DEFAULTS = dict(
    switch_cost=6.0,       # decode: cost of a permutation change (evidence is in [-1, 1] per mask and frame)
    max_passes=8,
    event_gap=15,          # frames without any change that separate two events
    event_slack=3.0,       # a change may move while its evidence loses less than this: that span joins the event
    cue_cross=0.9, cue_weak=0.5, cue_weak_frames=5, cue_pad=5, weak_share=0.25,     # per-camera swap signs
    cue_prior=0.3,         # undecided events: a camera whose masks are often weak is blamed first
    state_prior=0.0005,    # cost of one camera-frame whose output differs from the tracked label
    min_support=0.4,       # evidence per frame a renamed group needs with ONE other camera (falls with the
                           # square of the number of other cameras), else its masks are dropped for the stretch
    workers=1,             # processes for the evidence pass (the result does not depend on it)
)

SUMMARY_NAME = "identity_repair_summary.json"
REPORT_NAME = "identity_repair_report.json"
MOVES_NAME = ".identity_repair_moves.json"   # loose layout: renames in progress

MAX_SUBJECTS = 6    # the decode's state space is n!
DOWNSAMPLE = 8      # mask grid = image size / DOWNSAMPLE
IO_WORKERS = 8      # mask decode threads
MASK_COVER = 64     # a grid cell is foreground when >= 25% covered
NEAR_M = 0.2        # voxels closer than this to a camera are ignored
MIN_VIEWS = 3       # cameras that must see a voxel as foreground for it to carry evidence: two views cannot
                    # tell a body from a ghost intersection, nor who stands in front
TOL_FRAC = 0.25     # complete cameras (share of those viewing a voxel) allowed to see background there
FRONT_M = 0.5       # a body hides the hull voxels more than this far behind its first voxel on the ray
VIS_POOL = 4        # depth is compared on cells this many times larger (a 1/8 cell is thinner than a voxel)
COARSE_POOL = 8     # the coarse search reads the masks on cells this many times larger (any-pooling)
REACH_M = 8.0       # the search box reaches this far along every optical axis (or one rig diameter)
CORE_FRAC = 0.5     # the scene box holds the coarse cells this share of the cameras with masks see as foreground ...
CORE_PAD_M = 0.5    # ... grown by this
VOXEL_M = 0.05
FRAGMENT_SHARE = 0.1        # a mask below this share of the camera's largest mask is a fragment ...
INCOMPLETE_WEIGHT = 0.5     # ... and its camera-frame counts this much
CROSS_MEMORY = 10           # frames a mask's previous position is remembered for the cross-over sign

_MASK_NAME = re.compile(r"mask_(\d+)_(\d+)\.png$")


def resolve_mode(value, n_calibrated_cams: int, min_cameras: int) -> bool:
    """``masks.identity_repair``: ``auto`` needs ``min_cameras`` calibrated cameras, ``true`` two."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "auto":
            return n_calibrated_cams >= int(min_cameras)
        return v in {"1", "true", "yes", "on"} and n_calibrated_cams >= 2
    return bool(value) and n_calibrated_cams >= 2


# --------------------------------------------------------------------------
# cameras
# --------------------------------------------------------------------------

@dataclass
class RigCamera:
    """Calibrated camera; projects world points to raw mask pixels."""
    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    model: Optional[str] = None
    coeffs: Tuple[float, ...] = ()

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> pixels (N, 2) and depth (N,). Points whose
        pinhole projection falls far outside the image get NaN pixels, so a
        distortion polynomial can never fold them back inside."""
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = Xc[:, 0] / z
            yn = Xc[:, 1] / z
        K = self.K
        u0 = K[0, 0] * xn + K[0, 1] * yn + K[0, 2]
        v0 = K[1, 1] * yn + K[1, 2]
        far = ((u0 < -0.25 * self.width) | (u0 > 1.25 * self.width)
               | (v0 < -0.25 * self.height) | (v0 > 1.25 * self.height))
        if self.model in ("radtan", "opencv_brown"):
            c = list(self.coeffs) + [0.0] * 5
            k1, k2, p1, p2, k3 = c[:5]
            r2 = xn * xn + yn * yn
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
            yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
            u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
            v = K[1, 1] * yd + K[1, 2]
        elif self.model == "vicon_radial_2":
            u, v = _radial_correction(u0, v0, *[float(x) for x in self.coeffs[:5]])
        else:
            u, v = u0, v0
        uv = np.stack([u, v], 1)
        uv[far] = np.nan
        return uv, z


def camera_from_cam_data(name: str, cd: dict,
                         image_hw: Optional[Tuple[int, int]] = None) -> RigCamera:
    """Build a :class:`RigCamera` from a pipeline ``cam_data`` dict.

    Masks keep the geometry of the raw frames (SAM segments the raw frames, also
    with ``--undistort``), so the lens model applies whenever cam_data has one.
    """
    K = np.asarray(cd["cam_int"], dtype=np.float64).reshape(3, 3)
    E = np.asarray(cd["cam_ext"], dtype=np.float64)
    R, t = E[:3, :3], E[:3, 3]
    w = cd.get("cam_img_w")
    h = cd.get("cam_img_h")
    if w is None or h is None:
        if image_hw is None:
            raise ValueError(f"{name}: no image size in cam_data")
        h, w = image_hw
    model, coeffs = None, ()
    dist = _camera_from_cam_data(cd)
    if dist is not None:
        model, coeffs = dist.distortion_model, tuple(dist.distortion_coeffs)
    return RigCamera(name, K, R, t, int(np.asarray(w)), int(np.asarray(h)), model, coeffs)


# --------------------------------------------------------------------------
# masks (I/O layer)
# --------------------------------------------------------------------------

def list_mask_entries(mask_dir: str) -> List[Tuple[int, int, str]]:
    """``(frame, pid, name)`` for every mask entry (packed or loose)."""
    from core.mask_archive import MaskArchiveReader
    with MaskArchiveReader(mask_dir) as reader:
        names = reader.names()
    out = []
    for n in names:
        m = _MASK_NAME.match(n)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), n))
    return out


@dataclass
class CameraMasks:
    """Reduced-resolution masks of one camera, ids 1..n_ids.

    ``pix[off[n*t+k]:off[n*t+k+1]]`` are the flat grid cells of id ``k+1``
    at frame ``t``.
    """
    grid: Tuple[int, int]
    n_ids: int
    pix: np.ndarray
    off: np.ndarray

    @property
    def n_frames(self) -> int:
        return (len(self.off) - 1) // self.n_ids

    def plane(self, t: int, k: int) -> np.ndarray:
        if t >= self.n_frames:
            return self.pix[:0]
        i = self.n_ids * t + k
        return self.pix[self.off[i]:self.off[i + 1]]

    @classmethod
    def from_planes(cls, grid, n_ids: int, planes: Sequence[Sequence[np.ndarray]]) -> "CameraMasks":
        flat = [p for frame in planes for p in frame]
        off = np.zeros(len(flat) + 1, np.int64)
        off[1:] = np.cumsum([len(p) for p in flat])
        pix = (np.concatenate(flat).astype(np.uint32) if flat and off[-1]
               else np.zeros(0, np.uint32))
        return cls(tuple(grid), int(n_ids), pix, off)


def load_camera_masks(mask_dir: str, entries, n_frames: int, n_ids: int, downsample: int,
                      pool: ThreadPoolExecutor) -> Tuple[Optional[CameraMasks], Optional[Tuple[int, int]]]:
    """Decode ids 1..n_ids into reduced grids; returns the masks and the full
    image size (rows, cols). A packed archive is fetched with one sequential
    read (per-entry reads on a network share are latency-bound)."""
    from core.mask_archive import ARCHIVE_NAME, MaskArchiveReader
    wanted = [(f, p, n) for f, p, n in entries if 1 <= p <= n_ids and f < n_frames]
    shape = {}
    archive = os.path.join(mask_dir, ARCHIVE_NAME)
    blobs, reader = None, None
    if os.path.isfile(archive):
        import io
        with open(archive, "rb") as fh, zipfile.ZipFile(io.BytesIO(fh.read())) as z:
            blobs = {n: z.read(n) for _f, _p, n in wanted}
    else:
        reader = MaskArchiveReader(mask_dir)

    def decode(item):
        f, p, n = item
        img = (cv2.imdecode(np.frombuffer(blobs[n], np.uint8), cv2.IMREAD_GRAYSCALE)
               if blobs is not None else reader.read(n))
        if img is None:
            return f, p, None
        H, W = img.shape[:2]
        if shape.setdefault("hw", (H, W)) != (H, W):
            raise ValueError(f"{mask_dir}/{n}: mask is {H}x{W}, other masks of this camera are "
                             f"{shape['hw'][0]}x{shape['hw'][1]}")
        gh, gw = max(1, round(H / downsample)), max(1, round(W / downsample))
        small = cv2.resize((img > 127).astype(np.uint8) * 255, (gw, gh),
                           interpolation=cv2.INTER_AREA)
        return f, p, np.flatnonzero(small >= MASK_COVER).astype(np.uint32)

    try:
        decoded = list(pool.map(decode, wanted))
    finally:
        if reader is not None:
            reader.close()
    full = shape.get("hw")
    if full is None:
        return None, None
    grid = (max(1, round(full[0] / downsample)), max(1, round(full[1] / downsample)))
    empty = np.zeros(0, np.uint32)
    planes = [[empty] * n_ids for _ in range(n_frames)]
    for f, p, cells in decoded:
        if cells is not None:
            planes[f][p - 1] = cells
    return CameraMasks.from_planes(grid, n_ids, planes), full


def _frame_planes(masks: Sequence[CameraMasks], t: int):
    """Per camera, the masks of frame ``t`` in id order."""
    return [[m.plane(t, k) for k in range(m.n_ids)] for m in masks]


def _has_masks(planes) -> np.ndarray:
    return np.array([any(len(p) for p in pl) for pl in planes])


# --------------------------------------------------------------------------
# voxel lookup
# --------------------------------------------------------------------------

class VoxelIndex:
    """Voxel centres and their grid cell in every camera (static rig).

    ``idx[i, v]`` is the flat cell of voxel ``v`` in camera ``i`` (sentinel
    ``cells[i]`` when out of view). The inverse lookup (cell -> voxels) is a
    CSR per camera, so a mask's voxels are gathered from its cells directly.
    """

    def __init__(self, cams: Sequence[RigCamera], grids: Sequence[Tuple[int, int]],
                 V: np.ndarray, voxel_m: float, min_views: int = MIN_VIEWS):
        C = len(cams)
        self.voxel_m3 = float(voxel_m) ** 3
        idx = np.empty((C, len(V)), np.int64)
        for i, (cam, (gh, gw)) in enumerate(zip(cams, grids)):
            uv, z = cam.project(V)
            with np.errstate(invalid="ignore"):
                col = np.floor(uv[:, 0] * gw / cam.width)
                row = np.floor(uv[:, 1] * gh / cam.height)
                ok = (z > NEAR_M) & (col >= 0) & (col < gw) & (row >= 0) & (row < gh)
            idx[i] = np.where(ok, np.nan_to_num(row) * gw + np.nan_to_num(col), gh * gw)
        keep = ((idx < np.array([gh * gw for gh, gw in grids])[:, None]).sum(0)
                >= min_views)
        self.V = V[keep]
        self.idx = idx[:, keep].astype(np.int32)
        self.cells = np.array([gh * gw for gh, gw in grids], np.int64)
        self.n_views = (self.idx < self.cells[:, None]).sum(0)
        self.csr = []
        for i in range(C):
            pix = self.idx[i]
            vis = np.flatnonzero(pix < self.cells[i])
            order = vis[np.argsort(pix[vis], kind="stable")].astype(np.int32)
            cnt = np.bincount(pix[vis], minlength=int(self.cells[i]))
            self.csr.append((order, np.cumsum(cnt) - cnt, cnt))

    @property
    def n(self) -> int:
        return len(self.V)

    def voxels_of(self, i: int, cells: np.ndarray) -> np.ndarray:
        """Voxels projecting into ``cells`` of camera ``i``."""
        order, start, cnt = self.csr[i]
        lens = cnt[cells]
        total = int(lens.sum())
        if total == 0:
            return order[:0]
        ends = np.cumsum(lens)
        rep = np.repeat(start[cells] - ends + lens, lens) + np.arange(total)
        return order[rep]


def grid_points(lo: np.ndarray, hi: np.ndarray, step: float) -> np.ndarray:
    axes = [np.arange(a + step / 2, b, step) for a, b in zip(lo, hi)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


class ForegroundCounter:
    """Per voxel, the number of cameras whose masks cover it, carried from
    frame to frame: only the cells whose coverage changed are looked up (exact
    integer updates; a voxel lies in one cell per camera, so no update repeats
    a voxel)."""

    def __init__(self, index: VoxelIndex):
        self.index = index
        self.base = np.r_[0, np.cumsum(index.cells)]
        self.cover = np.zeros(self.base[-1], bool)
        self.fg = np.zeros(index.n, np.int32)

    def update(self, planes) -> np.ndarray:
        cover = np.zeros_like(self.cover)
        for i, pl in enumerate(planes):
            for cells in pl:
                cover[self.base[i] + cells] = True
        changed = np.flatnonzero(cover != self.cover)
        cut = np.searchsorted(changed, self.base)
        for i in range(len(planes)):
            d = changed[cut[i]:cut[i + 1]]
            if d.size:
                on = cover[d]
                self.fg[self.index.voxels_of(i, d[on] - self.base[i])] += 1
                self.fg[self.index.voxels_of(i, d[~on] - self.base[i])] -= 1
        self.cover = cover
        return self.fg


# --------------------------------------------------------------------------
# permutations
# --------------------------------------------------------------------------

def permutations(n: int) -> np.ndarray:
    """All permutations of n ids as rows, identity first."""
    return np.array(list(itertools.permutations(range(n))), np.int64)


def composition_table(perms: np.ndarray) -> np.ndarray:
    """``table[d, p]`` = index of the permutation q with q[k] = d[p[k]]
    (apply p, then d)."""
    index = {tuple(p): i for i, p in enumerate(perms.tolist())}
    S = len(perms)
    table = np.empty((S, S), np.int64)
    for d in range(S):
        for p in range(S):
            table[d, p] = index[tuple(perms[d][perms[p]].tolist())]
    return table


def permutation_scores(M: np.ndarray, perms: np.ndarray) -> np.ndarray:
    """(..., n, n) evidence -> (..., S) float32 score of every permutation."""
    n = perms.shape[1]
    picked = M[..., np.arange(n), perms]          # (..., S, n)
    total = picked[..., 0]
    for k in range(1, n):
        total = total + picked[..., k]
    return total.astype(np.float32)


def _state_segments(row: np.ndarray) -> List[Tuple[int, int, int]]:
    """Maximal runs of one non-zero permutation index: (start, end, index)."""
    out, t, T = [], 0, len(row)
    while t < T:
        if row[t]:
            s = t
            while t + 1 < T and row[t + 1] == row[s]:
                t += 1
            out.append((s, t, int(row[s])))
        t += 1
    return out


# --------------------------------------------------------------------------
# evidence: label-free hull and pairwise mask coverage
# --------------------------------------------------------------------------

class Hull:
    """Occupied voxels of one frame after another.

    Only COMPLETE cameras can declare a voxel empty: a camera holding fewer masks than there are ids may
    simply have lost that person, so its background proves nothing. A voxel is kept when at least
    MIN_VIEWS cameras see it as foreground, at most TOL_FRAC of the complete cameras viewing it see
    background, and it explains (best support, or nearly) a foreground ray of some camera: a ghost where
    a few cones cross loses on every one of its rays to the body the rig sees.

    Three counts per voxel are carried from frame to frame (exact integer updates): cameras seeing it as
    foreground, incomplete cameras seeing it as foreground, complete cameras viewing it."""

    def __init__(self, index):
        self.index = index
        self.counter = ForegroundCounter(index)          # all cameras
        self.counter_i = ForegroundCounter(index)        # incomplete cameras only (few: cheap to carry)
        self.seen = index.idx < index.cells[:, None]
        self.complete = np.zeros(len(index.cells), bool)
        self.nec = np.zeros(index.n, np.int16)              # complete cameras viewing each voxel
        self.slot = np.r_[0, np.cumsum(index.cells + 1)]    # per-camera cell offsets, out-of-view slot included
        self.best = np.zeros(self.slot[-1], np.int32)

    def frame(self, planes):
        """(voxels, their foreground counts, cameras with masks, cells (cameras with masks, voxels))."""
        index = self.index
        has = _has_masks(planes)
        fg = self.counter.update(planes)
        complete = np.array([all(len(p) for p in pl) for pl in planes])
        fgi = self.counter_i.update([[] if c else pl for pl, c in zip(planes, complete)])
        for i in np.flatnonzero(complete != self.complete):
            if complete[i]:
                self.nec += self.seen[i]
            else:
                self.nec -= self.seen[i]
        self.complete = complete
        hc = np.flatnonzero(has)
        cand = np.flatnonzero(fg >= MIN_VIEWS)
        nec = self.nec[cand]
        vox = cand[(nec - (fg[cand] - fgi[cand])) <= np.floor(TOL_FRAC * nec)]      # background votes of complete cameras
        if vox.size == 0:
            return vox, fg[vox], has, np.zeros((len(hc), 0), np.int32)
        f = fg[vox]
        cells = index.idx[np.ix_(hc, vox)]                               # (cameras with masks, voxels)
        sent = index.cells[hc, None]
        inview = cells < sent
        mine = self.counter.cover[self.counter.base[hc, None] + np.minimum(cells, sent - 1)] & inview
        g = self.slot[hc, None] + cells
        order = np.argsort(f, kind="stable")                             # ascending: the last write per cell is its maximum
        go = g[:, order]
        self.best[go] = f[order][None, :]
        b = self.best[g]
        keep = (mine & (f[None, :] >= b - np.floor(TOL_FRAC * b))).any(0)
        self.best[go] = 0
        return vox[keep], f[keep], has, cells[:, keep]


def _pooled(masks, t, f=COARSE_POOL):
    """Frame t's cells of every camera on a grid f times coarser: a superset of the foreground, so a
    coarse voxel is kept whenever any part of it could be occupied."""
    out = []
    for m in masks:
        gw = m.grid[1]
        gw2 = -(-gw // f)
        out.append([np.unique((m.plane(t, k) // gw // f) * gw2 + (m.plane(t, k) % gw) // f) for k in range(m.n_ids)])
    return out


def volume(cams, masks, n_frames, voxel_m=VOXEL_M, coarse_m=0.25, samples=400, pad_m=2.0):
    """Voxel lookup over the space the rig sees as occupied on sampled frames. A coarse search on pooled
    masks marks occupied coarse cells; the fine voxels are the children of those cells and of their
    neighbours, inside the box of the cells a good share of the rig agrees on (with up to 6 cameras that
    is every occupied cell). The search box holds the cameras and their optical axes, so a rig on one
    side of the scene works too. Returns (index, per-camera voxel depth) or None."""
    centres = np.array([c.centre for c in cams])
    reach = max(REACH_M, float(np.linalg.norm(centres.max(0) - centres.min(0))))
    pts = np.concatenate([centres, centres + reach * np.array([c.R[2] for c in cams])])
    lo = pts.min(0) - pad_m
    grids = [m.grid for m in masks]
    pooled = [(-(-g[0] // COARSE_POOL), -(-g[1] // COARSE_POOL)) for g in grids]
    coarse = VoxelIndex(cams, pooled, grid_points(lo, pts.max(0) + pad_m, coarse_m), coarse_m,
                           min_views=MIN_VIEWS)
    if coarse.n == 0:
        return None
    hit = np.zeros(coarse.n, bool)
    core = np.zeros(coarse.n, bool)
    hull = Hull(coarse)
    for t in np.unique(np.linspace(0, n_frames - 1, min(n_frames, samples)).astype(int)):
        vox, f, has = hull.frame(_pooled(masks, t))[:3]
        hit[vox] = True
        core[vox[f >= max(MIN_VIEWS, np.ceil(CORE_FRAC * has.sum()))]] = True
    if not hit.any():
        return None
    if core.any():
        # the scene is where a good share of the rig agrees; cone crossings far from it (few cameras, none
        # able to veto) explain only mask edges and are most of the volume on a large rig
        scene = coarse.V[core]
        pad = coarse_m / 2 + CORE_PAD_M
        hit &= ((coarse.V >= scene.min(0) - pad) & (coarse.V <= scene.max(0) + pad)).all(1)
    ijk = np.round((coarse.V[hit] - lo) / coarse_m - 0.5).astype(int)
    occ = np.zeros(ijk.max(0) + 3, bool)
    occ[tuple((ijk + 1).T)] = True
    cells = np.argwhere(binary_dilation(occ, np.ones((3, 3, 3), bool))) - 1
    k = int(round(coarse_m / voxel_m))
    sub = (np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * voxel_m
    V = (lo + cells[:, None, :] * coarse_m + sub[None]).reshape(-1, 3)
    index = VoxelIndex(cams, grids, V, voxel_m, min_views=MIN_VIEWS)
    depth = np.empty((len(cams), index.n), np.float32)
    for i, c in enumerate(cams):                               # per camera: no (cameras, voxels) float64 copy
        depth[i] = (index.V @ c.R.T + c.t)[:, 2]
    depth[index.idx >= index.cells[:, None]] = np.inf          # out of view: never the first voxel of a ray
    # per camera, the pooled cell of every cell (the out-of-view slot maps to pooled cell 0), one table for the rig
    index.slot = np.r_[0, np.cumsum(index.cells + 1)]
    pooled, base = np.zeros(index.slot[-1], np.int64), 0
    for i, (gh, gw) in enumerate(grids):
        c = np.arange(gh * gw)
        gw2 = -(-gw // VIS_POOL)
        pooled[index.slot[i]:index.slot[i] + gh * gw] = base + (c // gw // VIS_POOL) * gw2 + (c % gw) // VIS_POOL
        pooled[index.slot[i] + gh * gw] = base
        base += -(-gh // VIS_POOL) * gw2 + 1
    index.pooled, index.n_pooled = pooled, base
    return index, depth


_BIT_ID = np.zeros(256, np.int64)                      # byte with exactly one bit k set -> k + 1, else 0
_BIT_ID[1 << np.arange(8)] = 1 + np.arange(8)


def frame_coverage(index, vox, has, planes, n, depth, cells=None):
    """Cov (C*n, C*n) float32: the share of camera c's id-k cells whose ray crosses hull voxels that
    camera c2 sees as its id j and none that c2 sees as another id (a ray through two ids of a camera
    says nothing). Only the first body on the ray counts: voxels well behind the nearest one are hidden.
    A share of mask cells, not a volume: a far ghost intersection is large in voxels but explains only
    part of a mask. `cells`: (cameras with masks, voxels) cell of every voxel, when already gathered."""
    C = len(planes)
    hc = np.flatnonzero(has)
    H, V = len(hc), vox.size
    cov = np.zeros((C, n, C, n), np.float32)
    if H == 0 or V == 0:
        return cov.reshape(C * n, C * n)
    if cells is None:
        cells = index.idx[np.ix_(hc, vox)]
    slot = index.slot
    lab = np.zeros(slot[-1], np.uint8)                 # per cell: the single id covering it (bit k), else 0
    for i in hc:
        for k, ck in enumerate(planes[i]):
            lab[slot[i] + ck] |= np.uint8(1 << k)
    lab[(lab & (lab - 1)) != 0] = 0                    # cells claimed by two ids say nothing
    g = slot[hc, None] + cells
    bits = lab[g]                                      # (H, V): bit k = voxel lies on a ray of that camera's id k
    # visibility: voxels more than FRONT_M behind the first hull voxel of their (pooled) cell are hidden
    gcc = index.pooled[g]
    z = depth[np.ix_(hc, vox)]
    zmin = np.full(index.n_pooled, np.inf, np.float32)
    np.minimum.at(zmin, gcc.ravel(), z.ravel())
    own = (bits != 0) & (z <= zmin[gcc] + FRONT_M)
    # the ids of all cameras on each voxel, packed 8 cameras per word: one OR per group of voxels
    H8 = -(-H // 8) * 8
    packed = np.zeros((V, H8), np.uint8)
    packed[:, :H] = bits.T
    packed = packed.view(np.uint64)
    areas = np.array([[len(p) for p in planes[i]] for i in hc], np.int64)          # (H, n) mask cells
    for a, i in enumerate(hc):
        sel = np.flatnonzero(own[a])
        if sel.size == 0:
            continue
        order = sel[np.argsort(cells[a, sel], kind="stable")]
        cs = cells[a, order]
        start = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        crossed = np.bitwise_or.reduceat(packed[order], start, axis=0).view(np.uint8)[:, :H]    # (cells of i, cameras)
        code = _BIT_ID[crossed]                        # 1 + id when the ray crosses exactly one id of that camera
        k = _BIT_ID[bits[a, order[start]]] - 1         # id of each cell of camera i
        cnt = np.bincount(((k[:, None] * H + np.arange(H)) * (n + 1) + code).ravel(), minlength=n * H * (n + 1))
        cov[i][:, hc] = cnt.reshape(n, H, n + 1)[:, :, 1:] / np.maximum(areas[a], 1)[:, None, None]
    return cov.reshape(C * n, C * n)


_JOB = {}


def _frames(span):
    """Coverage of the frames [a, b): its own hull counters, so chunks are independent of each other."""
    a, b = span
    index, depth, masks, n = _JOB["index"], _JOB["depth"], _JOB["masks"], _JOB["n"]
    C = len(masks)
    out = np.zeros((b - a, C * n, C * n), np.float32)
    hull = Hull(index)
    for t in range(a, b):
        planes = _frame_planes(masks, t)
        vox, _f, has, cells = hull.frame(planes)
        if vox.size:
            out[t - a] = frame_coverage(index, vox, has, planes, n, depth, cells)
    return out


def geometry(cams, masks, n_frames, n, log=None, workers=1):
    """One pass over the frames on the ORIGINAL labels: cov (T, C, n, C, n) coverage shares and area
    (T, C, n) mask cells. `workers` > 1 splits the frames over forked processes (same result: every
    frame's hull depends on that frame only)."""
    C = len(cams)
    vol = volume(cams, masks, n_frames)
    cov = np.zeros((n_frames, C * n, C * n), np.float32)
    area = np.zeros((n_frames, C, n), np.float32)
    for i, m in enumerate(masks):
        sizes = np.diff(m.off).reshape(-1, m.n_ids)[:n_frames, :n]
        area[:len(sizes), i, :sizes.shape[1]] = sizes
    if vol is not None:
        _JOB.update(index=vol[0], depth=vol[1], masks=masks, n=n)
        if log:
            log(f"[identity_repair] {vol[0].n} voxels")
        workers = max(1, min(int(workers), n_frames // 20))
        cuts = np.linspace(0, n_frames, workers + 1).astype(int)
        spans = list(zip(cuts[:-1], cuts[1:]))
        try:
            if workers > 1:
                import multiprocessing
                with multiprocessing.get_context("fork").Pool(workers) as pool:
                    parts = pool.map(_frames, spans)
            else:
                parts = [_frames(spans[0])]
        finally:
            _JOB.clear()
        cov = np.concatenate(parts)
    return dict(cov=cov.reshape(n_frames, C, n, C, n), area=area)


def affinity(cov):
    """Symmetric (T, C, n, C, n): two ids are the same body only as far as EACH mask is explained by the other."""
    return np.minimum(cov, cov.transpose(0, 3, 4, 1, 2))


# --------------------------------------------------------------------------
# decision
# --------------------------------------------------------------------------

class Tables:
    def __init__(self, n):
        self.perms = permutations(n)
        self.comp = composition_table(self.perms)            # comp[d, p]: apply p, then d
        index = {tuple(p): i for i, p in enumerate(self.perms.tolist())}
        self.inv = np.array([index[tuple(np.argsort(p).tolist())] for p in self.perms])
        self.inv_perms = self.perms[self.inv]                   # inv_perms[s][j] = k with perms[s][k] == j


def camera_evidence(geo, A, st, tb, c):
    """(T, n, n) evidence of camera c on its ORIGINAL ids: entry (k, j) = how much better its id k matches
    identity j than the best other identity, as named by the other cameras under states st (mean over
    the cameras that hold a mask for that identity). Size-weighted."""
    T, C, n = geo["area"].shape
    oth = np.array([i for i in range(C) if i != c])
    if oth.size == 0:
        return np.zeros((T, n, n), np.float32)
    ids = tb.inv_perms[st[oth].T]                                   # (T, O, n): original id carrying identity j
    a = np.take_along_axis(A[:, c][:, :, oth, :], ids[:, None, :, :], axis=3)        # (T, n, O, n)
    have = np.take_along_axis(geo["area"][:, oth, :], ids, axis=2) > 0                # (T, O, n)
    num = (a * have[:, None]).sum(2)
    den = have.sum(1)[:, None, :]
    E = np.where(den > 0, num / np.maximum(den, 1), 0)
    alt = np.empty_like(E)
    for j in range(n):
        alt[:, :, j] = np.delete(E, j, axis=2).max(2) if n > 1 else 0
    area = geo["area"][:, c]
    big = np.maximum(area.max(1, keepdims=True), 1)
    M = (area / big)[:, :, None] * (E - alt)       # a fragment cannot outvote a body
    M[area.min(1) < FRAGMENT_SHARE * big[:, 0]] *= INCOMPLETE_WEIGHT
    return M.astype(np.float32)


def viterbi(sc, w):
    """sc (T, S) permutation scores (higher = better), w (T,) cost of changing permutation at frame t."""
    T, S = sc.shape
    out = np.zeros(T, np.int64)
    if T == 0:
        return out
    back = np.zeros((T, S), np.int32)
    idx = np.arange(S)
    acc = -sc[0].astype(np.float64)
    for t in range(1, T):
        b = int(acc.argmin())
        cross = acc[b] + w[t]
        back[t] = np.where(cross < acc, b, idx)
        acc = np.minimum(acc, cross) - sc[t]
    s = int(acc.argmin())
    for t in range(T - 1, -1, -1):
        out[t] = s
        s = back[t, s]
    return out


def relative_decode(geo, A, tb, cfg, log=None):
    """Returns the states (C, T) and, per camera, its permutation scores (T, S) under the final states."""
    T, C, n = geo["area"].shape
    st = np.zeros((C, T), np.int64)
    w = np.full(T, float(cfg["switch_cost"]))
    for p in range(int(cfg["max_passes"])):
        changed = 0
        for c in range(C):
            new = viterbi(permutation_scores(camera_evidence(geo, A, st, tb, c), tb.perms), w)
            changed += int((new != st[c]).sum())
            st[c] = new
        if log:
            log(f"[identity_repair] decode pass {p}: {changed} camera-frames changed")
        if not changed:
            break
    return st, [permutation_scores(camera_evidence(geo, A, st, tb, c), tb.perms) for c in range(C)]


def events(st, gap, score=None, slack=3.0):
    """Groups of permutation changes that belong to one decision: [(first frame, last frame)].
    Each change of a camera may sit anywhere its evidence barely cares (moving it costs less than
    `slack`): that span is where the tracker may really have swapped. Changes whose spans overlap, or
    lie less than `gap` frames apart, form one event. `score[c]` (T, S): permutation scores of camera c."""
    C, T = st.shape
    spans = []
    for c in range(C):
        for t in np.flatnonzero(st[c, 1:] != st[c, :-1]) + 1:
            lo = hi = int(t)
            if score is not None:
                p, q = st[c, t - 1], st[c, t]
                d = (score[c][:, q] - score[c][:, p]).astype(np.float64)      # gain of the new state per frame
                loss = 0.0
                while lo > 1 and st[c, lo - 2] == p:            # earlier: frames get q instead of p
                    loss -= d[lo - 1]
                    if loss > slack:
                        break
                    lo -= 1
                loss = 0.0
                while hi < T - 1 and st[c, hi + 1] == q:         # later: frames keep p instead of q
                    loss += d[hi]
                    if loss > slack:
                        break
                    hi += 1
            spans.append((lo, hi))
    if not spans:
        return []
    spans.sort()
    out = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def crossover(masks, n_frames):
    """Per camera (T, n, n) float32 X: X[t, k, j] = share of id k's cells at frame t that id j held at
    the previous frame it was present (within CROSS_MEMORY frames). A tracker that exchanges two ids
    shows X[t, k, j] > X[t, k, k]: the mask of k lands where j was. Needs no other camera."""
    out = []
    for m in masks:
        n = m.n_ids
        X = np.zeros((n_frames, n, n), np.float32)
        cells = int(m.grid[0] * m.grid[1])
        prev = np.zeros(cells, np.uint8)          # bit j: id j held the cell at its last present frame
        last = np.full(n, -10 ** 9)
        for t in range(min(n_frames, m.n_frames)):
            cur = [m.plane(t, k) for k in range(n)]
            for k in range(n):
                if len(cur[k]):
                    b = prev[cur[k]]
                    for j in range(n):
                        if t - last[j] <= CROSS_MEMORY:
                            X[t, k, j] = ((b >> j) & 1).mean()
            for k in range(n):
                if len(cur[k]):
                    prev &= np.uint8(~(1 << k) & 0xFF)
                    prev[cur[k]] |= np.uint8(1 << k)
                    last[k] = t
        out.append(X)
    return out


def swap_cue(X, weak, perm, a, b, cfg):
    """How plausible is it, from one camera's own masks, that it made the id change `perm` (the body
    with id j gets id perm[j]) inside [a, b]? Returns (strength in [0, 1], frame of the clearest sign).
    Signs: a cross-over (strong), or one of the moved ids missing or reduced to a fragment (weaker)."""
    pad = int(cfg["cue_pad"])
    lo, hi = max(1, a - pad), min(len(X), b + pad + 1)
    moved = [j for j in range(len(perm)) if perm[j] != j]
    if not moved or lo >= hi:
        return 0.0, a
    v = np.max([X[lo:hi, perm[j], j] - X[lo:hi, perm[j], perm[j]] for j in moved], 0)
    i = int(v.argmax())
    cross = float(np.clip(v[i], 0, 1)) * float(cfg["cue_cross"])
    w = weak[lo:hi][:, moved].any(1)
    lost = float(cfg["cue_weak"]) * min(1.0, w.sum() / float(cfg["cue_weak_frames"]))
    if cross >= lost:
        return cross, lo + i
    return lost, lo + int(np.flatnonzero(w)[-1]) if w.any() else a


def weak_masks(area, cfg):
    """(T, C, n) bool: id missing or below `weak_share` of its own running median area."""
    T = area.shape[0]
    med = np.zeros_like(area)
    for t0 in range(0, T, 30):
        w = area[max(0, t0 - 60):t0 + 90]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns: id never present
            med[t0:t0 + 30] = np.nanmedian(np.where(w > 0, w, np.nan), 0) if len(w) else 0
    return area < float(cfg["weak_share"]) * np.nan_to_num(med)


def attribute(st, tb, cfg, X, weak, score):
    """One decision per event, taken jointly for the whole sequence.

    Across an event, a candidate transport d of the consensus names declares some cameras swapped. Its
    cost: 1 per declared camera, minus that camera's own swap cue; half the cue of a camera whose clear
    cue it leaves unexplained. Between events, every camera-frame whose output differs from the tracked
    label costs `state_prior`: long stretches where the trackers agree with each other anchor the names,
    so one doubtful event cannot exchange the identities for the rest of the clip. The cheapest path over
    all events wins (Viterbi over the permutation applied to the consensus). Returns (states, decisions)."""
    C, T = st.shape
    comp, inv, perms = tb.comp, tb.inv, tb.perms
    S = len(perms)
    share = weak.any(2).mean(0)                     # share of frames with a weak mask, relative to the worst camera
    flaky = float(cfg["cue_prior"]) * share / max(float(share.max()), 1e-6)
    evs = events(st, int(cfg["event_gap"]), score, float(cfg["event_slack"]))
    recs = []
    for a, b in evs:
        s0, s1 = st[:, a - 1], st[:, min(b, T - 1)]
        tau = comp[s1, inv[s0]]                     # identity before -> identity after, per camera
        cost, when = {}, {}
        cands = sorted(set(tau.tolist()) | {0})
        cues = {}                                   # (d, c) -> (cue, frame) of the id change camera c made if d is the truth
        for d in cands:
            pi = comp[inv[s1], comp[d, s0]]
            for c in np.flatnonzero(pi):
                cues[d, c] = swap_cue(X[c], weak[:, c], perms[pi[c]], a, b, cfg)
        # in an embrace every camera shows swap signs: a sign counts only above what is usual in this event
        per_cam = [max([cues[d, c][0] for d in cands if (d, c) in cues] or [0.0]) for c in range(C)]
        usual = float(np.median(per_cam))
        for d in cands:
            pi = comp[inv[s1], comp[d, s0]]
            tot = 0.0
            for c in range(C):
                if pi[c]:
                    cue, t_c = cues[d, c]
                    tot += 1.0 - max(cue - usual, flaky[c], 0.0)
                    when[d, c] = t_c
                elif tau[c]:                        # this camera's own change is declared a renaming of the consensus:
                    tot += 0.5 * max(per_cam[c] - usual, 0.0)       # had it swapped instead, its sign would show
            cost[d] = tot
        recs.append(dict(start=a, end=b, tau=tau.tolist(), cost=cost, when=when, s0=s0, s1=s1))

    # stretches between events: frames [lo, hi); unary = state_prior * relabelled camera-frames under gauge G
    lam = float(cfg["state_prior"])
    bounds = [0] + [x for a, b in evs for x in (a, b + 1)] + [T]

    def unary(lo, hi):
        if hi <= lo:
            return np.zeros(S)
        cnt = np.bincount(st[:, lo:hi].ravel(), minlength=S)
        return lam * (cnt.sum() - cnt[inv])         # out = comp[G, s] is the tracked label only when s == inv[G]

    acc = unary(bounds[0], bounds[1])
    back = []
    for i, r in enumerate(recs):
        new = np.full(S, np.inf)
        arg = np.zeros((S, 2), np.int64)
        for d, cd in r["cost"].items():
            G2 = comp[np.arange(S), inv[d]]         # gauge after the event when the transport is d
            better = acc + cd < new[G2]
            new[G2[better]] = (acc + cd)[better]
            arg[G2[better], 0] = np.arange(S)[better]
            arg[G2[better], 1] = d
        back.append(arg)
        acc = new + unary(bounds[2 * i + 2], bounds[2 * i + 3])
    G = int(acc.argmin())
    path = []
    for arg in reversed(back):
        path.append((G, int(arg[G, 1])))
        G = int(arg[G, 0])
    path.reverse()                                  # per event: (gauge after, transport)
    out = comp[G, st]                               # gauge of the first stretch
    log = []
    for r, (G2, d) in zip(recs, path):
        a, b, s0, s1 = r["start"], r["end"], r["s0"], r["s1"]
        pi = comp[inv[s1], comp[d, s0]]
        order = sorted(r["cost"], key=lambda k: (r["cost"][k], k != 0))
        log.append(dict(start=a, end=b, transport=int(d), swapped=[int(c) for c in np.flatnonzero(pi)],
                        margin=round(r["cost"][order[1]] - r["cost"][order[0]], 3) if len(order) > 1 else None))
        before = comp[G, s0]
        first = {c: int(np.flatnonzero(st[c, a:b + 1] != st[c, a - 1:b])[0]) + a for c in range(C)
                 if (st[c, a:b + 1] != st[c, a - 1:b]).any()}           # first own change inside the event
        renamed = [first[c] for c in first if not pi[c]]                # cameras that only followed a renaming
        for c in range(C):
            out[c, b + 1:] = comp[G2, st[c, b + 1:]]
            if not pi[c]:                           # not swapped: holds its labels through the event
                out[c, a:b + 1] = before[c]
            elif c in first:                        # swapped, and the decode timed it: keep that timing
                out[c, a:first[c]] = before[c]
                out[c, first[c]:b + 1] = comp[G2, st[c, first[c]:b + 1]]
            else:                                   # swapped while the others were renamed: where they changed
                t_c = int(np.median(renamed)) if renamed else min(max(r["when"].get((d, c), a), a), b)
                out[c, a:t_c] = before[c]
                out[c, t_c:b + 1] = comp[G2, s1[c]]
        G = G2
    return out, log


def cycles(p):
    """Non-trivial cycles of a permutation, as lists of ids: the groups of ids a relabel renames together."""
    seen, out = set(), []
    for k in range(len(p)):
        if k in seen or p[k] == k:
            continue
        cyc, j = [], k
        while j not in seen:
            seen.add(j)
            cyc.append(j)
            j = int(p[j])
        out.append(cyc)
    return out


def check_groups(out, geo, A, tb, cfg):
    """Every renamed group of every relabelled stretch, each on its own evidence (a faint rename cannot
    ride on a clear one in the same camera, nor a clear one be refused with it). A group below the bar
    keeps its tracked names and loses its masks for that stretch. Returns the states, dropped (C, T, n)
    on the original ids, and the camera-frames changed."""
    C, T = out.shape
    n = tb.perms.shape[1]
    out = out.copy()
    dropped = np.zeros((C, T, n), bool)
    thr, changed = float(cfg["min_support"]) / max(1, C - 1) ** 2, 0      # one witness must be emphatic
    index = {tuple(p): i for i, p in enumerate(tb.perms.tolist())}
    for c in range(C):
        if not out[c].any():
            continue
        M = camera_evidence(geo, A, out, tb, c).astype(np.float64)
        cut = np.flatnonzero(np.diff(out[c])) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, T]):
            p = tb.perms[out[c, a]].copy()
            for cyc in cycles(p.copy()):
                if sum(M[a:b, k, p[k]] - M[a:b, k, k] for k in cyc).mean() < thr:
                    p[cyc] = cyc
                    dropped[c, a:b, cyc] = True
                    changed += b - a
            out[c, a:b] = index[tuple(p.tolist())]
    return out, dropped, changed


@dataclass
class IdentitySyncResult:
    cams: List[str] = field(default_factory=list)
    n_ids: int = 0
    perms: Optional[np.ndarray] = None        # (S, n) permutation table
    states: Optional[np.ndarray] = None       # (C, T) applied permutation indices: id k becomes perms[s][k]
    dropped: Optional[np.ndarray] = None      # (C, T, n) masks removed, on the original ids
    events: List[dict] = field(default_factory=list)
    checked_out: int = 0                      # camera-frames the support check changed
    skipped: str = ""


def compute(cams, masks, n_frames: int, cfg: Optional[dict] = None,
            log: Callable[[str], None] = print) -> IdentitySyncResult:
    """Pure decision step: per-camera relabels and dropped masks for an in-memory rig."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    n = masks[0].n_ids
    tb = Tables(n)
    C = len(cams)
    res = IdentitySyncResult(cams=[c.name for c in cams], n_ids=n, perms=tb.perms,
                             states=np.zeros((C, n_frames), np.int64),
                             dropped=np.zeros((C, n_frames, n), bool))
    if C <= n:
        res.skipped = f"{C} cameras for {n} people: the rig needs more cameras than people"
        return res
    geo = geometry(cams, masks, n_frames, n, log=log, workers=cfg["workers"])
    A = affinity(geo["cov"])
    relative, score = relative_decode(geo, A, tb, cfg, log)
    attributed, res.events = attribute(relative, tb, cfg, crossover(masks, n_frames),
                                       weak_masks(geo["area"], cfg), score)
    res.states, res.dropped, res.checked_out = check_groups(attributed, geo, A, tb, cfg)
    return res


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def rewrite_mask_entries(mask_dir: str, frame_perms: Dict[int, Tuple[int, ...]],
                         drops: Set[Tuple[int, int]] = frozenset()) -> Tuple[int, int]:
    """Relabel by a per-frame permutation (0-based: id k becomes ``perm[k]``)
    and delete the masks in ``drops`` ((frame, original id 0-based)).
    Returns (entries renamed, entries removed).

    Packed layout: one pass into a temp archive, then atomically swapped in.
    Loose layout: deletes, then a two-phase rename so renames never collide,
    recoverable by :func:`finish_moves`.
    """
    def target(f, p):
        perm = frame_perms.get(f)
        if perm is None or not 1 <= p <= len(perm) or perm[p - 1] == p - 1:
            return None
        return f"mask_{f:04d}_{perm[p - 1] + 1:02d}.png"

    archive = os.path.join(mask_dir, "masks.zip")
    renamed = removed = 0
    if not os.path.isfile(archive):
        moves = []
        for f, p, n in list_mask_entries(mask_dir):
            src = os.path.join(mask_dir, n)
            new = target(f, p)
            if (f, p - 1) in drops:
                os.remove(src)
                removed += 1
            elif new is not None:
                moves.append((src, os.path.join(mask_dir, new)))
        if moves:
            # Move list first, so a run killed between the two phases can be undone or finished (finish_moves).
            journal = os.path.join(mask_dir, MOVES_NAME)
            with open(journal + ".tmp", "w") as fh:
                json.dump([[os.path.basename(a), os.path.basename(b)] for a, b in moves], fh)
            os.replace(journal + ".tmp", journal)
            for src, _ in moves:
                os.replace(src, src + ".repair_tmp")
            os.replace(journal, journal + ".phase2")
            for src, dst in moves:
                os.replace(src + ".repair_tmp", dst)
            os.remove(journal + ".phase2")
        return len(moves), removed
    tmp = f"{archive}.tmp.{os.getpid()}"
    with zipfile.ZipFile(archive, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            name = info.filename
            m = _MASK_NAME.match(name)
            if m:
                f, p = int(m.group(1)), int(m.group(2))
                if (f, p - 1) in drops:
                    removed += 1
                    continue
                new = target(f, p)
                if new is not None:
                    name = new
                    renamed += 1
            zout.writestr(name, zin.read(info.filename))
    os.replace(tmp, archive)
    return renamed, removed


def finish_moves(mask_dir: str) -> bool:
    """Recover a loose-layout rename that was interrupted: killed while moving files aside, undo (the masks
    are as tracked again); killed while moving them to their new names, finish. True when it acted."""
    journal = os.path.join(mask_dir, MOVES_NAME)
    for path, forward in ((journal + ".phase2", True), (journal, False)):
        if os.path.isfile(path):
            with open(path) as fh:
                moves = json.load(fh)
            for src, dst in moves:
                tmp = os.path.join(mask_dir, src + ".repair_tmp")
                if os.path.isfile(tmp):
                    os.replace(tmp, os.path.join(mask_dir, dst if forward else src))
            os.remove(path)
            return True
    return False


def _fingerprint(mask_dir: str) -> str:
    """Names and content of a camera's mask entries (zip CRCs, or the CRC of each loose PNG): a camera
    tracked again under the same entry names no longer matches the repaired one."""
    archive = os.path.join(mask_dir, "masks.zip")
    if os.path.isfile(archive):
        with zipfile.ZipFile(archive) as z:
            items = sorted((i.filename, i.CRC) for i in z.infolist() if _MASK_NAME.match(i.filename))
    else:
        items = []
        for _f, _p, n in sorted(list_mask_entries(mask_dir), key=lambda e: e[2]):
            with open(os.path.join(mask_dir, n), "rb") as fh:
                items.append((n, zlib.crc32(fh.read())))
    return hashlib.sha256(repr(items).encode()).hexdigest()


def _runs(mask: np.ndarray) -> List[List[int]]:
    """[[start, end]] of the True runs of a 1-D bool array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [[int(a), int(b) - 1] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def run_identity_sync(seq_out_dir: str, cam_data_by_name: Dict[str, dict],
                      log: Callable[[str], None] = print) -> IdentitySyncResult:
    """Load the rig's masks, decide, rename and delete mask entries, and write
    the reports. Safe no-op outside 2 to MAX_SUBJECTS people, with too few
    cameras, or on masks this step already repaired."""
    names = sorted(c for c in cam_data_by_name
                   if os.path.isdir(os.path.join(seq_out_dir, c, "masks")))
    for c in names:
        if finish_moves(os.path.join(seq_out_dir, c, "masks")):
            log(f"[identity_repair] {c}: recovered mask renames of an interrupted run.")
    entries = {c: list_mask_entries(os.path.join(seq_out_dir, c, "masks")) for c in names}
    entries = {c: e for c, e in entries.items() if e}
    pids = sorted({pid for e in entries.values() for _f, pid, _n in e})
    res = IdentitySyncResult(cams=sorted(entries))
    n_ids = max(pids) if pids else 0
    summary_path = os.path.join(seq_out_dir, SUMMARY_NAME)
    if len(pids) < 2 or n_ids > MAX_SUBJECTS:
        res.skipped = f"mask ids {pids}: identity repair needs 2 to {MAX_SUBJECTS} people"
    elif len(entries) <= n_ids:
        res.skipped = f"{len(entries)} camera(s) with masks for {n_ids} people"
    elif os.path.isfile(summary_path):
        try:
            with open(summary_path) as fh:
                done = json.load(fh).get("fingerprints", {})
        except (OSError, ValueError):
            done = {}
        if done and done == {c: _fingerprint(os.path.join(seq_out_dir, c, "masks")) for c in entries}:
            res.skipped = "already applied to these masks"
    if res.skipped:
        log(f"[identity_repair] skipped: {res.skipped}.")
        return res
    t0 = time.time()
    n_frames = 1 + max(f for e in entries.values() for f, _p, _n in e)
    cams, masks = [], []
    workers = max(1, min(IO_WORKERS, len(os.sched_getaffinity(0))))
    with ThreadPoolExecutor(workers) as pool:
        for c in res.cams:
            m, full = load_camera_masks(os.path.join(seq_out_dir, c, "masks"), entries[c], n_frames,
                                           n_ids, DOWNSAMPLE, pool)
            if m is None:
                continue
            cams.append(camera_from_cam_data(c, cam_data_by_name[c], full))
            masks.append(m)
    log(f"[identity_repair] {len(cams)} camera(s), {n_frames} frame(s), {n_ids} people loaded "
        f"in {time.time() - t0:.0f}s.")
    if len(cams) <= n_ids:
        res.skipped = f"{len(cams)} camera(s) with decodable masks for {n_ids} people"
        log(f"[identity_repair] skipped: {res.skipped}.")
        return res
    res = compute(cams, masks, n_frames, log=log)
    if res.skipped:
        log(f"[identity_repair] skipped: {res.skipped}.")
        return res

    changed = {}
    for i, c in enumerate(res.cams):
        segs = _state_segments(res.states[i])
        drops = {(int(t), int(k)) for t, k in zip(*np.nonzero(res.dropped[i]))}
        if not segs and not drops:
            continue
        frame_perms = {f: tuple(int(x) for x in res.perms[s]) for a, b, s in segs for f in range(a, b + 1)}
        mask_dir = os.path.join(seq_out_dir, c, "masks")
        renamed, removed = rewrite_mask_entries(mask_dir, frame_perms, drops)
        changed[c] = {"relabeled": [{"start": a, "end": b, "new_ids": [int(x) + 1 for x in res.perms[s]]}
                                    for a, b, s in segs],
                      "dropped": [{"id": k + 1, "frames": _runs(res.dropped[i][:, k])}
                                  for k in range(res.n_ids) if res.dropped[i][:, k].any()]}
        with open(os.path.join(seq_out_dir, c, REPORT_NAME), "w") as fh:
            json.dump(changed[c], fh, indent=2)
        log(f"[identity_repair] {c}: relabeled {len(frame_perms)} frame(s) in {len(segs)} segment(s), "
            f"{renamed} file(s) renamed, {removed} mask(s) removed.")
    summary = {
        "cameras": res.cams, "frames": n_frames, "people": res.n_ids, "events": res.events,
        "changed": changed, "seconds": round(time.time() - t0, 1),
        "fingerprints": {c: _fingerprint(os.path.join(seq_out_dir, c, "masks"))
                         for c in entries},
    }
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    log(f"[identity_repair] {len(changed)} of {len(res.cams)} camera(s) changed "
        f"({time.time() - t0:.0f}s).")
    return res
