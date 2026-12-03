"""
Training-free lumen box proposals (detection + IoU tracking) for the
bronchoscopy bounding box task, adapted from the lumen scripts (lumen_core.py,
detect_roi.py, preview_boxes.py). With min_children=1, min_track_len=1,
handoff=False, track_cover=0 and child_motion=False it gives the same boxes
and box_ids as lumen_annotate.py.

Per frame: K-means on intensity inside the scope image, the darkest cluster
split into blobs gives the main (level-1) boxes; optionally K-means again
inside each blob gives nested (level-2) boxes. An IoU tracker with Hungarian
matching links boxes over frames. Additions for the web tool:

  - nested boxes are kept only when a parent has >= min_children of them;
    with fewer, a child may only continue an existing nested track, for at
    most lone_child frames since it last had a sibling (one of two openings
    briefly hidden)
  - tracks are handed over between the levels when an opening goes from
    nested to main box and back (handoff, handback), nested tracks move
    with their parent before matching (child_motion), and main boxes that
    grow or shrink a lot keep their track (track_cover)
  - main boxes on tracks shorter than min_track_len frames are dropped as
    noise (see Runner.process for chunk edges)
  - the tracker state is JSON, so the browser can send it back with the next
    chunk and the tracks continue across requests

box_id is only unique within one run; identify a track by (run_id, box_id).
"""

import hashlib
import logging
import os
import secrets
import time
from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from common.metaimage import MetaImage

logger = logging.getLogger(__name__)

L1_COLOR, L2_COLOR = "#ff9900", "#30e0e0"

BLACK_THRESHOLD = 15     # pixel brightness below this = black (ROI detection)
BLACK_FRAC = 0.05        # row/col is "black" if < this fraction is bright
N_SAMPLES = 15           # frames sampled over the video for ROI + scope mask


class LumenError(Exception):
    pass


class Cancelled(Exception):
    """A newer load of the same page replaced this one (see Runner.process should_stop).
    Not a LumenError, so it is not taken for an unreadable frame."""


# ── parameters ────────────────────────────────────────────────────────────────

@dataclass
class Params:
    # level 1
    k: int = 5                  # K-means clusters on the whole scope image
    min_area: float = 0.02      # min blob area, fraction of the scope image
    max_area: float = 1.0       # max blob area, fraction of the scope image
    blur: float = 0.0           # Gaussian sigma before clustering, px
    open: int = 0               # morphological opening on the dark mask
    erode: int = 5              # shrink the scope mask by this many px
    # level 2
    levels: int = 1             # 1 = level 1 only, 2 = level 1 + children
    k2: int = 3                 # K-means clusters inside each level-1 blob
    min_gap: float = 15.0       # darkest sub-centre this much below the next
    child_min: float = 0.03     # min child area, fraction of its parent blob
    child_max: float = 0.7      # max child area, fraction of its parent blob
    min_children: int = 2       # keep a parent's children only if it has this many ...
    lone_child: int = 5         # ... or, with fewer, a child may continue a nested track
                                # for this many frames since it last had a sibling (0 = off)
    open2: int = 0              # opening on the child mask
    # tracking
    track: bool = True
    track_iou: float = 0.3      # min IoU to continue a level-1 track
    track_iou2: float = None    # same for level 2 (None = track_iou)
    max_lost: int = 5           # frames a track survives without a match
    min_track_len: int = 2      # with tracking: drop main boxes whose track is in fewer frames
    handoff: bool = True        # a nested box that becomes a main box keeps its track
    handoff_cover: float = 0.5  # ... if at least this much of it lies inside the new main box
    handback: bool = True       # ... and gets it back when it is nested again (same cover)
    child_motion: bool = True   # nested tracks move with their parent box before matching
    track_cover: float = 0.6    # main boxes: continue a track IoU missed if this much of the
                                # smaller box lies inside the other (0 = off) ...
    track_max_ratio: float = 3.0  # ... and the areas differ at most this factor

    @property
    def iou2(self):
        return self.track_iou if self.track_iou2 is None else self.track_iou2


# Fields the UI may set, with (type, min, max). Everything else stays default.
PARAM_LIMITS = {
    "levels": (int, 1, 2),
    "min_area": (float, 0.001, 1.0),     # smaller: every speck of noise is a box
    "min_gap": (float, 0.0, 255.0),
    "child_min": (float, 0.0, 1.0),
    "child_max": (float, 0.0, 1.0),
    "min_children": (int, 1, 20),
    "lone_child": (int, 0, 20),
    "track": (bool, None, None),
    "track_iou": (float, 0.05, 1.0),    # 0 would link boxes that do not overlap at all
    "track_iou2": (float, 0.05, 1.0),
    "handoff": (bool, None, None),
    "handback": (bool, None, None),
    "child_motion": (bool, None, None),
    "track_cover": (float, 0.0, 1.0),
    # max_lost and min_track_len together set the look-ahead past each chunk,
    # (min_track_len - 1) * (max_lost + 1) frames: at most 44 with these limits.
    "max_lost": (int, 0, 10),
    "min_track_len": (int, 1, 5),
}


def params_from_dict(d):
    """Params from untrusted input: only known fields, type-checked, in range."""
    kw = {}
    for name, (typ, lo, hi) in PARAM_LIMITS.items():
        if name not in d or d[name] is None or d[name] == "":
            continue
        v = d[name]
        try:
            if typ is bool:
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on")
            else:
                v = typ(v)
        except (TypeError, ValueError):
            raise LumenError(f"Invalid value for {name}: {d[name]!r}")
        if lo is not None and not (lo <= v <= hi):
            raise LumenError(f"{name} must be between {lo} and {hi}")
        kw[name] = v
    return Params(**kw)


# ── frames ────────────────────────────────────────────────────────────────────

def read_mhd(path):
    """(H, W, C) uint8 array of an 8-bit .mhd frame, read with common.metaimage."""
    name = os.path.basename(path)
    try:
        image = MetaImage(filename=path)
    except Exception as e:      # MetaImage raises plain Exception and parse errors
        raise LumenError(f"Could not read {name}: {e}")
    # a header without ElementType gives a KeyError: still a bad frame to skip
    etype = image.attributes.get("ElementType")
    if etype != "MET_UCHAR":
        raise LumenError(f"{name}: unsupported pixel type {etype} (only 8-bit frames)")
    try:
        img = image.get_pixel_data()
    except Exception as e:
        raise LumenError(f"Could not read {name}: {e}")
    return img if img.ndim == 3 else img[..., None]


def sequence_frames(image_sequence):
    """{frame_nr: .mhd path} for every frame of the ImageSequence."""
    fmt = image_sequence.format
    if not fmt.lower().endswith(".mhd"):
        raise LumenError("Box suggestions only support .mhd image sequences")
    start = image_sequence.start_frame_nr
    return {f: fmt.replace("#", str(f))
            for f in range(start, start + image_sequence.nr_of_frames)}


def crop(img, roi):
    return img[roi["top"]:roi["bottom"] + 1, roi["left"]:roi["right"] + 1]


# ── ROI and scope mask ────────────────────────────────────────────────────────

def detect_roi(img):
    """Bounding rectangle of the bright scope image in one frame (detect_roi.py)."""
    H, W = img.shape[:2]
    gray = img.mean(axis=2)
    bright = gray > BLACK_THRESHOLD

    def row_is_black(r):
        return bright[r, :].mean() < BLACK_FRAC

    def col_is_black(c):
        return bright[:, c].mean() < BLACK_FRAC

    mid = bright[H // 4: 3 * H // 4, :]
    col_idx = np.where(mid.any(axis=0))[0]
    if len(col_idx) == 0:
        return None
    right_edge = int(col_idx[-1])

    seed_col = max(0, right_edge - H // 2)
    seed_row = H // 2
    if col_is_black(seed_col):
        seed_col = max(0, right_edge - H // 4)
    if col_is_black(seed_col):
        return None

    top = seed_row
    for r in range(seed_row, -1, -1):
        if row_is_black(r):
            break
        top = r
    bottom = seed_row
    for r in range(seed_row, H):
        if row_is_black(r):
            break
        bottom = r
    right = seed_col
    for c in range(seed_col, W):
        if col_is_black(c):
            break
        right = c
    left = seed_col
    for c in range(seed_col, -1, -1):
        if col_is_black(c):
            break
        left = c

    if right <= left:
        return None
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def estimate_roi(frame_paths, n_samples=10, images=None):
    """
    Conservative percentiles of detect_roi over a few frames (preview_boxes.py).
    images: the frames already read (same order as frame_paths), to read them once.
    """
    idx = np.linspace(0, len(frame_paths) - 1,
                      min(n_samples, len(frame_paths)), dtype=int)
    rois = []
    for i in idx:
        try:
            r = detect_roi(images[i] if images is not None else read_mhd(frame_paths[i]))
        except Exception:
            r = None
        if r:
            rois.append(r)
    if not rois:
        return None
    return {
        "top": int(np.percentile([r["top"] for r in rois], 75)),
        "bottom": int(np.percentile([r["bottom"] for r in rois], 25)),
        "left": int(np.percentile([r["left"] for r in rois], 75)),
        "right": int(np.percentile([r["right"] for r in rois], 25)),
    }


def _scope_raw(paths, roi, black=15, images=None):
    """
    Pixels inside the octagonal scope image, before erosion: bright in at least
    one sampled frame (the scope moves, so every image point is bright sometime).
    """
    acc = None
    for i, p in enumerate(paths):
        g = crop(images[i] if images is not None else read_mhd(p), roi).mean(axis=2) > black
        acc = g if acc is None else (acc | g)
    lab, n = ndimage.label(acc)
    if n > 1:                                   # keep the largest region only
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        acc = lab == sizes.argmax()
    return ndimage.binary_fill_holes(acc)


def roi_and_mask(frames, cache_dir, cache_key, erode=5):
    """
    (roi, mask) for a video, mask in ROI-crop coordinates. Estimated once from
    N_SAMPLES frames spread over the whole video and cached as
    <cache_dir>/<cache_key>_scope.npz.
    """
    paths = scope_sample_paths(frames)

    # The file times and sizes are part of the name, so replaced frames (e.g.
    # re-exported under the same names) get a new estimate.
    cache = os.path.join(cache_dir, f"{cache_key}_{files_signature(paths)}_scope.npz")
    roi = raw = None
    if os.path.isfile(cache):
        try:
            with np.load(cache) as z:
                roi = dict(zip(("left", "right", "top", "bottom"),
                               (int(v) for v in z["roi"])))
                raw = z["mask"]
            try:
                os.utime(cache)                 # in use: not pruned (views._prune_cache)
            except OSError:
                pass
        except Exception:               # damaged file: estimate again below
            roi = raw = None
    if raw is None:
        paths, images = _readable_samples(paths)      # each sample read once
        roi = estimate_roi(paths, n_samples=len(paths), images=images)
        if roi is None:
            raise LumenError("Could not find the scope image (ROI) in this video")
        raw = _scope_raw(paths, roi, images=images)
        tmp = f"{cache}.{secrets.token_hex(4)}.tmp.npz"
        try:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(tmp, mask=raw, roi=np.array(
                [roi["left"], roi["right"], roi["top"], roi["bottom"]]))
            os.replace(tmp, cache)              # atomic: no half-written cache
        except OSError:
            # only a speed-up: carry on without it (e.g. no write access)
            logger.warning("Could not cache the scope area in %s", cache, exc_info=True)
            try:
                os.remove(tmp)                  # e.g. disk full: no half-written leftovers
            except OSError:
                pass
    mask = ndimage.binary_erosion(raw, iterations=erode) if erode > 0 else raw
    return roi, mask


def scope_sample_paths(frames):
    """The N_SAMPLES frames, spread over the video, the scope area is estimated from."""
    nrs = sorted(frames)
    idx = np.linspace(0, len(nrs) - 1, min(N_SAMPLES, len(nrs)), dtype=int)
    return [frames[nrs[i]] for i in idx]


def lookahead_frames(params):
    """How many frames past a chunk Runner.process reads (see there)."""
    if not (params.track and params.min_track_len > 1):
        return 0
    return (params.min_track_len - 1) * (params.max_lost + 1)


def _readable_samples(paths):
    """
    (paths, images) of the sample frames that can be read and have the video's
    usual size, so one damaged frame among the samples does not stop the
    whole video.
    """
    read = {}
    for p in paths:
        try:
            read[p] = read_mhd(p)
        except LumenError:
            continue
    if not read:
        raise LumenError(f"None of the sampled frames could be read (e.g. {paths[0]})")
    shapes = [img.shape for img in read.values()]
    usual = max(set(shapes), key=shapes.count)
    keep = [p for p in paths if p in read and read[p].shape == usual]
    return keep, [read[p] for p in keep]


def _data_file(mhd_path):
    """The pixel-data file an .mhd header names, or None."""
    try:
        with open(mhd_path, encoding="latin-1") as f:
            for line in f:
                key, _, value = line.partition("=")
                if key.strip() == "ElementDataFile":
                    value = value.strip()
                    return None if value == "LOCAL" else os.path.join(os.path.dirname(mhd_path), value)
    except OSError:
        pass
    return None


def files_signature(paths):
    """
    Short hash of the files' modification times and sizes: each .mhd header
    and the pixel-data file it names (ElementDataFile), as a re-export may
    replace only the data.
    """
    h = hashlib.sha1()
    for p in paths:
        for q in (p, _data_file(p)):
            if q is None:
                continue
            try:
                st = os.stat(q)
                h.update(f"{q}|{st.st_mtime_ns}|{st.st_size};".encode("utf-8"))
            except OSError:
                h.update(f"{q}|-;".encode("utf-8"))
    return h.hexdigest()[:10]


def cache_key_for(image_sequence):
    """Cache name that changes if the sequence is re-pointed to other files."""
    h = hashlib.sha1(image_sequence.format.encode("utf-8")).hexdigest()[:10]
    return f"seq{image_sequence.pk}_{h}"


# ── level 1 ───────────────────────────────────────────────────────────────────

def kmeans_1d(hist, k, iters=100):
    """
    Exact Lloyd's K-means on 8-bit intensities, run on the 256-bin histogram.
    Initialised at intensity quantiles, so it is deterministic.
    """
    levels = np.arange(256, dtype=float)
    cdf = np.cumsum(hist) / hist.sum()
    centers = np.array([np.searchsorted(cdf, q)
                        for q in (np.arange(k) + 0.5) / k], dtype=float)
    for _ in range(iters):
        assign = np.abs(levels[:, None] - centers[None, :]).argmin(axis=1)
        new = centers.copy()
        for j in range(k):
            w = hist[assign == j]
            if w.sum() > 0:
                new[j] = (w * levels[assign == j]).sum() / w.sum()
        if np.allclose(new, centers):
            break
        centers = new
    return np.sort(centers)


def detect_level1(img, roi, mask, p):
    """Level-1 boxes (x, y, w, h) in source-frame pixels, plus blob labels."""
    gray = crop(img, roi).mean(axis=2)
    if p.blur > 0:
        gray = ndimage.gaussian_filter(gray, p.blur)
    gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    hist = np.bincount(gray[mask], minlength=256).astype(float)
    if hist.sum() == 0:
        return {"gray": gray, "labels": None, "kept": [], "boxes": []}
    centers = kmeans_1d(hist, p.k)
    cut = (centers[0] + centers[1]) / 2.0      # darkest cluster boundary
    dark = (gray < cut) & mask
    if p.open > 0:
        dark = ndimage.binary_opening(dark, iterations=p.open)

    lab, n = ndimage.label(dark, structure=np.ones((3, 3)))   # 8-connected
    scope_px = mask.sum()
    min_px, max_px = p.min_area * scope_px, p.max_area * scope_px
    areas = np.bincount(lab.ravel()) if n else np.zeros(1, dtype=int)

    kept, boxes = [], []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        if min_px < areas[i] <= max_px:
            y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            kept.append(i)
            boxes.append((roi["left"] + x0, roi["top"] + y0, x1 - x0, y1 - y0))
    return {"gray": gray, "labels": lab, "kept": kept, "boxes": boxes}


# ── level 2 ───────────────────────────────────────────────────────────────────

def split_blob(gray, blob, roi, p):
    """K-means inside one level-1 blob. Returns child boxes (x, y, w, h)."""
    hist = np.bincount(gray[blob], minlength=256).astype(float)
    centers = kmeans_1d(hist, p.k2)
    if centers[1] - centers[0] < p.min_gap:
        return []
    cut = (centers[0] + centers[1]) / 2.0

    dark = blob & (gray < cut)
    if p.open2 > 0:
        dark = ndimage.binary_opening(dark, iterations=p.open2)
    lab, n = ndimage.label(dark, structure=np.ones((3, 3)))
    parent_area = blob.sum()
    ys, xs = np.nonzero(blob)
    pbox = (roi["left"] + xs.min(), roi["top"] + ys.min(),
            xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)

    children = []
    areas = np.bincount(lab.ravel()) if n else [0]
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        frac = areas[i] / parent_area
        if frac < p.child_min or frac > p.child_max:
            continue
        box = (roi["left"] + sl[1].start, roi["top"] + sl[0].start,
               sl[1].stop - sl[1].start, sl[0].stop - sl[0].start)
        if iou_matrix([box], [pbox])[0, 0] >= 0.8:      # ≈ parent box
            continue
        children.append(box)
    return children


def detect(img, roi, mask, p):
    """
    {"level1": [box], "level2": [(box, parent_index)], "lone": [bool]}.
    Children of a parent with fewer than min_children of them are only
    included (marked lone) when lone_child > 0 and tracking is on: they may
    then continue a nested track, but not start one (see Runner.frame).
    """
    s1 = detect_level1(img, roi, mask, p)
    out = {"level1": list(s1["boxes"]), "level2": [], "lone": []}
    if p.levels < 2:
        return out
    keep_lone = p.track and p.lone_child > 0
    for pi, comp_id in enumerate(s1["kept"]):
        kids = split_blob(s1["gray"], s1["labels"] == comp_id, roi, p)
        lone = len(kids) < p.min_children
        if lone and not keep_lone:
            continue
        for box in kids:
            out["level2"].append((box, pi))
            out["lone"].append(lone)
    return out


# ── matching and tracking ─────────────────────────────────────────────────────

def iou_matrix(a, b):
    """IoU between two lists of (x, y, w, h) boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) -
                 np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) -
                 np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def match(a, b, thr, forbid=()):
    """
    Hungarian matching on IoU. Returns [(i, j, iou)] with iou >= thr.
    Pairs (i, j) in forbid are never matched.
    """
    m = iou_matrix(a, b)
    if m.size == 0:
        return []
    for i, j in forbid:
        m[i, j] = 0.0
    r, c = linear_sum_assignment(-m)
    return [(i, j, m[i, j]) for i, j in zip(r, c) if m[i, j] >= thr]


def match_cover(a, b, thr, max_ratio):
    """
    Hungarian matching on how much of the smaller box lies inside the other,
    for pairs whose areas differ at most max_ratio. Returns [(i, j, cover)].
    """
    if not a or not b:
        return []
    m = np.zeros((len(a), len(b)))
    for i, (ax, ay, aw, ah) in enumerate(a):
        for j, (bx, by, bw, bh) in enumerate(b):
            small, big = sorted((aw * ah, bw * bh))
            if small <= 0 or big > max_ratio * small:
                continue
            iw = min(ax + aw, bx + bw) - max(ax, bx)
            ih = min(ay + ah, by + bh) - max(ay, by)
            if iw > 0 and ih > 0:
                m[i, j] = iw * ih / small
    r, c = linear_sum_assignment(-m)
    return [(i, j, m[i, j]) for i, j in zip(r, c) if m[i, j] >= thr]


class _IdCounter:
    """Shared ID source for both trackers; its value is part of the run state."""

    def __init__(self, next_id=1):
        self.next_id = next_id

    def __call__(self):
        v = self.next_id
        self.next_id += 1
        return v


class IoUTracker:
    """
    The BronchoTop tracker: match new boxes to each track's last box by IoU
    (Hungarian, threshold iou_thr). Unmatched boxes start new tracks; a track
    unmatched for more than max_lost frames is removed. No motion model of
    its own, but the caller may pass predicted boxes to match against
    (Runner: nested tracks moved with their parent). Additions here: an
    optional hand-over of tracks from elsewhere (adopt), lone boxes that may
    only continue tracks, and, with cover_thr > 0, a second matching pass for
    boxes that changed size.
    """

    def __init__(self, iou_thr, max_lost, new_id, tracks=None, cover_thr=0.0, max_ratio=3.0,
                 mark_adopted=True):
        self.iou_thr, self.max_lost, self.new_id = iou_thr, max_lost, new_id
        self.cover_thr, self.max_ratio = cover_thr, max_ratio
        self.mark_adopted = mark_adopted
        # id -> {"box": last box, "lost": frames unmatched, "n": frames seen}, and
        # for nested tracks optionally "pid"/"pbox" (parent track and its box
        # when last matched) and "lone" (frames continued as lone child since
        # the track last had a sibling; frames it was lost in do not reset it)
        self.tracks = tracks if tracks is not None else {}

    def reset(self):
        self.tracks = {}

    def update(self, boxes, adopt=None, lone=None, lone_max=0, predicted=None):
        """
        Returns a track ID for each box, in order. adopt(js, boxes), if given,
        may hand boxes that matched no track an existing track from elsewhere:
        it returns {j: (track id, entry)} and the entry is taken over.

        Boxes with lone[j] true may continue a track (by matching or adopt),
        for at most lone_max frames since the track last continued with a
        non-lone box, but never start one: their ID is None when they continue
        nothing. A track at that limit is not matched to lone boxes at all, so
        another box can still continue it. predicted, if given, maps track IDs
        to the box to match against instead of the track's last box.
        """
        ids = list(self.tracks)
        predicted = predicted or {}
        prev = [predicted.get(t, self.tracks[t]["box"]) for t in ids]
        out = [None] * len(boxes)
        matched = set()
        is_lone = (lambda j: bool(lone[j])) if lone else (lambda j: False)
        # tracks at the lone limit may not take lone boxes; such a box that
        # would have continued one is not kept by adopt either
        forbid = [(i, j) for i, t in enumerate(ids) if self.tracks[t].get("lone", 0) >= lone_max
                  for j in range(len(boxes)) if is_lone(j)]
        refused = set()
        if forbid:
            iou = iou_matrix(prev, boxes)
            refused = {j for i, j in forbid if iou[i, j] >= self.iou_thr}
        for i, j, _ in match(prev, boxes, self.iou_thr, forbid):
            t = ids[i]
            n_lone = self.tracks[t].get("lone", 0) + 1 if is_lone(j) else 0
            refused.discard(j)
            self.tracks[t] = dict(self.tracks[t], box=boxes[j], lost=0, n=self.tracks[t]["n"] + 1)
            if n_lone or "lone" in self.tracks[t]:
                self.tracks[t]["lone"] = n_lone
            out[j] = t
            matched.add(t)
        if adopt:
            # adopt may take the track from elsewhere (handback pops it), so
            # it only gets boxes that may continue a track
            for j, (t, entry) in adopt([j for j in range(len(boxes))
                                        if out[j] is None and j not in refused
                                        and not (is_lone(j) and lone_max < 1)],
                                       boxes).items():
                self.tracks[t] = {"box": boxes[j], "lost": 0, "n": entry["n"] + 1}
                if self.mark_adopted:
                    self.tracks[t]["adopted"] = 1
                if is_lone(j):
                    self.tracks[t]["lone"] = 1
                out[j] = t
        if self.cover_thr:
            # Second chance for tracks IoU could not continue because the box
            # grew, shrank or shifted a lot (scope moving): most of the smaller
            # box lies inside the other, and the sizes differ at most max_ratio.
            free_t = [t for t in ids if t not in matched]
            free_j = [j for j in range(len(boxes)) if out[j] is None]
            for i, k, _ in match_cover([self.tracks[t]["box"] for t in free_t],
                                       [boxes[j] for j in free_j],
                                       self.cover_thr, self.max_ratio):
                t, j = free_t[i], free_j[k]
                self.tracks[t] = dict(self.tracks[t], box=boxes[j], lost=0, n=self.tracks[t]["n"] + 1)
                out[j] = t
                matched.add(t)
        for t in ids:
            if t not in matched:
                self.tracks[t]["lost"] += 1
                if self.tracks[t]["lost"] > self.max_lost:
                    del self.tracks[t]
        for j, b in enumerate(boxes):
            if out[j] is None and not is_lone(j):
                out[j] = self.new_id()
                self.tracks[out[j]] = {"box": b, "lost": 0, "n": 1}
        return out

    def dump(self):
        out = {}
        for t, d in self.tracks.items():
            e = {"box": [int(v) for v in d["box"]], "lost": d["lost"], "n": d["n"]}
            if d.get("adopted"):
                e["adopted"] = 1
            if d.get("pid") is not None:
                e["pid"] = int(d["pid"])
                e["pbox"] = [int(v) for v in d["pbox"]]
            if d.get("lone"):
                e["lone"] = int(d["lone"])
            out[str(t)] = e
        return out

    @staticmethod
    def load_tracks(d):
        out = {}
        for t, x in (d or {}).items():
            box = tuple(int(v) for v in x["box"])
            if len(box) != 4:
                raise ValueError("track box must have 4 values")
            out[int(t)] = {"box": box, "lost": int(x["lost"]), "n": int(x.get("n", 1))}
            if x.get("adopted"):
                out[int(t)]["adopted"] = 1
            if x.get("pid") is not None:
                pbox = tuple(int(v) for v in x["pbox"])
                if len(pbox) != 4:
                    raise ValueError("parent box must have 4 values")
                out[int(t)]["pid"], out[int(t)]["pbox"] = int(x["pid"]), pbox
            if x.get("lone"):
                out[int(t)]["lone"] = int(x["lone"])
        return out


# ── runner ────────────────────────────────────────────────────────────────────

def new_run_id():
    """Time + random part, e.g. 20261113-132401-a3f9."""
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


class Runner:
    """
    Detection (+ tracking) over frames in increasing order. Equivalent to
    lumen_core.Runner, but the tracker state can be saved with state() and
    restored by passing it back in, so a run can span several HTTP requests.
    A state from a run with other params is ignored and a new run starts.
    """

    def __init__(self, frames, roi, mask, params, state=None):
        self.frames, self.roi, self.mask, self.p = frames, roi, mask, params
        self.dropped = 0        # boxes dropped by min_track_len in the last process()
        self.skipped = []       # unreadable frames in the last process()
        self.skip_message = None    # why the first of them could not be read
        try:
            self._load(state if self._compatible(state, params) else None)
        except (KeyError, TypeError, ValueError, AttributeError):
            self._load(None)        # malformed state from the browser: new run

    def _load(self, state):
        params = self.p
        if state:
            self.run_id = state["run_id"]
            prev = state.get("prev")
            self.prev = None if prev is None else int(prev)
            self._ids = _IdCounter(int(state["next_id"]))
            t1 = IoUTracker.load_tracks(state["tracks"].get("1"))
            t2 = IoUTracker.load_tracks(state["tracks"].get("2"))
        else:
            self.run_id, self.prev = new_run_id(), None
            self._ids = _IdCounter(1)
            t1, t2 = {}, {}
        self.trackers = {1: IoUTracker(params.track_iou, params.max_lost, self._ids, t1,
                                       params.track_cover, params.track_max_ratio),
                         2: IoUTracker(params.iou2, params.max_lost, self._ids, t2,
                                       mark_adopted=False)}

    @staticmethod
    def _compatible(state, params):
        try:
            return bool(state) and state["params"] == asdict(params) \
                and isinstance(state["run_id"], str) and int(state["next_id"]) >= 1
        except (KeyError, TypeError, ValueError):
            return False

    def state(self):
        return {"run_id": self.run_id, "params": asdict(self.p), "prev": self.prev,
                "next_id": self._ids.next_id,
                "tracks": {"1": self.trackers[1].dump(), "2": self.trackers[2].dump()}}

    def _check_size(self, img, f):
        """The frame must fit the scope mask estimated from the rest of the video."""
        if crop(img, self.roi).shape[:2] != self.mask.shape:
            raise LumenError(f"Frame {f} has a different size than the rest of the video "
                             f"({img.shape[1]}x{img.shape[0]})")

    def frame(self, f):
        """Rows (box dicts) for one frame. Call in increasing frame order."""
        p = self.p
        path = self.frames.get(f)
        if path is None or not os.path.isfile(path):
            raise LumenError(f"Frame {f} not found")
        img = read_mhd(path)
        self._check_size(img, f)
        det = detect(img, self.roi, self.mask, p)
        l1, l2 = det["level1"], det["level2"]
        if p.track:
            if self.prev is None or f != self.prev + 1:
                for t in self.trackers.values():
                    t.reset()                       # never link across a gap
            t1, t2 = self.trackers[1], self.trackers[2]
            # handback candidates: main tracks that were nested once, seen on
            # the previous frame (taken before update may delete them)
            was_nested = {t: (e["box"], e["n"]) for t, e in t1.tracks.items()
                          if e.get("adopted") and e["lost"] == 0}
            id1 = t1.update(l1, self._adopt_nested if p.handoff and p.levels > 1 else None)
            if p.levels > 1:
                boxes2 = [b for b, _ in l2]
                parents = [l1[pi] for _, pi in l2]
                gone = {t: b for t, b in was_nested.items() if t not in id1}
                id2 = t2.update(
                    boxes2, (lambda js, bs: self._handback(js, bs, gone, parents))
                    if p.handback and gone else None,
                    lone=det.get("lone"), lone_max=p.lone_child,
                    predicted=self._predict_nested(l1, id1) if p.child_motion else None)
                for (box, pi), bid in zip(l2, id2):
                    if bid is not None:
                        t2.tracks[bid]["pid"], t2.tracks[bid]["pbox"] = id1[pi], tuple(l1[pi])
                keep = [k for k, bid in enumerate(id2) if bid is not None]
                l2, id2 = [l2[k] for k in keep], [id2[k] for k in keep]
            else:
                id2 = []
            prefix = "T"
        else:
            id1 = list(range(1, len(l1) + 1))
            id2 = list(range(len(l1) + 1, len(l1) + len(l2) + 1))
            prefix = "D"
        self.prev = f

        rows = [_row(f, prefix, box, 1, bid, None, self.run_id)
                for box, bid in zip(l1, id1)]
        if p.track:
            for r in rows:
                if self.trackers[1].tracks.get(r["box_id"], {}).get("adopted"):
                    r["was_nested"] = True
        rows += [_row(f, prefix, box, 2, bid, id1[pi], self.run_id)
                 for (box, pi), bid in zip(l2, id2)]
        return rows

    def _adopt_nested(self, js, boxes):
        """
        Handoff: when the scope moves closer, a large opening leaves the image
        and the openings nested in it become main boxes. A new main box (one
        that continued no main track) takes over the track of a recently seen
        nested box if at least handoff_cover of that box lies inside it, so
        the opening keeps its ID and name. Only one-to-one pairs are taken: a
        new box covering two nested boxes is most likely their parent again.
        """
        nested = self.trackers[2].tracks
        cover = {}                  # j -> [nested track ids it covers]
        for j in js:
            bx, by, bw, bh = boxes[j]
            for t, d in nested.items():
                x, y, w, h = d["box"]
                iw = min(bx + bw, x + w) - max(bx, x)
                ih = min(by + bh, y + h) - max(by, y)
                if iw > 0 and ih > 0 and iw * ih >= self.p.handoff_cover * w * h:
                    cover.setdefault(j, []).append(t)
        used = {}
        for ts in cover.values():
            for t in ts:
                used[t] = used.get(t, 0) + 1
        out = {}
        for j, ts in cover.items():
            if len(ts) == 1 and used[ts[0]] == 1:
                out[j] = (ts[0], nested.pop(ts[0]))
        return out

    def _predict_nested(self, l1, id1):
        """
        child_motion: where each nested track's box is expected on this frame,
        moved as much as its parent box moved since the track was last
        matched (the camera often moves more per frame than a small box is
        wide, so the boxes themselves would not overlap). Tracks whose parent
        track is not on this frame are matched as they are.
        """
        now = dict(zip(id1, l1))
        out = {}
        for t, e in self.trackers[2].tracks.items():
            nb = now.get(e.get("pid"))
            if nb is None:
                continue
            pb, (x, y, w, h) = e["pbox"], e["box"]
            dx = (nb[0] + nb[2] / 2) - (pb[0] + pb[2] / 2)
            dy = (nb[1] + nb[3] / 2) - (pb[1] + pb[3] / 2)
            out[t] = (x + dx, y + dy, w, h)
        return out

    def _handback(self, js, boxes, gone, parents):
        """
        Handback, the reverse of _adopt_nested: a main box that came from a
        nested box and is gone on this frame, because it is nested again,
        gives its track back to a new nested box that lies at least
        handoff_cover inside its last box. Its last box must also lie at least
        handoff_cover inside that nested box's parent (it really went inside
        another opening, not just missed a frame). One-to-one pairs only.
        gone: {track id: (last box, frames seen)} of such main tracks seen on
        the previous frame; parents[j]: the main box nested box j lies in.
        """
        def inside(a, b):           # share of box a that lies inside box b
            iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            return iw * ih / float(a[2] * a[3]) if iw > 0 and ih > 0 and a[2] * a[3] > 0 else 0.0
        cover = {}
        for j in js:
            for t, (b, _) in gone.items():
                if inside(boxes[j], b) >= self.p.handoff_cover and \
                        inside(b, parents[j]) >= self.p.handoff_cover:
                    cover.setdefault(j, []).append(t)
        used = {}
        for ts in cover.values():
            for t in ts:
                used[t] = used.get(t, 0) + 1
        main = self.trackers[1].tracks
        out = {}
        for j, ts in cover.items():
            if len(ts) == 1 and used[ts[0]] == 1:
                t = ts[0]
                main.pop(t, None)
                out[j] = (t, {"n": gone[t][1]})
        return out

    def process(self, frame_nrs, should_stop=None):
        """
        Rows for consecutive frames. With tracking and min_track_len > 1, main
        (level-1) boxes whose track appears in fewer than min_track_len frames
        are dropped as noise, together with their children. Nested (level-2)
        tracks are not filtered: small boxes overlap too little between frames
        for their tracks to be reliable.

        Whether a box on the last frames of the chunk is kept can depend on
        later frames, so the tracker also looks ahead past the chunk: a track
        that reaches min_track_len frames does so within
        (min_track_len - 1) * (max_lost + 1) frames. The look-ahead rows are
        not returned and the saved state is the one after the chunk, so the
        next chunk (starting at the next frame) gives exactly the same result
        as one long run. Frames seen in earlier chunks count via the state.

        should_stop: optional function, called before each frame; when it returns
        True, Cancelled is raised (the browser has started a newer load, so the
        result would be thrown away).
        """
        frame_nrs = list(frame_nrs)
        p = self.p
        self.dropped = 0
        self.skipped = []
        self.skip_message = None
        if not frame_nrs:
            return []
        filtering = p.track and p.min_track_len > 1
        continues = self.prev is not None and frame_nrs[0] == self.prev + 1
        # track id -> frames seen before this chunk (both levels: a nested
        # track may be handed over to level 1 in this chunk)
        before = ({tid: d["n"] for t in self.trackers.values() for tid, d in t.tracks.items()}
                  if filtering and continues else {})

        # An unreadable frame is skipped instead of failing the whole chunk
        # (the browser loads the whole video chunk by chunk, and one bad frame
        # would stop it). The tracks start again after it (frame() never links
        # across a gap).
        def check():
            if should_stop is not None and should_stop():
                raise Cancelled('Replaced by a newer load')

        rows = []
        for f in frame_nrs:
            check()
            try:
                rows += self.frame(f)
            except LumenError as e:
                self.skipped.append(f)
                self.skip_message = self.skip_message or str(e)
        if not filtering:
            return rows

        snapshot = self.state()
        ahead = []
        f = frame_nrs[-1]
        for _ in range(lookahead_frames(p)):
            f += 1
            if f not in self.frames:
                break                     # end of the video
            check()
            try:
                ahead += self.frame(f)
            except LumenError:
                break       # unreadable frame past the chunk: judge with what we have
        self._load(snapshot)

        # Frames a track spent as a nested box count too, for tracks handed
        # over to level 1 (IDs are unique across levels, so this changes
        # nothing for other tracks).
        seen = dict(before)
        for r in rows + ahead:
            seen[r["box_id"]] = seen.get(r["box_id"], 0) + 1
        parents = {(r["frame_nr"], r["box_id"]) for r in rows
                   if r["level"] == 1 and seen[r["box_id"]] >= p.min_track_len}
        out = [r for r in rows if (r["frame_nr"], r["box_id"] if r["level"] == 1
                                   else r["parent_id"]) in parents]
        self.dropped = len(rows) - len(out)
        return out


def _row(f, prefix, box, level, box_id, parent_id, run_id):
    x, y, w, h = (int(v) for v in box)
    return {"frame_nr": f, "label": f"{prefix}{box_id}", "x": x, "y": y,
            "width": w, "height": h,
            "color": L1_COLOR if level == 1 else L2_COLOR, "level": level,
            "box_id": int(box_id), "parent_id": parent_id, "run_id": run_id}
