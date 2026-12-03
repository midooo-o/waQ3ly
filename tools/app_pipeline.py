"""The app's preprocessing in Python: the single reference the fixture tools (and the Kotlin parity tests) follow.

It is the notebook's own `preprocess()` (extracted from notebook/waQ3ly_v4.ipynb) plus the camera-photo adaptations
the app adds on top of the training pipeline. Those are switched on by APP_PREPROC, which install_model.py merges into
the app's config.json:

  darkest_channel   ink is read from the darkest colour channel instead of luminance. Blue ink is bright in
                    luminance (gray ~ 0.30 R + 0.59 G + 0.11 B) but dark in red, so on bluish phone photos the
                    luminance strokes barely differ from the paper. Identical to luminance on gray images (scans).
  ink_floor_*       the fixed Otsu floor (45, tuned on dark scanned ink) scales down with the ink's own contrast:
                    floor = otsu_floor * min(1, ink_level / ink_floor_ref), at least ink_floor_min. ink_level is the
                    ink_floor_percentile-th rank value of the candidate ink (inv >= max(otsu, ink_floor_candidate)).
                    Training scans have ink_level >= ~70 (CEDAR, sampled) and mostly > 90, so they keep the floor of 45;
                    faint camera ink (ink_level 35-90) gets a proportionally lower floor instead of losing its strokes.
                    Below ink_floor_min_level the candidates are noise (grain/texture of a blank crop measures ~25), so
                    the fixed floor is kept and blank paper still has no ink.

and, in the app's flow (not part of preprocess()), crop-first: the confirmed crop is cut out of the decoded photo
before preprocessing, so a signature that covers part of the photo keeps its resolution instead of being shrunk with
the whole photo to the 800 px cap (see photo_canvas()).

  import app_pipeline as ap
  ns = ap.load_ns()               # ns["preprocess"](src, roi=None, return_box=False), as in the notebook
  canvas = ap.photo_canvas(ns, bgr_image)
"""
import json, os, re
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebook", "waQ3ly_v4.ipynb")
APP_CONFIG = os.path.join(ROOT, "app", "src", "main", "assets", "config.json")

# camera-photo adaptations of the app (merged into config.json's preprocessing_params by install_model.py)
APP_PREPROC = dict(darkest_channel=True, ink_floor_ref=90.0, ink_floor_min=15.0, ink_floor_candidate=20,
                   ink_floor_min_pixels=50, ink_floor_percentile=90, ink_floor_min_level=35)

# signature box (BitmapUtils.signatureRect / SignaturePreprocessor.mainCluster): same constants as the Kotlin defaults
CROP_KERNEL_HW, CROP_KEEP_RATIO = (25, 45), 0.15


def notebook_source():
    cells = json.load(open(NB, encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "def preprocess(" in "".join(c["source"]))
    return re.split(r"# cache keyed by|\n_key = ", src)[0]   # keep only the definitions, not the dataset caching


def with_app_preproc(preproc):
    """preprocessing_params of the app: the export config's values plus APP_PREPROC."""
    return {**preproc, **APP_PREPROC}


def app_params():
    """The preprocessing_params the app ships (app/src/main/assets/config.json)."""
    return json.load(open(APP_CONFIG))["preprocessing_params"]


def _patch(src, old, new):
    assert old in src, f"notebook preprocess() changed: {old!r} not found"
    return src.replace(old, new)


def load_ns(params=None):
    """Namespace of the notebook's preprocess() with the app adaptations in `params` (default: the app's config).

    ns["preprocess"] is the app's preprocessing, ns["PREPROC"] the merged parameters and ns["LAST"]["clean"] the ink
    mask (working resolution) of the last call, used for the signature box."""
    src = notebook_source()
    src = _patch(src, "img = to_gray(img)", "img = app_gray(img)")
    src = _patch(src, 'mask = (inv >= max(float(thr_val), PREPROC["otsu_floor"]))',
                 "mask = (inv >= max(float(thr_val), ink_floor(inv, thr_val)))")
    src = _patch(src, "    # binary ink, cropped to its bounding box",
                 "    LAST['clean'] = clean\n    # binary ink, cropped to its bounding box")
    ns = {"np": np, "cv2": cv2, "os": os, "H": 128, "W": 256, "LAST": {}}
    exec(src, ns)
    given = params if params is not None else app_params()
    p = ns["PREPROC"]
    p.update({k: v for k, v in given.items() if k in APP_PREPROC})
    to_gray = ns["to_gray"]

    def app_gray(img):
        """to_gray(), but the darkest colour channel instead of luminance (darkest_channel)."""
        if not p.get("darkest_channel") or np.asarray(img).ndim == 2:
            return to_gray(img)
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        dark = img[..., :3].min(axis=2)
        if img.shape[2] == 4:   # transparent pixels on white paper, exactly like to_gray
            a = img[..., 3].astype(np.float32) / 255.0
            return np.clip(dark.astype(np.float32) * a + 255.0 * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)
        return dark

    def ink_floor(inv, thr_val):
        """Otsu floor, lowered for faint ink (ink_floor_ref > 0). Integer rank, no interpolation: exact in Kotlin."""
        floor = float(p["otsu_floor"])
        ref = float(p.get("ink_floor_ref", 0.0))
        if ref <= 0:
            return floor
        cand = inv[inv >= max(int(thr_val), int(p["ink_floor_candidate"]))]
        if cand.size < int(p["ink_floor_min_pixels"]):
            return floor
        k = (cand.size - 1) * int(p["ink_floor_percentile"]) // 100
        level = int(np.partition(cand, k)[k])
        if level < int(p["ink_floor_min_level"]):   # noise, not faint ink
            return floor
        return max(float(p["ink_floor_min"]), floor * min(1.0, level / ref))

    ns["app_gray"], ns["ink_floor"] = app_gray, ink_floor
    return ns


def signature_rect(ns, img):
    """BitmapUtils.signatureRect(preprocess(img)): the main cluster of strokes + a margin, as fractions of the image."""
    ns["preprocess"](img)
    clean = ns["LAST"]["clean"]
    wh, ww = clean.shape
    if np.count_nonzero(clean) < ns["PREPROC"]["min_cc_area"]:   # Result.hasInk: a few specks are not a signature
        return (0.0, 0.0, 1.0, 1.0)
    d = cv2.dilate(clean, np.ones(CROP_KERNEL_HW, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((d > 0).astype(np.uint8), connectivity=8)
    main = clean > 0
    if n > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = areas >= CROP_KEEP_RATIO * areas[1:].max()
        keep[0] = False
        main = main & keep[labels]
    ys, xs = np.nonzero(main)
    left, top, cw, ch = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    m = max(0.10 * max(cw, ch), 0.02 * max(ww, wh))
    return (min(max((left - m) / ww, 0.0), 1.0), min(max((top - m) / wh, 0.0), 1.0),
            min(max((left + cw + m) / ww, 0.0), 1.0), min(max((top + ch + m) / wh, 0.0), 1.0))


def crop(img, rect):
    """BitmapUtils.crop: same rounding, and the whole image when the box is degenerate."""
    h, w = img.shape[:2]
    left = min(max(int(np.floor(rect[0] * w)), 0), w)
    top = min(max(int(np.floor(rect[1] * h)), 0), h)
    right = min(max(int(np.ceil(rect[2] * w)), 0), w)
    bottom = min(max(int(np.ceil(rect[3] * h)), 0), h)
    if right - left < 2 or bottom - top < 2:
        return img
    return img[top:bottom, left:right]


def photo_canvas(ns, img, rect=None):
    """The app's flow for a photo: crop to `rect` (default: the suggested signature box), then preprocess the crop."""
    return ns["preprocess"](crop(img, rect if rect is not None else signature_rect(ns, img)))
