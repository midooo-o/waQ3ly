"""Generate preprocessing parity fixtures for the Kotlin unit tests.

Runs the app's preprocessing in Python (tools/app_pipeline.py: the notebook's own `preprocess()`, extracted from
notebook/waQ3ly_v4.ipynb so there is a single source of truth, plus the app's camera-photo adaptations read from
app/src/main/assets/config.json) on a set of input images and writes, for each case, the input PNG and the expected
128x256 canvas PNG to app/src/test/resources/parity/, plus params.json so the Kotlin test uses the same settings.

Usage (needs numpy + opencv-python):  python tools/make_parity_fixtures.py [models/v4]
Without an export folder, the real CEDAR scans already in the parity folder are reused as inputs.
"""
import json, os, sys
import numpy as np
import cv2

import app_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "app", "src", "test", "resources", "parity")
REAL_CASES = ["ref1", "ref2", "ref3", "query_genuine", "query_forged", "query_other_writer"]


def synthetic_cases(rng):
    cases = {}
    # large shaded "photo": gradient paper + shadow + a signature-like stroke + dirt (exercises the 800px cap,
    # illumination normalization, speckle removal and the smart crop)
    h, w = 1500, 2400
    yy, xx = np.mgrid[0:h, 0:w]
    paper = 225 - 50 * (xx / w) - 25 * np.exp(-((yy - 300) ** 2 + (xx - 1800) ** 2) / 2e5)
    img = paper.astype(np.uint8)
    pts = np.stack([np.linspace(500, 1900, 40), 750 + 160 * np.sin(np.linspace(0, 9, 40))], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, 30, 9)
    cv2.putText(img, "Kamal", (700, 950), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 6, 40, 10)
    for _ in range(60):
        cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(1, 3)), 60, -1)
    cv2.rectangle(img, (40, 40), (140, 90), 50, -1)  # far-away blob (v4 keeps it: no smart crop, the user crops)
    cases["synthetic_photo"] = img
    # small signature (canvas fit upsamples -> INTER_LINEAR path)
    small = np.full((60, 110), 245, np.uint8)
    cv2.putText(small, "ab", (10, 45), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 20, 2)
    cases["synthetic_small"] = small
    # transparent PNG (BGRA): ink only in alpha
    t = np.zeros((300, 700, 4), np.uint8)
    a = np.zeros((300, 700), np.uint8)
    cv2.putText(a, "Signed", (30, 200), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4, 255, 6)
    t[..., 3] = a
    cases["synthetic_transparent"] = t
    # blank paper (no ink must be detected)
    cases["synthetic_blank"] = np.full((400, 800), 240, np.uint8)
    # phone photo of a ruled notebook page on a dark table: the lines and page edges count as ink, so the whole page
    # becomes the "signature" unless the user crops (ROI case below)
    page = np.full((1600, 1200), 70, np.uint8)                              # table
    page[100:1500, 150:1050] = 215                                          # paper
    for y in range(180, 1500, 45):
        cv2.line(page, (150, y), (1049, y), 150, 2)                         # ruled lines
    cv2.line(page, (260, 100), (260, 1499), 160, 2)                         # margin line
    cv2.putText(page, "Kamal", (420, 860), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 3, 25, 7)
    cases["synthetic_lined_page"] = page
    cases["synthetic_lined_cropped"] = page
    # phone photo of blue ballpoint on bluish-grey paper (BGR): faint in luminance, so it exercises the darkest-channel
    # ink and the ink-adaptive Otsu floor (with plain luminance and the fixed floor most strokes are lost)
    h, w = 1200, 1900
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 1 - 0.12 * (xx / w) - 0.10 * np.exp(-((yy - 250) ** 2 + (xx - 1500) ** 2) / 1.5e5)
    bgr = np.array([185, 172, 158], np.float32) * shade[..., None].astype(np.float32)
    alpha = np.zeros((h, w), np.uint8)
    pts = np.stack([np.linspace(350, 1550, 50), 640 + 120 * np.sin(np.linspace(0, 8, 50))], 1).astype(np.int32)
    cv2.polylines(alpha, [pts], False, 255, 3, cv2.LINE_AA)
    cv2.putText(alpha, "Kamal", (520, 600), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4, 255, 3, cv2.LINE_AA)
    a = (alpha.astype(np.float32) / 255.0 * 0.7)[..., None]
    bgr = bgr * (1 - a) + np.array([175, 95, 60], np.float32) * a
    bgr += rng.normal(0, 3, bgr.shape).astype(np.float32)
    cases["synthetic_blue_photo"] = np.clip(cv2.GaussianBlur(bgr, (0, 0), 1.0), 0, 255).astype(np.uint8)
    # blank crop of a dark, grainy, textured phone photo with a shadow edge: no ink (the ink-adaptive floor must not
    # turn the noise into strokes; its level ~25 stays under ink_floor_min_level)
    h, w = 600, 1000
    xx = np.mgrid[0:h, 0:w][1].astype(np.float32)
    p = np.full((h, w, 3), 200.0, np.float32) * np.array([1.0, 0.95, 0.88], np.float32)
    p *= (1 - 0.35 / (1 + np.exp(np.clip(-(xx - 600) / 6, -50, 50))))[..., None]
    p += rng.normal(0, 8, p.shape).astype(np.float32)
    p += cv2.GaussianBlur(rng.normal(0, 20, (h, w)).astype(np.float32), (0, 0), 2)[..., None]
    p = np.clip(p, 0, 255).astype(np.uint8)
    cases["synthetic_blank_noisy_photo"] = cv2.imdecode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 80])[1],
                                                        cv2.IMREAD_COLOR)
    return cases


# manual crop (fractions of the image: left, top, right, bottom), as chosen on the app's crop screen
ROIS = {
    "synthetic_lined_cropped": (0.33, 0.47, 0.82, 0.56),
    "query_genuine_partial": (0.1, 0.05, 0.7, 0.95),
}


def main(export=None):
    export = os.path.abspath(export) if export else os.path.join(ROOT, "models", "v4")
    ns = app_pipeline.load_ns()
    preprocess = ns["preprocess"]
    os.makedirs(OUT, exist_ok=True)
    cases = {}
    # real CEDAR test-writer images exported by the notebook (golden/)
    for folder in (os.path.join(export, "golden"),):
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(".png") and "canvas" not in f.lower():
                    cases[os.path.splitext(f)[0]] = cv2.imread(os.path.join(folder, f), cv2.IMREAD_UNCHANGED)
    if not cases:   # no export yet: reuse the real CEDAR scans already in the parity folder
        for n in REAL_CASES:
            p = os.path.join(OUT, f"{n}.png")
            if os.path.exists(p):
                cases[n] = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    params = dict(ns["PREPROC"], input_height=ns["H"], input_width=ns["W"])
    json.dump(params, open(os.path.join(OUT, "params.json"), "w"), indent=2)
    if "query_genuine" in cases:
        cases["query_genuine_partial"] = cases["query_genuine"]
    cases.update(synthetic_cases(np.random.default_rng(0)))
    for name, img in cases.items():
        cv2.imwrite(os.path.join(OUT, f"{name}.png"), img)
        roi = ROIS.get(name)
        if roi is not None:
            json.dump(list(roi), open(os.path.join(OUT, f"{name}.roi.json"), "w"))
        # re-read the written PNG so the fixture is exactly what the Kotlin test decodes
        canvas, box = preprocess(os.path.join(OUT, f"{name}.png"), roi=roi, return_box=True)
        cv2.imwrite(os.path.join(OUT, f"{name}_expected.png"), canvas)
        json.dump(list(box), open(os.path.join(OUT, f"{name}.box.json"), "w"))   # ink box fitted into the canvas
        print(f"{name:28s} {img.shape} roi={roi} -> ink pixels on canvas: {int((canvas > 0).sum())}")
    print("wrote", len(cases), "cases to", OUT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
