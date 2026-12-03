"""Camera-photo fixtures for the on-device test (GoldenOnDeviceTest.cameraPhotosGiveTheSameDecisions).

Turns the golden CEDAR scans into realistic phone photos: 4000x3000 JPEG, blue ink on grey paper, shadow gradient,
sensor noise, slight blur, stored rotated with EXIF orientation 6 (like a phone held in portrait). Expected results are
computed with the app's preprocessing in Python (tools/app_pipeline.py: the notebook's preprocess() + the app's
camera-photo adaptations) along the app's flow: decode at half size (inSampleSize 2), find the signature box, cut the
photo to it (crop-first), preprocess the crop, then embed with the exported TFLite model. The device test checks that
the app's camera path (Android JPEG decoder, EXIF rotation, Kotlin preprocessing, crop) gives the same decisions.

  python tools/make_camera_fixtures.py [models/v4]

Needs numpy, opencv-python, pillow and tensorflow.
"""
import json, os, sys
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

import app_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "app", "src", "androidTest", "assets", "golden")

DARK_BLUE = (150, 60, 40)      # gel / dark ballpoint (BGR)
BALLPOINT = (175, 95, 60)      # everyday blue ballpoint: bright in luminance, so the old pipeline cut it into dashes
# name: (source scan, signature width as a fraction of the photo width, ink colour, ink opacity)
CASES = {
    "camera_genuine": ("query_genuine", 0.6, DARK_BLUE, 1.0),
    "camera_forged": ("query_forged", 0.6, DARK_BLUE, 1.0),
    "camera_genuine_ballpoint": ("query_genuine", 0.35, BALLPOINT, 0.8),
    "camera_forged_ballpoint": ("query_forged", 0.35, BALLPOINT, 0.8),
    "camera_genuine_small": ("query_genuine", 0.06, DARK_BLUE, 1.0),
}


def camera_photo(scan_gray, rng, sig_frac, ink_bgr=DARK_BLUE, opacity=1.0):
    """Composite a scanned signature onto a synthetic 4000x3000 phone photo (BGR, upright)."""
    H, W = 3000, 4000
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    paper = 212 - 28 * (xx / W) - 22 * np.exp(-((yy - 600) ** 2 + (xx - 3300) ** 2) / 1.5e6)   # light falloff + shadow
    photo = np.stack([paper + 6, paper + 3, paper], -1)                                       # slightly bluish grey (BGR)
    # ink alpha from the scan: paper (~240) -> 0, dark ink -> opacity
    g = scan_gray.astype(np.float32)
    a = np.clip((232.0 - g) / 170.0, 0, 1) * opacity
    sw = int(W * sig_frac)
    sh = int(a.shape[0] * sw / a.shape[1])
    a = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_CUBIC if sw > a.shape[1] else cv2.INTER_AREA)
    y0, x0 = (H - sh) // 2 + 120, (W - sw) // 2 - 80
    ink = np.array(ink_bgr, np.float32)
    region = photo[y0:y0 + sh, x0:x0 + sw]
    photo[y0:y0 + sh, x0:x0 + sw] = region * (1 - a[..., None]) + ink * a[..., None]
    photo += rng.normal(0, 3.5, photo.shape).astype(np.float32)                                # sensor noise
    photo = cv2.GaussianBlur(photo, (0, 0), 1.2)                                               # slight defocus
    return np.clip(photo, 0, 255).astype(np.uint8)


def save_with_exif_rotation(upright_bgr, path):
    """Store the photo rotated 90 deg counter-clockwise + EXIF orientation 6, exactly like a phone held in portrait."""
    stored = np.ascontiguousarray(np.rot90(upright_bgr, 1))
    img = Image.fromarray(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(path, "JPEG", quality=88, exif=exif.tobytes())


def decoded_like_the_app(path):
    """BitmapUtils.decodeSampled: EXIF-rotated, subsampled by 2 while the long side stays >= 1600 (4000 -> 2000)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)        # IMREAD_COLOR applies the EXIF rotation
    h, w = img.shape[:2]
    s = 1
    while max(h, w) // (s * 2) >= 1600:
        s *= 2
    return img if s == 1 else cv2.resize(img, (w // s, h // s), interpolation=cv2.INTER_AREA)


def main(export=None):
    export = os.path.abspath(export) if export else os.path.join(ROOT, "models", "v4")
    gold = os.path.join(export, "golden")
    cfg = json.load(open(os.path.join(export, "config.json")))
    ns = app_pipeline.load_ns()
    old = app_pipeline.load_ns(dict(darkest_channel=False, ink_floor_ref=0.0))   # before the camera adaptations
    itp = tf.lite.Interpreter(model_path=os.path.join(export, "signature_embedding.tflite"))
    itp.allocate_tensors()
    i_in, i_out = itp.get_input_details()[0], itp.get_output_details()[0]

    def embed(canvas):
        itp.set_tensor(i_in["index"], canvas.astype(np.float32)[None, ..., None])
        itp.invoke()
        return itp.get_tensor(i_out["index"])[0].copy()

    g = np.load(os.path.join(gold, "test_vectors.npz"))
    refs = [g[f"emb_ref{i}"] for i in (1, 2, 3)]
    c = np.mean(refs, axis=0)
    c /= np.linalg.norm(c)
    spread = float(np.mean([np.linalg.norm(refs[a] - refs[b]) for a, b in ((0, 1), (0, 2), (1, 2))]))

    def score_of(canvas):
        return float(np.linalg.norm(embed(canvas) - c)) - cfg["score_lambda"] * spread

    def verdict(s):
        return "ACCEPT" if s <= cfg["threshold"] else "REJECT"

    rng = np.random.default_rng(0)
    expected = {"threshold": cfg["threshold"], "score_lambda": cfg["score_lambda"], "cases": {}}
    for name, (src, frac, ink, opacity) in CASES.items():
        scan = cv2.imread(os.path.join(gold, src + ".png"), cv2.IMREAD_GRAYSCALE)
        path = os.path.join(OUT, name + ".jpg")
        save_with_exif_rotation(camera_photo(scan, rng, frac, ink, opacity), path)
        img = decoded_like_the_app(path)
        rect = app_pipeline.signature_rect(ns, img)
        canvas = app_pipeline.photo_canvas(ns, img, rect)
        cv2.imwrite(os.path.join(OUT, name + "_canvas.png"), canvas)
        score = score_of(canvas)
        before = score_of(old["preprocess"](img))      # the previous app: whole photo, luminance, fixed floor
        expected["cases"][name] = {"source": src, "signature_fraction_of_width": frac, "ink_bgr": list(ink),
                                   "ink_opacity": opacity, "crop_rect": [round(v, 4) for v in rect],
                                   "score": round(score, 5), "accepted": bool(score <= cfg["threshold"])}
        print(f"{name:26s} {os.path.getsize(path) // 1024:4d} KB | score {score:.3f} -> {verdict(score)}"
              f" | previous pipeline {before:.3f} -> {verdict(before)}")
    with open(os.path.join(OUT, "camera_expected.json"), "w") as f:
        json.dump(expected, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
