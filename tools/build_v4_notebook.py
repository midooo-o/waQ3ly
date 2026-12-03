"""Builds notebook/waQ3ly_v4.ipynb from the cell sources below:  python tools/build_v4_notebook.py

The notebook is kept here as plain Python so it is reviewable and diffable; the .ipynb is generated from it.
The preprocessing cell is the single source of truth that tools/make_parity_fixtures.py and
tools/make_camera_fixtures.py load (the cell that contains "def preprocess(").
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebook", "waQ3ly_v4.ipynb")

CELLS = []
md = lambda s: CELLS.append(("markdown", s.strip("\n")))
code = lambda s: CELLS.append(("code", s.strip("\n")))

md(r'''
# waQ3ly v4: signature verification trained on your own GPU (WSL 2)

Same task as before: **3 genuine reference signatures -> centroid -> ACCEPTED / REJECTED**, fully on the phone.
Everything else is new:

| # | Change | Why |
|---|---|---|
| 1 | **Binary-ink preprocessing** (+ 3x3 median filter, 4 px canvas margin) | scans (gray), BHSig (black/white) and phone photos (blue ink, shadows) all become the same clean black strokes |
| 2 | **The backbone is fine-tuned** (MobileNetV2 from layer 36 on, BatchNorm frozen) | the previous model only trained its last layer and underfitted |
| 3 | **Multi-scale features** (stride 8 + stride 16) | fine stroke detail separates skilled forgeries |
| 4 | **Local patch embedding**: 4x8 regions, each a unit 16-D vector -> 512-D | compares the signature region by region |
| 5 | **Skilled forgeries weighted x1.5** in the triplet loss | the hardest and most important negatives |
| 6 | **Train / validation / test writers** (validation from the training pool) | threshold and early stopping never touch the 50 test writers |
| 7 | **Balanced threshold** (forgeries accepted = genuine rejected) | the supervisor asked for a model that is not too strict |

Ideas 3-5 are adapted from a classmate's model (credit them in the report).

**Run in Ubuntu (WSL)**: copy the dataset zips to `~/waq3ly/dataset/`, start Jupyter (README, "Training v4 locally"),
open this notebook and *Run All*. Outputs: `~/waq3ly/exports_v4/`, copied to `models/v4/` in the project at the end.
''')

md("## 1. Setup")
code(r'''
import os, re, json, glob, zipfile, random, shutil, hashlib, time, math
from concurrent.futures import ThreadPoolExecutor

import numpy as np, cv2, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import roc_curve, roc_auc_score
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # BHSig TIFFs trigger harmless tag warnings

# ---- paths (environment variables override them) ----
ROOT        = os.environ.get("WAQ3LY_ROOT", os.path.expanduser("~/waq3ly"))
DATASET_DIR = os.environ.get("WAQ3LY_DATASETS", f"{ROOT}/dataset")          # every .zip here is extracted
EXTRACT_DIR = os.environ.get("WAQ3LY_DATA_DIR", f"{ROOT}/datasets_extracted")
OUT_DIR     = os.environ.get("WAQ3LY_OUT", f"{ROOT}/exports_v4")
MODELS_OUT  = os.environ.get("WAQ3LY_MODELS_OUT", "/mnt/d/DL/DL Bouns/models/v4")   # copy for tools/install_model.py
QUICK = os.environ.get("WAQ3LY_QUICK") == "1"                                 # pipeline smoke test only

# ---- input contract shared with the app ----
H, W = 128, 256
SEED = 42
DATASETS = ["CEDAR", "Bengali", "Hindi"]

# ---- data / split ----
MAX_WRITERS_PER_DATASET = None       # e.g. 30 for a quick debugging run (None = all writers)
N_TEST_CEDAR, N_TEST_BHSIG = 10, 20  # test writers (the same 50 as earlier versions: same shuffles)
VAL_FRACTION = 0.15                  # of the remaining writers, per dataset: early stopping + threshold

# ---- model ----
ALPHA = 1.0                          # MobileNetV2 width
PATCH_DIM = 16                       # each of the 4x8 regions -> unit 16-D vector; embedding = 32 x 16 = 512-D
HEAD_DROPOUT = 0.25

# ---- training ----
P_WRITERS, K_GEN, K_FORG = 12, 5, 3  # batch = 12 writers x (5 genuine + 3 skilled forgeries) = 96 images
CEDAR_BATCH_SHARE = 0.5              # half of the writers in a batch come from CEDAR
STEPS_PER_EPOCH = 150
WARMUP_EPOCHS, WARMUP_LR = 4, 1e-3                 # phase 1: backbone frozen, head only
FT_EPOCHS, FT_LR, FT_PATIENCE = 30, 1e-4, 7        # phase 2: fine-tune, cosine decay, early stopping
FT_FROM_LAYER = 36                                 # MobileNetV2 layers >= this index are fine-tuned
WEIGHT_DECAY = 1e-4
MARGIN, SKILLED_WEIGHT = 0.30, 1.5
AUG_STRENGTH = 1.0
VAL_REPEATS  = {"CEDAR": 5, "Bengali": 2, "Hindi": 2}    # reference draws per writer (validation)
EVAL_REPEATS = {"CEDAR": 20, "Bengali": 5, "Hindi": 5}   # reference draws per writer (test)
SCORE_LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_BOOT = 1000                        # bootstrap resamples of test writers for confidence intervals

if QUICK:   # smoke test: tiny run, results meaningless
    N_TEST_CEDAR, N_TEST_BHSIG = 4, 4
    STEPS_PER_EPOCH, WARMUP_EPOCHS, FT_EPOCHS, N_BOOT = 3, 1, 2, 50
    VAL_REPEATS = EVAL_REPEATS = {"CEDAR": 2, "Bengali": 1, "Hindi": 1}

os.makedirs(OUT_DIR, exist_ok=True)
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)

def set_seeds(seed=SEED):
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)

set_seeds()
GPUS = tf.config.list_physical_devices("GPU")
print("TF", tf.__version__, "| GPU:", GPUS or "NONE (training on the CPU would be very slow)")
print("data:", DATASET_DIR, "| outputs:", OUT_DIR, "| final copy:", MODELS_OUT)
''')

md("## 2. Load datasets (CEDAR + BHSig260 Bengali / Hindi)")
code(r'''
os.makedirs(EXTRACT_DIR, exist_ok=True)
zips = sorted(glob.glob(f"{DATASET_DIR}/*.zip"))
assert zips, f"no .zip files in {DATASET_DIR} - copy the dataset zips there first"
for zp in zips:
    dst = os.path.join(EXTRACT_DIR, re.sub(r"\W+", "_", os.path.splitext(os.path.basename(zp))[0]))
    if not os.path.exists(dst):
        print("extracting", os.path.basename(zp), "...")
        with zipfile.ZipFile(zp) as z:
            z.extractall(dst)
print("zips:", [os.path.basename(z) for z in zips])

CEDAR_PAT = re.compile(r"(original|forgeries)_(\d+)_(\d+)\.\w+$", re.I)       # original_12_3.png / forgeries_12_3.png
BHSIG_PAT = re.compile(r"([BH])-S-(\d+)-([GF])-(\d+)\.\w+$", re.I)              # B-S-12-G-03.tif / H-S-12-F-07.tif
ID_OFFSET = {"CEDAR": 0, "Bengali": 1000, "Hindi": 2000}                        # global writer id = offset + id

found, renamed = {}, []
for p in sorted(glob.glob(EXTRACT_DIR + "/**/*", recursive=True)):
    b = os.path.basename(p)
    m = CEDAR_PAT.search(b)
    if m:
        key = ("CEDAR", int(m[2]), int(m[3]), m[1].lower().startswith("forg"))
    else:
        m = BHSIG_PAT.search(b)
        if not m:
            continue
        w = int(m[2])
        folder = os.path.basename(os.path.dirname(p))
        if folder.isdigit() and int(folder) != w:
            # BHSig260 ships Hindi/123/H-S-124-G-*.tif: writer 123's genuine signatures with a wrong number
            renamed.append(p)
            w = int(folder)
        key = ("Bengali" if m[1].upper() == "B" else "Hindi", w, int(m[4]), m[3].upper() == "F")
    found.setdefault(key, p)                     # the same image can be in several zips -> keep one copy
if renamed:
    print(f"{len(renamed)} BHSig files have a writer id in the file name that differs from their folder; using the folder")

if MAX_WRITERS_PER_DATASET:
    keep = {ds: sorted({k[1] for k in found if k[0] == ds})[:MAX_WRITERS_PER_DATASET] for ds in DATASETS}
    found = {k: v for k, v in found.items() if k[1] in keep[k[0]]}

records = [(p, ds, ID_OFFSET[ds] + w, s, f) for (ds, w, s, f), p in sorted(found.items())]
paths = [r[0] for r in records]
dataset_arr = np.array([r[1] for r in records])
writers_arr = np.array([r[2] for r in records])
forg_arr = np.array([r[4] for r in records])

for ds in DATASETS:
    m = dataset_arr == ds
    print(f"{ds:8s} writers {len(np.unique(writers_arr[m])):4d} | genuine {int((m & ~forg_arr).sum()):5d} | forged {int((m & forg_arr).sum()):5d}")
missing = [ds for ds in DATASETS if not (dataset_arr == ds).any()]
assert not missing, f"datasets not found in {DATASET_DIR}: {missing}"
print("total images:", len(records))
''')

md(r'''
## 3. Preprocessing v4: binary ink (the app contract)

The app's `SignaturePreprocessor.kt` implements exactly these steps (it reads `preprocessing_params` from config.json);
`tools/make_parity_fixtures.py` runs this cell to produce the Kotlin parity tests.

1. decode, transparent pixels on white, grayscale
2. long side capped at 800 px (`INTER_AREA`)
3. **3x3 median filter** (camera noise, paper texture)
4. illumination normalization: Gaussian background, `img * 255 / bg` (removes shadows and uneven light)
5. ink mask: `inverted >= max(Otsu, 45)`; with a manual crop (`roi`) ink outside the box is dropped
6. connected components smaller than 15 px removed (dust, noise)
7. crop to the ink's bounding box; **the canvas is the binary ink mask** (255 = ink)
8. fit into 128x256 keeping the aspect ratio, with a **4 px margin**, centred; `INTER_AREA` when shrinking gives
   smooth stroke edges
''')
code(r'''
PREPROC_VERSION = "v4"
PREPROC = dict(max_side=800, median_ksize=3, bg_min_ksize=51, bg_ksize_div=8, otsu_floor=45.0, min_cc_area=15,
               canvas_pad=4, binary_ink=True, smart_crop=False)

def to_gray(img):
    """uint8 grayscale; transparent pixels are composited on white paper."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        a = img[..., 3].astype(np.float32) / 255.0
        return np.clip(gray * a + 255.0 * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def preprocess(src, roi=None, return_box=False):
    """File path or image array -> (H, W) uint8 canvas: binary ink 255 (anti-aliased edges), paper 0.

    roi: optional (left, top, right, bottom) as fractions of the image - the app's manual crop. Only ink inside it is
    kept; everything else runs on the whole image, so roi=None is the training pipeline.
    return_box: also return the ink box (left, top, width, height) fitted into the canvas (for the app's parity tests).
    """
    assert PREPROC["binary_ink"] and not PREPROC["smart_crop"], "v4 implements binary ink without smart crop only"
    if isinstance(src, (str, os.PathLike)):
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {src}")
    else:
        img = np.asarray(src)
    img = to_gray(img)

    ih, iw = img.shape
    scale = PREPROC["max_side"] / max(ih, iw)
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA)
    if PREPROC["median_ksize"]:
        img = cv2.medianBlur(img, PREPROC["median_ksize"])

    # illumination normalization (removes shadows / uneven paper in phone photos)
    ksize = max(PREPROC["bg_min_ksize"], (min(img.shape) // PREPROC["bg_ksize_div"]) | 1)
    bg = cv2.GaussianBlur(img, (ksize, ksize), 0)
    norm = cv2.divide(img, bg, scale=255)
    inv = (255 - norm).astype(np.uint8)

    # ink mask: Otsu with a floor so blank paper does not become "ink"
    thr_val, _ = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (inv >= max(float(thr_val), PREPROC["otsu_floor"])).astype(np.uint8) * 255
    if roi is not None:   # manual crop: drop ink outside the selected rectangle
        h0, w0 = mask.shape
        x0, x1 = int(np.clip(np.floor(roi[0] * w0), 0, w0)), int(np.clip(np.ceil(roi[2] * w0), 0, w0))
        y0, y1 = int(np.clip(np.floor(roi[1] * h0), 0, h0)), int(np.clip(np.ceil(roi[3] * h0), 0, h0))
        keep = np.zeros_like(mask)
        keep[y0:y1, x0:x1] = 1
        mask = mask * keep

    # remove specks
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep_ids = np.where(stats[1:, cv2.CC_STAT_AREA] >= PREPROC["min_cc_area"])[0] + 1
    clean = np.isin(labels, keep_ids).astype(np.uint8) * 255
    if not np.any(clean):
        clean = mask

    # binary ink, cropped to its bounding box
    ys, xs = np.where(clean > 0)
    ink = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.zeros_like(clean)

    # fit into the canvas with a margin, keeping the aspect ratio, centred
    pad = PREPROC["canvas_pad"]
    h, w = ink.shape
    s = min((H - 2 * pad) / h, (W - 2 * pad) / w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    small = cv2.resize(ink, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((H, W), np.uint8)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    if return_box:
        return canvas, ((int(xs.min()), int(ys.min()), w, h) if len(xs) else (0, 0, w, h))
    return canvas
''')
code(r'''
# preprocess every image once (cached on the Linux disk)
_key = hashlib.md5((PREPROC_VERSION + json.dumps(PREPROC, sort_keys=True) + f"{H}x{W}" +
                    "|".join(f"{r[1]}{r[2]}_{r[3]}_{int(r[4])}" for r in records)).encode()).hexdigest()[:8]
CACHE = f"{OUT_DIR}/cache_{PREPROC_VERSION}_{_key}.npz"
if os.path.exists(CACHE):
    X = np.load(CACHE)["X"]
    print("loaded cache", CACHE)
else:
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:   # OpenCV releases the GIL
        X = np.stack(list(ex.map(preprocess, paths)))[..., None]
    np.savez_compressed(CACHE, X=X)
    print(f"preprocessed {len(X)} images in {time.time() - t0:.0f}s ->", CACHE)
print(X.shape, X.dtype)

data = {int(w): {"org":  np.where((writers_arr == w) & ~forg_arr)[0],
                 "forg": np.where((writers_arr == w) &  forg_arr)[0]}
        for w in np.unique(writers_arr)}
incomplete = [w for w, d in data.items() if len(d["org"]) < max(K_GEN, 4) or len(d["forg"]) < K_FORG]
for w in incomplete:
    print(f"WARNING: skipping writer {w} ({len(data[w]['org'])} genuine, {len(data[w]['forg'])} forged images)")
    del data[w]
ds_of = {w: str(dataset_arr[np.concatenate([d["org"], d["forg"]])[0]]) for w, d in data.items()}
empty = int((X.reshape(len(X), -1).max(axis=1) == 0).sum())
print(f"images with no ink found: {empty} of {len(X)}")

# visual check: raw scan vs what the model sees
fig, ax = plt.subplots(2, 6, figsize=(18, 3.6))
for j, ds in enumerate(DATASETS):
    w0 = min(w for w in data if ds_of[w] == ds)
    for k, (i, kind) in enumerate([(data[w0]["org"][0], "genuine"), (data[w0]["forg"][0], "forged")]):
        c = 2 * j + k
        ax[0, c].imshow(to_gray(cv2.imread(paths[i], cv2.IMREAD_UNCHANGED)), cmap="gray")
        ax[1, c].imshow(X[i, ..., 0], cmap="gray")
        ax[0, c].set_title(f"{ds} {kind} (raw)", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.show()
''')

md(r'''
## 4. Writer-independent split: train / validation / test

* **Test**: 10 CEDAR + 20 Bengali + 20 Hindi writers (the same shuffles as earlier versions). Used **once**, at the end.
  v4's own choices (epochs, lambda, threshold) never see them; earlier versions were evaluated on the same writers, so
  in the report call them "held out from v4 training and calibration".
* **Validation**: 15 % of the remaining writers of each dataset - early stopping, lambda and the threshold.
* **Train**: everything else.
''')
code(r'''
def writers_of(ds):
    return sorted(w for w in data if ds_of[w] == ds)

test_w, pool, val_w, train_w = {}, {}, {}, {}
ced = writers_of("CEDAR")
np.random.default_rng(SEED).shuffle(ced)
test_w["CEDAR"], pool["CEDAR"] = sorted(ced[len(ced) - N_TEST_CEDAR:]), sorted(ced[:len(ced) - N_TEST_CEDAR])
for i, ds in enumerate(["Bengali", "Hindi"]):
    ws = writers_of(ds)
    np.random.default_rng(SEED + 100 + i).shuffle(ws)
    test_w[ds], pool[ds] = sorted(ws[:N_TEST_BHSIG]), sorted(ws[N_TEST_BHSIG:])
if len(ced) == 55 and not QUICK:
    assert test_w["CEDAR"] == [2, 3, 9, 13, 14, 15, 34, 37, 44, 54], "CEDAR test writers differ from earlier versions"

for i, ds in enumerate(DATASETS):
    perm = list(pool[ds])
    np.random.default_rng(SEED + 7 + i).shuffle(perm)
    n_val = max(1, int(round(VAL_FRACTION * len(perm))))
    val_w[ds], train_w[ds] = sorted(perm[:n_val]), sorted(perm[n_val:])

train_all = sorted(sum(train_w.values(), []))
val_all = sorted(sum(val_w.values(), []))
test_all = sorted(sum(test_w.values(), []))
assert not (set(train_all) & set(val_all)) and not (set(train_all) & set(test_all)) and not (set(val_all) & set(test_all))
for ds in DATASETS:
    print(f"{ds:8s} train {len(train_w[ds]):4d} | val {len(val_w[ds]):3d} | test {len(test_w[ds]):3d}")
''')

md(r'''
## 5. Dataset-balanced P x K batches + weighted triplet loss

Each batch: 12 writers (half CEDAR, half BHSig) x (5 genuine + 3 skilled forgeries). Anchors and positives are genuine
signatures of the same writer; negatives are everything else. Triplets whose negative is the **anchor writer's own skilled
forgery** count `SKILLED_WEIGHT` times (batch-all mining, averaged over the active triplets).
''')
code(r'''
def pk_batches(writers, seed):
    rng = np.random.default_rng(seed)
    ced = [w for w in writers if ds_of[w] == "CEDAR"]
    bh = [w for w in writers if ds_of[w] != "CEDAR"]
    n_ced = int(round(P_WRITERS * CEDAR_BATCH_SHARE)) if ced and bh else (P_WRITERS if ced else 0)
    n_ced = min(n_ced, len(ced))
    while True:
        chosen = list(rng.choice(ced, n_ced, replace=False)) if n_ced else []
        chosen += list(rng.choice(bh, min(P_WRITERS - n_ced, len(bh)), replace=False)) if bh else []
        idx, lab = [], []
        for w in chosen:
            g = rng.choice(data[w]["org"], K_GEN, replace=False)
            f = rng.choice(data[w]["forg"], K_FORG, replace=False)
            idx += list(g) + list(f)
            lab += [(w, 0)] * K_GEN + [(w, 1)] * K_FORG
        yield X[idx].astype("float32"), np.array(lab, dtype="float32")

def make_dataset(writers, seed):
    sig = (tf.TensorSpec((None, H, W, 1), tf.float32), tf.TensorSpec((None, 2), tf.float32))
    return tf.data.Dataset.from_generator(lambda: pk_batches(writers, seed), output_signature=sig).prefetch(4)

def weighted_triplet_loss(margin=MARGIN, skilled_weight=SKILLED_WEIGHT):
    def loss(y_true, y_pred):
        y_pred = tf.cast(y_pred, tf.float32)
        writer = tf.cast(tf.round(y_true[:, 0]), tf.int32)
        forged = y_true[:, 1] > 0.5
        genuine = tf.logical_not(forged)
        dot = tf.matmul(y_pred, y_pred, transpose_b=True)               # embeddings are unit-norm
        dist = tf.sqrt(tf.maximum(2.0 - 2.0 * dot, 0.0) + 1e-9)
        n = tf.shape(y_pred)[0]
        same_w = tf.equal(writer[:, None], writer[None, :])
        not_self = tf.logical_not(tf.eye(n, dtype=tf.bool))
        pos = genuine[:, None] & genuine[None, :] & same_w & not_self
        neg = genuine[:, None] & tf.logical_not(same_w & genuine[None, :])
        w_neg = tf.where(same_w & forged[None, :], skilled_weight, 1.0)  # own skilled forgery = harder negative
        w = tf.cast(pos[:, :, None] & neg[:, None, :], tf.float32) * w_neg[:, None, :]
        trip = tf.nn.relu(dist[:, :, None] - dist[:, None, :] + margin)
        active_w = tf.reduce_sum(tf.where(trip > 1e-9, w, 0.0))
        return tf.reduce_sum(trip * w) / tf.maximum(active_w, 1.0)
    loss.__name__ = "weighted_triplet"
    return loss

xb, yb = next(pk_batches(train_all, SEED))
ids = yb[:, 0].astype(int)
print("batch:", xb.shape, "| writers per dataset:",
      {ds: len({w for w in ids if ds_of[w] == ds}) for ds in DATASETS}, "| forged:", int(yb[:, 1].sum()))
''')

md(r'''
## 6. Model: multi-scale MobileNetV2 + local patch embedding

`canvas (128x256x1, 0-255)` -> 3 channels, -1..1 (inside the model) -> MobileNetV2 features at stride 8
(`block_5_add`, 16x32) and stride 16 (`block_12_add`, 8x16) -> the stride-8 map average-pooled to 8x16 and concatenated ->
Conv 3x3 (96) + BN + ReLU -> average pool to **4x8 regions** -> Conv 1x1 (16) -> each region L2-normalized ->
flatten / sqrt(32) = **512-D unit vector**. The app's centroid / distance / threshold logic works for any dimension.

Augmentation (training only): stroke width, translation, rotation, zoom. (Ink contrast and binarization augmentations
from v3 are gone: the canvas is binary now.)
''')
code(r'''
def build_embedding():
    inp = layers.Input((H, W, 1), name="canvas")
    x = layers.Concatenate(axis=-1)([inp, inp, inp])          # app contract: 1 channel 0-255; adapter inside the model
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    base = tf.keras.applications.MobileNetV2(input_shape=(H, W, 3), alpha=ALPHA, include_top=False, weights="imagenet")
    backbone = Model(base.input, [base.get_layer("block_5_add").output, base.get_layer("block_12_add").output],
                     name="backbone")
    f8, f16 = backbone(x, training=False)                     # BatchNorm always in inference mode
    y = layers.Concatenate()([layers.AveragePooling2D(2)(f8), f16])
    y = layers.Conv2D(96, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.AveragePooling2D(2)(y)
    y = layers.Dropout(HEAD_DROPOUT)(y)
    y = layers.Conv2D(PATCH_DIM, 1)(y)
    n_regions = (H // 32) * (W // 32)
    y = layers.Reshape((n_regions, PATCH_DIM))(y)
    y = layers.UnitNormalization(axis=-1)(y)                  # every region is a unit vector
    y = layers.Flatten()(y)
    y = layers.Rescaling(1.0 / math.sqrt(n_regions), name="embedding")(y)   # -> unit 512-D vector
    return Model(inp, y, name="embedding_model"), base

class RandomStrokeWidth(layers.Layer):
    """Per sample: thicker pen (3x3 dilation), thinner pen (half-strength erosion) or unchanged."""
    def __init__(self, p_thick=0.2, p_thin=0.2, **kwargs):
        super().__init__(**kwargs)
        self.p_thick, self.p_thin = p_thick, p_thin

    def call(self, x, training=None):
        if not training:
            return x
        thick = tf.nn.max_pool2d(x, 3, 1, "SAME")
        thin = 0.5 * (x - tf.nn.max_pool2d(-x, 3, 1, "SAME"))
        r = tf.random.uniform([tf.shape(x)[0], 1, 1, 1])
        return tf.where(r < self.p_thick, thick, tf.where(r < self.p_thick + self.p_thin, thin, x))

def build_augmenter(strength=AUG_STRENGTH):
    s = strength
    return tf.keras.Sequential([
        RandomStrokeWidth(min(0.2 * s, 0.45), min(0.2 * s, 0.45)),
        layers.RandomTranslation(0.06 * s, 0.06 * s, fill_mode="constant", fill_value=0.0, seed=SEED),
        layers.RandomRotation(0.03 * s, fill_mode="constant", fill_value=0.0, seed=SEED + 1),
        layers.RandomZoom(0.12 * s, fill_mode="constant", fill_value=0.0, seed=SEED + 2),
    ], name="aug")                                            # active during training only

_m, _ = build_embedding()
EMB_DIM = int(_m.output_shape[-1])
print(f"embedding model: {_m.count_params():,} parameters | output {EMB_DIM}-D")
_e = _m(X[:4].astype("float32"), training=False).numpy()
print("unit norm check:", np.round(np.linalg.norm(_e, axis=1), 4))
del _m, _e

_aug = build_augmenter()
fig, ax = plt.subplots(len(DATASETS), 5, figsize=(16, 2 * len(DATASETS)))
for r, ds in enumerate(DATASETS):
    _x = X[data[train_w[ds][0]]["org"][:1]].astype("float32")
    ax[r, 0].imshow(_x[0, ..., 0], cmap="gray"); ax[r, 0].set_title(f"{ds} canvas", fontsize=9)
    for a in ax[r, 1:]:
        a.imshow(_aug(_x, training=True)[0, ..., 0], cmap="gray")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.show()
''')

md(r'''
## 7. Evaluation protocol (identical to the app) and metrics

For each writer and repeat: 3 random genuine references -> centroid. Queries: the remaining genuine signatures, the writer's
skilled forgeries, and as many genuine signatures of other writers of the same dataset. `score = d_centroid - lambda * spread`,
**ACCEPT if score <= threshold**. Metrics per dataset and macro-averaged (each dataset counts equally).

**Balanced threshold**: on the validation writers, the threshold where the macro share of skilled forgeries accepted equals
the macro share of genuine signatures rejected (the equal-error point).
''')
code(r'''
KIND_SKILLED, KIND_GENUINE, KIND_RANDOM = 0, 1, 2

def embed(model, idx, batch=64):          # 64 fits the 8 GB GPU next to the training model
    idx = np.asarray(idx)
    return np.concatenate([model(X[idx[i:i + batch]].astype("float32"), training=False).numpy()
                           for i in range(0, len(idx), batch)])

def writer_indices(writers):
    return np.concatenate([np.concatenate([data[w]["org"], data[w]["forg"]]) for w in writers])

def embed_writers(embed_fn, writers):
    """embed_fn(idx) -> embeddings. Only the rows of the given writers are filled."""
    idx = writer_indices(writers)
    e = embed_fn(idx)
    E = np.zeros((len(X), e.shape[1]), np.float32)
    E[idx] = e
    return E

def centroid_and_spread(R):
    c = R.mean(axis=0)
    c = c / max(np.linalg.norm(c), 1e-12)
    pair = [np.linalg.norm(R[a] - R[b]) for a in range(len(R)) for b in range(a + 1, len(R))]
    return c, float(np.mean(pair))

def protocol(E, writers, repeats=EVAL_REPEATS, seed=0, n_ref=3):
    rng = np.random.default_rng(seed)
    writers = list(writers)
    by_ds = {ds: [w for w in writers if ds_of[w] == ds] for ds in DATASETS}
    d, sp, kind, wr, dsn = [], [], [], [], []
    for w in writers:
        ds = ds_of[w]
        others = [ow for ow in by_ds[ds] if ow != w]
        org, forg = data[w]["org"], data[w]["forg"]
        for _ in range(repeats[ds]):
            refs = rng.choice(org, n_ref, replace=False)
            c, s = centroid_and_spread(E[refs])
            groups = [(np.setdiff1d(org, refs), KIND_GENUINE), (forg, KIND_SKILLED)]
            if others:
                groups.append(([rng.choice(data[others[rng.integers(len(others))]]["org"]) for _ in range(len(forg))], KIND_RANDOM))
            for qs, k in groups:
                dq = np.linalg.norm(E[np.asarray(qs)] - c, axis=1)
                n = len(dq)
                d += list(dq); sp += [s] * n; kind += [k] * n; wr += [w] * n; dsn += [ds] * n
    return {"d": np.array(d), "spread": np.array(sp), "kind": np.array(kind),
            "writer": np.array(wr), "dataset": np.array(dsn)}

def subset(rows, mask):
    return {k: v[mask] for k, v in rows.items()}

def score_of(rows, lam):
    return rows["d"] - lam * rows["spread"]

def eer(score, is_genuine):
    fpr, tpr, thr = roc_curve(is_genuine, -score)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[i] + fnr[i]) / 2), float(-thr[i])

def present(rows):
    return [ds for ds in DATASETS if (rows["dataset"] == ds).any()]

def skilled_eer(rows, lam=0.0):
    m = rows["kind"] != KIND_RANDOM
    return eer(score_of(rows, lam)[m], rows["kind"][m] == KIND_GENUINE)

def macro_eer(rows, lam=0.0):
    return float(np.mean([skilled_eer(subset(rows, rows["dataset"] == ds), lam)[0] for ds in present(rows)]))

def rates(rows, lam, thr):
    s, k = score_of(rows, lam), rows["kind"]
    acc = s <= thr
    out = {"FRR": float(np.mean(~acc[k == KIND_GENUINE])), "FAR_skilled": float(np.mean(acc[k == KIND_SKILLED]))}
    out["FAR_random"] = float(np.mean(acc[k == KIND_RANDOM])) if (k == KIND_RANDOM).any() else float("nan")
    return out

def macro_rates(rows, lam, thr):
    per = [rates(subset(rows, rows["dataset"] == ds), lam, thr) for ds in present(rows)]
    return {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}

def macro_far_frr(rows, lam, cand):
    """Macro skilled-forgery FAR and FRR for every candidate threshold (vectorized)."""
    fars, frrs = [], []
    for ds in present(rows):
        r = subset(rows, rows["dataset"] == ds)
        s = score_of(r, lam)
        sk, ge = np.sort(s[r["kind"] == KIND_SKILLED]), np.sort(s[r["kind"] == KIND_GENUINE])
        fars.append(np.searchsorted(sk, cand, side="right") / len(sk))
        frrs.append(1.0 - np.searchsorted(ge, cand, side="right") / len(ge))
    return np.mean(fars, axis=0), np.mean(frrs, axis=0)

def balanced_threshold(rows, lam):
    cand = np.unique(score_of(subset(rows, rows["kind"] != KIND_RANDOM), lam))
    far, frr = macro_far_frr(rows, lam, cand)
    i = int(np.argmin(np.abs(far - frr)))
    return float(cand[i]), float(far[i]), float(frr[i])

def fit_k(rows, lam, thr):
    """Steepness of the match % by weighted log-loss (genuine vs skilled; each dataset and class weighted equally)."""
    m = rows["kind"] != KIND_RANDOM
    s = score_of(rows, lam)[m]
    y = (rows["kind"][m] == KIND_GENUINE).astype(float)
    grp = np.char.add(rows["dataset"][m].astype(str), y.astype(int).astype(str))
    _, inv, counts = np.unique(grp, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    ks = np.linspace(0.5, 60, 600)
    def nll(k):
        p = np.clip(1 / (1 + np.exp(np.clip(k * (s - thr), -50, 50))), 1e-7, 1 - 1e-7)
        return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w)
    return float(ks[np.argmin([nll(k) for k in ks])])

def choose_policy(rows, verbose=True):
    """For every lambda the balanced threshold; keep the lambda with the lowest balanced error (smaller on ties)."""
    table = {lam: balanced_threshold(rows, lam) for lam in SCORE_LAMBDAS}
    if verbose:
        for lam, (t, far, frr) in table.items():
            print(f"lambda {lam:4.2f}: threshold {t:.4f} | forgeries accepted {far:.3f} | genuine rejected {frr:.3f}")
    err = {lam: (v[1] + v[2]) / 2 for lam, v in table.items()}
    best = min(err.values())
    lam = min(l for l in SCORE_LAMBDAS if err[l] <= best + 0.002)
    thr = table[lam][0]
    return lam, thr, fit_k(rows, lam, thr)

def report(rows, lam, thr, name=""):
    out = {}
    for ds in present(rows) + ["macro"]:
        if ds == "macro":
            m = dict(EER=macro_eer(rows, lam), **macro_rates(rows, lam, thr))
            m["AUC"] = float(np.mean([out[d]["AUC"] for d in present(rows)]))
        else:
            r = subset(rows, rows["dataset"] == ds)
            mk = r["kind"] != KIND_RANDOM
            m = dict(EER=skilled_eer(r, lam)[0], **rates(r, lam, thr),
                     AUC=float(roc_auc_score(r["kind"][mk] == KIND_GENUINE, -score_of(r, lam)[mk])))
        out[ds] = m
        print(f"{name:>6s} {ds:8s} | " + " | ".join(f"{k} {v:.3f}" for k, v in m.items()))
    return out

def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o

class ValEER(tf.keras.callbacks.Callback):
    """Macro validation EER each epoch -> keeps the best weights, early stopping."""
    def __init__(self, emb, writers, patience, best=np.inf, best_weights=None, label=""):
        super().__init__()
        self.emb, self.writers, self.patience, self.label = emb, writers, patience, label
        self.best, self.best_weights = best, best_weights
        self.best_epoch, self.wait, self.history = 0, 0, []

    def on_epoch_end(self, epoch, logs=None):
        E = embed_writers(lambda idx: embed(self.emb, idx), self.writers)
        v = macro_eer(protocol(E, self.writers, repeats=VAL_REPEATS, seed=123))
        self.history.append(v)
        if logs is not None:
            logs["val_eer"] = v
        tag = ""
        if v < self.best - 1e-4:
            self.best, self.best_weights, self.best_epoch, self.wait = v, self.emb.get_weights(), epoch + 1, 0
            tag = " *best*"
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True
                tag = " (early stop)"
        print(f"  {self.label} epoch {epoch + 1}: val macro EER = {v:.4f}{tag}", flush=True)

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.emb.set_weights(self.best_weights)

def tflite_embedder(model_bytes):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    itp = Interpreter(model_content=model_bytes)
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    def run(canvases):
        out = []
        for c in canvases:
            itp.set_tensor(i["index"], np.asarray(c, np.float32).reshape(1, H, W, 1))
            itp.invoke()
            out.append(itp.get_tensor(o["index"])[0].copy())
        return np.array(out)
    return run
''')

md(r'''
## 8. Train (phase 1: head warm-up, phase 2: fine-tune the backbone)

* **Phase 1**: backbone frozen, only the new head learns.
* **Phase 2**: MobileNetV2 layers from `FT_FROM_LAYER` on are trained too (BatchNorm stays frozen), cosine-decayed learning
  rate, early stopping on the validation EER; the best epoch's weights are kept.

Each epoch prints the validation macro EER (lower is better).
''')
code(r'''
def train_embedding(train_writers, val_writers, seed=SEED):
    tf.keras.backend.clear_session()
    set_seeds(seed)
    emb, base = build_embedding()
    inp = layers.Input((H, W, 1))
    train_model = Model(inp, emb(build_augmenter()(inp)), name="train_model")
    loss = weighted_triplet_loss()

    base.trainable = False
    train_model.compile(optimizer=tf.keras.optimizers.AdamW(WARMUP_LR, weight_decay=WEIGHT_DECAY), loss=loss)
    cb1 = ValEER(emb, val_writers, patience=10 ** 6, label="warm-up")
    t0 = time.time()
    train_model.fit(make_dataset(train_writers, seed), steps_per_epoch=STEPS_PER_EPOCH,
                    epochs=WARMUP_EPOCHS, callbacks=[cb1], verbose=2)
    t1 = time.time()

    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= FT_FROM_LAYER and not isinstance(layer, layers.BatchNormalization)
    lr = tf.keras.optimizers.schedules.CosineDecay(FT_LR, FT_EPOCHS * STEPS_PER_EPOCH, alpha=0.01)
    train_model.compile(optimizer=tf.keras.optimizers.AdamW(lr, weight_decay=WEIGHT_DECAY), loss=loss)
    n_trainable = sum(int(np.prod(v.shape)) for v in emb.trainable_weights)
    print(f"fine-tuning {n_trainable:,} of {emb.count_params():,} parameters")
    cb2 = ValEER(emb, val_writers, FT_PATIENCE, best=cb1.best, best_weights=cb1.best_weights, label="fine-tune")
    train_model.fit(make_dataset(train_writers, seed + 1), steps_per_epoch=STEPS_PER_EPOCH,
                    epochs=FT_EPOCHS, callbacks=[cb2], verbose=2)
    info = dict(warmup_hist=cb1.history, ft_hist=cb2.history, best_val_eer=cb2.best,
                best_ft_epoch=cb2.best_epoch, warmup_s=t1 - t0, finetune_s=time.time() - t1,
                trainable_params=n_trainable)
    return emb, info

t_start = time.time()
emb, train_info = train_embedding(train_all, val_all)
print(f"trained in {(time.time() - t_start) / 60:.1f} min | best validation macro EER {train_info['best_val_eer']:.4f} "
      f"(fine-tune epoch {train_info['best_ft_epoch']}; 0 = fine-tuning did not beat the warm-up)")
emb.save(f"{OUT_DIR}/embedding.keras")

hist = train_info["warmup_hist"] + train_info["ft_hist"]
plt.figure(figsize=(7, 3))
plt.plot(range(1, len(hist) + 1), hist, marker="o")
plt.axvline(len(train_info["warmup_hist"]) + 0.5, color="gray", lw=0.8, ls="--", label="fine-tuning starts")
plt.xlabel("epoch"); plt.ylabel("validation macro EER"); plt.legend(); plt.title("Training progress"); plt.show()
''')

md(r'''
## 9. Threshold (balanced, on validation writers) and the final test

λ, the threshold and `k` (steepness of the match %) are chosen on the **validation** writers only. Then the 50 sealed test
writers are scored **once**, with 95 % bootstrap confidence intervals (test writers resampled within each dataset).
''')
code(r'''
E = embed_writers(lambda idx: embed(emb, idx), train_all + val_all + test_all)
val_rows = protocol(E, val_all, seed=0)
LAM, THR, K = choose_policy(val_rows)
print(f"-> lambda {LAM} | balanced threshold {THR:.4f} | k {K:.2f}")

def similarity(score, thr=None, k=None):
    thr = THR if thr is None else thr
    k = K if k is None else k
    return 100.0 / (1.0 + np.exp(k * (np.asarray(score) - thr)))

print("\n== validation writers (used for the choices) ==")
val_metrics = report(val_rows, LAM, THR, "val")

print("\n== TEST writers (sealed until now) ==")
test_rows = protocol(E, test_all, seed=0)
test_metrics = report(test_rows, LAM, THR, "test")

def bootstrap_ci(rows, lam, thr, n=N_BOOT, seed=0):
    """95 % intervals of the macro EER / FAR / FRR, resampling test writers within each dataset."""
    rng = np.random.default_rng(seed)
    idx_of = {int(w): np.where(rows["writer"] == w)[0] for w in np.unique(rows["writer"])}
    w_by_ds = {ds: sorted({int(w) for w in np.unique(rows["writer"][rows["dataset"] == ds])}) for ds in present(rows)}
    vals = {"EER": [], "FAR_skilled": [], "FRR": []}
    for _ in range(n):
        pick = np.concatenate([idx_of[w] for ds in w_by_ds for w in rng.choice(w_by_ds[ds], len(w_by_ds[ds]))])
        r = subset(rows, pick)
        vals["EER"].append(macro_eer(r, lam))
        mr = macro_rates(r, lam, thr)
        vals["FAR_skilled"].append(mr["FAR_skilled"]); vals["FRR"].append(mr["FRR"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}

ci = bootstrap_ci(test_rows, LAM, THR)
print("\n95 % confidence intervals (macro, test):", {k: np.round(v, 3).tolist() for k, v in ci.items()})

train_eer = macro_eer(protocol(E, train_all, repeats={d: 1 for d in DATASETS}), LAM)
print(f"macro EER | train writers {train_eer:.3f} | validation {val_metrics['macro']['EER']:.3f} | "
      f"test {test_metrics['macro']['EER']:.3f}   (train << test would mean overfitting)")

st = score_of(test_rows, LAM)
fig, ax = plt.subplots(1, len(DATASETS), figsize=(16, 3.2))
for a, ds in zip(ax, DATASETS):
    mds = test_rows["dataset"] == ds
    for kind, name, al in ((KIND_GENUINE, "genuine", .6), (KIND_SKILLED, "skilled forgery", .6), (KIND_RANDOM, "other writer", .35)):
        a.hist(st[mds & (test_rows["kind"] == kind)], bins=40, alpha=al, label=name)
    a.axvline(THR, color="k", ls="--"); a.set_title(f"{ds} test writers"); a.legend(fontsize=7)
plt.show()
''')

md("## 10. Export for the app (TFLite + config.json + golden vectors + scores)")
code(r'''
tfl = tf.lite.TFLiteConverter.from_keras_model(emb).convert()
run_tfl = tflite_embedder(tfl)
idx = writer_indices(test_all)
Et = E.copy()
Et[idx] = run_tfl(X[idx, ..., 0])
rows_t = protocol(Et, test_all, seed=0)
tfl_diff = float(np.abs(Et[idx] - E[idx]).max())
tfl_agree = float(np.mean((score_of(rows_t, LAM) <= THR) == (score_of(test_rows, LAM) <= THR)))
print(f"TFLite float32: {len(tfl) // 1024} KB | max embedding diff {tfl_diff:.2e} | decision agreement {tfl_agree:.4f}")
assert tfl_diff < 1e-2 and tfl_agree > 0.995, "TFLite export does not match the Keras model"
with open(f"{OUT_DIR}/signature_embedding.tflite", "wb") as f:
    f.write(tfl)

policy_text = (f"balanced: threshold where the macro share of skilled forgeries accepted equals the macro share of genuine "
               f"signatures rejected (CEDAR / Bengali / Hindi), chosen on {len(val_all)} validation writers; "
               f"results reported on {len(test_all)} untouched test writers")
config = {
    "model_version": "v4",
    "input_height": H, "input_width": W, "input_channels": 1,
    "input_layout": f"NHWC: [batch, {H}, {W}, 1]",
    "input_range": "0-255 float32, binary ink mask (ink 255 with anti-aliased edges, background 0)",
    "model": f"MobileNetV2 alpha={ALPHA} (ImageNet init, fine-tuned from layer {FT_FROM_LAYER}), multi-scale (stride 8 + 16) "
             f"features, 4x8 local patch embedding ({PATCH_DIM}-D per region, L2-normalized); weighted triplet loss "
             f"(skilled forgeries x{SKILLED_WEIGHT}); trained on CEDAR + BHSig260",
    "model_input_adapter": "The model internally concatenates the one grayscale channel three times, then rescales 0-255 to -1..1",
    "tflite_precision": "float32",
    "embedding_dim": EMB_DIM,
    "embedding_normalization": "The TFLite model output is already L2-normalized",
    "reference_protocol": "3 genuine references -> embeddings -> mean -> L2-normalize = centroid",
    "distance": "d_centroid = Euclidean distance between the query embedding and the centroid",
    "reference_spread": "mean of the 3 pairwise Euclidean distances between the reference embeddings",
    "score_lambda": LAM,
    "score_formula": "score = d_centroid - score_lambda * reference_spread",
    "decision": "ACCEPT if score <= threshold, else REJECT",
    "decision_policy": policy_text,
    "target_far": None,
    "threshold": round(THR, 4),
    "similarity_k": round(K, 3),
    "similarity_formula": "100 / (1 + exp(similarity_k * (score - threshold)))",
    "preprocessing_version": PREPROC_VERSION,
    "preprocessing_params": PREPROC,
    "metrics": {"validation": val_metrics, "test": test_metrics, "test_ci95": ci,
                "train_writers_macro_eer": train_eer, "tflite_max_diff": tfl_diff, "note": policy_text},
    "training": {"warmup_epochs": WARMUP_EPOCHS, "finetune_best_epoch": train_info["best_ft_epoch"],
                 "fine_tune_from_layer": FT_FROM_LAYER, "trainable_params": train_info["trainable_params"],
                 "margin": MARGIN, "skilled_weight": SKILLED_WEIGHT,
                 "batch": f"{P_WRITERS} writers x ({K_GEN} genuine + {K_FORG} forged)",
                 "minutes": round((train_info["warmup_s"] + train_info["finetune_s"]) / 60, 1)},
    "datasets": {ds: {"writers": len(writers_of(ds)), "train": len(train_w[ds]), "val": len(val_w[ds]),
                      "test": len(test_w[ds])} for ds in DATASETS},
    "splits": {"train": train_all, "val": val_w, "test": test_w},
}
config = json_safe(config)
with open(f"{OUT_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=2, allow_nan=False)
np.savez_compressed(f"{OUT_DIR}/scores.npz", **{f"val_{k}": v for k, v in val_rows.items()},
                    **{f"test_{k}": v for k, v in test_rows.items()})
print(json.dumps({k: config[k] for k in ("threshold", "similarity_k", "score_lambda", "embedding_dim")}, indent=2))
''')
code(r'''
# Golden test vectors for the app's parity tests (a CEDAR test writer; a parity fixture, not an accuracy measurement)
GOLD = f"{OUT_DIR}/golden"
shutil.rmtree(GOLD, ignore_errors=True)
os.makedirs(GOLD)
rng = np.random.default_rng(7)
ctest = test_w["CEDAR"]
for _ in range(2000):
    w = ctest[rng.integers(len(ctest))]
    refs = rng.choice(data[w]["org"], 3, replace=False)
    qg, qf = rng.choice(np.setdiff1d(data[w]["org"], refs)), rng.choice(data[w]["forg"])
    c_k, s_k = centroid_and_spread(E[refs])
    if (np.linalg.norm(E[qg] - c_k) - LAM * s_k <= THR - 0.03) and (np.linalg.norm(E[qf] - c_k) - LAM * s_k > THR + 0.05):
        break
else:
    print("WARNING: no CEDAR case with a clear genuine-accept / forged-reject pair; using the last candidate "
          "(fine for parity tests, expected.json shows the real decisions)")
other = [x for x in ctest if x != w][0]
cases = {"ref1": refs[0], "ref2": refs[1], "ref3": refs[2],
         "query_genuine": qg, "query_forged": qf, "query_other_writer": rng.choice(data[other]["org"])}

gold, summary = {}, {"threshold": round(THR, 4), "similarity_k": round(K, 3), "score_lambda": LAM, "queries": {}}
te = dict(zip(cases, run_tfl([X[i, ..., 0] for i in cases.values()])))
for name, i in cases.items():
    if paths[i].lower().endswith(".png"):
        shutil.copy(paths[i], f"{GOLD}/{name}.png")             # the installer expects .png
    else:
        cv2.imwrite(f"{GOLD}/{name}.png", to_gray(cv2.imread(paths[i], cv2.IMREAD_UNCHANGED)))
    canvas = preprocess(f"{GOLD}/{name}.png")
    assert np.array_equal(canvas, X[i, ..., 0]), "preprocess is not deterministic / cache is stale"
    cv2.imwrite(f"{GOLD}/{name}_canvas.png", canvas)
    gold[f"canvas_{name}"] = canvas
    gold[f"emb_{name}"] = te[name]
c, spread = centroid_and_spread(np.stack([te["ref1"], te["ref2"], te["ref3"]]))
gold["centroid"], gold["spread"] = c, np.float32(spread)
thr_r, k_r = round(THR, 4), round(K, 3)                       # the app uses the rounded values from config.json
for q in ("query_genuine", "query_forged", "query_other_writer"):
    d = float(np.linalg.norm(te[q] - c))
    sc = d - LAM * spread
    summary["queries"][q] = dict(d_centroid=round(d, 5), score=round(sc, 5),
                                 d_each=[round(float(np.linalg.norm(te[q] - te[r])), 5) for r in ("ref1", "ref2", "ref3")],
                                 similarity=round(float(100 / (1 + np.exp(k_r * (sc - thr_r)))), 3),
                                 accepted=bool(sc <= thr_r))
summary["spread"] = round(spread, 5)
np.savez_compressed(f"{GOLD}/test_vectors.npz", **gold)
with open(f"{GOLD}/expected.json", "w") as f:
    json.dump(summary, f, indent=2)
shutil.make_archive(f"{OUT_DIR}/golden", "zip", GOLD)
print(json.dumps(summary, indent=2))

# copy what the app installer needs into the Windows project (models/v4)
os.makedirs(MODELS_OUT, exist_ok=True)
for f in ("signature_embedding.tflite", "config.json", "scores.npz", "golden.zip", "embedding.keras"):
    shutil.copy2(f"{OUT_DIR}/{f}", f"{MODELS_OUT}/{f}")
shutil.copytree(GOLD, f"{MODELS_OUT}/golden", dirs_exist_ok=True)
print("copied to", MODELS_OUT)
''')

md("## 11. Sanity checks and summary")
code(r'''
assert not (set(train_all) & set(test_all)) and not (set(val_all) & set(test_all)) and not (set(train_all) & set(val_all))
print("1. train / validation / test writers are disjoint: OK")
print("2. embedding std (collapse if << 0.01):", round(float(E[writer_indices(test_all)].std(axis=0).mean()), 4))
sh = dict(test_rows); sh["kind"] = np.random.default_rng(0).permutation(test_rows["kind"])
print("3. macro EER with shuffled labels (should be ~0.5):", round(macro_eer(sh, LAM), 3))
print(f"4. TFLite max embedding diff {tfl_diff:.2e} | decision agreement {tfl_agree:.4f}")
print("5. files in", MODELS_OUT, ":", sorted(os.listdir(MODELS_OUT)))

m = test_metrics["macro"]
print("\n====== RESULT (50 test writers: not used for any v4 training or threshold choice; "
      "the same test writers as earlier versions) ======")
print(f"EER {m['EER']:.3f} (95 % CI {ci['EER'][0]:.3f}-{ci['EER'][1]:.3f}) | AUC {m['AUC']:.3f}")
print(f"at the balanced threshold: skilled forgeries accepted {m['FAR_skilled']:.1%} "
      f"(CI {ci['FAR_skilled'][0]:.1%}-{ci['FAR_skilled'][1]:.1%}) | genuine rejected {m['FRR']:.1%} "
      f"(CI {ci['FRR'][0]:.1%}-{ci['FRR'][1]:.1%}) | other writers accepted {m['FAR_random']:.1%}")
for ds in DATASETS:
    t = test_metrics[ds]
    print(f"  {ds:8s} EER {t['EER']:.3f} | forgeries accepted {t['FAR_skilled']:.1%} | genuine rejected {t['FRR']:.1%}")
print("\nNext (Windows PowerShell, project folder):  python tools/install_model.py models/v4")
''')


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"v4-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
