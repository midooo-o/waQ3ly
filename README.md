# waQ3ly (وقّعلي) — Offline Signature Verification

**waQ3ly** is an academic Android app (Kotlin, Jetpack Compose, TensorFlow Lite): a questioned signature is compared
with **3 genuine signatures** of the same person and the app answers **ACCEPTED** or **REJECTED**, fully on-device.

The model (v4) is trained with metric learning on **CEDAR + BHSig260** in `notebook/waQ3ly_v4.ipynb` (generated from
`tools/build_v4_notebook.py`, trained locally on an RTX 4060 in WSL 2, see section 8). The notebook exports
`signature_embedding.tflite` + `config.json`; the app reads everything (preprocessing settings, threshold) from
`config.json`. The executed notebook keeps the outputs of the training run,
except two figures that showed signatures from the datasets.

---

## 1. Results (model v4, balanced threshold)

**Balanced threshold** (the supervisor asked for a model that is not too strict): the threshold where the share of
skilled forgeries accepted equals the share of genuine signatures rejected, chosen on 40 **validation** writers. The
numbers below are on **50 test writers** (10 CEDAR, 20 Bengali, 20 Hindi) that were not used for any v4 training or
threshold choice (earlier versions were evaluated on the same writers). 95 % confidence intervals: bootstrap over
test writers.

| Test writers | Skilled forgeries accepted | Other writers accepted | Genuine rejected | EER | AUC |
|---|---|---|---|---|---|
| CEDAR | 10.4 % | 0.0 % | 14.8 % | 0.121 | 0.945 |
| Bengali | 11.8 % | 0.2 % | 6.4 % | 0.081 | 0.971 |
| Hindi | 7.8 % | 0.0 % | 2.8 % | 0.048 | 0.990 |
| **Macro average** | **10.0 %** (5.7–14.9) | **0.1 %** | **8.0 %** (3.9–13.6) | **0.083** (0.056–0.112) | **0.969** |

**Compared with v3** (same 50 test writers): EER 0.207 → **0.083**, AUC 0.877 → **0.969**. v3 used a strict "bank"
policy (≤ 10 % forgeries accepted) that rejected ~40 % of genuine signatures; v4 rejects 8 % at the same forgery rate.

**What changed, and why it helped**: v3's final model only trained its last layer (the MobileNetV2 backbone stayed
ImageNet) and underfitted. v4 fine-tunes the backbone, uses multi-scale features and a local-patch embedding, weights
skilled forgeries ×1.5 in the loss, and uses binary-ink preprocessing (scans, BHSig and phone photos look alike).
Training EER 0.009 vs test 0.083: the model fits its training writers closely, but validation (0.087) and test agree.
Ideas for the multi-scale / patch head and the skilled-forgery weight were adapted from a classmate's model.

## 2. Data

| Dataset | Writers | Per writer | Use (train / validation / test) |
|---|---|---|---|
| CEDAR (Kalera, Srihari & Xu, 2004) | 55 | 24 genuine + 24 skilled forgeries | 38 / 7 / 10 |
| BHSig260 Bengali (Pal et al., 2016) | 100 | 24 genuine + 30 skilled forgeries | 68 / 12 / 20 |
| BHSig260 Hindi (Pal et al., 2016) | 160 | 24 genuine + 30 skilled forgeries | 119 / 21 / 20 |

Note: BHSig260 names writer 123's genuine files `H-S-124-G-*`; the notebook takes the writer id from the folder.

**Data not included**: this repository contains no signature images from CEDAR or BHSig260 (they belong to real people);
get the datasets from their authors. The test fixtures made from them are therefore also left out: after a fresh clone
`PreprocessorParityTest` runs on the synthetic cases only, and `GoldenOnDeviceTest` is skipped. Training (section 8)
and `tools/install_model.py` recreate them.

## 3. Model and training

| | |
|---|---|
| Backbone | MobileNetV2 (α = 1.0), ImageNet initialization, **fine-tuned from layer 36** (BatchNorm frozen) |
| Head | features at stride 8 (`block_5_add`) and 16 (`block_12_add`) → Conv 3×3 (96) + BN + ReLU → 4×8 regions → Conv 1×1 (16) → each region L2-normalized → **512-D unit vector** |
| Training | dataset-balanced P×K batches (12 writers × (5 genuine + 3 skilled forgeries), half CEDAR), batch-all triplet loss, margin 0.30, own skilled forgeries ×1.5; 4 warm-up epochs (head only) + fine-tuning with cosine LR and early stopping on validation EER (best: epoch 15, 7.7 min on an RTX 4060 laptop) |
| Augmentation | stroke width, translation, rotation, zoom |
| Input | `[1, 128, 256, 1]` float32, 0–255 binary ink (channel ×3 and rescaling to −1..1 inside the model) |
| Output | `[1, 512]` L2-normalized embedding, 2.6 MB float32 TFLite (99.9 % same decisions as Keras) |

## 4. Decision (identical in the notebook and the app)

```
centroid = L2normalize(mean(e_ref1, e_ref2, e_ref3))
spread   = mean pairwise distance between the 3 reference embeddings
score    = ||e_test - centroid|| - λ · spread        λ = 0.25
ACCEPTED if score <= 0.5774, otherwise REJECTED
match %  = 100 / (1 + exp(k · (score - threshold)))   k = 15.5 (50 % exactly at the threshold)
```

**Reference check**: before verifying, each genuine signature is scored the same way against the other two
(`SignatureScoring.checkReferences`). One that the other two would reject is flagged ("looks different from the other
two"): a wrong photo, another person, or an unusual signature. It is a warning only; verification still works.

## 5. Preprocessing v4 (identical in Python and Kotlin)

`preprocess()` in the notebook and `ml/SignaturePreprocessor.kt` implement the same steps (settings in `config.json`,
`preprocessing_params`): grayscale (alpha composited on white) → cap at 800 px (`INTER_AREA`) → **3×3 median filter** →
illumination normalization (Gaussian background, `img·255/bg`) → invert → ink mask `≥ max(Otsu, 45)` → drop specks
< 15 px → crop to the ink → **binary ink** (255) fitted into 128×256 with a **4 px margin**, aspect ratio kept, centred
(`INTER_AREA` gives smooth stroke edges). Older configs without these keys keep the v2/v3 behaviour.

**Camera-photo adaptations (app only, `tools/app_pipeline.py`)**: everyday blue ballpoint is bright in luminance, so on
a bluish phone photo the fixed floor of 45 (tuned on dark scanned ink) kept only the stroke cores and the model saw a
dashed signature (a genuine ballpoint photo scored 1.20 → rejected). The app therefore adds, via extra
`preprocessing_params` keys that `tools/install_model.py` merges into `config.json`:
- `darkest_channel`: ink is read from min(R, G, B) instead of luminance (identical on gray scans);
- `ink_floor_*`: the floor scales with the ink's own contrast, `45 · min(1, level / 90)` (≥ 15), where `level` is the
  90th-percentile rank of the candidate ink. Training scans have `level` ≥ 90 almost always (CEDAR minimum ≈ 70), so they
  keep the fixed floor; a `level` below 35 is noise (blank-paper grain ≈ 25) and also keeps it;
- fewer ink pixels than one minimal blob (15 px) counts as "no signature".

All parity fixtures made of scans are pixel-identical with and without these keys. Older configs without them keep the
fixed floor.

**Manual crop**: in the app the confirmed crop is **cut out of the decoded photo first** (≥ 1600 px long side) and only
the crop is preprocessed, so a signature that covers part of the photo keeps its thin strokes instead of being shrunk
with the whole photo to 800 px. (`preprocess(img, roi=...)` / `preprocessArgb(..., roi)` still support the older
mask-only crop, used by the parity tests.)

**Signature box (app only)**: the app also finds the main cluster of strokes (blobs far from it, such as a stain or a
page edge, are ignored) for the suggested crop, the auto-cropped photo and the "signature too small" check.

**Parity** (`PreprocessorParityTest`, fixtures from `tools/make_parity_fixtures.py`): Kotlin vs Python on real CEDAR
scans and synthetic edge cases, with identical crop boxes and ≥ 99.9 % of pixels within ±2. A case may differ by a
1-pixel crop box (OpenCV's fixed-point Gaussian vs the float port can flip one edge pixel); that is accepted only when
the box is within 1 px and every ink pixel has ink within 1 px on the other side.

**Camera photos** (`tools/make_camera_fixtures.py`): the golden scans turned into 12 MP phone photos (dark blue and
everyday ballpoint blue ink, grey shadowed paper, noise, blur, JPEG, EXIF rotation). The on-device test follows the
app's flow (suggested box → crop-first → preprocessing) and checks that it gives the same decisions as Python: genuine
photos accepted (ballpoint 0.276, was 1.202 before the adaptations), forged photos rejected, and a signature covering
~6 % of the photo width refused as too small.

## 6. App

- **Paper-and-ink design**: light cheque-paper background, navy ink, serif titles; the verdict is a rubber stamp
  (ACCEPTED green / REJECTED red) with a match meter, the closest genuine signature, and the tested reliability of the
  model (from `config.json`). Technical details (score, threshold, distances) are folded away.
- Every signature can be **chosen from the gallery or taken with the camera** (the camera app writes the full-resolution
  photo into the app's private cache; no camera permission needed).
- **Crop step** after every photo, starting from the detected signature box; only ink inside the box is used.
- Each card shows the photo next to **what the model sees**; progress "n of 4 signatures ready".
- **Reference check alert** on the upload and result screens when one genuine signature does not match the other two.
- **Photo quality check**: if a signature would have to be enlarged more than 1.5× to fill the canvas, the app asks for
  a retake; between 1.0× and 1.5× it warns.
- **Survives Android killing the app** (e.g. while the camera is open): the screen and every photo + crop are kept in
  `SavedStateHandle` and rebuilt when the app is reopened.
- Memory-safe decoding (subsampled, EXIF orientation), background model loading, serialized TFLite calls, reference
  embeddings cached while only the questioned signature changes.

```
app/src/main/java/com/example/waq3ly/
├── MainActivity.kt
├── ml/  ModelConfig.kt · ImageOps.kt · SignaturePreprocessor.kt · SignatureVerifier.kt · VerificationResult.kt · BitmapUtils.kt
└── ui/  screens · components · theme · viewmodel
```

## 7. Build, test, run

```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
.\gradlew.bat assembleDebug                 # build
.\gradlew.bat testDebugUnitTest             # JVM: preprocessing parity, scoring, golden decisions, config
.\gradlew.bat connectedDebugAndroidTest     # emulator/device: TFLite, raw scans and camera photos -> decisions vs notebook
```

## 8. Training v4 locally (WSL 2 + NVIDIA GPU)

`notebook/waQ3ly_v4.ipynb` is generated from `tools/build_v4_notebook.py` (edit the .py, then
`python tools/build_v4_notebook.py`). Its preprocessing cell is the Python source of truth for the app's
`SignaturePreprocessor.kt` (v4: binary ink, 3x3 median, 4 px margin, no smart crop).

**One-time setup** (Windows 11 + NVIDIA driver; do not install a Linux NVIDIA driver inside WSL):

```powershell
wsl --install -d Ubuntu-24.04
```

Then, inside Ubuntu: `bash "/mnt/d/DL/DL Bouns/tools/wsl_setup.sh"` (Python venv `~/waq3ly-venv`, TensorFlow with CUDA,
Jupyter; it ends with a GPU check that must list `GPU:0`).

**Data**: copy the dataset zips (CEDAR + BHSig260) into Ubuntu, e.g.
`cp /mnt/c/Users/<you>/Downloads/archive*.zip ~/waq3ly/dataset/`. The notebook extracts them and removes duplicates.

**Train** (inside Ubuntu):

```bash
source ~/waq3ly-venv/bin/activate
cd "/mnt/d/DL/DL Bouns/notebook"
jupyter lab --no-browser
```

Open the `http://localhost:8888/lab?token=...` link in a Windows browser, open `waQ3ly_v4.ipynb`, *Run → Run All Cells*.
The first run preprocesses all 16,680 images once (cached in `~/waq3ly/exports_v4/`). Outputs go to
`~/waq3ly/exports_v4/` and are copied to `models/v4/` at the end. Keep the laptop plugged in.

**Install into the app** (Windows PowerShell, project folder):

```powershell
python tools/install_model.py models/v4
```

It copies the model and config into the app, the golden vectors into the tests, and regenerates the parity and
camera-photo fixtures. Then run the tests (section 7). Tools need `numpy`, `opencv-python`, `pillow` and `tensorflow`.

## 9. Limitations

- About 1 in 10 skilled forgeries is still accepted and about 1 in 12 genuine signatures is refused (test writers,
  balanced threshold); CEDAR, the dataset closest to real paper scans, is the hardest (EER 0.12). Real systems use such
  a score as decision support with human review.
- The 50 test writers are the same as for earlier versions, so they are held out from v4 training and calibration but
  not from the project as a whole; a fresh split would give a cleaner final number.
- Trained on scanned datasets. Camera photos are handled by the same preprocessing (verified with synthetic phone
  photos), but real-world photos still differ (perspective, glare, textured paper): fill the frame with the signature,
  use white paper and even light.
- The main levers for accuracy are a larger model / higher input resolution and more diverse training writers.
- Academic project, not intended for an app store release.
