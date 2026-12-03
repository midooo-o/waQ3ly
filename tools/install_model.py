"""Install a notebook export (e.g. models/v4) into the Android app.

  python tools/install_model.py models/v4

Copies:
  <export>/signature_embedding.tflite, config.json   -> app/src/main/assets/
    (config.json gets the app's camera-photo adaptations, app_pipeline.APP_PREPROC, in preprocessing_params)
  <export>/golden/expected.json + embeddings         -> app/src/test/resources/golden/ (JVM scoring test)
  golden raw images + canvases + embeddings + expected -> app/src/androidTest/assets/golden/ (on-device tests)
and regenerates the preprocessing parity fixtures (needs numpy + opencv-python).
"""
import json, os, shutil, subprocess, sys
import numpy as np

import app_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "app", "src", "main", "assets")
TEST_RES = os.path.join(ROOT, "app", "src", "test", "resources", "golden")
ANDROID_TEST = os.path.join(ROOT, "app", "src", "androidTest", "assets", "golden")
NAMES = ["ref1", "ref2", "ref3", "query_genuine", "query_forged", "query_other_writer"]


def main(export):
    export = os.path.abspath(export)
    gold = os.path.join(export, "golden")
    required = [os.path.join(export, f) for f in ("signature_embedding.tflite", "config.json")] + \
               [os.path.join(gold, f) for f in ("test_vectors.npz", "expected.json")] + \
               [os.path.join(gold, n + ".png") for n in NAMES]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        sys.exit("missing files:\n  " + "\n  ".join(missing))

    cfg = json.load(open(os.path.join(export, "config.json")))
    print(f"installing model {cfg.get('model_version')} | threshold {cfg['threshold']} | k {cfg['similarity_k']} "
          f"| lambda {cfg.get('score_lambda', 0)}")

    shutil.copy2(os.path.join(export, "signature_embedding.tflite"), os.path.join(ASSETS, "signature_embedding.tflite"))
    app_cfg = dict(cfg, preprocessing_params=app_pipeline.with_app_preproc(cfg["preprocessing_params"]))
    with open(os.path.join(ASSETS, "config.json"), "w") as f:
        json.dump(app_cfg, f, indent=2)

    z = np.load(os.path.join(gold, "test_vectors.npz"))
    vectors = {"embeddings": {n: z[f"emb_{n}"].astype(float).tolist() for n in NAMES},
               "centroid": z["centroid"].astype(float).tolist(), "spread": float(z["spread"])}
    for d in (TEST_RES, ANDROID_TEST):
        os.makedirs(d, exist_ok=True)
        shutil.copy2(os.path.join(gold, "expected.json"), os.path.join(d, "expected.json"))
        json.dump(vectors, open(os.path.join(d, "embeddings.json"), "w"))
    for n in NAMES:  # raw images + canvases exactly as fed to the model in Python
        shutil.copy2(os.path.join(gold, f"{n}.png"), os.path.join(ANDROID_TEST, f"{n}.png"))
        shutil.copy2(os.path.join(gold, f"{n}_canvas.png"), os.path.join(ANDROID_TEST, f"{n}_canvas.png"))

    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "make_parity_fixtures.py"), export])
    # camera-photo fixtures depend on the model and threshold (needs pillow + tensorflow)
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "make_camera_fixtures.py"), export])
    print("done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "v4"))
