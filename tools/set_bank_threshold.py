"""Change the bank policy (target skilled-forgery FAR) of a v3 export without retraining.

  python tools/set_bank_threshold.py models/v3 0.10

Runs the notebook's own §7 helpers and §11b cell (calibration on the deployed model) on <export>/scores.npz, rewriting <export>/config.json and
<export>/golden/expected.json (+ golden.zip). The original config is kept once as config_original.json.
Then install into the app with:  python tools/install_model.py models/v3
Needs numpy, scikit-learn, opencv-python and tensorflow (the notebook's setup cell imports them).
"""
import json, os, shutil, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebook", "waQ3ly.ipynb")


def cell(marker):
    cells = json.load(open(NB, encoding="utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"]))


def main(export, target):
    export = os.path.abspath(export)
    if not os.path.isdir(os.path.join(export, "golden")) and os.path.exists(os.path.join(export, "golden.zip")):
        zipfile.ZipFile(os.path.join(export, "golden.zip")).extractall(os.path.join(export, "golden"))
    backup = os.path.join(export, "config_original.json")
    if not os.path.exists(backup):
        shutil.copy2(os.path.join(export, "config.json"), backup)

    os.environ["WAQ3LY_OUT"] = export
    ns = {"__name__": "__main__"}
    exec(cell("BACKBONE_WEIGHTS ="), ns)                       # §1 setup (constants, imports)
    exec(cell("KIND_SKILLED, KIND_GENUINE, KIND_RANDOM"), ns)  # §7 evaluation helpers + policy functions
    src = cell("def apply_bank_policy")
    assert "NEW_TARGET_FAR = TARGET_FAR" in src
    exec(src.replace("NEW_TARGET_FAR = TARGET_FAR", f"NEW_TARGET_FAR = {float(target)!r}"), ns)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
