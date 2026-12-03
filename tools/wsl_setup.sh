#!/usr/bin/env bash
# One-time setup of a GPU TensorFlow environment for training waQ3ly inside WSL 2 (Ubuntu 24.04).
# Run inside Ubuntu:  bash "/mnt/d/DL/DL Bouns/tools/wsl_setup.sh"
# Needs: the normal Windows NVIDIA driver (do NOT install a Linux NVIDIA driver inside WSL).
set -euo pipefail

VENV="$HOME/waq3ly-venv"
WORK="$HOME/waq3ly"                       # datasets + cache live on the Linux disk (much faster than /mnt/d)

echo "== 1/4 system packages"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip libgl1 libglib2.0-0 unzip

echo "== 2/4 Python environment: $VENV"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
# tensorflow[and-cuda] brings its own CUDA + cuDNN libraries; only the Windows driver is needed.
pip install "tensorflow[and-cuda]" opencv-python-headless scikit-learn matplotlib pillow jupyterlab ipykernel ai-edge-litert
# TF 2.21 does not search every pip CUDA folder (e.g. libcusolver.so.11 is missed -> "GPUs: []"):
# add them all to LD_LIBRARY_PATH whenever the venv is activated.
if ! grep -q "waq3ly-cuda-libs" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<'HOOK'
# waq3ly-cuda-libs: let TensorFlow find the pip-installed CUDA libraries
_nv="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia"
if [ -d "$_nv" ]; then
  export LD_LIBRARY_PATH="$(ls -d "$_nv"/*/lib | paste -sd:)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _nv
HOOK
fi
source "$VENV/bin/activate"

echo "== 3/4 folders"
mkdir -p "$WORK/dataset" "$WORK/exports_v3" "$WORK/my_signatures/references" "$WORK/my_signatures/queries"

echo "== 4/4 GPU check"
nvidia-smi || echo "nvidia-smi not found: update the Windows NVIDIA driver"
python - <<'EOF'
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", gpus)
if gpus:
    x = tf.random.normal((2048, 2048))
    print("matmul on GPU OK:", float(tf.reduce_sum(x @ x)) != 0.0)
else:
    print("NO GPU visible to TensorFlow")
EOF

cat <<EOF

Done. Next:
  1. Copy the dataset zips to $WORK/dataset/   (e.g.  cp /mnt/d/path/to/*.zip $WORK/dataset/)
  2. Start Jupyter:  source $VENV/bin/activate && cd "/mnt/d/DL/DL Bouns/notebook" && \\
       WAQ3LY_ROOT=$WORK jupyter lab --no-browser
     then open the http://localhost:8888/... link it prints in your Windows browser.
EOF
