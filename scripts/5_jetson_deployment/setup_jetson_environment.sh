#!/usr/bin/env bash
# One-time setup on the Jetson, run from the unpacked bundle folder:
#     bash scripts/5_jetson_deployment/setup_jetson_environment.sh
# Checks what JetPack already provides (CUDA PyTorch, TensorRT), then installs the
# pinned Ultralytics WITHOUT replacing NVIDIA's PyTorch build.
set -u
PY=${PY:-python3}
ok()   { echo "  [ok]   $*"; }
fail() { echo "  [FAIL] $*"; exit 1; }

echo "== device"
tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
head -1 /etc/nv_tegra_release 2>/dev/null || echo "  (no /etc/nv_tegra_release: is this a Jetson?)"
$PY -V

echo "== PyTorch with CUDA (must come from NVIDIA's Jetson wheel; PyPI torch is CPU-only on aarch64)"
if $PY -c "import torch,sys; print('  torch', torch.__version__, 'CUDA', torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 1)"; then
    ok "GPU visible to torch"
else
    fail "torch missing or without CUDA. Install NVIDIA's PyTorch for your JetPack (https://docs.ultralytics.com/guides/nvidia-jetson/), or run inside the Ultralytics Jetson docker image, then re-run this script."
fi

echo "== TensorRT python bindings (part of JetPack)"
$PY -c "import tensorrt; print('  TensorRT', tensorrt.__version__)" && ok "tensorrt importable" \
    || fail "import tensorrt failed: sudo apt install python3-libnvinfer (or create the venv with --system-site-packages)"

echo "== torchvision (NVIDIA/Ultralytics Jetson wheel matching your torch)"
$PY -c "import torchvision; print('  torchvision', torchvision.__version__)" && ok "torchvision importable" \
    || fail "torchvision missing: install the Jetson wheel that matches your torch (same guide). Do NOT pip install torchvision from PyPI: it replaces the CUDA torch."

echo "== Ultralytics 8.4.233, installed WITHOUT its dependencies so pip cannot swap NVIDIA's torch or JetPack's OpenCV"
$PY -m pip install --no-deps "ultralytics==8.4.233" || fail "pip install failed (internet?)"
$PY -m pip install matplotlib pillow pyyaml requests scipy psutil polars ultralytics-thop onnx onnxslim || fail "pip install failed"
$PY -c "import cv2" 2>/dev/null || $PY -m pip install opencv-python
$PY -c "import torch; assert torch.cuda.is_available()" || fail "the CUDA torch was replaced: reinstall NVIDIA's wheel"

# Jetson torch builds are compiled against NumPy 1.x; a NumPy 2 pulled in by pip breaks them.
if ! $PY -c "import numpy, torch; torch.from_numpy(numpy.zeros(2))" 2>/dev/null; then
    echo "  NumPy incompatible with this torch build -> installing numpy<2"
    $PY -m pip install "numpy<2" || fail "numpy downgrade failed"
fi
$PY -c "import ultralytics, numpy, cv2; print('  ultralytics', ultralytics.__version__, '| numpy', numpy.__version__, '| opencv', cv2.__version__)"
$PY -c "import cv2, re, sys; sys.exit(0 if re.search(r'GStreamer:\s+YES', cv2.getBuildInformation()) else 1)" \
    && ok "OpenCV has GStreamer (CSI camera: --source csi:0)" \
    || echo "  [info] this OpenCV has no GStreamer: video files and USB cameras work, a CSI camera does not (see README)"

echo "== tools"
if [ -x /usr/src/tensorrt/bin/trtexec ] || command -v trtexec >/dev/null; then ok "trtexec (2:4 sparsity test)"; else echo "  [info] trtexec not found: the sparsity test is skipped"; fi
command -v tegrastats >/dev/null && ok "tegrastats (power)" || echo "  [info] tegrastats not found: no power numbers"

echo "== power mode (for the report use MAXN: sudo nvpmodel -m 0 && sudo jetson_clocks)"
nvpmodel -q 2>/dev/null || sudo nvpmodel -q 2>/dev/null || echo "  (nvpmodel needs sudo)"
echo "== setup done"
