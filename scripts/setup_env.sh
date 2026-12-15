#!/bin/bash
# Clones and prepares all external open-source dependencies.
# Run once, then set the printed environment variables in your shell profile.
# set -e

# WORKDIR="${1:-$HOME/ps1_external}"
# mkdir -p "$WORKDIR" && cd "$WORKDIR"

echo "==> Cloning baseline repo (LHM recommended for 16GB VRAM budget)"
git clone https://github.com/aigc3d/LHM.git

echo "==> Cloning SMPL-X"
git clone https://github.com/vchoutas/smplx.git
pip install -e smplx

echo "==> Cloning SMPLer-X (body fitting fallback)"
git clone https://github.com/caizhongang/SMPLer-X.git

echo "==> Cloning Sapiens (normal map estimator)"
git clone https://github.com/facebookresearch/sapiens.git

echo "==> Cloning ArcFace (insightface) — training-time identity loss"
git clone https://github.com/deepinsight/insightface.git

echo "==> Cloning AdaFace — eval-only identity model (do NOT reuse ArcFace for eval)"
git clone https://github.com/mk-minchul/AdaFace.git

echo "==> Installing PyTorch3D (differentiable rendering)"
pip install "git+https://github.com/facebookresearch/pytorch3d.git"

echo "==> Cloning NoW evaluation script (official face benchmark)"
git clone https://github.com/soubhiksanyal/now_evaluation.git

echo "==> Cloning ECON (optional alternative baseline)"
git clone https://github.com/YuliangXiu/ECON.git

# echo ""
# echo "=== Now download pretrained checkpoints per each repo's own README ==="
# echo "=== (SMPL-X body model files require a license agreement at https://smpl-x.is.tue.mpg.de ) ==="
# echo ""
# echo "Add these to your shell profile, pointing at the clones above:"
# echo "  export LHM_REPO=$WORKDIR/LHM"
# echo "  export ECON_REPO=$WORKDIR/ECON"
# echo "  export SMPLERX_REPO=$WORKDIR/SMPLer-X"
# echo ""
# echo "AMASS motion data: register and download manually at https://amass.is.tue.mpg.de"
# echo "4D-DRESS dataset: request access at https://eth-ait.github.io/4d-dress/"

# pip install trimesh scipy numpy open3d
