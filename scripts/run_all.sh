#!/bin/bash
# Reproduces every number in docs/results.md (after Stage 1 / LHM has produced outputs/baseline/mesh.ply).
# Run from the project root:  bash scripts/run_all.sh
# Needs: env/ (see README "Setup"), models/smplx, pretrained/{model.onnx, adaface_ir101_ms1mv2.ckpt, sapiens/...}
set -euo pipefail
cd "$(dirname "$0")/.."
W=$PWD
export HOME=$W/.home XDG_CACHE_HOME=$W/.home/.cache TMPDIR=$W/.tmp
mkdir -p "$TMPDIR"
PY=${PY:-$W/env/bin/python}
ARC=${ARC:-pretrained/model.onnx}
ADA=${ADA:-pretrained/adaface_ir101_ms1mv2.ckpt}
SAPIENS=${SAPIENS:-pretrained/sapiens/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2}
EVAL2=$HOME/.insightface/models/buffalo_l/w600k_r50.onnx      # downloaded by insightface on first use
MAIN=${MAIN:-inputs/test.jpeg}
# extra subjects for the multi-subject average (LHM example photos: full body, one person)
EXTRA=${EXTRA:-"LHM/train_data/example_imgs/000057.png LHM/train_data/example_imgs/0000_test.png LHM/train_data/example_imgs/11.JPG LHM/train_data/example_imgs/000000_half2.jpg LHM/train_data/example_imgs/00000_half.png LHM/train_data/example_imgs/video_image_20240913__-videos_clips__-data__-326594731337_0.png LHM/train_data/example_imgs/yl.jpg"}
AMASS=smplx/transfer_data/support_data/github_data/amass_sample.npz

# ONLY_TRACK_C=1 skips steps 0-3 (normals, Track A, baseline identity), e.g. to re-run Track C alone
if [ "${ONLY_TRACK_C:-0}" != 1 ]; then
# 0. Sapiens normals for every subject
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'NO GPU visible to torch: refusing to run on CPU (set ALLOW_CPU=1 to force)')" \
  || [ "${ALLOW_CPU:-0}" = 1 ]
MISSING=""
for img in $MAIN $EXTRA; do s=$(basename "${img%.*}"); [ -f outputs/normals/${s}_normal.png ] || MISSING="$MISSING $img"; done
[ -z "$MISSING" ] || $PY scripts/predict_normals.py --ckpt $SAPIENS --images $MISSING --out_dir outputs/normals
# insightface detector + w600k_r50 recogniser (2nd eval-only network) are fetched once into $HOME/.insightface
$PY -c "from insightface.app import FaceAnalysis as F; F(name='buffalo_l', providers=['CPUExecutionProvider']).prepare(ctx_id=-1)"
[ -f "$EVAL2" ] || echo "WARNING: $EVAL2 missing, Eval-2 column will be empty"

run_a () {   # subject_name image out_variant extra-args...
  local name=$1 img=$2 var=$3; shift 3
  local stem; stem=$(basename "${img%.*}")
  [ -f outputs/track_a/$name/$var/metrics.json ] && { echo "skip $name/$var"; return; }
  E2=""; [ -f "$EVAL2" ] && E2="--eval2_ckpt $EVAL2"
  $PY scripts/run_track_a.py --image "$img" --out outputs/track_a/$name/$var --smplx_model_path models \
      --arcface_ckpt $ARC --adaface_ckpt $ADA $E2 --normal_map outputs/normals/${stem}_normal.png "$@"
}
V1="--precond_geo 0 --precond_tex 0 --lambda_anchor 0 --lambda_sym 0 --no_eot --lambda_normal 0"

# 1. Track A, main subject: ours + ablations
N=$(basename "${MAIN%.*}")
run_a $N $MAIN full
run_a $N $MAIN v1_kaggle_method $V1
run_a $N $MAIN no_id          --lambda_id 0
run_a $N $MAIN no_normal      --lambda_normal 0
run_a $N $MAIN no_photo       --lambda_photo 0
run_a $N $MAIN no_precond     --precond_geo 0 --precond_tex 0
run_a $N $MAIN no_anchor_sym  --lambda_anchor 0 --lambda_sym 0
run_a $N $MAIN no_eot         --no_eot
run_a $N $MAIN front_only     --yaws 0
run_a $N $MAIN yaws3          --yaws -15 0 15
run_a $N $MAIN smooth0        --lambda_smooth 0
run_a $N $MAIN smooth0.5      --lambda_smooth 0.5

# 2. Track A, other subjects: ours vs the first method
for img in $EXTRA; do
  s=$(basename "${img%.*}")
  run_a $s $img full || echo "Track A failed on $img (no face?)"
  run_a $s $img v1_kaggle_method $V1 || true
done

# 3. Stage-1 baseline scored with the same identity metric (EWA splatting, and the old disk splats)
for mode in ewa disk; do
  $PY scripts/eval_baseline_identity.py --image $MAIN --mesh outputs/baseline/mesh.ply --adaface_ckpt $ADA \
      --out outputs/baseline_identity_$mode --render_mode $mode --compare outputs/track_a/$N/full
done
fi   # ONLY_TRACK_C

$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'NO GPU visible to torch')" || [ "${ALLOW_CPU:-0}" = 1 ]
# 4. Track C on the LHM avatar
C="--mesh outputs/baseline/mesh.ply --mesh_pose canonical --fit_body --smplx_model_path models"
$PY scripts/run_track_c.py $C --motion $AMASS --stride 10 --out outputs/track_c_lhm
$PY scripts/run_track_c.py $C --motion twist --out outputs/track_c_lhm_twist
$PY scripts/run_track_c.py $C --motion bank --out outputs/track_c_lhm_bank
$PY scripts/run_track_c.py $C --motion $AMASS --stride 10 --k 1 --out outputs/track_c_lhm_k1
$PY scripts/run_track_c.py $C --motion $AMASS --stride 10 --mesh_kind points --out outputs/track_c_lhm_points

# 5. Track C against 3D ground truth (synthetic SMPL-X + D subject built from the LHM avatar; GT skinned with
#    LBS and with DQS; limbs-apart source poses; pose bank + AMASS + twist targets)
$PY scripts/eval_track_c_synthetic.py --track_c_dir outputs/track_c_lhm --motion $AMASS --twist \
    --out outputs/track_c_gt_eval
# same with a loose garment (+3 cm on torso / upper arms / thighs): the LHM subject's clothes are tight
$PY scripts/eval_track_c_synthetic.py --track_c_dir outputs/track_c_lhm --twist --extra_garment_cm 3 \
    --out outputs/track_c_gt_eval_loose

# 6. Tables
$PY scripts/collect_results.py --outputs outputs --md docs/results.md
