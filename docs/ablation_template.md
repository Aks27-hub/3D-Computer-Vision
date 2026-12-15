# Ablation Tables — fill these in for the report (25% of grade)

## Track A — Face Detail & Identity

| Variant | L_normal only | L_id only | Joint (ours) |
|---|---|---|---|
| NoW median error (mm) | | | |
| Identity cos-sim (AdaFace, mean over ±15°/±30°) | | | |
| Identity cos-sim, min over views | | | |

| Yaw-angle set ablation | {0} | {-15,0,15} | {-30,-15,0,15,30} (ours) |
|---|---|---|---|
| Identity cos-sim (AdaFace) | | | |

| Loss weight (lambda_smooth) | 0.0 | 0.15 (ours) | 0.5 |
|---|---|---|---|
| Normal error (deg) | | | |
| Visual artefacts (qualitative) | | | |

## Track C — Animation-Ready

| Skinning method | LBS | DQS (ours) |
|---|---|---|
| Mean volume ratio (twisted poses) | | |
| Min volume ratio (worst frame) | | |
| Mean edge stretch | | |
| PSNR / SSIM / LPIPS on held-out poses | | |

| Weight-transfer method | Nearest-neighbour (k=1) | k-NN inverse-distance (ours, k=8) |
|---|---|---|
| Weight entropy (seam quality proxy) | | |
| Qualitative seam artefacts | | |

## Baseline Comparison (Stage 1, 20% of grade)

| Method | Chamfer ↓ | P2S ↓ | Normal error ↓ | GPU-hours | Peak VRAM (GB) |
|---|---|---|---|---|---|
| LHM / ECON / SiTH (whichever chosen) | | | | | |
| + Track A | | | | | |
| + Track A + Track C | | | | | |
