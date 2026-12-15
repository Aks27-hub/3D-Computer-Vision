"""
Score the Stage-1 baseline (LHM Gaussian .ply) with the SAME identity metric as Track A:
AdaFace cosine between the input photo and the head rendered at the held-out yaws, using the same
5-point alignment. Writes baseline_identity.json and a view sheet, and prints a comparison table
against any Track A metrics.json files you pass.

Usage:
  python scripts/eval_baseline_identity.py --image photo.jpg --mesh outputs/baseline/mesh.ply \
      --adaface_ckpt weights/adaface_ir101.ckpt --out outputs/baseline_identity \
      --compare outputs/track_a_full outputs/abl_no_id
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from PIL import Image

from src.face_render import detect_face, square_box, crop_square, pil_to_tensor
from src.face_nets import FrozenFaceNet, five_points_from_68
from src.eval_metrics import identity_similarity_across_views, render_landmark_nme
from src.gaussian_head import load_gaussian_ply, select_head, GaussianHeadRenderer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mesh", required=True, help="LHM Gaussian .ply")
    ap.add_argument("--adaface_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256, help="photo crop size (same as run_track_a --res)")
    ap.add_argument("--render_res", type=int, default=512)
    ap.add_argument("--eval_yaws", type=float, nargs="+", default=[-45, -20, 20, 45])
    ap.add_argument("--compare", nargs="*", default=[], help="Track A output dirs containing metrics.json")
    ap.add_argument("--eval2_ckpt", default=None, help="optional 2nd eval-only recogniser (.onnx)")
    ap.add_argument("--render_mode", default="ewa", choices=["ewa", "disk"],
                    help="ewa = proper Gaussian splatting (default); disk = the first Kaggle run's renderer")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # photo crop + alignment (identical to run_track_a)
    pil = Image.open(args.image).convert("RGB")
    bbox, lm68 = detect_face(np.asarray(pil))
    box = square_box(bbox)
    crop = pil_to_tensor(crop_square(pil, box, args.res), device)
    lm5_photo = five_points_from_68((lm68 - np.array(box[:2], dtype=np.float32)) * (args.res / box[2]))

    # baseline head renders
    head = select_head(load_gaussian_ply(args.mesh))
    rend = GaussianHeadRenderer(head, S=args.render_res, device=device, mode=args.render_mode)
    frontal = rend.render(0.0)
    try:        # align the renders by their own detected landmarks (same procedure as for the photo)
        b2, l2 = detect_face((frontal[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        lm5_render, aligned_by = five_points_from_68(l2), "detected on frontal render"
    except RuntimeError:
        # fall back: assume the render framing matches the photo crop framing (rough, reported in the json)
        lm5_render, aligned_by = lm5_photo * (args.render_res / args.res), "FALLBACK: photo landmarks, rescaled"
        print("WARNING: no face detected on the Gaussian render; using photo landmarks for alignment")

    ada = FrozenFaceNet(args.adaface_ckpt, "adaface", device)
    ada.set_alignment(lm5_photo, args.res)
    f_in_crop = crop
    views = [rend.render(y) for y in args.eval_yaws]

    # embed the photo with its own alignment, the renders with theirs
    with torch.no_grad():
        f_in = ada(f_in_crop)
        ada.set_alignment(lm5_render, args.render_res)
        sims = [float((f_in * ada(v)).sum()) for v in views]
        frontal_sim = float((f_in * ada(frontal)).sum())
        gray = float((ada(frontal) * ada(torch.full_like(frontal, 0.5))).sum())
    rep = {"method": "LHM baseline (Gaussian head render)", "render_mode": args.render_mode,
           "aligned_by": aligned_by, "frontal_cos_sim": frontal_sim,
           "n_head_gaussians": int(len(head["xyz"])), "eval_yaws": args.eval_yaws,
           "mean_cos_sim": float(np.mean(sims)), "min_cos_sim": float(np.min(sims)), "per_view": sims,
           "frontal_vs_grey_cos": gray}
    # frame-independent landmark error of the frontal render (same procedure as run_track_a)
    lm68_photo = (lm68 - np.array(box[:2], dtype=np.float32)) * (args.res / box[2])
    small = torch.nn.functional.interpolate(frontal, size=args.res, mode="area")
    rep["render_lmk_nme"] = render_landmark_nme(small, lm68_photo)
    if args.eval2_ckpt:
        e2 = FrozenFaceNet(args.eval2_ckpt, "arcface", device)
        with torch.no_grad():
            e2.set_alignment(lm5_photo, args.res)
            g_in = e2(crop)
            e2.set_alignment(lm5_render, args.render_res)
            s2 = [float((g_in * e2(v)).sum()) for v in views]
        rep["eval2"] = {"mean_cos_sim": float(np.mean(s2)), "min_cos_sim": float(np.min(s2)), "per_view": s2}
    json.dump(rep, open(out / "baseline_identity.json", "w"), indent=2)

    sheet = [torch.nn.functional.interpolate(t, size=args.res, mode="area") for t in [frontal] + views]
    arr = np.concatenate([(t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                          for t in [crop] + sheet], 1)
    Image.fromarray(arr).save(out / "baseline_views.png")

    print(f"\nAdaFace identity on held-out yaws {args.eval_yaws} (higher is better)")
    print(f"{'LHM baseline':24s} mean {rep['mean_cos_sim']:.3f}  min {rep['min_cos_sim']:.3f}")
    for d in args.compare:
        m = json.load(open(Path(d) / "metrics.json"))
        for key, label in (("adaface_initial", "initial fit"), ("adaface_refined", "refined")):
            if key in m:
                print(f"{Path(d).name + ' ' + label:24s} mean {m[key]['mean_cos_sim']:.3f}  "
                      f"min {m[key]['min_cos_sim']:.3f}")


if __name__ == "__main__":
    main()
