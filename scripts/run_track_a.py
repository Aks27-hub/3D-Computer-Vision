"""
Track A end-to-end: face detail + identity preservation (single in-the-wild image).

  1. insightface: detect face + 68 landmarks, square crop (S x S)
  2. fit SMPL-X head (FLAME topology) + weak-perspective camera to the 51 inner landmarks
  3. subdivide head mesh, init vertex colours (+ per-vertex photo confidence) from the photo
  4. joint optimisation: ArcFace identity (multi-yaw, EOT) + photometric + Sapiens-normal + smoothness
     + texture anchor / symmetry, in a Laplacian-preconditioned parameterisation (src/identity_loss.py)
  5. evaluate on HELD-OUT yaws with AdaFace (different network from training) for the initial fit vs the
     refined result; landmark NME, normal error vs Sapiens, roughness and texture-noise measures

Usage:
  python scripts/run_track_a.py --image face.jpg --out outputs/track_a \
      --smplx_model_path models --arcface_ckpt pretrained/model.onnx \
      --adaface_ckpt pretrained/adaface_ir101_ms1mv2.ckpt [--normal_map normals.png]
Ablations: --lambda_id 0, --lambda_normal 0, --lambda_photo 0, --lambda_anchor 0, --lambda_sym 0,
           --precond_geo 0 --precond_tex 0, --no_eot, --yaws 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from PIL import Image

from src.utils import build_smplx_model, ResourceLogger
from src.face_render import (detect_face, square_box, crop_square, pil_to_tensor, load_normal_target,
                             head_vertex_ids, fit_head, subdivide, FaceScene, photo_foreground_mask,
                             auto_flip_normals)
from src.face_nets import FrozenFaceNet, five_points_from_68
from src.identity_loss import IdentityLossConfig, optimise_identity_and_detail
from src.face_detail import save_refined_mesh
from src.eval_metrics import (identity_similarity_across_views, mesh_roughness_deg, texture_hf_energy,
                              normal_angle_error_deg, render_landmark_nme)

LAMBDAS = ("lambda_id", "lambda_photo", "lambda_normal", "lambda_smooth", "lambda_tex", "lambda_anchor",
           "lambda_sym", "precond_geo", "precond_tex", "max_displacement", "lr_geo", "lr_tex")


def save_sheet(tensors, path):
    """Horizontal strip of [1,3,S,S] images."""
    arr = np.concatenate([(t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                          for t in tensors], axis=1)
    Image.fromarray(arr).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smplx_model_path", default="models")
    ap.add_argument("--arcface_ckpt", default=None, help="needed unless --lambda_id 0")
    ap.add_argument("--adaface_ckpt", default=None, help="eval-only identity model")
    ap.add_argument("--eval2_ckpt", default=None,
                    help="optional 2nd eval-only recogniser (.onnx, e.g. insightface buffalo_l w600k_r50.onnx)")
    ap.add_argument("--normal_map", default=None, help="Sapiens normal PNG aligned with --image")
    ap.add_argument("--no_auto_flip", action="store_true",
                    help="use --flip_* as given instead of choosing the normal-map signs automatically")
    ap.add_argument("--flip_x", action="store_true"); ap.add_argument("--flip_y", action="store_true")
    ap.add_argument("--flip_z", action="store_true")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--subdiv", type=int, default=1)
    ap.add_argument("--n_iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_eot", action="store_true", help="ablation: no jitter of the identity-loss renders")
    ap.add_argument("--yaws", type=float, nargs="+", default=[-30, -15, 0, 15, 30])
    ap.add_argument("--eval_yaws", type=float, nargs="+", default=[-45, -20, 20, 45],
                    help="held-out: keep disjoint from --yaws")
    for k in LAMBDAS:
        ap.add_argument(f"--{k}", type=float, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    S = args.res
    t_start = time.time()

    cfg = IdentityLossConfig(yaw_angles_deg=args.yaws, n_iters=args.n_iters, eot=not args.no_eot, seed=args.seed)
    for k in LAMBDAS:
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    assert not set(args.yaws) & set(args.eval_yaws), "eval yaws must be held out"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # 1. detection + crop
    pil = Image.open(args.image).convert("RGB")
    bbox, lm68 = detect_face(np.asarray(pil))
    box = square_box(bbox)
    crop = pil_to_tensor(crop_square(pil, box, S), device)
    lm_full = (lm68 - np.array(box[:2], dtype=np.float32)) * (S / box[2])      # all 68, crop pixels
    lm_px = lm_full[17:]
    lm5 = five_points_from_68(lm_full)             # for ArcFace/AdaFace alignment

    # 2. head fit
    model = build_smplx_model(args.smplx_model_path, device=device)
    head_ids, head_faces = head_vertex_ids(model)
    fit = fit_head(model, lm_px, device)
    print(f"landmark NME (/IOD) of the fit: {fit['landmark_nme_iod']:.4f}")
    v_head = fit["verts_full"][head_ids].cpu().numpy()
    v_sub, f_sub = subdivide(v_head, head_faces, args.subdiv)

    scene = FaceScene(v_sub, f_sub, fit["rot"], fit["s"], fit["t"], S, device)
    fg = photo_foreground_mask(crop)
    save_sheet([crop, crop * fg + 0.5 * (1 - fg)], f"{out}/debug_photo_foreground.png")
    colors0, conf = scene.init_colors(crop, fg=fg, return_conf=True)

    # landmarks follow their nearest head vertex (+ constant offset) through the refinement
    lmk3d = fit["lmk3d"]
    lmk_vid = torch.cdist(lmk3d, scene.verts).argmin(1)
    lmk_off = lmk3d - scene.verts[lmk_vid]
    lm_t = torch.tensor(lm_px, dtype=torch.float32, device=device)

    def nme(verts):
        p = scene.to_px(scene.cam_space(verts[lmk_vid] + lmk_off, 0.0))
        return float((p - lm_t).norm(dim=-1).mean() / fit["iod_px"])

    r0 = scene.render(scene.verts, colors0, 0.0)
    normal_target = normal_valid = None
    normal_info = None
    if args.normal_map:
        normal_target, normal_valid = load_normal_target(
            args.normal_map, box, S, device, args.flip_x, args.flip_y, args.flip_z)
        if not args.no_auto_flip:
            normal_target, flips, cos = auto_flip_normals(normal_target, r0["normal"], r0["mask"] * normal_valid)
            normal_info = {"auto_flip": True, "flips_xyz": flips, "cos_with_initial_fit": cos}
            print(f"normal map: auto flips {flips}, mean cos with the initial fit {cos:.3f}")
        else:
            normal_info = {"auto_flip": False, "flips_xyz": (args.flip_x, args.flip_y, args.flip_z)}

    arcface = None
    if cfg.lambda_id > 0:
        if not args.arcface_ckpt:
            raise SystemExit("--arcface_ckpt required (or pass --lambda_id 0)")
        arcface = FrozenFaceNet(args.arcface_ckpt, "arcface", device)
        arcface.set_alignment(lm5, S)
        print(f"ArcFace sanity (face vs grey cosine, must be low): {arcface.check_discriminative(crop):.3f}")

    # 3. optimise
    with ResourceLogger("track_a", f"{out}/resource_stats.json"):
        verts, colors, history = optimise_identity_and_detail(
            scene, colors0, crop, arcface, cfg, normal_target, normal_valid, photo_fg=fg, conf=conf)
    del arcface
    torch.cuda.empty_cache() if device == "cuda" else None

    save_refined_mesh(verts, scene.faces, colors, f"{out}/refined_head.obj")
    save_refined_mesh(scene.verts, scene.faces, colors0, f"{out}/initial_head.obj")
    json.dump(history, open(f"{out}/history.json", "w"))

    # 4. evaluation on held-out yaws (AdaFace, not the training network)
    cfg_dump = {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()}
    cfg_dump["resolved"] = {k: getattr(cfg, k) for k in LAMBDAS + ("eot", "seed")}
    r1 = scene.render(verts, colors, 0.0)
    lowconf = (1 - conf)

    def photo_l1(r):
        m = r["mask"] * fg
        return float(((r["rgb"] - crop).abs() * m).sum() / (3 * m.sum().clamp(min=1)))

    report = {
        "image": str(args.image),
        "landmark_nme_iod": fit["landmark_nme_iod"],
        "landmark_nme_iod_initial": nme(scene.verts),
        "landmark_nme_iod_refined": nme(verts),
        "photo_l1_initial": photo_l1(r0), "photo_l1_refined": photo_l1(r1),
        "roughness_deg_initial": mesh_roughness_deg(scene.verts, scene.faces),
        "roughness_deg_refined": mesh_roughness_deg(verts, scene.faces),
        "tex_hf_lowconf_initial": texture_hf_energy(colors0, scene.faces, lowconf),
        "tex_hf_lowconf_refined": texture_hf_energy(colors, scene.faces, lowconf),
        "tex_hf_all_refined": texture_hf_energy(colors, scene.faces),
        "mean_abs_displacement_mm": float((verts - scene.verts).norm(dim=1).mean() * 1000),
        "render_lmk_nme_initial": render_landmark_nme(r0["rgb"], lm_full),
        "render_lmk_nme_refined": render_landmark_nme(r1["rgb"], lm_full),
        "n_verts": int(scene.verts.shape[0]),
        "config": cfg_dump,
    }
    if normal_target is not None:
        nm0 = r0["mask"] * normal_valid
        nm1 = r1["mask"] * normal_valid
        report["normal"] = normal_info
        report["normal_err_deg_initial"] = normal_angle_error_deg(r0["normal"], normal_target, nm0)
        report["normal_err_deg_refined"] = normal_angle_error_deg(r1["normal"], normal_target, nm1)
        save_sheet([normal_target * 0.5 + 0.5, (r0["normal"] * 0.5 + 0.5) * r0["mask"],
                    (r1["normal"] * 0.5 + 0.5) * r1["mask"]], f"{out}/debug_normal_target_vs_render.png")
    views_init = [scene.render(scene.verts, colors0, y)["rgb"] for y in args.eval_yaws]
    views_ref = [scene.render(verts, colors, y)["rgb"] for y in args.eval_yaws]
    save_sheet([crop] + views_init + views_ref, f"{out}/eval_views_init_then_refined.png")
    save_sheet([crop, r0["rgb"], r1["rgb"], (r1["normal"] * 0.5 + 0.5) * r1["mask"]],
               f"{out}/frontal_photo_init_refined_normal.png")
    for key, ckpt, kind in (("adaface", args.adaface_ckpt, "adaface"), ("eval2", args.eval2_ckpt, "arcface")):
        if not ckpt:
            continue
        net = FrozenFaceNet(ckpt, kind, device)
        net.set_alignment(lm5, S)
        print(f"{key} sanity (face vs grey cosine): {net.check_discriminative(crop):.3f}")
        if key == "adaface":
            save_sheet([net.align(x) for x in [crop] + views_init + views_ref], f"{out}/debug_aligned_crops.png")
        report[f"{key}_initial"] = identity_similarity_across_views(net, crop, views_init)
        report[f"{key}_refined"] = identity_similarity_across_views(net, crop, views_ref)
        print(f"{key} held-out yaws  initial: {report[f'{key}_initial']['mean_cos_sim']:.4f}"
              f"  refined: {report[f'{key}_refined']['mean_cos_sim']:.4f}")
        del net
    if not args.adaface_ckpt:
        print("No --adaface_ckpt: skipped the identity evaluation (do NOT report ArcFace numbers).")
    report["wall_time_s"] = time.time() - t_start
    json.dump(report, open(f"{out}/metrics.json", "w"), indent=2)
    print(f"Wrote {out}/refined_head.obj/.ply and metrics.json")


if __name__ == "__main__":
    main()
