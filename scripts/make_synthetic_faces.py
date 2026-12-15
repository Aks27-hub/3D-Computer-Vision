"""
Synthetic 3D-ground-truth faces for Track A (NoW needs a licence we do not have).

Each sample = a SMPL-X head with RANDOM shape over all 300 shape components and 50 expression components (the
Track A fit only has 10 + 10, so the GT contains real shape detail outside the fit's space), textured with the
photo texture of one of the real subjects (same subdivided FLAME-topology head, so colours transfer 1:1), rendered
frontally with Lambertian shading (so a normal estimator sees shape cues) on a white background.

Writes per sample:  <out>/<name>/image.png, gt_head.obj (SMPL-X model space, metres), meta.json (nose tip, ...).
Then run run_track_a.py on image.png and score with scripts/eval_face_3d.py.

Usage:
  python scripts/make_synthetic_faces.py --donors outputs/track_a/*/full/initial_head.ply --out outputs/synth_faces
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import trimesh
from PIL import Image

from src.utils import resolve_smplx_root
from src.face_render import head_vertex_ids, subdivide, FaceScene, LM_SLICE

NOSE_TIP_IN_SLICE = 30 - 17          # iBUG 30 within the 51 inner landmarks


def build_full_shape_model(model_path, device):
    import smplx
    return smplx.create(model_path=resolve_smplx_root(model_path), model_type="smplx", gender="neutral",
                        use_face_contour=True, use_pca=False, flat_hand_mean=True, num_betas=300,
                        num_expression_coeffs=100, ext="npz").to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors", nargs="+", required=True, help="initial_head.ply files with vertex colours")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smplx_model_path", default="models")
    ap.add_argument("--per_donor", type=int, default=1)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--beta_std", type=float, default=1.0)
    ap.add_argument("--expr_std", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    model = build_full_shape_model(args.smplx_model_path, device)
    head_ids, head_faces = head_vertex_ids(model)
    print(f"SMPL-X: {model.num_betas} shape / {model.num_expression_coeffs} expression components", flush=True)
    donors = sorted(set(sum([glob.glob(d) for d in args.donors], [])))
    assert donors, "no donor textures found"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for di, dpath in enumerate(donors):
        donor = trimesh.load(dpath, process=False)
        cols = np.asarray(donor.visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
        for k in range(args.per_donor):
            name = f"synth_{di:02d}_{k}"
            # sizes follow the model file (older SMPL-X releases ship only 10 shape / 10 expression components)
            nb, ne = model.num_betas, model.num_expression_coeffs
            betas = rng.normal(0, args.beta_std, nb).astype(np.float32)
            expr = np.zeros(ne, np.float32); expr[:min(50, ne)] = rng.normal(0, args.expr_std, min(50, ne))
            jaw = np.array([abs(rng.normal(0, 0.05)), 0, 0], np.float32)
            with torch.no_grad():
                o = model(betas=torch.tensor(betas, device=device)[None],
                          expression=torch.tensor(expr, device=device)[None],
                          jaw_pose=torch.tensor(jaw, device=device)[None])
            v_full = o.vertices[0]
            lm = o.joints[0, LM_SLICE]
            v_sub, f_sub = subdivide(v_full[head_ids].cpu().numpy(), head_faces, 1)
            if len(v_sub) != len(cols):
                raise SystemExit(f"donor {dpath} has {len(cols)} verts, head mesh has {len(v_sub)} (use --subdiv 1)")
            # camera: frontal (small random yaw/pitch), head fills ~55% of the frame
            yaw, pitch = rng.uniform(-8, 8), rng.uniform(-5, 5)
            rot = torch.tensor(np.deg2rad([pitch, yaw, 0.0]), dtype=torch.float32, device=device)
            vt = torch.tensor(v_sub, dtype=torch.float32, device=device)
            ext = float((vt[:, 1].max() - vt[:, 1].min()))
            s = 0.62 * args.res / ext
            c = vt.mean(0)
            t = torch.tensor([args.res / 2 - s * c[0].item(), args.res / 2 + s * c[1].item() + 0.04 * args.res],
                             device=device)
            sc = FaceScene(v_sub, f_sub, rot, s, t, args.res, device)
            r = sc.render(sc.verts, torch.tensor(cols, device=device), 0.0, bg=1.0)
            light = torch.nn.functional.normalize(torch.tensor([0.25, 0.35, 1.0], device=device), dim=0)
            lam = (r["normal"] * light[None, :, None, None]).sum(1, keepdim=True).clamp(0, 1)
            img = r["rgb"] * (0.35 + 0.75 * lam) * r["mask"] + (1 - r["mask"])
            d = out / name; d.mkdir(exist_ok=True)
            Image.fromarray((img[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(
                d / "image.png")
            trimesh.Trimesh(v_sub, f_sub, process=False).export(d / "gt_head.obj")
            json.dump({"donor": dpath, "yaw": yaw, "pitch": pitch, "beta_std": args.beta_std,
                       "expr_std": args.expr_std, "nose_tip": lm[NOSE_TIP_IN_SLICE].cpu().tolist(),
                       "landmarks51": lm.cpu().tolist()}, open(d / "meta.json", "w"), indent=1)
            print("wrote", d)


if __name__ == "__main__":
    main()
