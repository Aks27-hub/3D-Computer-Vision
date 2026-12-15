"""
Track C end-to-end: skinning-weight transfer + un-posing + re-posing (LBS and DQS on the same weights).

Pipeline
  1. Body: SMPL-X params of the SOURCE pose (--smplx_params), or, for LHM's canonical export (which is in
     SMPL-X zero pose but does not save its betas), --fit_body: fit betas/scale/translation to the points
  2. Surface: a mesh is used as is; a 3D-Gaussian .ply is either skinned as points (--mesh_kind points) or
     turned into a closed surface by screened Poisson reconstruction (--mesh_kind poisson, the default), so
     that volume and edge diagnostics are defined
  3. Transfer SMPL-X LBS weights onto the surface (k-NN, inverse distance; --k 1 = plain nearest neighbour)
  4. Un-pose to canonical space (skipped for --mesh_pose canonical)
  5. For every target pose (AMASS .npz / SMPL-X .pkl / the built-in twist test): LBS and DQS, diagnostics:
     volume ratio, edge stretch and, for twist poses, the limb cross-section ratio at the twisted joint
  6. Sanity check: re-posing with the source pose must reproduce the input (LBS round trip)

Target frames always use the SUBJECT's betas (the clip's own betas describe the mocap actor).

Usage:
  python scripts/run_track_c.py --mesh outputs/baseline/mesh.ply --mesh_pose canonical --fit_body \
      --smplx_model_path models --motion smplx/.../amass_sample.npz --out outputs/track_c
  python scripts/run_track_c.py ... --motion twist --out outputs/track_c_twist
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

from src.utils import load_smplx_params, build_smplx_model, smplx_kinematics, ResourceLogger, load_mesh
from src.skinning_transfer import (nearest_neighbour_weight_transfer, weight_entropy_report, align_mesh_to_body,
                                   SkinningTransferConfig, fit_body_to_points, points_to_mesh,
                                   inpaint_weight_transfer)
from src.reposing import repose_mesh, unpose_lbs, twist_poses, limb_radius_ratio, pose_bank
from src.gaussian_head import load_gaussian_ply


def load_target_params(motion_path: str, stride: int = 1, max_frames: int = None):
    """Returns a list of SMPL-X param dicts (numpy, root-relative, Y-up)."""
    if motion_path.endswith(".pkl"):
        return [load_smplx_params(motion_path)]
    data = np.load(motion_path, allow_pickle=True)
    poses = data["poses"]
    T, D = poses.shape
    # AMASS is Z-up, SMPL-X is Y-up: rotate global orientation by Rx(-90 deg).
    fix = Rot.from_euler("x", -90, degrees=True)
    go = (fix * Rot.from_rotvec(poses[:, :3])).as_rotvec()
    frames = []
    idx = range(0, T, stride)
    for t in (list(idx)[:max_frames] if max_frames else idx):
        p = {"global_orient": go[t], "body_pose": poses[t, 3:66], "_name": f"frame_{t:04d}"}
        if D >= 165:      # SMPL-X: jaw, eyes, hands
            p.update(jaw_pose=poses[t, 66:69], leye_pose=poses[t, 69:72],
                     reye_pose=poses[t, 72:75], left_hand_pose=poses[t, 75:120],
                     right_hand_pose=poses[t, 120:165])
        elif D == 156:    # SMPL+H: hands only
            p.update(left_hand_pose=poses[t, 66:111], right_hand_pose=poses[t, 111:156])
        frames.append(p)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="clothed mesh / LHM Gaussian .ply (FULL body, not the face)")
    ap.add_argument("--smplx_params", default=None, help="SMPL-X params .pkl of the source pose")
    ap.add_argument("--fit_body", action="store_true", help="fit SMPL-X betas to the mesh (LHM canonical export)")
    ap.add_argument("--smplx_model_path", default="models", help="folder containing smplx/ (or smplx/ itself)")
    ap.add_argument("--motion", required=True, help="AMASS .npz, SMPL-X params .pkl, 'twist' or 'bank' (12 varied poses)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="both", choices=["lbs", "dqs", "both"])
    ap.add_argument("--mesh_kind", default="poisson", choices=["poisson", "points", "mesh"],
                    help="for point clouds / Gaussians: Poisson surface (default) or skin the points directly")
    ap.add_argument("--mesh_pose", default="source", choices=["source", "canonical"])
    ap.add_argument("--k", type=int, default=8, help="neighbours for the weight transfer (1 = nearest only)")
    ap.add_argument("--transfer", default="knn", choices=["knn", "inpaint"],
                    help="knn = inverse-distance k-NN; inpaint = robust transfer by weight inpainting (needs faces)")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--save_frames", type=int, default=6, help="posed .npy/.ply saved for the first N frames")
    ap.add_argument("--no_align", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = build_smplx_model(args.smplx_model_path, device=device)
    body_faces = np.asarray(model.faces, dtype=np.int64)
    lbs_w = model.lbs_weights.detach().cpu().numpy()
    methods = ["lbs", "dqs"] if args.method == "both" else [args.method]
    info = {"mesh": args.mesh, "motion": args.motion, "mesh_kind": args.mesh_kind, "k": args.k}

    with ResourceLogger("track_c_transfer", f"{out}/resource_stats_transfer.json"):
        # ---- surface points / mesh -------------------------------------------------------------
        is_gauss = args.mesh.endswith(".ply") and b"scale_0" in open(args.mesh, "rb").read(4000)
        if is_gauss:
            g = load_gaussian_ply(args.mesh)
            pts = g["xyz"][g["opacity"] > 0.3]
            faces = np.zeros((0, 3), np.int64)
        else:
            m = load_mesh(args.mesh)
            pts, faces = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int64)

        # ---- body ------------------------------------------------------------------------------
        if args.smplx_params:
            src_params = load_smplx_params(args.smplx_params)
            scale, transl = 1.0, None
        elif args.fit_body:
            assert args.mesh_pose == "canonical", "--fit_body fits a zero-pose body (LHM canonical export)"
            fb = fit_body_to_points(model, pts, device=device)
            print(f"body fit: chamfer {fb['chamfer_m'] * 100:.2f} cm, scale {fb['scale']:.3f}")
            src_params = {"betas": fb["betas"]}
            scale, transl = fb["scale"], fb["transl"]
            info["body_fit"] = {"betas": fb["betas"].tolist(), "scale": scale, "transl": transl.tolist(),
                                "chamfer_cm": fb["chamfer_m"] * 100}
            # into the SMPL-X model frame (pure similarity, no ICP needed)
            pts = (pts - transl) / scale
        else:
            src_params = {"betas": np.zeros(10, np.float32)}
            scale, transl = 1.0, None
            print("WARNING: no --smplx_params / --fit_body: neutral betas")
        if args.mesh_pose == "canonical":     # mesh already in rest pose -> use shape only
            src_params = {k: v for k, v in src_params.items() if k in ("betas", "expression")}
        src = smplx_kinematics(model, src_params, device=device)
        subj_betas = np.asarray(src_params.get("betas", np.zeros(10)), np.float32).reshape(-1)[:10]

        if is_gauss and args.mesh_kind == "poisson":
            tm = points_to_mesh(pts, src["posed_verts"], body_faces)
            verts, faces = np.asarray(tm.vertices, np.float32), np.asarray(tm.faces, np.int64)
            info["poisson"] = {"verts": len(verts), "faces": len(faces), "watertight": bool(tm.is_watertight)}
            print(f"Poisson surface: {len(verts)} verts, {len(faces)} faces, watertight={tm.is_watertight}")
        else:
            verts = pts.astype(np.float32)
            if args.mesh_pose == "source" and src.get("transl") is not None:
                verts = verts - src["transl"]
            if not args.no_align and not args.fit_body and not args.smplx_params:
                verts, *_ = align_mesh_to_body(verts, src["posed_verts"])
        trimesh.Trimesh(verts, faces, process=False).export(out / "input_surface.ply")

        # ---- weights ---------------------------------------------------------------------------
        cfg = SkinningTransferConfig(k_neighbours=args.k)
        if args.transfer == "inpaint" and len(faces):
            W, info["inpaint"] = inpaint_weight_transfer(verts, faces, src["posed_verts"], body_faces, lbs_w)
            print("inpainting:", info["inpaint"])
        else:
            W = nearest_neighbour_weight_transfer(verts, src["posed_verts"], lbs_w, cfg)
        info["transfer"] = args.transfer if len(faces) else "knn"
        info["weight_entropy"] = weight_entropy_report(W)
        print("Weight-entropy report:", info["weight_entropy"])
        canon = verts if args.mesh_pose == "canonical" else unpose_lbs(verts, W, src["A"])
        np.save(out / "canonical_verts.npy", canon)
        np.save(out / "faces.npy", faces)
        np.save(out / "lbs_weights.npy", W.astype(np.float16))

    # ---- round trip: re-posing with the source pose must give back the input ----------------
    rt, _ = repose_mesh(canon, faces, W, src["A"][:, :3, :3], src["A"][:, :3, 3], method="lbs", device=device)
    info["round_trip_err_m"] = float(np.abs(rt - verts).max())
    print(f"Round-trip (unpose -> repose with source pose) max error: {info['round_trip_err_m']:.2e} m")

    # ---- targets ---------------------------------------------------------------------------
    if args.motion == "twist":
        frames = twist_poses(betas=subj_betas)
    elif args.motion == "bank":
        frames = pose_bank()
    else:
        frames = load_target_params(args.motion, args.stride, args.max_frames)
    rest_k = smplx_kinematics(model, {"betas": subj_betas}, device=device)

    from src.vis import render_mesh, save_grid
    rows = {m: [] for m in methods}
    ext = float((canon.max(0) - canon.min(0))[:2].max()) * 1.15
    per_frame = []
    with ResourceLogger("track_c_repose", f"{out}/resource_stats_repose.json"):
        for t, p in enumerate(frames):
            p = dict(p); p["betas"] = subj_betas
            k = smplx_kinematics(model, {kk: v for kk, v in p.items() if not kk.startswith("_")}, device=device)
            rec = {"frame": p.get("_name", str(t))}
            for meth in methods:
                posed, d = repose_mesh(canon, faces, W, k["A"][:, :3, :3], k["A"][:, :3, 3],
                                       method=meth, device=device)
                rec[f"{meth}_volume_ratio"] = d.volume_ratio
                rec[f"{meth}_edge_stretch"] = d.mean_edge_stretch
                rec[f"{meth}_edge_stretch_max"] = d.max_edge_stretch
                if "_joint" in p:
                    rec["joint"] = p["_joint"]
                    rec[f"{meth}_radius_ratio"] = limb_radius_ratio(canon, posed, rest_k["rest_joints"],
                                                                   k["posed_joints"], p["_joint"])
                if t < args.save_frames:
                    np.save(out / f"posed_{meth}_{t:04d}.npy", posed)
                    if len(faces):
                        trimesh.Trimesh(posed, faces, process=False).export(out / f"posed_{meth}_{t:04d}.ply")
                        rows[meth].append(render_mesh(posed, faces, 256, center=posed.mean(0), extent=ext,
                                                      device=device))
            per_frame.append(rec)
            if t % 10 == 0:
                print(rec)

    if len(faces) and rows[methods[0]]:
        save_grid([[render_mesh(canon, faces, 256, center=canon.mean(0), extent=ext, device=device)]
                   + rows[m] for m in methods], out / f"posed_frames_{'_'.join(methods)}.png")

    def agg(key, fn):
        v = np.array([r[key] for r in per_frame if key in r and r[key] is not None], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(fn(v)) if len(v) else None

    summary = dict(info, frames=len(frames))
    for meth in methods:
        summary[meth] = {
            "volume_ratio_mean": agg(f"{meth}_volume_ratio", np.mean),
            "volume_ratio_min": agg(f"{meth}_volume_ratio", np.min),
            "volume_dev_mean": agg(f"{meth}_volume_ratio", lambda v: np.mean(np.abs(v - 1))),
            "edge_stretch_mean": agg(f"{meth}_edge_stretch", np.mean),
            "edge_stretch_max": agg(f"{meth}_edge_stretch_max", np.max),
        }
        if args.motion == "twist":
            summary[meth]["radius_ratio_mean"] = agg(f"{meth}_radius_ratio", np.mean)
            summary[meth]["radius_ratio_min"] = agg(f"{meth}_radius_ratio", np.min)
            by_angle = {}
            for r in per_frame:
                a = int(r["frame"].rsplit("_", 1)[1])
                by_angle.setdefault(a, []).append(r[f"{meth}_radius_ratio"])
            summary[meth]["radius_ratio_by_angle"] = {a: float(np.nanmean(v)) for a, v in sorted(by_angle.items())}
    json.dump(per_frame, open(out / "per_frame.json", "w"), indent=1)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print("\nSummary:", json.dumps({m: summary[m] for m in methods}, indent=1))


if __name__ == "__main__":
    main()
