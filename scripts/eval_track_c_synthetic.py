"""
Track C evaluation WITH 3D ground truth (frame A -> frame B protocol of the problem statement), on a synthetic
clothed subject, because 4D-Dress needs a licence we do not have.

Subject  : SMPL-X + D. D = per-vertex offsets along the body normal that reproduce the LHM avatar's clothing and
           hair, measured by casting a ray from each body vertex along its normal to the canonical LHM surface
           made by run_track_c.py (hands/face capped at 1 cm, 0..12 cm, lightly smoothed; --offset_scale
           enlarges them to emulate looser garments).
GT       : the subject deformed by SMPL-X (shape + D + pose-corrective blendshapes) and skinned with
           --gt_skinning lbs (SMPL-X's own deformation, which itself shows the candy-wrapper collapse) or
           dqs. Each skinning method scores best against a GT built with it, so we report BOTH.
Input    : GT of the SOURCE frame, re-meshed (Poisson from 40k surface samples: unknown topology, as for a real
           reconstruction) + the SMPL-X fit of that frame. Source frames have all limbs clear of the torso
           (src_apose, src_step): a re-mesh of a pose where the arms touch the body glues arm and torso, and
           re-posing then stretches the glue into membranes that dominate any area-based metric.
Method   : run_track_c pipeline: weight transfer (k-NN) -> un-pose with the source pose -> re-pose (LBS / DQS).
Targets  : 'bank' = 12 poses that move every major joint (src/reposing.pose_bank), 'amass' = the AMASS sample
           clip (one seated person: small motion), 'twist' = single-joint twists at 90 and 170 deg.
Metrics  : vs the TARGET GT: Chamfer and P2S (cm, --n_samples area samples, default 100k), V2S (cm, mean over the re-posed mesh's
           VERTICES to the GT surface: insensitive to a few huge faces), normal error (deg), near-joint P2S (GT
           points within 10 cm of shoulders, elbows, wrists, knees), |volume ratio - GT volume ratio|,
           membrane faces (% of faces whose longest edge stretched > 3x), cross-section ratio at twisted joints.

Usage:
  python scripts/eval_track_c_synthetic.py --track_c_dir outputs/track_c_lhm \
      --motion smplx/transfer_data/support_data/github_data/amass_sample.npz --out outputs/track_c_gt_eval
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from src.utils import build_smplx_model, smplx_kinematics, ResourceLogger, _params_to_kwargs
from src.skinning_transfer import (nearest_neighbour_weight_transfer, SkinningTransferConfig,
                                   inpaint_weight_transfer)
from src.reposing import (repose_mesh, unpose_lbs, twist_poses, limb_radius_ratio, signed_volume,
                          source_poses, pose_bank, rot_trans_to_dualquat, dqs_transform)
from scripts.run_track_c import load_target_params

NEAR_JOINTS = (16, 17, 18, 19, 20, 21, 4, 5)        # shoulders, elbows, wrists, knees
HAND_FACE_JOINTS = set([15, 22, 23, 24]) | set(range(25, 55))   # head/jaw/eyes + fingers
TRANSFERS = ("k1", "k8", "inpaint")
METHODS = [(m, t) for t in TRANSFERS for m in ("lbs", "dqs")]


def smplx_plus_d(model, params: dict, D: torch.Tensor, device, skinning: str = "lbs") -> tuple:
    """SMPL-X deformation of (v_template + B_s(betas) + D + B_p(theta)); joints from the body WITHOUT D.
    skinning='lbs' is exactly SMPL-X; 'dqs' blends the same joint transforms as dual quaternions.
    Returns (verts [V,3] np, joints [J,3] np), root-relative (transl ignored)."""
    from smplx.lbs import batch_rodrigues, batch_rigid_transform, blend_shapes
    kw = _params_to_kwargs(params, device)
    kw.pop("transl", None)
    with torch.no_grad():
        out = model(**kw, return_full_pose=True)
        full_pose = out.full_pose.reshape(1, -1, 3)
        J = full_pose.shape[1]
        betas = kw.get("betas", torch.zeros(1, 10, device=device))
        v_shaped = model.v_template[None] + blend_shapes(betas, model.shapedirs[..., :betas.shape[1]])
        joints = torch.einsum("bik,ji->bjk", v_shaped, model.J_regressor)
        rot = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(1, J, 3, 3)
        pose_feat = (rot[:, 1:] - torch.eye(3, device=device)).reshape(1, -1)
        pose_off = (pose_feat @ model.posedirs).reshape(1, -1, 3)
        v_posed = v_shaped + D[None] + pose_off
        Jt, A = batch_rigid_transform(rot, joints, model.parents)
        if skinning == "dqs":
            dq = rot_trans_to_dualquat(A[0, :, :3, :3], A[0, :, :3, 3])
            v = dqs_transform(v_posed[0], model.lbs_weights, dq)[None]
        else:
            T = torch.einsum("vj,bjmn->bvmn", model.lbs_weights, A)
            vh = torch.cat([v_posed, torch.ones_like(v_posed[..., :1])], -1)
            v = torch.einsum("bvmn,bvn->bvm", T, vh)[..., :3]
    return v[0].cpu().numpy(), Jt[0].cpu().numpy()


def clothing_offsets(body_v, body_f, lbs_w, surface: trimesh.Trimesh, max_off=0.12, start=0.03,
                     cap_hand_face=0.01, smooth_iters=3):
    """Ray-cast clothing thickness: a ray starts `start` inside each body vertex and runs along its normal; the
    first surface hit gives the offset (the LHM surface can sit slightly inside the fitted body, hence the inside
    start). Misses fall back to the closest-point distance. Hands/face are capped (LHM resolves them poorly)."""
    body = trimesh.Trimesh(body_v, body_f, process=False)
    n = body.vertex_normals
    origins = body_v - start * n
    locs, ray_idx, _ = surface.ray.intersects_location(origins, n, multiple_hits=True)
    t = np.full(len(body_v), np.nan)
    if len(locs):
        dist = ((locs - origins[ray_idx]) * n[ray_idx]).sum(1)
        ok = dist > 0
        order = np.lexsort((dist[ok], ray_idx[ok]))          # per ray, nearest hit first
        r, dd = ray_idx[ok][order], dist[ok][order]
        first = np.r_[True, r[1:] != r[:-1]]
        t[r[first]] = dd[first]
    d = t - start
    miss = ~np.isfinite(d) | (d > max_off + 0.05)
    if miss.any():
        q, _, _ = trimesh.proximity.closest_point(surface, body_v[miss])
        d[miss] = ((q - body_v[miss]) * n[miss]).sum(1)
    d = np.clip(d, 0.0, max_off)
    hf = np.isin(lbs_w.argmax(1), list(HAND_FACE_JOINTS))
    d[hf] = np.minimum(d[hf], cap_hand_face)
    nbr = body.vertex_neighbors
    for _ in range(smooth_iters):
        d = 0.5 * d + 0.5 * np.array([d[nb].mean() if len(nb) else d[i] for i, nb in enumerate(nbr)])
    return (d[:, None] * n).astype(np.float32), d, float(miss.mean())


GARMENT_JOINTS = [0, 3, 6, 9, 13, 14, 16, 17, 1, 2]     # pelvis, spine, collars, upper arms, thighs


def loose_garment(body_v, body_f, lbs_w, extra_m: float, smooth_iters=8):
    """Extra thickness (m) on the garment region (torso, upper arms, thighs), feathered at the borders: emulates a
    loose shirt + trousers, because the LHM subject wears tight clothes and its measured offsets are ~1 cm."""
    if extra_m <= 0:
        return np.zeros(len(body_v), np.float32)
    w = np.isin(lbs_w.argmax(1), GARMENT_JOINTS).astype(np.float64)
    nbr = trimesh.Trimesh(body_v, body_f, process=False).vertex_neighbors
    for _ in range(smooth_iters):
        w = 0.5 * w + 0.5 * np.array([w[nb].mean() if len(nb) else w[i] for i, nb in enumerate(nbr)])
    return (extra_m * w).astype(np.float32)


def remesh(verts, faces, n=40000, depth=8, seed=0):
    """Poisson re-mesh from surface samples: new, unknown topology (as from a real reconstruction)."""
    import open3d as o3d
    tm = trimesh.Trimesh(verts, faces, process=False)
    pts, fid = trimesh.sample.sample_surface_even(tm, n, seed=seed)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pc.normals = o3d.utility.Vector3dVector(tm.face_normals[fid])
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    out = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles), process=True)
    comps = out.split(only_watertight=False)
    out = max(comps, key=lambda c: len(c.faces)) if len(comps) > 1 else out
    trimesh.repair.fix_normals(out)
    return out


def limb_clearance_cm(verts, W):
    """Smallest distance between a forearm/hand vertex and a torso/leg vertex (cm). The shoulder is excluded (arm
    and torso always meet there). < ~1 cm means a Poisson re-mesh can glue the forearm to the body."""
    dom = W.argmax(1)
    arm = np.isin(dom, [18, 19, 20, 21] + list(range(25, 55)))
    torso = np.isin(dom, [0, 1, 2, 3, 4, 5, 6, 9])
    d, _ = cKDTree(verts[torso]).query(verts[arm])
    return float(d.min() * 100)


def membrane_pct(rest_v, posed_v, faces, thr=3.0):
    e = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1)          # [F,3,2]
    l0 = np.linalg.norm(rest_v[e[..., 0]] - rest_v[e[..., 1]], axis=-1)
    l1 = np.linalg.norm(posed_v[e[..., 0]] - posed_v[e[..., 1]], axis=-1)
    return float(((l1 / (l0 + 1e-9)).max(1) > thr).mean() * 100)


def surface_metrics(pred_v, pred_f, gt_v, gt_f, gt_joints, n=200000, seed=0):
    """Sample-based surface distances; n = 200k samples per surface keeps the sampling floor at ~0.2 cm."""
    pred = trimesh.Trimesh(pred_v, pred_f, process=False)
    gt = trimesh.Trimesh(gt_v, gt_f, process=False)
    ps, pf = trimesh.sample.sample_surface(pred, n, seed=seed)
    gs, gf = trimesh.sample.sample_surface(gt, n, seed=seed + 1)
    tree_g = cKDTree(gs)
    d_pg, i_pg = tree_g.query(ps)                  # pred -> gt
    d_gp, _ = cKDTree(ps).query(gs)
    d_vg, _ = tree_g.query(pred_v)                 # pred VERTICES -> gt
    pn, gn = pred.face_normals[pf], gt.face_normals[gf]
    ang = np.degrees(np.arccos(np.clip(np.abs((pn * gn[i_pg]).sum(1)), 0, 1)))
    near = np.min(np.linalg.norm(gs[:, None] - gt_joints[None, list(NEAR_JOINTS)], axis=2), 1) < 0.10
    return {"chamfer_cm": float((d_pg.mean() + d_gp.mean()) / 2 * 100), "p2s_cm": float(d_pg.mean() * 100),
            "v2s_cm": float(d_vg.mean() * 100), "normal_err_deg": float(ang.mean()),
            "near_joint_p2s_cm": float(d_gp[near].mean() * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track_c_dir", required=True, help="run_track_c output on the LHM avatar (canonical)")
    ap.add_argument("--smplx_model_path", default="models")
    ap.add_argument("--motion", default=None, help="AMASS .npz for the 'amass' target subset (optional)")
    ap.add_argument("--amass_stride", type=int, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt_skinning", nargs="+", default=["lbs", "dqs"], choices=["lbs", "dqs"])
    ap.add_argument("--offset_scale", type=float, default=1.0, help="scale the measured clothing offsets")
    ap.add_argument("--extra_garment_cm", type=float, default=0.0,
                    help="add a loose garment of this thickness on torso / upper arms / thighs (e.g. 3)")
    ap.add_argument("--twist", action="store_true", help="also evaluate single-joint twists (90, 170 deg)")
    ap.add_argument("--n_samples", type=int, default=100000, help="surface samples per mesh for the metrics")
    ap.add_argument("--max_targets", type=int, default=None, help="smoke test: only the first N targets")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tc = Path(args.track_c_dir)
    summ = json.load(open(tc / "summary.json"))
    betas = np.asarray(summ.get("body_fit", {}).get("betas", np.zeros(10)), np.float32)

    model = build_smplx_model(args.smplx_model_path, device=device)
    bf = np.asarray(model.faces, np.int64)
    lbs_w = model.lbs_weights.detach().cpu().numpy()
    rest = smplx_kinematics(model, {"betas": betas}, device=device)
    surface = trimesh.load(tc / "input_surface.ply", process=False)
    D, dmag, miss = clothing_offsets(rest["rest_verts"], bf, lbs_w, surface)
    dmag = dmag * args.offset_scale + loose_garment(rest["rest_verts"], bf, lbs_w, args.extra_garment_cm / 100)
    D = (dmag[:, None] * trimesh.Trimesh(rest["rest_verts"], bf, process=False).vertex_normals).astype(np.float32)
    D_t = torch.tensor(D, device=device)
    np.save(out / "clothing_offsets_m.npy", dmag.astype(np.float32))
    off = {"mean": float(dmag.mean() * 100), "median": float(np.median(dmag) * 100),
           "p95": float(np.percentile(dmag, 95) * 100), "max": float(dmag.max() * 100),
           "body_only_mean": float(dmag[~np.isin(lbs_w.argmax(1), list(HAND_FACE_JOINTS))].mean() * 100),
           "ray_miss_frac": miss, "scale": args.offset_scale,
           "extra_garment_cm": args.extra_garment_cm}
    print("clothing offsets (cm):", off)

    targets = [dict(t, _set="bank") for t in pose_bank()]
    if args.motion:
        clip = load_target_params(args.motion, stride=args.amass_stride)
        targets += [dict(t, _set="amass") for t in clip]
    if args.twist:
        targets += [dict(t, _set="twist") for t in twist_poses(angles_deg=(90, 170))]

    if args.max_targets:
        targets = targets[:args.max_targets]
    NS = args.n_samples
    rows, src_info = [], {}
    with ResourceLogger("track_c_gt_eval", f"{out}/resource_stats.json"):
        for gts in args.gt_skinning:
            rest_gt, _ = smplx_plus_d(model, {"betas": betas}, D_t, device, gts)
            if gts == "lbs":
                trimesh.Trimesh(rest_gt, bf, process=False).export(out / "gt_subject_rest.ply")
            for si, sp in enumerate(source_poses()):
                sname = sp["_name"]
                sp_kw = {"betas": betas, "body_pose": sp["body_pose"]}
                src_k = smplx_kinematics(model, sp_kw, device=device)
                gt_src, _ = smplx_plus_d(model, sp_kw, D_t, device, gts)
                inp = remesh(gt_src, bf, seed=si)
                inp_v, inp_f = np.asarray(inp.vertices, np.float32), np.asarray(inp.faces, np.int64)
                if gts == "lbs":
                    inp.export(out / f"input_{sname}.ply")
                    src_info[sname] = {"arm_torso_clearance_cm": limb_clearance_cm(gt_src, lbs_w),
                                       "input_verts": len(inp_v), "input_watertight": bool(inp.is_watertight)}
                canon, W = {}, {}
                for k in TRANSFERS:
                    if k == "inpaint":
                        W[k], inf = inpaint_weight_transfer(inp_v, inp_f, src_k["posed_verts"], bf, lbs_w)
                        if gts == "lbs":
                            src_info[sname]["inpaint"] = inf
                    else:
                        W[k] = nearest_neighbour_weight_transfer(inp_v, src_k["posed_verts"], lbs_w,
                                                                 SkinningTransferConfig(k_neighbours=int(k[1:])))
                    canon[k] = unpose_lbs(inp_v, W[k], src_k["A"])
                v_can_vol = {k: signed_volume(canon[k], inp_f) for k in canon}
                for tp in targets:
                    tkw = {kk: v for kk, v in tp.items() if not kk.startswith("_")}
                    tkw["betas"] = betas
                    tk = smplx_kinematics(model, tkw, device=device)
                    gt_v, gt_j = smplx_plus_d(model, tkw, D_t, device, gts)
                    gt_vol_ratio = signed_volume(gt_v, bf) / signed_volume(rest_gt, bf)
                    base = {"gt_skinning": gts, "source": sname, "target": tp["_name"], "set": tp["_set"],
                            "gt_volume_ratio": gt_vol_ratio}
                    rows.append(dict(base, method="static", transfer="-",
                                     **surface_metrics(inp_v, inp_f, gt_v, bf, gt_j, n=NS)))
                    for meth, k in METHODS:
                        posed, _ = repose_mesh(canon[k], inp_f, W[k], tk["A"][:, :3, :3], tk["A"][:, :3, 3],
                                               method=meth, device=device)
                        r = dict(base, method=meth, transfer=k, **surface_metrics(posed, inp_f, gt_v, bf, gt_j, n=NS))
                        r["volume_ratio"] = signed_volume(posed, inp_f) / v_can_vol[k]
                        r["volume_ratio_err"] = abs(r["volume_ratio"] - gt_vol_ratio)
                        r["membrane_pct"] = membrane_pct(canon[k], posed, inp_f)
                        if "_joint" in tp:
                            r["radius_ratio"] = limb_radius_ratio(canon[k], posed, rest["rest_joints"],
                                                                  tk["posed_joints"], tp["_joint"])
                            r["gt_radius_ratio"] = limb_radius_ratio(rest_gt, gt_v, rest["rest_joints"],
                                                                     tk["posed_joints"], tp["_joint"])
                        rows.append(r)
                    print(gts, sname, tp["_name"],
                          {f"{r['method']}_{r['transfer']}": round(r["v2s_cm"], 3) for r in rows[-1 - len(METHODS):]})

    json.dump(rows, open(out / "per_pair.json", "w"), indent=1)
    keys = ("chamfer_cm", "p2s_cm", "v2s_cm", "normal_err_deg", "near_joint_p2s_cm", "volume_ratio_err",
            "membrane_pct", "radius_ratio", "gt_radius_ratio")
    agg = {"clothing_offset_cm": off, "sources": src_info, "gt_skinning": args.gt_skinning, "results": {}}
    for gts in args.gt_skinning:
        for subset in ("bank", "amass", "twist"):
            sel = [r for r in rows if r["gt_skinning"] == gts and r["set"] == subset]
            if not sel:
                continue
            res = agg["results"].setdefault(gts, {}).setdefault(subset, {})
            for meth, k in [("static", "-")] + METHODS:
                rr = [r for r in sel if r["method"] == meth and r["transfer"] == k]
                key = meth if meth == "static" else f"{meth}_{k}"
                res[key] = {m: float(np.nanmean([r[m] for r in rr])) for m in keys if rr and m in rr[0]}
                res[key]["n_pairs"] = len(rr)
    json.dump(agg, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
