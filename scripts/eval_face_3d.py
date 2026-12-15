"""
Score Track A reconstructions of the synthetic faces (scripts/make_synthetic_faces.py) against their 3D GT,
following the NoW protocol as closely as the data allows:
  1. similarity alignment (scale + rotation + translation) of the reconstruction to the GT using 7 landmark
     vertices (eye corners x4, nose tip, mouth corners x2) — NoW aligns with the same 7 landmarks
  2. rigid ICP refinement on the face region
  3. errors on the GT FACE REGION (GT vertices within 95 mm of the nose tip, NoW's crop size) to the
     reconstructed surface: mean / median scan-to-mesh distance (mm) and normal angle (deg)
Rows: initial = FLAME-topology fit (no refinement), and the refined_head.obj of every Track A variant given.

Usage:
  python scripts/eval_face_3d.py --synth_dir outputs/synth_faces --runs_dir outputs/track_a_synth \
      --variants full v1_kaggle_method no_normal no_id --out outputs/synth_faces_eval.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from src.eval_metrics import icp_align

LMK7 = [36 - 17, 39 - 17, 42 - 17, 45 - 17, 30 - 17, 48 - 17, 54 - 17]   # inside the 51 inner landmarks


def similarity(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, md - s * R @ ms


def face_errors(rec: trimesh.Trimesh, gt: trimesh.Trimesh, gt_lmk, rec_lmk, nose, radius=0.095):
    s, R, t = similarity(rec_lmk, gt_lmk)
    v = (s * rec.vertices @ R.T + t)
    region = np.linalg.norm(gt.vertices - nose, axis=1) < radius
    gv = gt.vertices[region]
    # ICP on the reconstruction's own face region only (the whole head would be dragged into the GT crop)
    src = v[np.linalg.norm(v - nose, axis=1) < radius]
    _, R2, t2 = icp_align(src, gv, n_iters=30)
    v_icp = v @ R2.T + t2
    rec_al = trimesh.Trimesh(v_icp, rec.faces, process=False)
    # exact scan-to-mesh distance (closest point on the surface) and barycentric-interpolated normals
    pts, d, fid = trimesh.proximity.closest_point(rec_al, gv)
    bary = trimesh.triangles.points_to_barycentric(rec_al.triangles[fid], pts)
    rn = (rec_al.vertex_normals[rec_al.faces[fid]] * bary[:, :, None]).sum(1)
    rn /= np.linalg.norm(rn, axis=1, keepdims=True) + 1e-12
    gn = gt.vertex_normals[region]
    ang = np.degrees(np.arccos(np.clip((gn * rn).sum(1), -1, 1)))
    return {"mean_mm": float(d.mean() * 1000), "median_mm": float(np.median(d) * 1000),
            "p90_mm": float(np.percentile(d, 90) * 1000), "normal_deg": float(ang.mean()), "scale": float(s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth_dir", required=True)
    ap.add_argument("--runs_dir", required=True, help="<runs_dir>/<sample>/<variant>/{initial,refined}_head.obj")
    ap.add_argument("--variants", nargs="+", default=["full"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for sd in sorted(Path(args.synth_dir).glob("synth_*")):
        meta = json.load(open(sd / "meta.json"))
        gt = trimesh.load(sd / "gt_head.obj", process=False)
        lm51 = np.asarray(meta["landmarks51"])[LMK7]
        # landmark VERTEX ids on the shared topology: nearest GT vertices to the GT 3D landmarks
        vid = cKDTree(gt.vertices).query(lm51)[1]
        nose = np.asarray(meta["nose_tip"])
        done_initial = False
        for var in args.variants:
            rd = Path(args.runs_dir) / sd.name / var
            if not (rd / "refined_head.obj").exists():
                continue
            todo = [("refined", var, rd / "refined_head.obj")]
            if not done_initial:
                todo.insert(0, ("initial", "initial (FLAME-topology fit)", rd / "initial_head.obj"))
                done_initial = True
            for kind, label, p in todo:
                rec = trimesh.load(p, process=False)
                if len(rec.vertices) != len(gt.vertices):
                    print("topology mismatch", p); continue
                e = face_errors(rec, gt, gt.vertices[vid], rec.vertices[vid], nose)
                rows.append(dict(sample=sd.name, method=label, **e))
                print(sd.name, label, {k: round(v, 3) for k, v in e.items()})
    summ = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]
        summ[m] = {k: float(np.mean([r[k] for r in rr])) for k in ("mean_mm", "median_mm", "p90_mm", "normal_deg")}
        summ[m]["std_mean_mm"] = float(np.std([r["mean_mm"] for r in rr]))
        summ[m]["n"] = len(rr)
    # paired comparison vs the initial fit
    for m in summ:
        if m.startswith("initial"):
            continue
        diffs = []
        for r in rows:
            if r["method"] != m:
                continue
            ini = [q for q in rows if q["sample"] == r["sample"] and q["method"].startswith("initial")]
            if ini:
                diffs.append(r["mean_mm"] - ini[0]["mean_mm"])
        summ[m]["delta_mean_mm_vs_initial"] = float(np.mean(diffs)) if diffs else None
        summ[m]["n_better_than_initial"] = int(np.sum(np.array(diffs) < 0)) if diffs else None
    json.dump({"rows": rows, "summary": summ}, open(args.out, "w"), indent=2)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
