"""
Track C, Part 1 — Skinning-weight transfer.

The clothed reconstruction mesh (from LHM/ECON/SiTH) does NOT ship with LBS
weights. SMPL-X does (one weight per joint per vertex, model.lbs_weights).
This module transfers those weights onto the clothed mesh via nearest-surface
correspondence, with a k-NN-smoothed variant to avoid hard seams at
garment/skin boundaries (this smoothing is the small novel bit worth ablating
against plain nearest-neighbour).

For subjects *without* a template skeleton (the "stretch" option in the PS),
see UniRig (https://github.com/zjp-shub/UniRig) or
Make-It-Animatable (https://github.com/jasongzy/Make-It-Animatable) instead of
this module.
"""
from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree


@dataclass
class SkinningTransferConfig:
    k_neighbours: int = 8
    distance_power: float = 2.0   # inverse-distance weighting exponent
    align: bool = True            # scale/translate (+ICP) clothed mesh onto the body first
    icp_iters: int = 20


def align_mesh_to_body(mesh_verts: np.ndarray, body_verts: np.ndarray, icp_iters: int = 20):
    """
    Baselines output meshes in their own scale/frame. Match height + centroid to the
    SMPL-X body, then refine with a few rigid ICP steps (rotation only matters if
    the baseline frame is rotated; check visually). Returns (aligned_verts, scale, R, t)
    with aligned = scale * (R @ v) + t  applied in that order (ICP part on top).
    """
    from .eval_metrics import icp_align
    scale = (body_verts[:, 1].max() - body_verts[:, 1].min()) / \
            (mesh_verts[:, 1].max() - mesh_verts[:, 1].min() + 1e-8)
    v = mesh_verts * scale
    shift = body_verts.mean(0) - v.mean(0)
    v = v + shift
    if icp_iters > 0:
        v, R, t = icp_align(v, body_verts, n_iters=icp_iters)
    else:
        R, t = np.eye(3), np.zeros(3)
    return v.astype(np.float32), scale, shift, R, t


def nearest_neighbour_weight_transfer(
    target_verts: np.ndarray,      # [N, 3] clothed-mesh vertices
    source_verts: np.ndarray,      # [M, 3] SMPL-X vertices (posed in same frame/space)
    source_lbs_weights: np.ndarray,  # [M, J] SMPL-X skinning weights
    cfg: SkinningTransferConfig = SkinningTransferConfig(),
) -> np.ndarray:
    """
    Returns [N, J] skinning weights for the target (clothed) mesh, via
    inverse-distance-weighted k-NN lookup against the SMPL-X body surface.
    This correctly handles vertices embedded in loose clothing by blending
    multiple nearby SMPL-X vertices rather than snapping to the single
    nearest one (which produces visible seams at sleeve/hem boundaries).
    """
    tree = cKDTree(source_verts)
    dists, idxs = tree.query(target_verts, k=cfg.k_neighbours)
    if cfg.k_neighbours == 1:
        dists, idxs = dists[:, None], idxs[:, None]

    # inverse-distance weights, with epsilon to avoid div-by-zero on exact matches
    inv_dist = 1.0 / np.power(dists + 1e-6, cfg.distance_power)
    inv_dist /= inv_dist.sum(axis=1, keepdims=True)

    J = source_lbs_weights.shape[1]
    target_weights = np.zeros((target_verts.shape[0], J), dtype=np.float32)
    for k in range(cfg.k_neighbours):
        target_weights += inv_dist[:, k:k + 1] * source_lbs_weights[idxs[:, k]]

    # renormalise per-vertex so weights sum to 1 across joints
    row_sums = target_weights.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    target_weights /= row_sums
    return target_weights


def transfer_skinning(clothed_mesh_path: str, smplx_verts: np.ndarray,
                       smplx_lbs_weights: np.ndarray,
                       cfg: SkinningTransferConfig = SkinningTransferConfig(),
                       verts_offset: np.ndarray = None) -> dict:
    """End-to-end: load clothed mesh, (optionally) align it to the SMPL-X body,
    transfer weights, return a payload ready for reposing.py.
    `smplx_verts` must be the body in the SAME pose as the clothed mesh and
    root-relative (no transl); `verts_offset` is subtracted from the mesh first."""
    from .utils import load_mesh
    mesh = load_mesh(clothed_mesh_path)
    target_verts = np.asarray(mesh.vertices, dtype=np.float32)
    if verts_offset is not None:
        target_verts = target_verts - verts_offset
    if cfg.align:
        target_verts, *_ = align_mesh_to_body(target_verts, smplx_verts, cfg.icp_iters)
    weights = nearest_neighbour_weight_transfer(target_verts, smplx_verts, smplx_lbs_weights, cfg)
    return {
        "mesh": mesh,
        "verts": target_verts,
        "faces": np.asarray(mesh.faces),
        "lbs_weights": weights,  # [N, J]
    }


def weight_entropy_report(weights: np.ndarray) -> dict:
    """
    Diagnostic: per-vertex entropy of the weight distribution tells you how
    'confident' the transfer was (low entropy = clearly dominated by one
    joint, as expected for most body vertices; unexpectedly high entropy on
    skin regions flags a bad correspondence worth inspecting).
    """
    eps = 1e-8
    entropy = -(weights * np.log(weights + eps)).sum(axis=1)
    return {
        "mean_entropy": float(entropy.mean()),
        "max_entropy": float(entropy.max()),
        "frac_high_entropy": float((entropy > np.log(weights.shape[1]) * 0.5).mean()),
    }


# --------------------------------------------------------------------------
# LHM support: fit the (unsaved) SMPL-X shape to the canonical Gaussians, and mesh them
# --------------------------------------------------------------------------

def fit_body_to_points(model, points: np.ndarray, n_iters: int = 400, device: str = "cuda",
                       init_betas: np.ndarray = None) -> dict:
    """LHM exports its avatar in SMPL-X zero pose with the betas its pose estimator predicted, but does not save
    them. Recover betas (+ a global scale/translation for safety) by a robust symmetric Chamfer fit of the
    zero-pose SMPL-X body to the Gaussian centres. Returns dict(betas [10], scale, transl [3], verts [V,3], err)."""
    pts = torch.tensor(points, dtype=torch.float32, device=device)
    pts = pts[torch.randperm(len(pts), device=device)[:20000]]
    betas = torch.zeros(1, 10, device=device) if init_betas is None else \
        torch.tensor(np.asarray(init_betas)[:10], dtype=torch.float32, device=device)[None]
    betas.requires_grad_(True)
    logs = torch.zeros(1, device=device, requires_grad=True)
    transl = torch.zeros(1, 3, device=device, requires_grad=True)
    with torch.no_grad():
        v0 = model(betas=betas).vertices[0]
        transl += (pts.mean(0) - v0.mean(0))[None]
    opt = torch.optim.Adam([{"params": [betas], "lr": 0.05}, {"params": [logs], "lr": 0.005},
                            {"params": [transl], "lr": 0.005}])

    def huber(d, delta=0.02):
        return torch.where(d < delta, 0.5 * d ** 2 / delta, d - 0.5 * delta)

    for it in range(n_iters):
        opt.zero_grad()
        v = model(betas=betas).vertices[0] * logs.exp() + transl
        d = torch.cdist(v[::2], pts)                      # half the body vertices is plenty
        loss = huber(d.min(1).values).mean() + huber(d.min(0).values).mean() + 1e-3 * (betas ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = model(betas=betas).vertices[0] * logs.exp() + transl
        d = torch.cdist(v, pts)
        err = float(d.min(1).values.mean() + d.min(0).values.mean())
    return {"betas": betas.detach()[0].cpu().numpy(), "scale": float(logs.exp()),
            "transl": transl.detach()[0].cpu().numpy(), "verts": v.cpu().numpy(), "chamfer_m": err}


def points_to_mesh(points: np.ndarray, body_verts: np.ndarray, body_faces: np.ndarray, depth: int = 9,
                   density_quantile: float = 0.0, target_faces: int = 60000) -> trimesh.Trimesh:
    """Watertight-ish surface from a point cloud (LHM Gaussian centres) by screened Poisson reconstruction.
    Normals are estimated from the k-NN plane fit and ORIENTED by the normal of the nearest fitted-body vertex
    (the body is a reliable inside/outside reference; tangent-plane propagation flips on thin limbs).
    Needs open3d."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    n = np.asarray(pc.normals)
    body = trimesh.Trimesh(body_verts, body_faces, process=False)
    _, idx = cKDTree(body_verts).query(points)
    ref = body.vertex_normals[idx]
    n[(n * ref).sum(1) < 0] *= -1
    pc.normals = o3d.utility.Vector3dVector(n)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    # Poisson output is closed; trimming low-density vertices (density_quantile > 0) opens holes and makes
    # volume diagnostics meaningless, so by default nothing is trimmed (floating blobs go below instead)
    if density_quantile > 0:
        dens = np.asarray(dens)
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_quantile))
    if len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_faces)
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=True)
    # keep the largest connected component (Poisson leaves small floating blobs)
    comps = tm.split(only_watertight=False)
    if len(comps) > 1:
        tm = max(comps, key=lambda m: len(m.faces))
    if not tm.is_watertight:
        trimesh.repair.fill_holes(tm)
    trimesh.repair.fix_normals(tm)
    return tm


# --------------------------------------------------------------------------
# Robust transfer by weight inpainting (after Abdrashitov et al., "Robust Skin Weights Transfer via Weight
# Inpainting", SIGGRAPH Asia 2023)
# --------------------------------------------------------------------------

def inpaint_weight_transfer(target_v: np.ndarray, target_f: np.ndarray, body_v: np.ndarray, body_f: np.ndarray,
                            body_w: np.ndarray, dist_ratio: float = 0.05, max_angle_deg: float = 30.0,
                            knn_fallback: int = 8):
    """
    1. Closest point on the BODY SURFACE for every target vertex; its weights = barycentric blend of the triangle's
       vertex weights.
    2. Trust a vertex only if it is close (< dist_ratio x body bbox diagonal) AND its normal agrees with the body's
       (< max_angle_deg). Loose cloth, hair and glued/webbed regions fail one of the two tests.
    3. Inpaint the rest: minimise sum_ij ||w_i - w_j||^2 over the mesh graph with the trusted rows fixed, i.e. solve
       L_uu W_u = -L_uk W_k (harmonic interpolation; one sparse factorisation, all joints at once).
    4. Clamp to >= 0 and renormalise rows. Rows the solve cannot reach (no trusted vertex in their component)
       fall back to k-NN.
    Returns (weights [N, J], info dict).
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    body = trimesh.Trimesh(body_v, body_f, process=False)
    tgt = trimesh.Trimesh(target_v, target_f, process=False)
    q, dist, tri = trimesh.proximity.closest_point(body, target_v)
    bary = trimesh.triangles.points_to_barycentric(body.triangles[tri], q)
    bary = np.clip(bary, 0, 1); bary /= bary.sum(1, keepdims=True)
    W_cp = np.einsum("nk,nkj->nj", bary, body_w[body_f[tri]])
    diag = np.linalg.norm(body_v.max(0) - body_v.min(0))
    cosang = (tgt.vertex_normals * body.face_normals[tri]).sum(1)
    known = (dist < dist_ratio * diag) & (cosang > np.cos(np.deg2rad(max_angle_deg)))
    N = len(target_v)
    e = tgt.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(N, N)).tocsr()
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    W = W_cp.copy()
    u = np.where(~known)[0]; k = np.where(known)[0]
    unreached = np.zeros(N, bool)
    if len(u):
        Luu = L[u][:, u] + sp.eye(len(u)) * 1e-8
        rhs = -(L[u][:, k] @ W_cp[k])
        W[u] = splu(Luu.tocsc()).solve(np.asarray(rhs))
        unreached[u] = W[u].sum(1) < 0.5             # component without any trusted vertex
    if unreached.any():
        W[unreached] = nearest_neighbour_weight_transfer(target_v[unreached], body_v, body_w,
                                                         SkinningTransferConfig(k_neighbours=knn_fallback))
    W = np.clip(W, 0, None)
    W /= np.clip(W.sum(1, keepdims=True), 1e-8, None)
    return W.astype(np.float32), {"known_frac": float(known.mean()), "unreached_frac": float(unreached.mean())}
