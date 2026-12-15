"""
Evaluation harness tying together all metrics the problem statement requires.

With 3D ground truth:
  - Chamfer distance, point-to-surface distance, normal error
    (ICON/ECON protocol: https://github.com/YuliangXiu/ECON — use their
    `eval.py` alignment + metric code directly where possible for comparability)
  - Face-only: official NoW script (https://github.com/soubhiksanyal/now_evaluation)
  - Track C: reconstruct frame A, repose to frame B, compare vs frame B's scan

Without 3D ground truth:
  - silhouette IoU, 2D landmark reprojection error
  - identity similarity across rendered views (AdaFace — NOT ArcFace, see note
    in identity_loss.py)
  - cloth penetration rate (target < 1%, relevant mainly for Track B but the
    utility is included here for completeness)
"""
from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------
# Chamfer / P2S / normal error (align to ICON/ECON protocol)
# --------------------------------------------------------------------------

def icp_align(source: np.ndarray, target: np.ndarray, n_iters: int = 50):
    """Simple point-to-point ICP for pre-alignment before metric computation,
    matching the alignment step used in the ICON/ECON evaluation protocol.
    For exact reproducibility, prefer calling ECON's own alignment script:
    https://github.com/YuliangXiu/ECON/blob/main/lib/dataset/mesh_util.py
    """
    src = source.copy()
    R_total, t_total = np.eye(3), np.zeros(3)
    tree = cKDTree(target)
    for _ in range(n_iters):
        _, idx = tree.query(src)
        tgt_corr = target[idx]
        src_mean, tgt_mean = src.mean(0), tgt_corr.mean(0)
        H = (src - src_mean).T @ (tgt_corr - tgt_mean)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = tgt_mean - R @ src_mean
        src = (R @ src.T).T + t
        R_total, t_total = R @ R_total, R @ t_total + t
    return src, R_total, t_total


def chamfer_and_p2s(pred_verts: np.ndarray, gt_verts: np.ndarray):
    """Bidirectional Chamfer distance + one-directional point-to-surface (pred->gt)."""
    tree_gt = cKDTree(gt_verts)
    tree_pred = cKDTree(pred_verts)
    d_pred_to_gt, _ = tree_gt.query(pred_verts)
    d_gt_to_pred, _ = tree_pred.query(gt_verts)
    chamfer = float(d_pred_to_gt.mean() + d_gt_to_pred.mean())
    p2s = float(d_pred_to_gt.mean())  # point-to-surface: pred points to GT surface
    return chamfer, p2s


def normal_error(pred_mesh: trimesh.Trimesh, gt_mesh: trimesh.Trimesh) -> float:
    """Mean angular error (degrees) between nearest-point normals."""
    tree = cKDTree(gt_mesh.vertices)
    _, idx = tree.query(pred_mesh.vertices)
    pred_n = pred_mesh.vertex_normals
    gt_n = gt_mesh.vertex_normals[idx]
    cos = np.clip((pred_n * gt_n).sum(axis=1), -1, 1)
    angles = np.degrees(np.arccos(np.abs(cos)))  # abs: ignore normal direction flips
    return float(angles.mean())


@dataclass
class BodyMetrics:
    chamfer: float
    p2s: float
    normal_error_deg: float


def evaluate_against_gt(pred_mesh_path: str, gt_mesh_path: str) -> BodyMetrics:
    pred = trimesh.load(pred_mesh_path, process=False)
    gt = trimesh.load(gt_mesh_path, process=False)
    aligned_pred_verts, R, t = icp_align(np.asarray(pred.vertices), np.asarray(gt.vertices))
    pred_aligned = trimesh.Trimesh(vertices=aligned_pred_verts, faces=pred.faces, process=False)

    chamfer, p2s = chamfer_and_p2s(aligned_pred_verts, np.asarray(gt.vertices))
    n_err = normal_error(pred_aligned, gt)
    return BodyMetrics(chamfer=chamfer, p2s=p2s, normal_error_deg=n_err)


# --------------------------------------------------------------------------
# Face benchmark (NoW) — thin wrapper, calls the official script
# --------------------------------------------------------------------------

def run_now_benchmark(predicted_meshes_dir: str, now_repo_path: str) -> dict:
    """
    Wraps the official NoW evaluation script rather than reimplementing its
    (nontrivial) scan alignment and masking procedure.
    Repo: https://github.com/soubhiksanyal/now_evaluation
    """
    import subprocess, json
    cmd = ["python", "compute_error.py", "--predicted_mesh_folder", predicted_meshes_dir]
    subprocess.run(cmd, cwd=now_repo_path, check=True)
    # The official script writes its own results file; adjust the filename
    # to whatever version you clone reports (check its README).
    with open(f"{now_repo_path}/results/err_distance.json") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Identity similarity across views — EVAL uses AdaFace, not ArcFace
# --------------------------------------------------------------------------

def FrozenAdaFace(checkpoint_path: str, device="cuda"):
    """Eval-only identity network, deliberately DIFFERENT from the ArcFace model used as
    the training signal (see src/face_nets.py). Inputs: [B,3,H,W] RGB in [0,1]."""
    from .face_nets import FrozenFaceNet
    return FrozenFaceNet(checkpoint_path, kind="adaface", device=device)


@torch.no_grad()
def identity_similarity_across_views(adaface, input_crop: torch.Tensor,
                                      rendered_crops: list) -> dict:
    """Cosine similarity between the input face and the face rendered at each held-out
    yaw (use yaws NOT used in training). Track A headline metric for the no-GT setting."""
    f_input = adaface(input_crop)
    sims = [float((f_input * adaface(c)).sum(dim=1).item()) for c in rendered_crops]
    return {"mean_cos_sim": float(np.mean(sims)), "min_cos_sim": float(np.min(sims)), "per_view": sims}


# --------------------------------------------------------------------------
# Silhouette IoU / 2D landmark reprojection (no-GT setting)
# --------------------------------------------------------------------------

def silhouette_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred_bool, gt_bool = pred_mask.astype(bool), gt_mask.astype(bool)
    inter = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    return float(inter) / float(union + 1e-8)


def landmark_reprojection_error(pred_landmarks_2d: np.ndarray, gt_landmarks_2d: np.ndarray) -> float:
    """Mean per-landmark pixel distance, normalised by inter-ocular distance
    (standard practice for face landmark error)."""
    iod = np.linalg.norm(gt_landmarks_2d[36] - gt_landmarks_2d[45]) + 1e-8  # eye corners, 68-pt scheme
    dists = np.linalg.norm(pred_landmarks_2d - gt_landmarks_2d, axis=1)
    return float(dists.mean() / iod)


# --------------------------------------------------------------------------
# Cloth penetration rate (relevant to Track B; included for completeness)
# --------------------------------------------------------------------------

def cloth_penetration_rate(cloth_verts: np.ndarray, body_mesh: trimesh.Trimesh) -> float:
    """Fraction of cloth vertices that lie inside the body mesh (penetration).
    Target < 1% per the problem statement."""
    inside = body_mesh.contains(cloth_verts)
    return float(inside.mean())


# --------------------------------------------------------------------------
# Track A artefact measures (quantitative stand-ins for "visual artefacts")
# --------------------------------------------------------------------------

def mesh_roughness_deg(verts: torch.Tensor, faces: torch.Tensor) -> float:
    """Mean dihedral angle (deg) between the normals of faces sharing an edge. Grows with high-frequency
    geometric noise (the bumpy normal map of the first Kaggle run)."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = torch.nn.functional.normalize(torch.cross(v1 - v0, v2 - v0, dim=1), dim=1)
    F_ = faces.shape[0]
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0).sort(1).values
    fid = torch.arange(F_, device=faces.device).repeat(3)
    key = e[:, 0] * (int(verts.shape[0]) + 1) + e[:, 1]
    order = torch.argsort(key)
    key, fid = key[order], fid[order]
    same = key[1:] == key[:-1]
    a, b = fid[:-1][same], fid[1:][same]
    cos = (fn[a] * fn[b]).sum(1).clamp(-1, 1)
    return float(torch.rad2deg(torch.acos(cos)).mean())


def texture_hf_energy(colors: torch.Tensor, faces: torch.Tensor, weight: torch.Tensor = None) -> float:
    """Mean |c_i - mean of its 1-ring| (x100, 0..255-ish scale /2.55), optionally weighted per vertex.
    Measures high-frequency texture ("rainbow" adversarial patterns)."""
    V = colors.shape[0]
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    e = torch.cat([e, e.flip(1)], 0)
    s = torch.zeros_like(colors).index_add_(0, e[:, 0], colors[e[:, 1]])
    c = torch.zeros(V, device=colors.device).index_add_(0, e[:, 0], torch.ones(len(e), device=colors.device))
    hf = (colors - s / c.clamp(min=1)[:, None]).norm(dim=1)
    if weight is None:
        return float(hf.mean() * 100)
    return float((hf * weight).sum() / weight.sum().clamp(min=1e-8) * 100)


def normal_angle_error_deg(pred_n: torch.Tensor, target_n: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean angle (deg) between rendered and predicted (Sapiens) normals inside the mask. [1,3,H,W] inputs."""
    cos = (pred_n * target_n).sum(1, keepdim=True).clamp(-1, 1)
    ang = torch.rad2deg(torch.acos(cos))
    return float((ang * mask).sum() / mask.sum().clamp(min=1))


# --------------------------------------------------------------------------
# Frame-independent landmark error of a frontal render (same procedure for LHM, FLAME fit, ours)
# --------------------------------------------------------------------------

def procrustes_landmark_nme(lm_pred: np.ndarray, lm_ref: np.ndarray) -> float:
    """68-point 2D landmarks detected on a render vs those of the photo: similarity-align pred to ref (removes the
    different framing of each method's render), then mean distance / inter-ocular distance of ref."""
    P, R = np.asarray(lm_pred, np.float64), np.asarray(lm_ref, np.float64)
    mp, mr = P.mean(0), R.mean(0)
    p, r = P - mp, R - mr
    U, S, Vt = np.linalg.svd(r.T @ p)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (p ** 2).sum()
    aligned = s * p @ Rm.T + mr
    iod = np.linalg.norm(R[36] - R[45]) + 1e-8
    return float(np.linalg.norm(aligned - R, axis=1).mean() / iod)


def render_landmark_nme(rgb: torch.Tensor, lm_ref68: np.ndarray, upscale: int = 512):
    """Detect 68 landmarks on a [1,3,S,S] render (insightface) and return procrustes_landmark_nme vs the photo's
    68 landmarks, or None if no face is detected on the render."""
    from .face_render import detect_face
    S = rgb.shape[-1]
    img = torch.nn.functional.interpolate(rgb, size=upscale, mode="bilinear", align_corners=False)
    arr = (img[0].permute(1, 2, 0).clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)
    try:
        _, lm = detect_face(arr)
    except RuntimeError:
        return None
    return procrustes_landmark_nme(lm * (S / upscale), lm_ref68)
