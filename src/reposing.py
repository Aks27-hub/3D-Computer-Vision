"""
Track C, Part 2 — Re-posing via Linear Blend Skinning (LBS) and Dual Quaternion
Skinning (DQS).

Implements Eq. 3 of the problem statement:
    mu_i' = sum_j w_ij (R_j mu_i + t_j)

LBS is the default; DQS is provided to compare against the "candy-wrapper"
volume-loss artefact at twisting joints (Kavan et al. 2007), since the
problem statement flags this explicitly as something to check/avoid.

Motion sources to drive with (not included here, download separately):
  AMASS   : https://amass.is.tue.mpg.de     (Mahmood et al., ICCV 2019)
  Mixamo  : https://www.mixamo.com
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Linear Blend Skinning (LBS)
# --------------------------------------------------------------------------

def lbs_transform(verts: torch.Tensor, weights: torch.Tensor,
                   joint_rotations: torch.Tensor, joint_translations: torch.Tensor) -> torch.Tensor:
    """
    verts             : [N, 3]
    weights           : [N, J]
    joint_rotations   : [J, 3, 3]  per-joint rotation matrices R_j
    joint_translations: [J, 3]     per-joint translations t_j
    Returns posed verts [N, 3], per Eq. 3: mu_i' = sum_j w_ij (R_j mu_i + t_j)
    """
    # [N, J, 3] = R_j @ mu_i for every vertex-joint pair
    transformed = torch.einsum('jab,nb->nja', joint_rotations, verts) + joint_translations[None, :, :]
    posed = (weights.unsqueeze(-1) * transformed).sum(dim=1)  # [N, 3]
    return posed


# --------------------------------------------------------------------------
# Dual Quaternion Skinning (DQS) — avoids LBS volume loss at twists
# --------------------------------------------------------------------------

def rot_trans_to_dualquat(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """R: [J,3,3], t: [J,3] -> dual quaternions [J, 8] (real part q, dual part q')."""
    J = R.shape[0]
    q_real = matrix_to_quaternion(R)  # [J, 4] (w, x, y, z), stable for any rotation
    q_real = F.normalize(q_real, dim=1)

    t_quat = torch.cat([torch.zeros(J, 1, device=t.device), t], dim=1)  # [J, 4]
    q_dual = 0.5 * quat_mul(t_quat, q_real)
    return torch.cat([q_real, q_dual], dim=1)  # [J, 8]


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Shepperd's method: picks the numerically largest component, so it is
    stable near 180 deg rotations (the naive trace formula is not)."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    w2, x2 = 1 + m00 + m11 + m22, 1 + m00 - m11 - m22
    y2, z2 = 1 - m00 + m11 - m22, 1 - m00 - m11 + m22
    cands = torch.stack([
        torch.stack([w2, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, x2, m01 + m10, m02 + m20], -1),
        torch.stack([m02 - m20, m01 + m10, y2, m12 + m21], -1),
        torch.stack([m10 - m01, m02 + m20, m12 + m21, z2], -1),
    ], dim=1)                                           # [J, 4 cases, 4]
    best = torch.stack([w2, x2, y2, z2], -1).argmax(-1)  # [J]
    q = cands[torch.arange(R.shape[0]), best]            # [J, 4]
    diag = torch.stack([w2, x2, y2, z2], -1)[torch.arange(R.shape[0]), best]
    q = q / (2 * torch.sqrt(diag.clamp(min=1e-8)))[:, None]
    return F.normalize(q, dim=1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def dqs_transform(verts: torch.Tensor, weights: torch.Tensor, dual_quats: torch.Tensor) -> torch.Tensor:
    """
    verts      : [N, 3]
    weights    : [N, J]
    dual_quats : [J, 8]  (from rot_trans_to_dualquat)
    Blends dual quaternions per-vertex (with sign-consistency fix to avoid
    'blending through the wrong side' artefacts), then applies the resulting
    rigid transform. This is the standard fix for LBS's candy-wrapper collapse.
    """
    q_real, q_dual = dual_quats[:, :4], dual_quats[:, 4:]

    # sign consistency per vertex: flip each influencing quaternion into the same
    # hemisphere as that vertex's dominant joint (q and -q encode the same rotation).
    ref = q_real[weights.argmax(dim=1)]                                  # [N, 4]
    signs = torch.where((q_real[None, :, :] * ref[:, None, :]).sum(-1) < 0, -1.0, 1.0)  # [N, J]
    q_real = q_real[None, :, :] * signs[..., None]                      # [N, J, 4]
    q_dual = q_dual[None, :, :] * signs[..., None]

    blended_real = (weights.unsqueeze(-1) * q_real).sum(dim=1)   # [N, 4]
    blended_dual = (weights.unsqueeze(-1) * q_dual).sum(dim=1)   # [N, 4]
    norm = blended_real.norm(dim=1, keepdim=True).clamp(min=1e-8)
    blended_real = blended_real / norm
    blended_dual = blended_dual / norm

    # recover rotation + translation from the blended dual quaternion
    R = quat_to_rotmat(blended_real)
    t_quat = 2 * quat_mul(blended_dual, quat_conj(blended_real))
    t = t_quat[:, 1:]

    posed = torch.einsum('nab,nb->na', R, verts) + t
    return posed


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return q * torch.tensor([1, -1, -1, -1], device=q.device, dtype=q.dtype)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = q.unbind(-1)
    N = q.shape[0]
    R = torch.zeros(N, 3, 3, device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (qy ** 2 + qz ** 2)
    R[:, 0, 1] = 2 * (qx * qy - qz * qw)
    R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw)
    R[:, 1, 1] = 1 - 2 * (qx ** 2 + qz ** 2)
    R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw)
    R[:, 2, 1] = 2 * (qy * qz + qx * qw)
    R[:, 2, 2] = 1 - 2 * (qx ** 2 + qy ** 2)
    return R


# --------------------------------------------------------------------------
# Diagnostics: tearing / volume loss / neighbour drift
# --------------------------------------------------------------------------

@dataclass
class PoseDiagnostics:
    volume_ratio: float          # posed_volume / rest_volume (1.0 = no loss)
    mean_edge_stretch: float      # average |posed_edge_len / rest_edge_len - 1|
    max_edge_stretch: float


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Divergence-theorem volume. Exact for closed meshes and a usable proxy for
    the nearly-closed meshes baselines output (trimesh.volume is garbage there)."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def compute_pose_diagnostics(rest_verts: np.ndarray, posed_verts: np.ndarray,
                              faces: np.ndarray) -> PoseDiagnostics:
    if len(faces) == 0:
        # point cloud / Gaussian centres: no volume, edges = k-NN graph of the rest pose
        from scipy.spatial import cKDTree
        _, nn = cKDTree(rest_verts).query(rest_verts, k=7)
        edges = np.unique(np.sort(np.stack([np.repeat(np.arange(len(rest_verts)), 6),
                                            nn[:, 1:].reshape(-1)], 1), axis=1), axis=0)
        vol_ratio = float("nan")
    else:
        vol_ratio = float(signed_volume(posed_verts, faces) /
                          (signed_volume(rest_verts, faces) + 1e-12))
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        edges = np.unique(np.sort(e, axis=1), axis=0)
    rest_len = np.linalg.norm(rest_verts[edges[:, 0]] - rest_verts[edges[:, 1]], axis=1)
    posed_len = np.linalg.norm(posed_verts[edges[:, 0]] - posed_verts[edges[:, 1]], axis=1)
    stretch = np.abs(posed_len / (rest_len + 1e-8) - 1)

    return PoseDiagnostics(
        volume_ratio=vol_ratio,
        mean_edge_stretch=float(stretch.mean()),
        max_edge_stretch=float(stretch.max()),
    )


def unpose_lbs(posed_verts: np.ndarray, weights: np.ndarray, A: np.ndarray) -> np.ndarray:
    """
    Invert LBS for a mesh that sits in a known source pose: per-vertex blended
    transform T_v = sum_j w_vj A_j (4x4), canonical = T_v^{-1} [v; 1].
    `A` are the SMPL-X rest->posed transforms of the SOURCE pose (utils.smplx_kinematics).
    """
    T = np.einsum("nj,jab->nab", weights.astype(np.float64), A.astype(np.float64))
    vh = np.concatenate([posed_verts, np.ones((len(posed_verts), 1))], axis=1)
    canon = np.linalg.solve(T, vh[:, :, None])[:, :3, 0]
    return canon.astype(np.float32)


def repose_mesh(rest_verts: np.ndarray, faces: np.ndarray, weights: np.ndarray,
                 joint_rotations: np.ndarray, joint_translations: np.ndarray,
                 method: str = "dqs", device: str = "cuda"):
    """
    High-level entry point: repose a mesh with either LBS or DQS and return
    posed vertices + diagnostics. `joint_rotations`/`joint_translations` come
    from retargeting an AMASS/Mixamo clip's joint angles through the SMPL-X
    kinematic chain (use `smplx`'s own forward-kinematics utilities to turn
    pose parameters theta into per-joint world transforms before calling this).
    """
    v = torch.tensor(rest_verts, dtype=torch.float32, device=device)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    R = torch.tensor(joint_rotations, dtype=torch.float32, device=device)
    t = torch.tensor(joint_translations, dtype=torch.float32, device=device)

    if method == "lbs":
        posed = lbs_transform(v, w, R, t)
    elif method == "dqs":
        dq = rot_trans_to_dualquat(R, t)
        posed = dqs_transform(v, w, dq)
    else:
        raise ValueError(f"Unknown method {method}")

    posed_np = posed.detach().cpu().numpy()
    diagnostics = compute_pose_diagnostics(rest_verts, posed_np, faces)
    return posed_np, diagnostics


# --------------------------------------------------------------------------
# Twist test: candy-wrapper volume loss is local, so measure it locally
# --------------------------------------------------------------------------

# (joint, parent, bone axis in the T-pose, region radius in metres); SMPL-X joint indices
TWIST_JOINTS = {
    "L_wrist": (20, 18, (1.0, 0.0, 0.0), 0.06), "R_wrist": (21, 19, (1.0, 0.0, 0.0), 0.06),
    "L_elbow": (18, 16, (1.0, 0.0, 0.0), 0.07), "R_elbow": (19, 17, (1.0, 0.0, 0.0), 0.07),
    "L_shoulder": (16, 13, (1.0, 0.0, 0.0), 0.08), "R_shoulder": (17, 14, (1.0, 0.0, 0.0), 0.08),
    "L_knee": (4, 1, (0.0, 1.0, 0.0), 0.09), "R_knee": (5, 2, (0.0, 1.0, 0.0), 0.09),
}


def twist_poses(angles_deg=(45, 90, 135, 170), joints=None, betas=None) -> list:
    """SMPL-X param dicts twisting one joint about its own bone axis (rest = T-pose). Each dict carries
    '_name' and '_joint'. The candy-wrapper artefact of LBS appears at large twist angles."""
    out = []
    for name in (joints or TWIST_JOINTS):
        j, _, axis, _ = TWIST_JOINTS[name]
        for a in angles_deg:
            bp = np.zeros(63, np.float32)
            bp[3 * (j - 1):3 * j] = np.deg2rad(a) * np.asarray(axis, np.float32)
            p = {"body_pose": bp, "_name": f"twist_{name}_{a}", "_joint": name}
            if betas is not None:
                p["betas"] = betas
            out.append(p)
    return out


def _dist_to_line(p, a, d):
    d = d / (np.linalg.norm(d) + 1e-12)
    v = p - a
    return np.linalg.norm(v - (v @ d)[:, None] * d[None], axis=1)


def limb_radius_ratio(rest_verts: np.ndarray, posed_verts: np.ndarray, rest_joints: np.ndarray,
                      posed_joints: np.ndarray, joint_name: str) -> float:
    """Mean (posed / rest) distance of the vertices around `joint_name` to the bone axis (parent -> joint line).
    1.0 = cross-section preserved; LBS candy-wrapper collapse at a twisted joint drives it towards 0."""
    j, par, _, r = TWIST_JOINTS[joint_name]
    near = np.linalg.norm(rest_verts - rest_joints[j], axis=1) < r
    if near.sum() < 10:
        return float("nan")
    d_rest = _dist_to_line(rest_verts[near], rest_joints[j], rest_joints[j] - rest_joints[par])
    d_pose = _dist_to_line(posed_verts[near], posed_joints[j], posed_joints[j] - posed_joints[par])
    keep = d_rest > 0.01                                   # ignore points sitting on the axis
    return float((d_pose[keep] / d_rest[keep]).mean())


# --------------------------------------------------------------------------
# Pose bank: varied, clearly different target poses (and limbs-apart source poses)
# Signs verified on SMPL-X (y up, subject faces +z, +x = subject's left):
#   L_shoulder z<0 / R_shoulder z>0 lowers the arm, hip x<0 = leg forward, knee x>0 = flex,
#   L_elbow y<0 / R_elbow y>0 = forearm forward, L_hip z>0 / R_hip z<0 = leg out sideways.
# --------------------------------------------------------------------------

_J = {"L_hip": 1, "R_hip": 2, "spine1": 3, "L_knee": 4, "R_knee": 5, "spine2": 6, "spine3": 9, "neck": 12,
      "head": 15, "L_shoulder": 16, "R_shoulder": 17, "L_elbow": 18, "R_elbow": 19}


def _pose(**rot) -> np.ndarray:
    """rot: joint=(x, y, z) axis-angle in degrees -> body_pose [63]."""
    bp = np.zeros(63, np.float32)
    for name, xyz in rot.items():
        j = _J[name]
        bp[3 * (j - 1):3 * j] += np.deg2rad(np.asarray(xyz, np.float32))
    return bp


_APOSE = dict(L_shoulder=(0, 0, -45), R_shoulder=(0, 0, 45), L_hip=(0, 0, 8), R_hip=(0, 0, -8))


def _with(base, **extra):
    d = {k: np.asarray(v, np.float32) for k, v in base.items()}
    for k, v in extra.items():
        d[k] = d.get(k, np.zeros(3, np.float32)) + np.asarray(v, np.float32)
    return d


def source_poses() -> list:
    """Frame-A poses with every limb clear of the torso (a re-mesh cannot glue arm to body)."""
    return [
        {"_name": "src_apose", "body_pose": _pose(**_APOSE)},
        {"_name": "src_step", "body_pose": _pose(**_with(_APOSE, L_hip=(-25, 0, 0), R_hip=(15, 0, 0),
                                                         L_knee=(20, 0, 0), L_elbow=(0, -30, 0),
                                                         R_elbow=(0, 30, 0)))},
    ]


def pose_bank() -> list:
    """Frame-B poses that move every major joint a lot (the AMASS sample clip is one seated person)."""
    P = {
        "arms_up": _with(_APOSE, L_shoulder=(0, 0, 105), R_shoulder=(0, 0, -105)),
        "arms_down": _with(_APOSE, L_shoulder=(0, 0, -35), R_shoulder=(0, 0, 35)),
        "elbows_90": _with(_APOSE, L_elbow=(0, -90, 0), R_elbow=(0, 90, 0)),
        "arms_forward": _with(_APOSE, L_shoulder=(0, -80, 40), R_shoulder=(0, 80, -40)),
        "wave": _with(_APOSE, L_shoulder=(0, 0, 150), L_elbow=(0, 0, 70)),
        "walk": _with(_APOSE, L_hip=(-35, 0, 0), R_hip=(25, 0, 0), R_knee=(40, 0, 0),
                      L_shoulder=(0, 25, 0), R_shoulder=(0, 25, 0)),
        "kick": _with(_APOSE, L_hip=(-80, 0, 0), L_knee=(10, 0, 0)),
        "squat": _with(_APOSE, L_hip=(-90, 0, 10), R_hip=(-90, 0, -10), L_knee=(110, 0, 0), R_knee=(110, 0, 0),
                       spine1=(20, 0, 0)),
        "lunge": _with(_APOSE, L_hip=(-70, 0, 0), L_knee=(80, 0, 0), R_hip=(30, 0, 0), R_knee=(20, 0, 0)),
        "torso_twist": _with(_APOSE, spine1=(0, 15, 0), spine2=(0, 15, 0), spine3=(0, 15, 0)),
        "side_bend": _with(_APOSE, spine1=(0, 0, 12), spine2=(0, 0, 12), spine3=(0, 0, 12)),
        "bow": _with(_APOSE, spine1=(30, 0, 0), spine2=(20, 0, 0), spine3=(10, 0, 0), neck=(15, 0, 0)),
    }
    return [{"_name": f"bank_{k}", "body_pose": _pose(**v)} for k, v in P.items()]
