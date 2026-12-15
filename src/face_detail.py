"""
Track A, Part 1 — Detail from normal maps.

Novel piece: a differentiable vertex-displacement procedure that pushes each
face-mesh vertex along its own normal direction to reduce disagreement between
(a) the mesh's own rendered normals and (b) an off-the-shelf per-pixel normal
estimate of the input image, while a cotangent-Laplacian smoothness term keeps
the surface from developing spikes/noise. This is combined in identity_loss.py
with an ArcFace identity-preservation term — the *joint* schedule between the
two losses is the thing to ablate.

External dependency (not reimplemented here):
  Sapiens normal estimator: https://github.com/facebookresearch/sapiens
  (Khirodkar et al., ECCV 2024) — run it separately to produce normal_map.png,
  or substitute any other per-pixel normal estimator with the same interface.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh


@dataclass
class FaceDetailConfig:
    n_iters: int = 300
    lr: float = 1e-3
    lambda_normal: float = 1.0
    lambda_smooth: float = 0.15
    max_displacement: float = 0.01  # in mesh units; prevents runaway offsets


def compute_vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Standard area-weighted vertex normals, differentiable w.r.t. verts."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)
    vertex_normals = torch.zeros_like(verts)
    for i in range(3):
        vertex_normals.index_add_(0, faces[:, i], face_normals)
    return F.normalize(vertex_normals, dim=1, eps=1e-8)


def build_cotangent_laplacian(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Sparse cotangent Laplacian for smoothness regularisation. For a project
    deliverable, pytorch3d.ops.cot_laplacian is a drop-in faster alternative:
    https://github.com/facebookresearch/pytorch3d
    This explicit version is kept for transparency / when pytorch3d isn't available.
    """
    V = verts.shape[0]
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]

    def cot(a, b, c):
        u, v = verts[a] - verts[c], verts[b] - verts[c]
        cos = (u * v).sum(-1)
        sin = torch.cross(u, v, dim=-1).norm(dim=-1).clamp(min=1e-8)
        return cos / sin

    cot0, cot1, cot2 = cot(i1, i2, i0), cot(i2, i0, i1), cot(i0, i1, i2)

    idx = torch.cat([
        torch.stack([i1, i2], 1), torch.stack([i2, i1], 1),
        torch.stack([i2, i0], 1), torch.stack([i0, i2], 1),
        torch.stack([i0, i1], 1), torch.stack([i1, i0], 1),
    ], dim=0).t()
    vals = torch.cat([cot0, cot0, cot1, cot1, cot2, cot2], dim=0) * 0.5

    L = torch.sparse_coo_tensor(idx, vals, size=(V, V)).coalesce()
    diag_vals = torch.sparse.sum(L, dim=1).to_dense()
    diag = torch.sparse_coo_tensor(
        torch.stack([torch.arange(V, device=verts.device)] * 2),
        diag_vals, size=(V, V)
    )
    return (diag - L).coalesce()


def laplacian_smoothness_loss(delta: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Penalise high-frequency displacement noise: delta^T L delta."""
    Ld = torch.sparse.mm(L, delta)
    return (delta * Ld).sum() / delta.shape[0]


class DisplacementField(nn.Module):
    """Per-vertex scalar displacement along the normal (not full 3D offset —
    this keeps the optimisation well-posed and prevents tangential drift that
    would distort UVs/identity)."""
    def __init__(self, n_verts: int, device="cuda"):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(n_verts, 1, device=device))

    def forward(self, verts: torch.Tensor, normals: torch.Tensor, max_disp: float):
        bounded = torch.tanh(self.scale) * max_disp
        return verts + bounded * normals, bounded


def edge_index(faces: torch.Tensor) -> torch.Tensor:
    """Unique undirected edges [E, 2] (used for texture smoothness)."""
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    return torch.unique(torch.sort(e, dim=1).values, dim=0)


def masked_normal_loss(pred_n: torch.Tensor, target_n: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - cos between rendered and predicted (Sapiens) normals, inside mask. [1,3,H,W] inputs."""
    cos = (pred_n * target_n).sum(1, keepdim=True)
    return ((1 - cos) * mask).sum() / mask.sum().clamp(min=1.0)


# The normal-detail objective is optimised jointly with identity in
# identity_loss.optimise_identity_and_detail (set lambda_id=0 for the normal-only ablation).


def save_refined_mesh(verts: torch.Tensor, faces: torch.Tensor, colors, out_path: str):
    """Writes .obj (geometry) and, if colors given, a sibling .ply with vertex colours."""
    import numpy as np
    v, f = verts.detach().cpu().numpy(), faces.cpu().numpy()
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.export(out_path)
    if colors is not None:
        c = (colors.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False).export(
            str(out_path).rsplit(".", 1)[0] + ".ply")
    return out_path
