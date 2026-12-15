"""
Track A — joint identity + normal-detail + photometric optimisation.

    L = l_id L_id + l_photo L_photo + l_normal L_normal + l_smooth L_smooth + l_tex L_tex
        + l_anchor L_anchor + l_sym L_sym

  L_id     : Eq. 1, 1 - cos(phi(I_crop), phi(A(R(M, T, yaw + e)))) averaged over the training yaws, with
             phi = FROZEN ArcFace (training signal only; evaluation uses AdaFace, see eval_metrics) and A a
             random photometric/geometric jitter (expectation over transformations, EOT). The jitter stops
             the optimiser from finding a single adversarial pattern for one fixed view.
  L_photo  : masked L1 between the frontal render and the photo (person pixels only)
  L_normal : 1 - cos between rendered and Sapiens normals (frontal), inside the mask
  L_smooth : cotangent-Laplacian smoothness of the (normalised) normal displacement
  L_tex    : edge-wise smoothness of the vertex colours
  L_anchor : (1 - c_i) |t_i - t0_i|^2 : texture the photo does not see (confidence c_i ~ 0: sides of the
             head, ears, under the chin) stays close to its photo-diffused initial value. Without it the
             identity loss paints these regions with high-frequency "rainbow" patterns (first Kaggle run).
  L_sym    : relu(c_m(i) - c_i) |t_i - sg(t_m(i))|^2 : a low-confidence vertex copies the colour of its
             mirror vertex m(i) when the mirror side was seen better (faces are near bilaterally symmetric).

Default method = L_id (EOT) + L_photo + L_normal + L_smooth + L_tex in the preconditioned parameterisation.
L_anchor / L_sym are kept as options (ablation: --lambda_anchor 2 --lambda_sym 0.5); they did not change any metric.

Unknowns: per-vertex scalar displacement along the vertex normal (bounded by tanh) and per-vertex colours.
Both are optimised in a Laplacian-preconditioned ("large steps", Nicolet et al., SIGGRAPH Asia 2021)
parameterisation  x = x0 + (I + lam L)^-1 u : a gradient step on u is a smooth, low-frequency update of x,
so high-frequency noise in geometry and texture has to be paid for explicitly instead of appearing for free.
Ablations = switch individual lambdas / preconditioners to 0 (see docs/ablation_template.md).
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from .face_detail import (compute_vertex_normals, build_cotangent_laplacian,
                          laplacian_smoothness_loss, edge_index, masked_normal_loss)


@dataclass
class IdentityLossConfig:
    yaw_angles_deg: List[float] = field(default_factory=lambda: [-30, -15, 0, 15, 30])
    n_iters: int = 300
    lr_geo: float = 5e-2          # on the tanh-pre-activation, so effective step is lr*max_disp
    lr_tex: float = 5e-3
    lambda_id: float = 1.0
    lambda_photo: float = 5.0
    lambda_normal: float = 0.5
    lambda_smooth: float = 0.05
    lambda_tex: float = 0.5
    lambda_anchor: float = 0.0    # optional; no measurable effect in the ablations (round 2) -> off by default
    lambda_sym: float = 0.0       # optional; same
    precond_geo: float = 20.0     # lam of (I + lam L)^-1 for the displacement (0 = plain per-vertex)
    precond_tex: float = 10.0     # same for the colours
    eot: bool = True              # random jitter of the identity-loss renders
    eot_yaw_deg: float = 4.0
    max_displacement: float = 0.01   # metres (SMPL-X units)
    seed: int = 0


def identity_loss(arcface, f_input: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
    """Eq. 1 with a precomputed (constant) input embedding."""
    return (1.0 - (f_input * arcface(rendered)).sum(dim=1)).mean()


def uniform_laplacian(n: int, faces: torch.Tensor) -> torch.Tensor:
    """Dense graph Laplacian D - A ([n,n]) of the mesh edge graph."""
    e = edge_index(faces)
    L = torch.zeros(n, n, device=faces.device)
    L[e[:, 0], e[:, 1]] = -1.0
    L[e[:, 1], e[:, 0]] = -1.0
    L[torch.arange(n), torch.arange(n)] = -L.sum(1)
    return L


def smoothing_operator(n: int, faces: torch.Tensor, lam: float):
    """(I + lam L)^-1 as a dense matrix (n ~ 15k on the subdivided head: ~0.9 GB fp32), or None for lam = 0."""
    if lam <= 0:
        return None
    A = torch.eye(n, device=faces.device) + lam * uniform_laplacian(n, faces)
    Lc = torch.linalg.cholesky(A)
    del A
    return torch.cholesky_inverse(Lc)


def mirror_index(verts: torch.Tensor, max_dist: float = 0.004) -> torch.Tensor:
    """m(i): index of the vertex closest to the x-mirrored position of i (model space, x = left/right),
    -1 where no vertex lies within max_dist (asymmetric tessellation)."""
    mir = verts * torch.tensor([-1.0, 1.0, 1.0], device=verts.device)
    d = torch.cdist(mir, verts)
    dmin, idx = d.min(1)
    idx[dmin > max_dist] = -1
    return idx


def eot_jitter(img: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random small shift/scale + brightness/contrast change of a [1,3,S,S] render (differentiable)."""
    dev = img.device
    r = torch.rand(5, generator=gen, device="cpu")
    s = 1.0 + (r[0].item() - 0.5) * 0.06                   # +-3% scale
    tx, ty = (r[1].item() - 0.5) * 0.04, (r[2].item() - 0.5) * 0.04   # +-2% shift
    theta = torch.tensor([[[s, 0, tx], [0, s, ty]]], dtype=img.dtype, device=dev)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    gain = 1.0 + (r[3].item() - 0.5) * 0.2                 # +-10% brightness
    contrast = 1.0 + (r[4].item() - 0.5) * 0.2             # +-10% contrast
    m = out.mean()
    return ((out - m) * contrast + m * gain).clamp(0, 1)


def optimise_identity_and_detail(scene, colors0, input_crop, arcface, cfg: IdentityLossConfig,
                                 normal_target=None, normal_valid=None, photo_fg=None, conf=None):
    """
    scene       : face_render.FaceScene (camera + renderer + base verts/faces)
    colors0     : [V,3] initial vertex colours (face_render.FaceScene.init_colors)
    input_crop  : [1,3,S,S] photo crop in [0,1], same crop/camera as the scene
    photo_fg    : optional [1,1,S,S] person mask; background pixels are excluded from the photometric loss
    conf        : optional [V] in [0,1], how well the photo observes each vertex (FaceScene.init_colors);
                  needed by L_anchor / L_sym (both are skipped without it)
    returns (refined_verts [V,3], refined_colors [V,3], history list[dict])
    """
    dev, V = scene.device, scene.verts.shape[0]
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    P_geo = smoothing_operator(V, scene.faces, cfg.precond_geo)
    P_tex = smoothing_operator(V, scene.faces, cfg.precond_tex)
    u_geo = torch.nn.Parameter(torch.zeros(V, 1, device=dev))
    u_tex = torch.nn.Parameter(torch.zeros(V, 3, device=dev))
    opt = torch.optim.Adam([{"params": [u_geo], "lr": cfg.lr_geo}, {"params": [u_tex], "lr": cfg.lr_tex}])
    base_normals = compute_vertex_normals(scene.verts, scene.faces)
    L = build_cotangent_laplacian(scene.verts, scene.faces)
    edges = edge_index(scene.faces)
    use_id = cfg.lambda_id > 0 and arcface is not None
    f_in = arcface(input_crop).detach() if use_id else None
    if conf is not None:
        conf = conf.to(dev).float().clamp(0, 1)
        mirror = mirror_index(scene.verts)
        has_m = mirror >= 0
        w_sym = torch.zeros(V, device=dev)
        w_sym[has_m] = (conf[mirror[has_m]] - conf[has_m]).clamp(min=0)

    def current():
        g = u_geo if P_geo is None else P_geo @ u_geo
        t = u_tex if P_tex is None else P_tex @ u_tex
        delta = torch.tanh(g) * cfg.max_displacement
        return scene.verts + delta * base_normals, delta, (colors0 + t).clamp(0, 1)

    history = []
    for it in range(cfg.n_iters):
        opt.zero_grad()
        verts, delta, col = current()

        front = scene.render(verts, col, 0.0)
        m = front["mask"]
        mp = m if photo_fg is None else m * photo_fg       # only compare where the photo shows the person
        l_photo = ((front["rgb"] - input_crop).abs() * mp).sum() / (3 * mp.sum().clamp(min=1.0))

        l_id = torch.zeros((), device=dev)
        if use_id:
            ls = []
            for yaw in cfg.yaw_angles_deg:
                if cfg.eot:
                    y = yaw + (torch.rand(1, generator=gen).item() * 2 - 1) * cfg.eot_yaw_deg
                    r = eot_jitter(scene.render(verts, col, y)["rgb"], gen)
                else:
                    r = (front if yaw == 0 else scene.render(verts, col, yaw))["rgb"]
                ls.append(identity_loss(arcface, f_in, r))
            l_id = torch.stack(ls).mean()

        l_normal = torch.zeros((), device=dev)
        if normal_target is not None and cfg.lambda_normal > 0:
            l_normal = masked_normal_loss(front["normal"], normal_target, m * normal_valid)

        l_smooth = laplacian_smoothness_loss(delta / cfg.max_displacement, L)
        l_tex = ((col[edges[:, 0]] - col[edges[:, 1]]) ** 2).mean()
        l_anchor = torch.zeros((), device=dev)
        l_sym = torch.zeros((), device=dev)
        if conf is not None:
            l_anchor = ((1 - conf)[:, None] * (col - colors0) ** 2).sum(1).mean()
            if cfg.lambda_sym > 0 and has_m.any():
                l_sym = (w_sym[has_m, None] * (col[has_m] - col[mirror[has_m]].detach()) ** 2).sum(1).mean()

        loss = (cfg.lambda_id * l_id + cfg.lambda_photo * l_photo + cfg.lambda_normal * l_normal
                + cfg.lambda_smooth * l_smooth + cfg.lambda_tex * l_tex
                + cfg.lambda_anchor * l_anchor + cfg.lambda_sym * l_sym)
        loss.backward()
        opt.step()

        history.append({"iter": it, "id": float(l_id), "photo": float(l_photo),
                        "normal": float(l_normal), "smooth": float(l_smooth), "tex": float(l_tex),
                        "anchor": float(l_anchor), "sym": float(l_sym), "total": float(loss)})
        if it % 25 == 0:
            h = history[-1]
            print(f"[trackA] it {it:4d} id={h['id']:.4f} photo={h['photo']:.4f} normal={h['normal']:.4f} "
                  f"smooth={h['smooth']:.4f} anchor={h['anchor']:.4f} total={h['total']:.4f}")

    with torch.no_grad():
        verts, _, col = current()
    del P_geo, P_tex
    return verts.detach(), col.detach(), history
