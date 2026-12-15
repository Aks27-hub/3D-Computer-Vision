"""
Track A infrastructure: face detection/crop, head-mesh fit, weak-perspective camera,
and a differentiable (PyTorch3D) renderer for RGB + normals at arbitrary yaw.

Why SMPL-X for the face: the SMPL-X head uses FLAME topology and ships its own
shape/expression/jaw parameters, so we get a FLAME-style fit from 2D landmarks
without a separate FLAME licence or DECA/SMIRK install. (Swap in DECA/SMIRK by
replacing fit_head(); everything downstream only needs verts, faces, camera.)

Conventions (camera frame = OpenGL style): x right, y up, z towards the viewer.
Weak perspective:  u = s*x + tx,  v = -s*y + ty   (crop pixels, v down).
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .face_detail import compute_vertex_normals

LM_SLICE = slice(76, 127)          # 51 inner face landmarks in smplx output.joints (iBUG 17..67)
HEAD_JOINTS = (15, 22)             # head, jaw


# --------------------------------------------------------------------------
# Detection + crop
# --------------------------------------------------------------------------

def detect_face(image_rgb: np.ndarray):
    """insightface RetinaFace + 68-pt 3D landmarks. Returns (bbox[4], lm68_xy[68,2])."""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_3d_68"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    faces = app.get(image_rgb[:, :, ::-1])          # insightface expects BGR
    if not faces:
        raise RuntimeError("No face detected in the image.")
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.bbox.astype(np.float32), f.landmark_3d_68[:, :2].astype(np.float32)


def square_box(bbox, margin: float = 1.35):
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    side = margin * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    return float(cx - side / 2), float(cy - side / 2), float(side)


def crop_square(img: Image.Image, box, S: int) -> Image.Image:
    x0, y0, side = box
    return img.crop((int(round(x0)), int(round(y0)),
                     int(round(x0 + side)), int(round(y0 + side)))).resize((S, S), Image.BILINEAR)


def pil_to_tensor(img: Image.Image, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0) \
        .permute(2, 0, 1)[None].to(device)


def load_normal_target(path: str, box, S: int, device, flip_x=False, flip_y=False, flip_z=False):
    """Sapiens (or any) normal-map PNG, aligned with the ORIGINAL image -> crop -> unit normals
    in the camera frame used here (x right, y up, z towards viewer). Check the sign
    conventions with the debug overlay and use the flip flags if the overlay disagrees."""
    n = pil_to_tensor(crop_square(Image.open(path), box, S), device)[0] * 2 - 1   # [3,S,S]
    sign = torch.tensor([-1. if flip_x else 1., -1. if flip_y else 1., -1. if flip_z else 1.],
                        device=device)[:, None, None]
    n = F.normalize(n * sign, dim=0)
    valid = ((n * 0.5 + 0.5).abs().sum(0) > 0.05)[None, None].float()
    return n[None], valid


def photo_foreground_mask(img: torch.Tensor, thr: float = 0.12, margin_px: int = 3) -> torch.Tensor:
    """[1,3,S,S] photo crop -> [1,1,S,S] mask, 1 = person, 0 = background (and a thin fringe of it).
    Background = pixels close to the median border colour AND connected to the image border; this stops the
    (white) backdrop from being sampled as skin/hair colour and from pulling the photometric loss to white."""
    from scipy import ndimage
    a = img[0].permute(1, 2, 0).detach().cpu().numpy()
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg_col = np.median(border, axis=0)
    close = np.linalg.norm(a - bg_col, axis=-1) < thr
    lab, n = ndimage.label(close)
    touch = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    bg = np.isin(lab, touch[touch > 0])
    if margin_px > 0:
        bg = ndimage.binary_dilation(bg, iterations=margin_px)
    return torch.from_numpy((~bg).astype(np.float32))[None, None].to(img.device)


def diffuse_colors(col: torch.Tensor, valid: torch.Tensor, faces: torch.Tensor, n_iters: int = 200):
    """Fill colours of invalid vertices by repeatedly averaging their already-known mesh neighbours."""
    V = col.shape[0]
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    e = torch.cat([e, e.flip(1)], 0)                       # directed both ways
    col, valid = col.clone(), valid.clone()
    for _ in range(n_iters):
        if valid.all():
            break
        w = valid.float()[e[:, 1]]
        s = torch.zeros_like(col).index_add_(0, e[:, 0], col[e[:, 1]] * w[:, None])
        c = torch.zeros(V, device=col.device).index_add_(0, e[:, 0], w)
        new = (~valid) & (c > 0)
        col[new] = s[new] / c[new, None]
        valid = valid | new
    if not valid.all():
        col[~valid] = col[valid].mean(0)
    return col


# --------------------------------------------------------------------------
# Head mesh from SMPL-X + landmark fit
# --------------------------------------------------------------------------

def head_vertex_ids(model):
    """Head vertices (FLAME-topology region of SMPL-X) and re-indexed faces, eyeballs dropped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = model.lbs_weights.detach().cpu().numpy()
    faces = np.asarray(model.faces, dtype=np.int64)
    sel = (w[:, HEAD_JOINTS[0]] + w[:, HEAD_JOINTS[1]]) > 0.5
    f = faces[sel[faces].all(1)]
    V = len(w)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(V, V)),
                                  directed=False)
    used = np.unique(f)
    keep = used[lab[used] == np.bincount(lab[used]).argmax()]
    remap = -np.ones(V, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    f2 = remap[f]
    return keep, f2[(f2 >= 0).all(1)]


def head_forward(model, betas, expr, jaw):
    out = model(betas=betas, expression=expr, jaw_pose=jaw, return_verts=True)
    return out.vertices[0], out.joints[0, LM_SLICE]


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    from smplx.lbs import batch_rodrigues
    return batch_rodrigues(r[None])[0]


def fit_head(model, lm_px: np.ndarray, device, n_iters: int = 300, cam_only_iters: int = 100):
    """Fit weak-perspective camera + betas/expression/jaw to the 51 inner 2D landmarks
    (crop pixels). Returns dict with the fit and normalised landmark error (/IOD)."""
    lm = torch.tensor(lm_px, dtype=torch.float32, device=device)
    iod = float(np.linalg.norm(lm_px[19] - lm_px[28]) + 1e-6)     # outer eye corners (iBUG 36/45)
    betas = torch.zeros(1, 10, device=device, requires_grad=True)
    expr = torch.zeros(1, 10, device=device, requires_grad=True)
    jaw = torch.zeros(1, 3, device=device, requires_grad=True)
    with torch.no_grad():
        _, l0 = head_forward(model, betas, expr, jaw)
    s0 = float(lm.std(0).mean() / l0[:, :2].std(0).mean())
    rot = torch.zeros(3, device=device, requires_grad=True)
    logs = torch.tensor(np.log(s0), dtype=torch.float32, device=device, requires_grad=True)
    t = torch.stack([lm[:, 0].mean() - s0 * l0[:, 0].mean(),
                     lm[:, 1].mean() + s0 * l0[:, 1].mean()]).detach().clone().requires_grad_(True)

    def project(l3d):
        c = l3d @ _rodrigues(rot).T
        s = logs.exp()
        return torch.stack([s * c[:, 0] + t[0], -s * c[:, 1] + t[1]], -1)

    opt = torch.optim.Adam([
        {"params": [rot], "lr": 0.02}, {"params": [logs], "lr": 0.01}, {"params": [t], "lr": 0.5},
        {"params": [betas, expr], "lr": 0.03}, {"params": [jaw], "lr": 0.01}])
    for it in range(n_iters):
        opt.zero_grad()
        _, l3d = head_forward(model, betas, expr, jaw)
        err = ((project(l3d) - lm) ** 2).sum(-1).mean() / iod ** 2
        loss = err + 1e-3 * (betas ** 2).mean() + 1e-3 * (expr ** 2).mean() + 1e-2 * (jaw ** 2).mean()
        loss.backward()
        if it < cam_only_iters:
            for p in (betas, expr, jaw):
                p.grad = None
        opt.step()
    with torch.no_grad():
        verts, l3d = head_forward(model, betas, expr, jaw)
        nme = float(((project(l3d) - lm).norm(dim=-1)).mean() / iod)
    return {"verts_full": verts.detach(), "rot": rot.detach(), "s": float(logs.detach().exp()),
            "t": t.detach(), "betas": betas.detach(), "expression": expr.detach(),
            "jaw_pose": jaw.detach(), "landmark_nme_iod": nme, "lmk3d": l3d.detach(), "iod_px": iod}


def subdivide(verts: np.ndarray, faces: np.ndarray, n: int = 1):
    """Midpoint subdivision: the 5k-vertex FLAME-style head is too coarse for fine detail."""
    import trimesh
    for _ in range(n):
        verts, faces = trimesh.remesh.subdivide(verts, faces)
    return verts, faces


# --------------------------------------------------------------------------
# Scene + differentiable renderer
# --------------------------------------------------------------------------

class FaceScene:
    def __init__(self, verts, faces, rot, s, t, S: int, device):
        self.verts = torch.as_tensor(verts, dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(faces, dtype=torch.int64, device=device)
        self.R = _rodrigues(rot.to(device))
        self.s, self.t, self.S, self.device = float(s), t.to(device), S, device
        self.center = (self.verts @ self.R.T).mean(0)
        from pytorch3d.renderer import FoVOrthographicCameras, MeshRasterizer, RasterizationSettings
        self.rasterizer = MeshRasterizer(
            cameras=FoVOrthographicCameras(znear=0.1, zfar=10.0, device=device),
            raster_settings=RasterizationSettings(image_size=S, blur_radius=0.0, faces_per_pixel=1))

    def cam_space(self, verts, yaw_deg: float = 0.0):
        vc = verts @ self.R.T
        if yaw_deg != 0.0:
            a = torch.tensor(np.deg2rad(yaw_deg), dtype=torch.float32, device=self.device)
            c, s_ = torch.cos(a), torch.sin(a)
            Ry = torch.stack([torch.stack([c, torch.zeros_like(c), s_]),
                              torch.tensor([0., 1., 0.], device=self.device),
                              torch.stack([-s_, torch.zeros_like(c), c])])
            vc = (vc - self.center) @ Ry.T + self.center
        return vc

    def to_px(self, vc):
        return torch.stack([self.s * vc[:, 0] + self.t[0], -self.s * vc[:, 1] + self.t[1]], -1)

    def render(self, verts, colors, yaw_deg: float = 0.0, bg: float = 0.5):
        """Returns dict(rgb [1,3,S,S], mask [1,1,S,S], normal [1,3,S,S], pix_to_face)."""
        from pytorch3d.ops import interpolate_face_attributes
        from pytorch3d.structures import Meshes
        S = self.S
        vc = self.cam_space(verts, yaw_deg)
        uv = self.to_px(vc)
        k = 2.0 / S
        ndc = torch.stack([-(uv[:, 0] * k - 1), -(uv[:, 1] * k - 1), -self.s * vc[:, 2] * k + 3.0], -1)
        frags = self.rasterizer(Meshes([ndc], [self.faces]))
        p2f, bary = frags.pix_to_face, frags.bary_coords
        mask = (p2f >= 0).float()                                   # [1,S,S,1]
        rgb = interpolate_face_attributes(p2f, bary, colors[self.faces])[..., 0, :]
        nrm = compute_vertex_normals(vc, self.faces)
        nrm = F.normalize(interpolate_face_attributes(p2f, bary, nrm[self.faces])[..., 0, :],
                          dim=-1, eps=1e-8)
        m = mask
        rgb = rgb * m + bg * (1 - m)
        return {"rgb": rgb.permute(0, 3, 1, 2), "mask": m.permute(0, 3, 1, 2),
                "normal": (nrm * m).permute(0, 3, 1, 2), "pix_to_face": p2f}

    @torch.no_grad()
    def init_colors(self, img: torch.Tensor, verts=None, fg=None, min_facing: float = 0.35,
                    return_conf: bool = False):
        """Per-vertex colours sampled from the photo (frontal projection). A vertex is only trusted if it is
        visible, faces the camera (n_z > min_facing: grazing vertices sample the silhouette edge) and lands on
        the person (fg mask, if given). All other vertices get colour diffused from their trusted neighbours,
        so the white backdrop never leaks into the texture."""
        verts = self.verts if verts is None else verts
        vc = self.cam_space(verts, 0.0)
        uv = self.to_px(vc)
        grid = (uv / self.S * 2 - 1)[None, None]
        col = F.grid_sample(img, grid, align_corners=False)[0, :, 0, :].T.contiguous()
        r = self.render(verts, col, 0.0)
        fids = torch.unique(r["pix_to_face"][r["pix_to_face"] >= 0])
        vis = torch.zeros(len(verts), dtype=torch.bool, device=self.device)
        vis[self.faces[fids].reshape(-1)] = True
        nz = compute_vertex_normals(vc, self.faces)[:, 2]
        vis &= nz > min_facing
        if fg is not None:
            on_person = F.grid_sample(fg, grid, mode="nearest", align_corners=False)[0, 0, 0] > 0.5
            vis &= on_person
        colors = diffuse_colors(col, vis, self.faces).clamp(0, 1)
        if not return_conf:
            return colors
        # confidence: trusted AND facing the camera (grazing views sample a smeared photo)
        conf = vis.float() * ((nz - min_facing) / (1 - min_facing)).clamp(0, 1).sqrt()
        return colors, conf


def auto_flip_normals(target: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor):
    """Pick the per-axis sign of a predicted normal map (Sapiens etc. use different camera conventions) that
    best agrees with the rendered normals of the initial fit inside the mask. target/ref [1,3,S,S], mask [1,1,S,S].
    Returns (flipped target, flips (fx, fy, fz), mean cosine after flipping)."""
    best = None
    for fx in (1.0, -1.0):
        for fy in (1.0, -1.0):
            for fz in (1.0, -1.0):
                sgn = torch.tensor([fx, fy, fz], device=target.device)[None, :, None, None]
                cos = ((target * sgn * ref).sum(1, keepdim=True) * mask).sum() / mask.sum().clamp(min=1)
                if best is None or float(cos) > best[2]:
                    best = (target * sgn, (fx < 0, fy < 0, fz < 0), float(cos))
    return best
