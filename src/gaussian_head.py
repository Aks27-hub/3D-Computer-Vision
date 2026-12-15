"""
Render a 3D-Gaussian .ply (LHM canonical export) from several yaw angles, so the Stage-1 baseline can be scored
with exactly the same identity metric (AdaFace, same views, same alignment) as Track A.

Pure torch (no pytorch3d / diff-gaussian-rasterization). Two renderers:
  * "ewa"  (default): proper 3DGS splatting with an orthographic camera. Each Gaussian's 3D covariance
            Sigma = R S S^T R^T is projected to 2D (EWA, Zwicker et al. 2001), alphas are
            opacity * exp(-0.5 d^T Sigma2D^-1 d) and are composited front-to-back. This is the faithful way
            to look at an LHM avatar and gives the baseline its best chance.
  * "disk" : the old opaque-disk z-buffer splatter (kept for comparison with the first Kaggle run, whose
            blobby renders made the baseline look worse than it is).
Conventions: y up, subject faces +z, yaw = rotation about y through the head centre (as in face_render.py).
"""
import numpy as np
import torch
import torch.nn.functional as F


def load_gaussian_ply(path: str):
    """Binary little-endian 3DGS .ply -> dict(xyz, rgb 0..1, opacity 0..1, scale [N,3] metres, rot [N,4] wxyz)."""
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.readline()
        lines = header.decode(errors="replace").splitlines()
        names = [l.split()[2] for l in lines if l.startswith("property")]
        n = int([l.split()[2] for l in lines if l.startswith("element vertex")][0])
        data = np.fromfile(f, dtype=np.float32, count=n * len(names)).reshape(n, len(names))
    col = {k: data[:, i] for i, k in enumerate(names)}
    xyz = np.stack([col["x"], col["y"], col["z"]], 1)
    if "f_dc_0" in col:       # SH degree-0 -> RGB
        rgb = 0.5 + 0.28209479177387814 * np.stack([col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]], 1)
    else:
        rgb = np.stack([col["red"], col["green"], col["blue"]], 1) / 255.0
    op = col.get("opacity", np.ones(n, np.float32))
    if op.min() < 0 or op.max() > 1:        # stored as a logit
        op = 1 / (1 + np.exp(-op))
    if "scale_0" in col:
        scale = np.exp(np.stack([col["scale_0"], col["scale_1"], col["scale_2"]], 1))   # stored as log
    else:
        scale = np.full((n, 3), 0.005, np.float32)
    if "rot_0" in col:
        rot = np.stack([col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]], 1)
        rot = rot / (np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12)
    else:
        rot = np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1))
    return {"xyz": xyz.astype(np.float32), "rgb": np.clip(rgb, 0, 1).astype(np.float32),
            "opacity": op.astype(np.float32), "scale": scale.astype(np.float32), "rot": rot.astype(np.float32)}


def select_head(g: dict, head_height: float = 0.26, min_opacity: float = 0.3):
    """Points within `head_height` metres of the top of the body (SMPL-X-sized heads are ~0.23 m)."""
    keep = g["opacity"] > min_opacity
    ymax = np.percentile(g["xyz"][keep, 1], 99.9)
    keep &= g["xyz"][:, 1] > ymax - head_height
    return {k: v[keep] for k, v in g.items()}


def quat_to_rotmat_np(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


class GaussianHeadRenderer:
    def __init__(self, head: dict, S: int = 512, window: float = 0.36, device="cpu", bg: float = 0.5,
                 mode: str = "ewa", center=None):
        self.xyz = torch.as_tensor(head["xyz"], dtype=torch.float32, device=device)
        self.rgb = torch.as_tensor(head["rgb"], dtype=torch.float32, device=device)
        self.op = torch.as_tensor(head["opacity"], dtype=torch.float32, device=device)
        sc = head.get("scale"); rt = head.get("rot")
        self.scale = None if sc is None else torch.as_tensor(sc, dtype=torch.float32, device=device)
        self.rot = None if rt is None else torch.as_tensor(rt, dtype=torch.float32, device=device)
        self.S, self.window, self.device, self.bg, self.mode = S, window, device, bg, mode
        if center is None:
            lo, hi = self.xyz.min(0).values, self.xyz.max(0).values
            center = (lo + hi) / 2
        self.center = torch.as_tensor(center, dtype=torch.float32, device=device)
        # disk mode: splat radius from the point spacing (~1.2x median nearest-neighbour distance, px)
        sub = self.xyz[torch.randperm(len(self.xyz), device=device)[:2000]]
        nn_d = torch.cdist(sub, self.xyz).topk(2, largest=False).values[:, 1].median().item()
        self.radius_px = max(1.0, 1.2 * nn_d / window * S)

    def render(self, yaw_deg: float = 0.0) -> torch.Tensor:
        """[1,3,S,S] RGB in 0..1."""
        if self.mode == "ewa" and self.scale is not None:
            return self.render_ewa(yaw_deg)[0]
        return self.render_disk(yaw_deg)

    def _rot(self, yaw_deg):
        a = np.deg2rad(yaw_deg)
        c, s = float(np.cos(a)), float(np.sin(a))
        return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def render_ewa(self, yaw_deg: float = 0.0, chunk: int = 8192):
        """Returns (rgb [1,3,S,S], alpha [1,1,S,S])."""
        S, dev = self.S, self.device
        Ry = self._rot(yaw_deg)
        p = (self.xyz - self.center) @ Ry.T
        k = S / self.window                                          # metres -> px
        mu = torch.stack([(p[:, 0] / self.window + 0.5) * S, (0.5 - p[:, 1] / self.window) * S], -1)
        Rg = Ry[None] @ quat_to_rotmat_np(self.rot)                   # gaussian frame -> camera
        M = Rg * self.scale[:, None, :]                                # R S
        cov3 = M @ M.transpose(1, 2)
        J = torch.tensor([[k, 0, 0], [0, -k, 0]], dtype=torch.float32, device=dev)
        cov2 = J[None] @ cov3 @ J.T[None] + 0.3 * torch.eye(2, device=dev)[None]   # +low-pass filter
        det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] ** 2
        inv = torch.stack([cov2[:, 1, 1], -cov2[:, 0, 1], cov2[:, 0, 0]], -1) / det[:, None]   # a, b, c
        order = torch.argsort(p[:, 2], descending=True)               # +z = closest to viewer first
        mu, inv, rgb, op = mu[order], inv[order], self.rgb[order], self.op[order]
        ys, xs = torch.meshgrid(torch.arange(S, device=dev, dtype=torch.float32) + 0.5,
                                torch.arange(S, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
        pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
        out_rgb = torch.empty(S * S, 3, device=dev)
        out_a = torch.empty(S * S, device=dev)
        for i in range(0, S * S, chunk):
            d = pix[i:i + chunk, None, :] - mu[None]                  # [P,N,2]
            q = inv[None, :, 0] * d[..., 0] ** 2 + 2 * inv[None, :, 1] * d[..., 0] * d[..., 1] \
                + inv[None, :, 2] * d[..., 1] ** 2
            a = (op[None] * torch.exp(-0.5 * q)).clamp(max=0.99)
            a = torch.where(a < 1 / 255, torch.zeros_like(a), a)
            T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1]], 1), 1)
            w = a * T
            out_rgb[i:i + chunk] = w @ rgb
            out_a[i:i + chunk] = w.sum(1)
        img = out_rgb + self.bg * (1 - out_a[:, None])
        return (img.reshape(S, S, 3).permute(2, 0, 1)[None].clamp(0, 1).contiguous(),
                out_a.reshape(1, 1, S, S))

    @torch.no_grad()
    def render_disk(self, yaw_deg: float = 0.0) -> torch.Tensor:
        S, dev = self.S, self.device
        p = (self.xyz - self.center) @ self._rot(yaw_deg).T
        px = (p[:, 0] / self.window + 0.5) * S
        py = (0.5 - p[:, 1] / self.window) * S
        depth = -p[:, 2]                                   # smaller = closer to the viewer (+z)
        r = int(np.ceil(self.radius_px))
        offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                if dx * dx + dy * dy <= self.radius_px ** 2]
        ix = (px.round().long()[:, None] + torch.tensor([o[0] for o in offs], device=dev)[None])
        iy = (py.round().long()[:, None] + torch.tensor([o[1] for o in offs], device=dev)[None])
        ok = (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
        flat = (iy * S + ix)[ok]
        d = depth[:, None].expand_as(ix)[ok]
        pid = torch.arange(len(px), device=dev)[:, None].expand_as(ix)[ok]
        zbuf = torch.full((S * S,), float("inf"), device=dev).scatter_reduce(0, flat, d, "amin")
        win = d <= zbuf[flat] + 1e-9
        img = torch.full((S * S, 3), self.bg, device=dev)
        img[flat[win]] = self.rgb[pid[win]]
        return img.reshape(S, S, 3).permute(2, 0, 1)[None].contiguous()
