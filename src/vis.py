"""Small figure helpers: orthographic, normal-shaded renders of whole-body meshes (pytorch3d rasteriser)."""
import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def render_mesh(verts: np.ndarray, faces: np.ndarray, S: int = 384, yaw_deg: float = 0.0,
                center=None, extent: float = None, device: str = "cuda", tint=(0.75, 0.75, 0.8)) -> np.ndarray:
    """Returns an [S,S,3] uint8 image: Lambert-ish shading from the vertex normals, grey background.
    y up, viewer on +z. `center`/`extent` (metres) fix the framing so several renders line up."""
    from pytorch3d.renderer import FoVOrthographicCameras, MeshRasterizer, RasterizationSettings
    from pytorch3d.ops import interpolate_face_attributes
    from pytorch3d.structures import Meshes
    from .face_detail import compute_vertex_normals
    v = torch.as_tensor(verts, dtype=torch.float32, device=device)
    f = torch.as_tensor(faces, dtype=torch.int64, device=device)
    a = np.deg2rad(yaw_deg)
    Ry = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]],
                      dtype=torch.float32, device=device)
    c = v.mean(0) if center is None else torch.as_tensor(center, dtype=torch.float32, device=device)
    v = (v - c) @ Ry.T
    ext = float((v.max(0).values - v.min(0).values)[:2].max()) * 1.05 if extent is None else extent
    ndc = torch.stack([-v[:, 0] * 2 / ext, v[:, 1] * 2 / ext, -v[:, 2] * 2 / ext + 3.0], -1)
    rast = MeshRasterizer(cameras=FoVOrthographicCameras(znear=0.1, zfar=10.0, device=device),
                          raster_settings=RasterizationSettings(image_size=S, blur_radius=0.0, faces_per_pixel=1))
    fr = rast(Meshes([ndc], [f]))
    n = compute_vertex_normals(v, f)
    nn = interpolate_face_attributes(fr.pix_to_face, fr.bary_coords, n[f])[0, ..., 0, :]
    nn = torch.nn.functional.normalize(nn, dim=-1)
    light = torch.nn.functional.normalize(torch.tensor([0.3, 0.4, 1.0], device=device), dim=0)
    shade = (nn @ light).abs().clamp(0, 1) * 0.8 + 0.2
    img = shade[..., None] * torch.tensor(tint, device=device)
    m = (fr.pix_to_face[0, ..., 0] >= 0)[..., None].float()
    img = img * m + 0.92 * (1 - m)
    return (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def save_grid(rows, path, labels=None):
    """rows: list of lists of [H,W,3] uint8 -> one PNG (rows stacked vertically)."""
    lines = [np.concatenate(r, axis=1) for r in rows]
    w = max(l.shape[1] for l in lines)
    lines = [np.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0)), constant_values=235) for l in lines]
    Image.fromarray(np.concatenate(lines, axis=0)).save(path)
