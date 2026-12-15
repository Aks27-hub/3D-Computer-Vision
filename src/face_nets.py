"""
Frozen face-recognition networks.
  ArcFace (insightface/recognition/arcface_torch, iresnet100) -> TRAINING identity loss
  AdaFace (mk-minchul/AdaFace, IR-101)                         -> EVALUATION only

Both take [B,3,112,112] RGB in [0,1] here and handle their own normalisation, so
callers (renderer output, photo crops) never think about channel order.
Gradients flow to the INPUT; backbone weights are frozen.

Weights (download yourself):
  ArcFace      : insightface arcface_torch r100 backbone.pth, OR an insightface .onnx recognition model
                 (e.g. w600k_r50.onnx); .onnx is converted to torch with onnx2torch
  AdaFace IR101: https://github.com/mk-minchul/AdaFace#pretrained-models (adaface_ir101_*.ckpt)
Repo roots are taken from env ARCFACE_REPO / ADAFACE_REPO, default <project>/insightface, <project>/AdaFace.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent


def _to_112(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2:] != (112, 112):
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
    return x


# Standard ArcFace 5-point template on a 112x112 crop (left eye, right eye, nose, left/right mouth corner;
# "left" = image-left). Both ArcFace and AdaFace were trained on faces warped to this template.
ARCFACE_TEMPLATE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                                 [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def five_points_from_68(lm68: np.ndarray) -> np.ndarray:
    """iBUG-68 landmarks [68,2] -> the 5 template points (eye centres, nose tip, mouth corners)."""
    return np.stack([lm68[36:42].mean(0), lm68[42:48].mean(0), lm68[30], lm68[48], lm68[54]]).astype(np.float32)


def _umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity transform dst ~ s*R@src + t (2D)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(dc.T @ sc / len(src))
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / ((sc ** 2).sum() / len(src)))
    return s, R, mu_d - s * R @ mu_s


def alignment_theta(lm5_px: np.ndarray, S: int, out: int = 112) -> torch.Tensor:
    """affine_grid theta [1,2,3] that warps an SxS image so lm5_px lands on the ArcFace template."""
    s, R, t = _umeyama(np.asarray(lm5_px, np.float64), ARCFACE_TEMPLATE_112.astype(np.float64) * (out / 112))
    M = np.eye(3); M[:2, :2] = s * R; M[:2, 2] = t                     # src px -> dst px
    n_out = np.array([[out / 2, 0, out / 2 - 0.5], [0, out / 2, out / 2 - 0.5], [0, 0, 1]])   # norm -> dst px
    p_in = np.array([[2 / S, 0, 1 / S - 1], [0, 2 / S, 1 / S - 1], [0, 0, 1]])                 # src px -> norm
    return torch.tensor((p_in @ np.linalg.inv(M) @ n_out)[:2], dtype=torch.float32)[None]


def load_arcface_onnx(ckpt: str) -> nn.Module:
    """insightface model-zoo ONNX recognition nets (w600k_r50.onnx, glint360k_r100.onnx, ...) ->
    differentiable torch module via onnx2torch (onnxruntime itself cannot backprop).
    Their preprocessing is RGB, (x-127.5)/127.5 == our [-1,1] convention. Needs `pip install onnx onnx2torch`."""
    import onnx
    from onnx2torch import convert
    model = onnx.load(ckpt)
    # insightface exports often have a dynamic/fixed batch axis; make it dynamic so batch>1 works
    for t in list(model.graph.input) + list(model.graph.output):
        t.type.tensor_type.shape.dim[0].dim_param = "batch"
    net = convert(model)
    # ONNX Model Zoo exports (arcfaceresnet100-8 etc.) normalise INSIDE the graph: (x-127.5)*0.0078125 on
    # raw 0..255 pixels. Feeding them [-1,1] makes every image look constant (embeddings ~identical, loss ~0).
    from onnx import numpy_helper
    baked = any(a.size == 1 and abs(float(a.reshape(-1)[0]) - 127.5) < 1e-3
                for a in (numpy_helper.to_array(i) for i in model.graph.initializer))
    return _Rescale255(net) if baked else net


class _Rescale255(nn.Module):
    """[-1,1] -> [0,255] for ONNX graphs that already contain the (x-127.5)/128 normalisation."""
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 127.5 + 127.5)


def load_arcface_backbone(ckpt: str, name: str = "r100") -> nn.Module:
    if str(ckpt).lower().endswith(".onnx"):
        return load_arcface_onnx(ckpt)
    repo = os.environ.get("ARCFACE_REPO", str(_ROOT / "insightface"))
    sys.path.insert(0, str(Path(repo) / "recognition" / "arcface_torch"))
    from backbones import get_model          # noqa: E402  (insightface arcface_torch)
    net = get_model(name, fp16=False)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return net


def load_adaface_backbone(ckpt: str, arch: str = "ir_101") -> nn.Module:
    repo = os.environ.get("ADAFACE_REPO", str(_ROOT / "AdaFace"))
    sys.path.insert(0, repo)
    import net as adaface_net                # noqa: E402  (AdaFace/net.py)
    model = adaface_net.build_model(arch)
    sd = torch.load(ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")})
    return model


class FrozenFaceNet(nn.Module):
    """kind='arcface' (RGB, [-1,1]) or kind='adaface' (BGR, [-1,1])."""
    def __init__(self, ckpt: str, kind: str = "arcface", device: str = "cuda"):
        super().__init__()
        self.kind = kind
        self.backbone = (load_arcface_backbone(ckpt) if kind == "arcface"
                         else load_adaface_backbone(ckpt)).to(device).eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.theta = None

    def set_alignment(self, lm5_px: np.ndarray, S: int):
        """Warp every SxS input (photo crop and renders share one pixel frame) so the 5 face landmarks
        match the ArcFace template before recognition. Without it the loose crop is resized blindly."""
        self.theta = alignment_theta(lm5_px, S).to(next(self.backbone.parameters()).device)

    def align(self, rgb01: torch.Tensor) -> torch.Tensor:
        if self.theta is None:
            return _to_112(rgb01)
        grid = F.affine_grid(self.theta.expand(rgb01.shape[0], -1, -1), (rgb01.shape[0], 3, 112, 112),
                             align_corners=False)
        return F.grid_sample(rgb01, grid, mode="bilinear", padding_mode="border", align_corners=False)

    @torch.no_grad()
    def check_discriminative(self, face01: torch.Tensor, max_cos: float = 0.9):
        """Guards against a mis-normalised network: a face and a flat grey image must NOT embed alike."""
        c = float((self(face01) * self(torch.full_like(face01, 0.5))).sum())
        if c > max_cos:
            raise RuntimeError(f"{self.kind}: face vs flat-grey cosine = {c:.3f} > {max_cos}: the network is "
                               "not discriminating (wrong input range / wrong .onnx file?)")
        return c

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        x = self.align(rgb01) * 2 - 1
        if self.kind == "adaface":
            x = x.flip(1)                     # RGB -> BGR
        # Renderer output / photo crops are permuted HWC tensors, which conv layers treat as
        # channels_last and propagate; AdaFace's Flatten uses .view() and fails on that layout.
        out = self.backbone(x.contiguous())
        if isinstance(out, (tuple, list)):    # AdaFace returns (embedding, norm)
            out = out[0]
        return F.normalize(out, dim=1)
