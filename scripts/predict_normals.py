"""
Per-pixel surface normals for an image with Sapiens (Khirodkar et al., ECCV 2024), torchscript release.

Writes a PNG aligned with the input image: RGB = (n + 1) / 2 with n the unit normal (x, y, z) in Sapiens'
camera convention. run_track_a.py reads it with --normal_map and picks the axis signs automatically
(auto_flip_normals), so the convention does not have to be known here.

Weights (public, ~4.7 GB):
  https://huggingface.co/facebook/sapiens-normal-1b-torchscript
  -> pretrained/sapiens/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2
Preprocessing follows sapiens/lite/demo/vis_normal.py: RGB, resize to 1024x768 (H x W),
mean [123.5, 116.5, 103.5], std [58.5, 57.0, 57.5]. The image is padded to 3:4 first (no stretching).

Usage:
  python scripts/predict_normals.py --images inputs/a.jpg inputs/b.png --out_dir outputs/normals
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "pretrained/sapiens/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2"
MEAN = torch.tensor([123.5, 116.5, 103.5])[:, None, None]
STD = torch.tensor([58.5, 57.0, 57.5])[:, None, None]
H_IN, W_IN = 1024, 768


@torch.no_grad()
def predict(model, img: Image.Image, device) -> np.ndarray:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = a.shape[:2]
    # pad to 3:4 (W:H) around the image with edge colour, remember the crop
    if w / h > W_IN / H_IN:
        H2, W2 = int(round(w * H_IN / W_IN)), w
    else:
        H2, W2 = h, int(round(h * W_IN / H_IN))
    py, px = (H2 - h) // 2, (W2 - w) // 2
    pad = np.pad(a, ((py, H2 - h - py), (px, W2 - w - px), (0, 0)), mode="edge")
    x = torch.from_numpy(pad).permute(2, 0, 1)
    x = ((x - MEAN) / STD)[None].to(device)
    x = F.interpolate(x, size=(H_IN, W_IN), mode="bilinear", align_corners=False)
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = F.interpolate(out.float(), size=(H2, W2), mode="bilinear", align_corners=False)[0]
    out = out[:, py:py + h, px:px + w]
    n = F.normalize(out, dim=0).permute(1, 2, 0).cpu().numpy()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    model = torch.jit.load(args.ckpt, map_location=device).eval()
    for p in args.images:
        n = predict(model, Image.open(p), device)
        png = ((n + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        dst = out / (Path(p).stem + "_normal.png")
        Image.fromarray(png).save(dst)
        np.save(out / (Path(p).stem + "_normal.npy"), n.astype(np.float16))
        print("wrote", dst)
    if device == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


if __name__ == "__main__":
    sys.exit(main())
