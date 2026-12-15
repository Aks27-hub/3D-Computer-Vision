"""
Shared utilities: mesh I/O, SMPL-X convenience wrappers, and resource logging.

Depends on:
  - trimesh            (pip install trimesh)
  - smplx              (https://github.com/vchoutas/smplx)
  - torch
"""
import json
import time
import pickle
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import torch
import trimesh


# --------------------------------------------------------------------------
# Mesh I/O
# --------------------------------------------------------------------------

def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())
    if not hasattr(mesh, "faces") or mesh.faces is None:
        # point cloud, e.g. LHM's exported 3D-Gaussian .ply (centres only, no triangles)
        mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices),
                               faces=np.zeros((0, 3), dtype=np.int64), process=False)
    return mesh


def save_mesh(mesh: trimesh.Trimesh, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)


def mesh_vertices_tensor(mesh: trimesh.Trimesh, device="cuda") -> torch.Tensor:
    return torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=device)


def mesh_faces_tensor(mesh: trimesh.Trimesh, device="cuda") -> torch.Tensor:
    return torch.tensor(np.asarray(mesh.faces), dtype=torch.int64, device=device)


# --------------------------------------------------------------------------
# SMPL-X helpers
# --------------------------------------------------------------------------

def load_smplx_params(path: str) -> dict:
    """Load a pickled dict of SMPL-X parameters (betas, body_pose, global_orient,
    jaw_pose, expression, transl, ...) as produced by SMPLer-X or the baseline method."""
    with open(path, "rb") as f:
        return pickle.load(f)


def resolve_smplx_root(model_path: str) -> str:
    """smplx.create() wants the folder that CONTAINS a `smplx/` subfolder
    (e.g. `models/`), not `models/smplx/` itself. Accept either."""
    p = Path(model_path)
    if p.name.lower() == "smplx" and any(p.glob("SMPLX_*")):
        return str(p.parent)
    return str(p)


def build_smplx_model(model_path: str, gender: str = "neutral", device: str = "cuda"):
    """
    Thin wrapper around the official smplx package.
    flat_hand_mean=True + use_pca=False so that an all-zero pose is a flat T-pose
    and hand poses are plain 15x3 axis-angle (the AMASS SMPL-X convention).
    Repo: https://github.com/vchoutas/smplx
    """
    import smplx
    model = smplx.create(
        model_path=resolve_smplx_root(model_path),
        model_type="smplx",
        gender=gender,
        use_face_contour=True,
        use_pca=False,
        flat_hand_mean=True,
        num_betas=10,
        num_expression_coeffs=10,
        ext="npz",
    ).to(device)
    return model


def _fit_dim(v: torch.Tensor, n: int) -> torch.Tensor:
    """Truncate / zero-pad last dim to n (baselines may output 100 expr coeffs, etc.)."""
    v = v.reshape(1, -1)
    if v.shape[1] >= n:
        return v[:, :n]
    return torch.cat([v, v.new_zeros(1, n - v.shape[1])], dim=1)


_PARAM_DIMS = {"betas": 10, "expression": 10, "body_pose": 63, "global_orient": 3,
               "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3,
               "left_hand_pose": 45, "right_hand_pose": 45, "transl": 3}


def _params_to_kwargs(params: dict, device: str) -> dict:
    kwargs = {}
    for k, n in _PARAM_DIMS.items():
        if k in params:
            v = params[k]
            v = v if torch.is_tensor(v) else torch.tensor(np.asarray(v), dtype=torch.float32)
            kwargs[k] = _fit_dim(v.float(), n).to(device)
    return kwargs


def smplx_forward(model, params: dict, device: str = "cuda"):
    """SMPL-X forward pass from a params dict. Returns (output, model.lbs_weights [V, J])."""
    output = model(**_params_to_kwargs(params, device), return_verts=True)
    return output, model.lbs_weights


def smplx_kinematics(model, params: dict, device: str = "cuda") -> dict:
    """
    Per-joint rigid transforms A_j (4x4) that map REST-pose (shaped, zero-pose)
    points to the posed configuration: p' = A_j [p; 1]. These are exactly the
    (R_j, t_j) that reposing.lbs_transform / dqs_transform expect.
    `transl` is stripped: everything is returned in a root-relative frame.

    Returns dict(A [J,4,4], rest_verts [V,3], posed_verts [V,3], transl [3]).
    """
    from smplx.lbs import batch_rigid_transform, batch_rodrigues
    kw = _params_to_kwargs(params, device)
    transl = kw.pop("transl", torch.zeros(1, 3, device=device))
    shape_kw = {k: kw[k] for k in ("betas", "expression") if k in kw}
    with torch.no_grad():
        rest = model(**shape_kw, return_verts=True)               # zero pose
        posed = model(**kw, return_verts=True, return_full_pose=True)
        full_pose = posed.full_pose.reshape(1, -1, 3)             # [1, 55, 3] (incl. hand mean)
        J = full_pose.shape[1]
        rot_mats = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(1, J, 3, 3)
        _, A = batch_rigid_transform(rot_mats, rest.joints[:, :J], model.parents,
                                     dtype=rot_mats.dtype)
    posed_joints = (A[0, :, :3, :3] @ rest.joints[0, :J, :, None])[..., 0] + A[0, :, :3, 3]
    return {
        "A": A[0].cpu().numpy(),
        "rest_joints": rest.joints[0, :J].cpu().numpy(),
        "posed_joints": posed_joints.cpu().numpy(),
        "rest_verts": rest.vertices[0].cpu().numpy(),
        "posed_verts": posed.vertices[0].cpu().numpy(),
        "transl": transl[0].cpu().numpy(),
    }


# --------------------------------------------------------------------------
# Resource logging (rubric explicitly asks for peak VRAM + GPU-hours)
# --------------------------------------------------------------------------

@dataclass
class RunStats:
    stage: str
    start_time: float
    end_time: float = 0.0
    peak_vram_mb: float = 0.0
    external_peak_vram_mb: float = 0.0   # peak measured via nvidia-smi (subprocess runs)

    def finish(self):
        self.end_time = time.time()
        if torch.cuda.is_available():
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    @property
    def gpu_hours(self):
        """Wall-clock hours the stage held the (single) GPU."""
        return (self.end_time - self.start_time) / 3600.0

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


class ResourceLogger:
    """Context manager: wrap any stage to auto-log GPU-hours and peak VRAM.

    Usage:
        with ResourceLogger("track_a", "outputs/track_a/stats.json"):
            run_track_a(...)
    """
    def __init__(self, stage_name: str, out_path: str):
        self.stage_name = stage_name
        self.out_path = out_path
        self.stats = None

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.stats = RunStats(stage=self.stage_name, start_time=time.time())
        return self.stats

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stats.finish()
        self.stats.save(self.out_path)
        print(f"[{self.stage_name}] GPU-hours: {self.stats.gpu_hours:.4f}, "
              f"Peak VRAM (torch): {self.stats.peak_vram_mb:.1f} MB, "
              f"(nvidia-smi, subprocess): {self.stats.external_peak_vram_mb:.1f} MB")


def run_with_vram_tracking(cmd, cwd=None, env=None, poll_s: float = 0.5, stats: "RunStats" = None):
    """
    Run a subprocess (e.g. LHM/ECON inference) and record peak GPU memory used
    on the machine via nvidia-smi, since torch.cuda.max_memory_allocated() in
    THIS process cannot see a child process. Run on an otherwise idle GPU for a
    clean number. Returns peak MB above the pre-launch baseline.
    """
    import subprocess, threading, shutil

    def used_mb():
        if shutil.which("nvidia-smi") is None:
            return 0.0
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True)
            return max(float(x) for x in out.strip().splitlines())
        except Exception:
            return 0.0

    base, peak, stop = used_mb(), [0.0], threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], used_mb() - base)
            stop.wait(poll_s)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    finally:
        stop.set()
        t.join()
    if stats is not None:
        stats.external_peak_vram_mb = max(stats.external_peak_vram_mb, peak[0])
    return peak[0]
