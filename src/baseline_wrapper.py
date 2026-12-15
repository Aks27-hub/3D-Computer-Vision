"""
Stage 1: Baseline wrapper.

Shells out to the official repos (clone them first, see scripts/setup_env.sh) and
normalises their output to:
    { "mesh_path": ..., "smplx_params_path": ..., "texture_path": ..., "method": ... }

LHM  : https://github.com/aigc3d/LHM           (Qiu et al., ICCV 2025)
ECON : https://github.com/YuliangXiu/ECON       (Xiu et al., CVPR 2023)
SiTH : https://github.com/SiTH-Diffusion/SiTH   (Ho et al., CVPR 2024)

LHM notes (verified against the cloned repo's inference_mesh.sh / human_lrm.py):
  * entry point is `python -m LHM.launch infer.human_lrm key=value ...`, run from the LHM repo root
  * `export_mesh=True` with `motion_seqs_dir=None` exports the canonical (rest-pose) avatar as a
    3D-GAUSSIAN .ply (centres + attributes, NO triangles) under <LHM_REPO>/exps/meshs/... .
    Track C therefore treats it as a point cloud (skinning of centres; k-NN drift diagnostics).
  * LHM does NOT write SMPL-X params to disk -> use --mesh_pose canonical in run_track_c
    with betas from SMPLer-X (fit_smplx_if_missing), or save LHM's shape_param yourself.
  * LHM needs py3.10/torch2.3: set LHM_PYTHON to that env's interpreter (see the Kaggle notebook).
  * Peak VRAM must be measured from outside the process (nvidia-smi) -> run_with_vram_tracking.
"""
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Literal

from .utils import ResourceLogger, run_with_vram_tracking

LHM_MODEL = os.environ.get("LHM_MODEL", "LHM-1B")   # LHM-500M / LHM-1B (500M is lighter on VRAM)


def _build_cmd(method: str, image: str, image_dir: str, out: str):
    """Returns (cmd, results_dir_to_scan). `image`/`out` are absolute paths."""
    if method == "lhm":
        cmd = [os.environ.get("LHM_PYTHON", "python"), "-m", "LHM.launch", "infer.human_lrm", f"model_name={LHM_MODEL}",
               f"image_input={image}", "export_mesh=True", "motion_seqs_dir=None",
               "motion_img_dir=None", "vis_motion=true", "motion_img_need_mask=true"]
        return cmd, "."                                   # LHM writes under exps/meshs/... or dumps/...
    if method == "econ":
        cmd = ["python", "-m", "apps.infer", "-cfg", "./configs/econ.yaml",
               "-in_dir", image_dir, "-out_dir", out]    # check ECON README for your version
        return cmd, out
    if method == "sith":
        cmd = ["python", "test.py", "--img_path", image, "--out_dir", out]  # unverified
        return cmd, out
    raise ValueError(method)


def run_baseline(image_path: str, out_dir: str,
                 method: Literal["lhm", "econ", "sith"] = "lhm") -> dict:
    env_var = {"lhm": "LHM_REPO", "econ": "ECON_REPO", "sith": "SITH_REPO"}[method]
    repo = os.environ.get(env_var)
    if repo is None:
        raise RuntimeError(f"Set environment variable {env_var} to your local clone of {method}.")

    image = str(Path(image_path).resolve())
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd, res_dir = _build_cmd(method, image, str(Path(image).parent), str(out))
    res_dir = Path(res_dir) if Path(res_dir).is_absolute() else Path(repo) / res_dir

    t0 = time.time()
    with ResourceLogger(f"baseline_{method}", f"{out}/resource_stats.json") as stats:
        run_with_vram_tracking(cmd, cwd=repo, stats=stats)

    # newest mesh written by this run (not "the first .obj found anywhere")
    roots = [res_dir / "exps", res_dir / "dumps"] if method == "lhm" else [res_dir]
    meshes = [p for r in roots if r.exists() for ext in ("*.obj", "*.ply")
              for p in r.rglob(ext) if p.stat().st_mtime >= t0 - 1]
    if not meshes:
        raise RuntimeError(f"No mesh newer than this run found under {res_dir}; check the logs.")
    mesh_src = max(meshes, key=lambda p: p.stat().st_mtime)
    mesh_path = out / f"mesh{mesh_src.suffix}"
    shutil.copy(mesh_src, mesh_path)

    smplx = [p for p in res_dir.rglob("*.pkl") if "smpl" in p.name.lower()]
    result = {
        "mesh_path": str(mesh_path),
        "smplx_params_path": str(smplx[0]) if smplx else None,
        "texture_path": None,
        "method": method,
    }
    with open(out / "baseline_manifest.pkl", "wb") as f:
        pickle.dump(result, f)
    return result


def fit_smplx_if_missing(image_path: str, out_dir: str) -> str:
    """
    Fallback body fit (needed for Track C weights and Track A face region).
    TODO: SMPLer-X ships a demo script (main/inference.py), not a stable CLI; its
    arguments differ by version. Run it per its README (it writes SMPL-X params per
    image), then convert the result to a pickle with keys
    betas, body_pose[63], global_orient[3], (jaw_pose, expression, hands, transl).
    """
    raise NotImplementedError(
        "Run SMPLer-X per its README, save params as a .pkl dict "
        "(betas, body_pose, global_orient, transl, ...) and pass it via --smplx_params."
    )
