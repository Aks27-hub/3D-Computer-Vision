"""
Round 3 experiments (strengthening the evidence), spread over every visible GPU (Kaggle T4 x2 -> 2 workers):

  seeds     : 8 subjects x seeds {0,1,2} x {ours, first Kaggle method}          -> outputs/track_a_r3/<subj>/<var>_s<seed>
  ablations : main subject x seeds {0,1,2} x 10 ablations                      -> outputs/track_a_r3/test/<abl>_s<seed>
  photo     : 8 subjects x lambda_photo {0, 1, 2.5} (5 = ours), seed 0         -> outputs/track_a_r3/<subj>/photo<l>_s0
  synth     : 8 synthetic 3D-GT faces x {ours, first method, no normal, no id} -> outputs/track_a_synth/..., scored
              by scripts/eval_face_3d.py -> outputs/synth_faces_eval.json
  baseline  : LHM identity re-scored with the 2nd recogniser + frontal-render landmark error
  track C   : weight inpainting runs on the LHM avatar + both GT evaluations (now with inpainting rows); runs on a
              CPU-side worker next to the GPU jobs

Resumable: a job is skipped when its output file exists. Logs: outputs/logs/<job>.log.
Usage (project root):  python scripts/run_round3.py [--only seeds ablations photo synth baseline trackc]
Env: PY (python of the main env), ARC, ADA, SAPIENS as in run_all.sh.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
PY = os.environ.get("PY", str(ROOT / "env/bin/python"))
ARC = os.environ.get("ARC", "pretrained/model.onnx")
ADA = os.environ.get("ADA", "pretrained/adaface_ir101_ms1mv2.ckpt")
SAPIENS = os.environ.get("SAPIENS", "pretrained/sapiens/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2")
HOME = str(ROOT / ".home")
ENV = dict(os.environ, HOME=HOME, XDG_CACHE_HOME=f"{HOME}/.cache", TMPDIR=str(ROOT / ".tmp"))
EVAL2 = f"{HOME}/.insightface/models/buffalo_l/w600k_r50.onnx"
X = "LHM/train_data/example_imgs"
SUBJECTS = {"test": "inputs/test.jpeg", "000057": f"{X}/000057.png", "0000_test": f"{X}/0000_test.png",
            "11": f"{X}/11.JPG", "000000_half2": f"{X}/000000_half2.jpg", "00000_half": f"{X}/00000_half.png",
            "video_image_20240913__-videos_clips__-data__-326594731337_0":
                f"{X}/video_image_20240913__-videos_clips__-data__-326594731337_0.png",
            "yl": f"{X}/yl.jpg"}
MAIN = "test"
V1 = "--precond_geo 0 --precond_tex 0 --lambda_anchor 0 --lambda_sym 0 --no_eot --lambda_normal 0"
ABLATIONS = {"no_id": "--lambda_id 0", "no_normal": "--lambda_normal 0", "no_photo": "--lambda_photo 0",
             "no_precond": "--precond_geo 0 --precond_tex 0", "with_anchor_sym": "--lambda_anchor 2 --lambda_sym 0.5",
             "no_eot": "--no_eot", "front_only": "--yaws 0", "yaws3": "--yaws -15 0 15",
             "smooth0": "--lambda_smooth 0", "smooth0.5": "--lambda_smooth 0.5"}
AMASS = "smplx/transfer_data/support_data/github_data/amass_sample.npz"


def track_a(img, normal_png, out, extra="", seed=0):
    e2 = f"--eval2_ckpt {EVAL2}" if os.path.exists(EVAL2) else ""
    cmd = (f"{PY} scripts/run_track_a.py --image '{img}' --out {out} --smplx_model_path models "
           f"--arcface_ckpt {ARC} --adaface_ckpt {ADA} {e2} --normal_map {normal_png} --seed {seed} {extra}")
    return (Path(out).name + "@" + Path(out).parent.name, cmd, f"{out}/metrics.json")


def normal_of(img):
    return f"outputs/normals/{Path(img).stem}_normal.png"


def gpu_jobs(only):
    jobs = []
    if "seeds" in only:
        for s, img in SUBJECTS.items():
            for seed in (0, 1, 2):
                jobs.append(track_a(img, normal_of(img), f"outputs/track_a_r3/{s}/full_s{seed}", "", seed))
                jobs.append(track_a(img, normal_of(img), f"outputs/track_a_r3/{s}/v1_kaggle_method_s{seed}", V1, seed))
    if "ablations" in only:
        img = SUBJECTS[MAIN]
        for name, flags in ABLATIONS.items():
            for seed in (0, 1, 2):
                jobs.append(track_a(img, normal_of(img), f"outputs/track_a_r3/{MAIN}/{name}_s{seed}", flags, seed))
    if "photo" in only:
        for s, img in SUBJECTS.items():
            for lam in ("0", "1", "2.5"):
                jobs.append(track_a(img, normal_of(img), f"outputs/track_a_r3/{s}/photo{lam}_s0", f"--lambda_photo {lam}"))
    if "synth" in only:
        for d in sorted(Path("outputs/synth_faces").glob("synth_*")):
            img = str(d / "image.png")
            nrm = f"outputs/normals_synth/{d.name}_normal.png"
            for name, flags in (("full", ""), ("v1_kaggle_method", V1), ("no_normal", "--lambda_normal 0"),
                                ("no_id", "--lambda_id 0")):
                jobs.append(track_a(img, nrm, f"outputs/track_a_synth/{d.name}/{name}", flags))
    return jobs


def trackc_jobs():
    C = "--mesh outputs/baseline/mesh.ply --mesh_pose canonical --fit_body --smplx_model_path models --transfer inpaint"
    return [
        ("trackc_inpaint_amass", f"{PY} scripts/run_track_c.py {C} --motion {AMASS} --stride 10 --out outputs/track_c_lhm_inpaint",
         "outputs/track_c_lhm_inpaint/summary.json"),
        ("trackc_inpaint_bank", f"{PY} scripts/run_track_c.py {C} --motion bank --out outputs/track_c_lhm_inpaint_bank",
         "outputs/track_c_lhm_inpaint_bank/summary.json"),
        ("trackc_inpaint_twist", f"{PY} scripts/run_track_c.py {C} --motion twist --out outputs/track_c_lhm_inpaint_twist",
         "outputs/track_c_lhm_inpaint_twist/summary.json"),
        ("trackc_gt_tight", f"{PY} scripts/eval_track_c_synthetic.py --track_c_dir outputs/track_c_lhm --motion {AMASS} "
                            f"--twist --out outputs/track_c_gt_eval_r3", "outputs/track_c_gt_eval_r3/summary.json"),
        ("trackc_gt_loose", f"{PY} scripts/eval_track_c_synthetic.py --track_c_dir outputs/track_c_lhm --twist "
                            f"--extra_garment_cm 3 --out outputs/track_c_gt_eval_loose_r3",
         "outputs/track_c_gt_eval_loose_r3/summary.json"),
    ]


def run(name, cmd, done, gpu=None):
    if os.path.exists(done):
        return name, "skip"
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    env = dict(ENV)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t = time.time()
    with open(f"outputs/logs/{name}.log", "w") as log:
        rc = subprocess.call(cmd, shell=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    ok = rc == 0 and os.path.exists(done)
    return name, f"{'ok' if ok else 'FAILED rc=' + str(rc)} {time.time() - t:.0f}s"


def run_pool(jobs, n_gpu):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    results, lock = [], threading.Lock()

    def worker(g):
        while True:
            try:
                name, cmd, done = q.get_nowait()
            except queue.Empty:
                return
            r = run(name, cmd, done, g)
            with lock:
                results.append(r)
                print(f"[gpu{g}] {len(results)}/{len(jobs)} {r[0]}: {r[1]}", flush=True)

    th = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    [t.start() for t in th]
    return th, results


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.check_call(cmd, shell=True, cwd=ROOT, env=ENV)


def logged(cmd, log):
    """run cmd, tee'ing everything to outputs/logs/<log>.log; raise with the log tail on failure"""
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    print("+", cmd, flush=True)
    with open(f"outputs/logs/{log}.log", "w") as f:
        rc = subprocess.call(cmd, shell=True, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    if rc:
        tail = open(f"outputs/logs/{log}.log").read()[-3000:]
        print(tail, flush=True)
        raise RuntimeError(f"{log} failed (exit {rc})")


def prepare_synth():
    imgs = sorted(Path("outputs/synth_faces").glob("synth_*/image.png"))
    if not imgs:   # (re)generate when no sample exists, even if an earlier crash left an empty folder
        subprocess.call("rm -rf outputs/synth_faces", shell=True, cwd=ROOT)
        # SMPLX_FULL: folder with smplx/SMPLX_NEUTRAL.npz of SMPL-X v1.1 (300 shape + 100 expression components), so
        # the GT heads carry shape detail outside the 10-component space Track A fits in; else the default models/
        full = os.environ.get("SMPLX_FULL", "models")
        logged(f"{PY} scripts/make_synthetic_faces.py --smplx_model_path {full} "
               f"--donors outputs/track_a/*/full/initial_head.ply --out outputs/synth_faces", "synth_generate")
        imgs = sorted(Path("outputs/synth_faces").glob("synth_*/image.png"))
    print(f"{len(imgs)} synthetic faces", flush=True)
    todo = [p for p in imgs if not os.path.exists(f"outputs/normals_synth/{p.parent.name}_normal.png")]
    if todo:   # predict_normals names outputs by file stem: stage the images under unique names first
        stage = ROOT / ".tmp/synth_stage"; stage.mkdir(parents=True, exist_ok=True)
        for p in todo:
            link = stage / f"{p.parent.name}.png"
            if not link.exists():
                link.symlink_to(ROOT / p)
        logged(f"{PY} scripts/predict_normals.py --ckpt {SAPIENS} --out_dir outputs/normals_synth --images "
               + " ".join(str(stage / f"{p.parent.name}.png") for p in todo), "synth_normals")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["seeds", "ablations", "photo", "synth", "baseline", "trackc"])
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    n_gpu = int(subprocess.run([PY, "-c", "import torch;print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"], env=ENV,
                               capture_output=True, text=True).stdout.strip() or 0)
    if n_gpu == 0 and not args.allow_cpu:
        sys.exit("No GPU visible to torch: refusing to run on CPU (pass --allow_cpu to force).")
    n_gpu = max(n_gpu, 1)
    print(f"GPU workers: {n_gpu}", flush=True)
    sh(f"{PY} -c \"from insightface.app import FaceAnalysis as F; F(name='buffalo_l', "
       f"providers=['CPUExecutionProvider']).prepare(ctx_id=-1)\"")

    # ---- prerequisites --------------------------------------------------------------------------
    missing = [img for img in SUBJECTS.values() if not os.path.exists(normal_of(img))]
    if missing:
        sh(f"{PY} scripts/predict_normals.py --ckpt {SAPIENS} --images " + " ".join(f"'{m}'" for m in missing)
           + " --out_dir outputs/normals")
    if "synth" in args.only:
        try:
            prepare_synth()
        except Exception as e:   # never lose the other experiments because of this one
            print(f"SYNTHETIC FACES FAILED ({e}); see outputs/logs/synth_*.log", flush=True)
    if "baseline" in args.only:
        for mode in ("ewa",):
            out = f"outputs/baseline_identity_{mode}_r3"
            if not os.path.exists(f"{out}/baseline_identity.json"):
                sh(f"{PY} scripts/eval_baseline_identity.py --image {SUBJECTS[MAIN]} --mesh outputs/baseline/mesh.ply "
                   f"--adaface_ckpt {ADA} --eval2_ckpt {EVAL2} --out {out} --render_mode {mode}")

    # ---- Track C on a side worker (mostly CPU), Track A jobs on the GPUs ---------------------------
    side = None
    if "trackc" in args.only:
        def side_run():
            for j in trackc_jobs():
                print("[trackC]", *run(*j, gpu=0), flush=True)
        side = threading.Thread(target=side_run); side.start()
    jobs = gpu_jobs(args.only)
    print(f"{len(jobs)} Track A jobs", flush=True)
    th, results = run_pool(jobs, n_gpu)
    [t.join() for t in th]
    if side:
        side.join()

    if "synth" in args.only and list(Path("outputs/track_a_synth").glob("*/*/refined_head.obj")):
        sh(f"{PY} scripts/eval_face_3d.py --synth_dir outputs/synth_faces --runs_dir outputs/track_a_synth "
           f"--variants full v1_kaggle_method no_normal no_id --out outputs/synth_faces_eval.json")
    sh(f"{PY} scripts/collect_results.py --outputs outputs --md docs/results.md")
    sh(f"{PY} scripts/make_figures.py --outputs outputs --out docs/figures")
    failed = [r for r in results if r[1].startswith("FAILED")]
    print(f"done. failed Track A jobs: {len(failed)}", *failed, sep="\n")


if __name__ == "__main__":
    main()
