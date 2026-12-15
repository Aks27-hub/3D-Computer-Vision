"""
Report figures (static PNGs in docs/figures/). Uses round-3 results when present, else round 2.

  python scripts/make_figures.py --outputs outputs --out docs/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated default palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def runs(O, subj, var):
    """metrics of a variant: round-3 seeds if present, else the single round-2 run."""
    r = [m for m in (jl(O / "track_a_r3" / subj / f"{var}_s{s}" / "metrics.json") for s in (0, 1, 2)) if m]
    if r:
        return r
    m = jl(O / "track_a" / subj / {"with_anchor_sym": "full"}.get(var, var) / "metrics.json")
    return [m] if m else []


def ada(m, k="adaface_refined"):
    return m[k]["mean_cos_sim"]


def fig_subjects(O, out):
    rows = []
    base = O / "track_a_r3" if (O / "track_a_r3").exists() else O / "track_a"
    for d in sorted(base.iterdir()):
        for cand in ("full_s0", "full"):
            p = d / cand / "frontal_photo_init_refined_normal.png"
            if p.exists():
                rows.append(Image.open(p).convert("RGB")); break
    if not rows:
        return
    w = max(r.width for r in rows)
    rows = [r.resize((w, int(r.height * w / r.width))) for r in rows]
    half = (len(rows) + 1) // 2
    cols = [rows[:half], rows[half:]]
    H = max(sum(r.height for r in c) for c in cols)
    canvas = Image.new("RGB", (w * len(cols), H), "white")
    for ci, c in enumerate(cols):
        y = 0
        for r in c:
            canvas.paste(r, (ci * w, y)); y += r.height
    canvas.save(out / "fig_a_subjects.png")


def fig_ablation(O, out, subj):
    items = [("full", "Ours"), ("v1_kaggle_method", "First Kaggle method"), ("no_id", "λ_id = 0"),
             ("no_normal", "λ_normal = 0"), ("no_photo", "λ_photo = 0"), ("no_precond", "no preconditioning"),
             ("with_anchor_sym", "+ anchor / symmetry"), ("no_eot", "no EOT jitter"), ("front_only", "yaws {0}"),
             ("yaws3", "yaws {−15,0,15}"), ("smooth0", "λ_smooth = 0"), ("smooth0.5", "λ_smooth = 0.5")]
    lab, mu, sd = [], [], []
    for v, l in items:
        r = runs(O, subj, v)
        if v == "with_anchor_sym" and not (O / "track_a_r3").exists():
            continue
        if r:
            x = [ada(m) for m in r]; lab.append(l); mu.append(np.mean(x)); sd.append(np.std(x) if len(x) > 1 else 0)
    if not lab:
        return
    ini = np.mean([ada(m, "adaface_initial") for m in runs(O, subj, "full")])
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(lab) + 0.8))
    y = np.arange(len(lab))[::-1]
    ax.barh(y, mu, height=0.55, color=C1, xerr=sd, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.axvline(ini, color=INK2, ls="--", lw=1)
    ax.text(ini, y[0] + 0.6, " initial fit", color=INK2, va="bottom", fontsize=8)
    ax.set_yticks(y, lab); ax.get_yticklabels()[0].set_fontweight("bold")
    lo = min(min(mu) - 0.05, ini - 0.03)
    ax.set_xlim(lo, max(mu) + 0.05); ax.grid(axis="y", visible=False)
    for yi, m in zip(y, mu):
        ax.text(m + 0.004, yi, f"{m:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("held-out identity (AdaFace cosine, mean over ±20°, ±45°)")
    n = len(runs(O, subj, "full"))
    ax.set_title(f"Track A ablations, main subject ({n} seed{'s' if n > 1 else ''}, ± = std)", fontsize=9, loc="left")
    fig.savefig(out / "fig_a_ablation.png"); plt.close(fig)


def fig_photo(O, out):
    R = O / "track_a_r3"
    if not R.exists():
        return
    subs = [d.name for d in R.iterdir()]
    pts = []
    for lam, d in (("0", "photo0_s0"), ("1", "photo1_s0"), ("2.5", "photo2.5_s0"), ("5 (ours)", "full_s0")):
        mm = [m for m in (jl(R / s / d / "metrics.json") for s in subs) if m]
        if mm:
            pts.append((lam, np.mean([m["photo_l1_refined"] for m in mm]), np.mean([ada(m) for m in mm]), len(mm)))
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=C1, lw=2, marker="o", ms=6)
    for lam, x, yv, n in pts:
        ax.annotate(f"λ_photo={lam}", (x, yv), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
    ax.set_xlabel("photometric L1 to the photo (frontal) ↓"); ax.set_ylabel("held-out identity (AdaFace) ↑")
    ax.set_title(f"Photometric weight sweep (mean of {pts[0][3]} subjects, seed 0)", fontsize=9, loc="left")
    fig.savefig(out / "fig_a_photo_tradeoff.png"); plt.close(fig)


def fig_transfer(O, out):
    G = jl(O / "track_c_gt_eval_r3/summary.json") or jl(O / "track_c_gt_eval/summary.json")
    if not G:
        return
    bank = G["results"].get("lbs", {}).get("bank", {})
    tr = [t for t in ("k1", "k8", "inpaint") if f"lbs_{t}" in bank]
    names = {"k1": "nearest (k=1)", "k8": "k-NN IDW (k=8)", "inpaint": "robust inpainting"}
    mets = [("v2s_cm", "vertex-to-GT surface (cm) ↓"), ("membrane_pct", "membrane faces (%) ↓"),
            ("normal_err_deg", "normal error (°) ↓")]
    fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.4))
    w = 0.8 / len(tr)
    for ax, (k, t) in zip(axs, mets):
        for i, tt in enumerate(tr):
            v = [bank[f"{m}_{tt}"][k] for m in ("lbs", "dqs")]
            ax.bar(np.arange(2) + (i - (len(tr) - 1) / 2) * w, v, width=w * 0.92, color=(C1, C2, C3)[i],
                   label=names[tt])
        ax.set_xticks([0, 1], ["LBS", "DQS"]); ax.set_title(t, fontsize=8.5, loc="left"); ax.grid(axis="x", visible=False)
    fig.suptitle("Weight transfer vs 3D ground truth (pose bank, GT skinned with LBS)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=len(tr), loc="upper center",
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out / "fig_c_transfer.png"); plt.close(fig)


def fig_twist(O, out):
    s = jl(O / "track_c_lhm_twist/summary.json")
    if not s or "radius_ratio_by_angle" not in s["lbs"]:
        return
    a = sorted(s["lbs"]["radius_ratio_by_angle"], key=float)
    x = [float(t) for t in a]
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    for meth, col, lab in (("lbs", C1, "LBS"), ("dqs", C2, "DQS")):
        y = [s[meth]["radius_ratio_by_angle"][t] for t in a]
        ax.plot(x, y, color=col, lw=2, marker="o", ms=6)
        ax.text(x[-1] + 4, y[-1], lab, color=INK, va="center", fontsize=8.5)
    ax.axhline(1, color=INK2, ls="--", lw=1)
    ax.set_xlabel("twist angle at the joint (°)"); ax.set_ylabel("limb cross-section / rest")
    ax.set_title("Candy-wrapper test on the LHM avatar", fontsize=9, loc="left")
    ax.set_xlim(min(x) - 5, max(x) + 25)
    fig.savefig(out / "fig_c_twist.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--main_subject", default="test")
    a = ap.parse_args()
    O, out = Path(a.outputs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fn in (lambda: fig_subjects(O, out), lambda: fig_ablation(O, out, a.main_subject), lambda: fig_photo(O, out),
               lambda: fig_transfer(O, out), lambda: fig_twist(O, out)):
        fn()
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
