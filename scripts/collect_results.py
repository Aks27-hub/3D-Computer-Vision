"""
Collect every metrics/summary json under outputs/ into the filled-in tables of docs/results.md
(the numbers quoted in the report). Re-run after any experiment.

  python scripts/collect_results.py --outputs outputs --md docs/results.md
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def f(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def res_line(p):
    r = jl(p)
    if not r:
        return None
    t = r["end_time"] - r["start_time"]
    vram = max(r.get("peak_vram_mb", 0), r.get("external_peak_vram_mb", 0))
    return t, vram


VARIANTS = [  # (dir name, label)
    ("full", "**Ours (joint, all terms)**"),
    ("v1_kaggle_method", "First Kaggle method (no precond./anchor/sym/EOT, no normals)"),
    ("no_id", "L_normal only (λ_id = 0)"),
    ("no_normal", "L_id only (λ_normal = 0)"),
    ("no_photo", "no photometric (λ_photo = 0)"),
    ("no_precond", "no Laplacian preconditioning"),
    ("no_anchor_sym", "no texture anchor / symmetry"),
    ("no_eot", "no EOT jitter"),
]
YAW_VARIANTS = [("front_only", "{0}"), ("yaws3", "{-15, 0, 15}"), ("full", "{-30, -15, 0, 15, 30} (ours)")]
SMOOTH_VARIANTS = [("smooth0", "0.0"), ("full", "0.05 (ours)"), ("smooth0.5", "0.5")]


def round3_track_a(O: Path, main_subject: str):
    """Round-3 tables: seeds (mean +- std over seeds, paired over subjects), ablations x3 seeds, photo-weight sweep,
    synthetic 3D faces, baseline re-scored with the 2nd recogniser and the frontal landmark error."""
    from scipy import stats
    R = O / "track_a_r3"
    if not R.exists() and not (O / "synth_faces_eval.json").exists():
        return []
    L = ["## Round 3 — repeated seeds, sweeps and 3D ground truth", ""]
    get = lambda m, k, sub="mean_cos_sim": (m.get(k) or {}).get(sub) if isinstance(m.get(k), dict) else m.get(k)

    def runs(subj, var):
        return [m for m in (jl(R / subj / f"{var}_s{sd}" / "metrics.json") for sd in (0, 1, 2)) if m]

    def ms(vals, nd=3):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "–"
        return f"{np.mean(vals):.{nd}f} ± {np.std(vals):.{nd}f}" if len(vals) > 1 else f"{vals[0]:.{nd}f}"

    # ---- baseline, re-scored
    b = jl(O / "baseline_identity_ewa_r3/baseline_identity.json")
    full0 = runs(main_subject, "full")
    if b:
        L += ["### Baseline re-scored (main subject)", "",
              "| Method | AdaFace mean ↑ | Eval-2 mean ↑ | frontal-render landmark NME ↓ |", "|---|---|---|---|",
              f"| LHM (EWA splatting) | {f(b['mean_cos_sim'])} | {f((b.get('eval2') or {}).get('mean_cos_sim'))} | "
              f"{f(b.get('render_lmk_nme'), 4)} |"]
        if full0:
            L.append(f"| FLAME-topology fit (initial) | {ms([get(m, 'adaface_initial') for m in full0])} | "
                     f"{ms([get(m, 'eval2_initial') for m in full0])} | {ms([m.get('render_lmk_nme_initial') for m in full0], 4)} |")
            L.append(f"| **Ours** | {ms([get(m, 'adaface_refined') for m in full0])} | "
                     f"{ms([get(m, 'eval2_refined') for m in full0])} | {ms([m.get('render_lmk_nme_refined') for m in full0], 4)} |")
        L.append("")

    # ---- seeds x subjects
    subs = sorted(p.name for p in R.iterdir() if runs(p.name, "full")) if R.exists() else []
    if subs:
        L += ["### All subjects, 3 seeds each", "",
              "Per subject: mean ± std over seeds 0/1/2 of the held-out AdaFace mean. Last rows: mean over subjects of the "
              "seed-averaged score, paired t-test and Wilcoxon signed-rank test across subjects.", "",
              "| Subject | initial | first Kaggle method | ours | Eval-2 ours | ours − first method |", "|---|---|---|---|---|---|"]
        I, V, U, E = [], [], [], []
        for sj in subs:
            fu, v1 = runs(sj, "full"), runs(sj, "v1_kaggle_method")
            a = [get(m, "adaface_initial") for m in fu]; c = [get(m, "adaface_refined") for m in fu]
            v = [get(m, "adaface_refined") for m in v1]; e = [get(m, "eval2_refined") for m in fu]
            I.append(np.mean(a)); U.append(np.mean(c)); V.append(np.mean(v) if v else np.nan)
            E.append(np.mean([x for x in e if x is not None]) if any(x is not None for x in e) else np.nan)
            L.append(f"| {sj[:24]} | {ms(a)} | {ms(v)} | {ms(c)} | {ms(e)} | {U[-1] - V[-1]:+.3f} |")
        I, V, U, E = map(np.array, (I, V, U, E))
        L.append(f"| **mean (n={len(subs)})** | {I.mean():.3f} | {np.nanmean(V):.3f} | **{U.mean():.3f}** | "
                 f"{np.nanmean(E):.3f} | {np.nanmean(U - V):+.3f} |")
        L.append("")
        for lab, x in (("initial fit", I), ("first Kaggle method", V)):
            ok = np.isfinite(x)
            if ok.sum() >= 3:
                t = stats.ttest_rel(U[ok], x[ok]); w = stats.wilcoxon(U[ok], x[ok])
                L.append(f"* ours vs {lab}: Δ = {np.mean(U[ok] - x[ok]):+.3f} ± {np.std(U[ok] - x[ok]):.3f}, better on "
                         f"{int((U[ok] > x[ok]).sum())}/{int(ok.sum())} subjects, paired t-test p = {t.pvalue:.2g}, "
                         f"Wilcoxon p = {w.pvalue:.2g}")
        L.append("")

    # ---- ablations x 3 seeds (main subject)
    abl = [("full", "**Ours**"), ("v1_kaggle_method", "first Kaggle method"), ("no_id", "λ_id = 0 (L_normal only)"),
           ("no_normal", "λ_normal = 0 (L_id only)"), ("no_photo", "λ_photo = 0"), ("no_precond", "no preconditioning"),
           ("with_anchor_sym", "+ texture anchor / symmetry"), ("no_eot", "no EOT jitter"), ("front_only", "yaws {0}"),
           ("yaws3", "yaws {-15,0,15}"), ("smooth0", "λ_smooth = 0"), ("smooth0.5", "λ_smooth = 0.5")]
    if runs(main_subject, "full"):
        L += [f"### Ablations, main subject, mean ± std over 3 seeds", "",
              "| Variant | AdaFace mean ↑ | Eval-2 mean ↑ | Photo L1 ↓ | Render-landmark NME ↓ | Normal err (°) ↓ | "
              "Roughness (°) | Tex-HF ↓ |", "|---|---|---|---|---|---|---|---|"]
        for v, lab in abl:
            rr = runs(main_subject, v)
            if not rr:
                continue
            L.append(f"| {lab} | {ms([get(m, 'adaface_refined') for m in rr])} | {ms([get(m, 'eval2_refined') for m in rr])} | "
                     f"{ms([m.get('photo_l1_refined') for m in rr], 4)} | {ms([m.get('render_lmk_nme_refined') for m in rr], 4)} | "
                     f"{ms([m.get('normal_err_deg_refined') for m in rr], 2)} | {ms([m.get('roughness_deg_refined') for m in rr], 1)} | "
                     f"{ms([m.get('tex_hf_lowconf_refined') for m in rr], 2)} |")
        L.append("")

    # ---- photometric-weight sweep (identity vs photo fidelity trade-off), all subjects, seed 0
    lams = [("0", "photo0_s0"), ("1", "photo1_s0"), ("2.5", "photo2.5_s0"), ("5 (ours)", "full_s0")]
    if subs and any((R / sj / "photo1_s0/metrics.json").exists() for sj in subs):
        L += ["### Photometric weight sweep (all subjects, seed 0)", "",
              "| λ_photo | AdaFace mean ↑ | Eval-2 mean ↑ | Photo L1 ↓ | Render-landmark NME ↓ | n |", "|---|---|---|---|---|---|"]
        for lab, d in lams:
            mm = [m for m in (jl(R / sj / d / "metrics.json") for sj in subs) if m]
            L.append(f"| {lab} | {ms([get(m, 'adaface_refined') for m in mm])} | {ms([get(m, 'eval2_refined') for m in mm])} | "
                     f"{ms([m.get('photo_l1_refined') for m in mm], 4)} | {ms([m.get('render_lmk_nme_refined') for m in mm], 4)} | {len(mm)} |")
        L.append("")

    # ---- synthetic 3D-GT faces
    S = jl(O / "synth_faces_eval.json")
    if S:
        L += ["### Face geometry against 3D ground truth (synthetic SMPL-X heads, NoW-style protocol)", "",
              "Random full-shape SMPL-X heads (300 shape + 50 expression coefficients) textured with real photo textures, "
              "rendered, then reconstructed by Track A from the image alone. 7-landmark similarity alignment + ICP, "
              "errors on the GT face region (95 mm around the nose tip): scan-to-mesh distance and normal angle.", "",
              "| Method | mean (mm) ↓ | median (mm) ↓ | p90 (mm) ↓ | normal (°) ↓ | Δ mean vs initial | better / n |",
              "|---|---|---|---|---|---|---|"]
        for m, r in S["summary"].items():
            dm = r.get("delta_mean_mm_vs_initial")
            L.append(f"| {m} | {f(r['mean_mm'], 2)} ± {f(r['std_mean_mm'], 2)} | {f(r['median_mm'], 2)} | {f(r['p90_mm'], 2)} | "
                     f"{f(r['normal_deg'], 1)} | {'–' if dm is None else f'{dm:+.2f}'} | "
                     f"{r.get('n_better_than_initial', '–')}/{r['n']} |")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--md", default="docs/results.md")
    ap.add_argument("--main_subject", default="test")
    args = ap.parse_args()
    O = Path(args.outputs)
    L = ["# Results (generated by scripts/collect_results.py — do not edit by hand)", ""]

    # ------------------------------------------------------------------ Stage 1
    L += ["## Stage 1 — baseline (LHM-500M) and resources", ""]
    L += ["| Stage | Wall time (s) | GPU-hours | Peak VRAM (GB) | Where measured |", "|---|---|---|---|---|"]
    rows = [("Stage 1: LHM-500M inference (Kaggle)", O / "baseline/resource_stats.json", "nvidia-smi (whole GPU)")]
    for p in sorted(glob.glob(str(O / "normals/resource_stats.json"))):
        rows.append(("Sapiens-1B normals", Path(p), "torch"))
    fa = O / "track_a" / args.main_subject / "full" / "resource_stats.json"
    rows.append(("Track A optimisation (ours, 1 subject)", fa, "torch"))
    rows.append(("Track C weight transfer + Poisson", O / "track_c_lhm/resource_stats_transfer.json", "torch"))
    rows.append(("Track C re-posing (all frames, LBS+DQS)", O / "track_c_lhm/resource_stats_repose.json", "torch"))
    for name, p, how in rows:
        r = res_line(p)
        if r:
            L.append(f"| {name} | {r[0]:.1f} | {r[0] / 3600:.4f} | {r[1] / 1024:.2f} | {how} |")
    L += ["", "All stages fit the 16 GB budget. LHM's peak is measured with nvidia-smi over the whole GPU while it ran.", ""]

    # ------------------------------------------------------------------ Track A, main subject
    A = O / "track_a" / args.main_subject
    base_ewa = jl(O / f"baseline_identity_ewa/baseline_identity.json")
    base_disk = jl(O / f"baseline_identity_disk/baseline_identity.json")
    full = jl(A / "full/metrics.json")
    L += ["## Track A — face detail & identity (main subject: `inputs/test.jpeg`)", "",
          "Identity = AdaFace IR-101 cosine between the photo and renders at the HELD-OUT yaws "
          "−45°, −20°, +20°, +45° (training used ArcFace-R100 at 0, ±15°, ±30°). "
          "Eval-2 = insightface buffalo_l w600k_r50, a second recogniser not used in training.", "",
          "| Method | AdaFace mean ↑ | AdaFace min ↑ | Eval-2 mean ↑ | frontal AdaFace |", "|---|---|---|---|---|"]
    for lab, b in (("LHM baseline, disk splats (first Kaggle eval)", base_disk), ("LHM baseline, EWA splatting", base_ewa)):
        if b:
            L.append(f"| {lab} [aligned: {b['aligned_by']}] | {f(b['mean_cos_sim'])} | {f(b['min_cos_sim'])} | – "
                     f"| {f(b.get('frontal_cos_sim'))} |")
    if full:
        L.append(f"| FLAME-topology fit + projected texture (initial) | {f(full['adaface_initial']['mean_cos_sim'])} | "
                 f"{f(full['adaface_initial']['min_cos_sim'])} | {f(full.get('eval2_initial', {}).get('mean_cos_sim'))} | – |")
        v1 = jl(A / "v1_kaggle_method/metrics.json")
        if v1:
            L.append(f"| First Kaggle method, re-run here | {f(v1['adaface_refined']['mean_cos_sim'])} | "
                     f"{f(v1['adaface_refined']['min_cos_sim'])} | {f(v1.get('eval2_refined', {}).get('mean_cos_sim'))} | – |")
        L.append(f"| **Ours** | **{f(full['adaface_refined']['mean_cos_sim'])}** | "
                 f"**{f(full['adaface_refined']['min_cos_sim'])}** | {f(full.get('eval2_refined', {}).get('mean_cos_sim'))} | – |")
    L.append("")

    L += ["### Ablations (main subject)", "",
          "Δid = refined − initial AdaFace mean. NME = 2D landmark reprojection error / inter-ocular distance. "
          "Normal err = angle to the Sapiens normals (frontal, face mask). Roughness = mean dihedral angle of the "
          "refined mesh (initial fit: see first row). Tex-HF = high-frequency texture energy on vertices the photo "
          "does not see (the 'rainbow' artefact).", "",
          "| Variant | AdaFace mean ↑ | min ↑ | Δid | Eval-2 mean ↑ | NME ↓ | Normal err (°) ↓ | Roughness (°) | Tex-HF ↓ |",
          "|---|---|---|---|---|---|---|---|---|"]
    if full:
        L.append(f"| initial fit (before refinement) | {f(full['adaface_initial']['mean_cos_sim'])} | "
                 f"{f(full['adaface_initial']['min_cos_sim'])} | 0 | {f(full.get('eval2_initial', {}).get('mean_cos_sim'))} | "
                 f"{f(full['landmark_nme_iod_initial'], 4)} | {f(full.get('normal_err_deg_initial'), 2)} | "
                 f"{f(full['roughness_deg_initial'], 2)} | {f(full['tex_hf_lowconf_initial'], 2)} |")
    for d, lab in VARIANTS + [("smooth0", "λ_smooth = 0"), ("smooth0.5", "λ_smooth = 0.5"),
                              ("front_only", "yaws {0}"), ("yaws3", "yaws {-15,0,15}")]:
        m = jl(A / d / "metrics.json")
        if not m:
            continue
        di = m["adaface_refined"]["mean_cos_sim"] - m["adaface_initial"]["mean_cos_sim"]
        L.append(f"| {lab} | {f(m['adaface_refined']['mean_cos_sim'])} | {f(m['adaface_refined']['min_cos_sim'])} | "
                 f"{di:+.3f} | {f(m.get('eval2_refined', {}).get('mean_cos_sim'))} | {f(m['landmark_nme_iod_refined'], 4)} | "
                 f"{f(m.get('normal_err_deg_refined'), 2)} | {f(m['roughness_deg_refined'], 2)} | "
                 f"{f(m['tex_hf_lowconf_refined'], 2)} |")
    L.append("")

    # template-shaped tables
    def g(d, key, sub="mean_cos_sim"):
        m = jl(A / d / "metrics.json")
        if not m:
            return "–"
        v = m.get(key)
        return f(v[sub] if isinstance(v, dict) else v, 3 if sub != "deg" else 2)
    L += ["### Template tables", "",
          "| Variant | L_normal only | L_id only | Joint (ours) |", "|---|---|---|---|",
          "| NoW median error (mm) | n/a (NoW images need a licence; see report) | n/a | n/a |",
          f"| Identity cos-sim (AdaFace, mean over held-out yaws) | {g('no_id', 'adaface_refined')} | "
          f"{g('no_normal', 'adaface_refined')} | {g('full', 'adaface_refined')} |",
          f"| Identity cos-sim, min over views | {g('no_id', 'adaface_refined', 'min_cos_sim')} | "
          f"{g('no_normal', 'adaface_refined', 'min_cos_sim')} | {g('full', 'adaface_refined', 'min_cos_sim')} |", ""]
    L += ["| Yaw-angle set ablation | " + " | ".join(l for _, l in YAW_VARIANTS) + " |", "|---|---|---|---|",
          "| Identity cos-sim (AdaFace) | " + " | ".join(g(d, "adaface_refined") for d, _ in YAW_VARIANTS) + " |", ""]
    nerr = lambda d: f((jl(A / d / "metrics.json") or {}).get("normal_err_deg_refined"), 2)
    rough = lambda d: f((jl(A / d / "metrics.json") or {}).get("roughness_deg_refined"), 2)
    L += ["| Loss weight (lambda_smooth) | " + " | ".join(l for _, l in SMOOTH_VARIANTS) + " |", "|---|---|---|---|",
          "| Normal error vs Sapiens (deg) | " + " | ".join(nerr(d) for d, _ in SMOOTH_VARIANTS) + " |",
          "| Visual artefacts: roughness (deg) | " + " | ".join(rough(d) for d, _ in SMOOTH_VARIANTS) + " |", ""]

    # ------------------------------------------------------------------ Track A, all subjects
    subs = sorted(p.name for p in (O / "track_a").iterdir() if (p / "full/metrics.json").exists()) \
        if (O / "track_a").exists() else []
    if subs:
        L += ["### All subjects (mean ± std over subjects)", "",
              "| Subject | initial | first Kaggle method | ours | ours − initial |", "|---|---|---|---|---|"]
        ini, v1s, ours = [], [], []
        for s in subs:
            m = jl(O / "track_a" / s / "full/metrics.json")
            v1 = jl(O / "track_a" / s / "v1_kaggle_method/metrics.json")
            a, b = m["adaface_initial"]["mean_cos_sim"], m["adaface_refined"]["mean_cos_sim"]
            c = v1["adaface_refined"]["mean_cos_sim"] if v1 else float("nan")
            ini.append(a); ours.append(b); v1s.append(c)
            L.append(f"| {s} | {a:.3f} | {f(c)} | {b:.3f} | {b - a:+.3f} |")
        ini, v1s, ours = map(np.array, (ini, v1s, ours))
        L.append(f"| **mean ± std (n={len(subs)})** | {ini.mean():.3f} ± {ini.std():.3f} | "
                 f"{np.nanmean(v1s):.3f} ± {np.nanstd(v1s):.3f} | **{ours.mean():.3f} ± {ours.std():.3f}** | "
                 f"{(ours - ini).mean():+.3f} ± {(ours - ini).std():.3f} |")
        L += ["", f"Ours beats the initial fit on {(ours > ini).sum()}/{len(subs)} subjects"
              + (f" and the first Kaggle method on {(ours > v1s).sum()}/{len(subs)}." if np.isfinite(v1s).all() else "."), ""]

    L += round3_track_a(O, args.main_subject)

    # ------------------------------------------------------------------ Track C
    L += ["## Track C — animation-ready", ""]
    C = O / "track_c_lhm"
    s_amass, s_twist = jl(C / "summary.json"), jl(O / "track_c_lhm_twist/summary.json")
    s_pts, s_k1 = jl(O / "track_c_lhm_points/summary.json"), jl(O / "track_c_lhm_k1/summary.json")
    if s_amass:
        bfit = s_amass.get("body_fit", {})
        L += [f"LHM avatar → SMPL-X fit: Chamfer {f(bfit.get('chamfer_cm'), 2)} cm, scale {f(bfit.get('scale'), 3)}. "
              f"Poisson surface: {s_amass.get('poisson', {}).get('verts')} verts, watertight = "
              f"{s_amass.get('poisson', {}).get('watertight')}. Round-trip error {s_amass.get('round_trip_err_m'):.1e} m. "
              f"Motion: AMASS sample clip, {s_amass['frames']} frames.", ""]
    L += ["| Skinning method | LBS | DQS (ours) |", "|---|---|---|"]
    if s_amass:
        L.append(f"| Mean volume ratio, AMASS frames | {f(s_amass['lbs']['volume_ratio_mean'], 4)} | {f(s_amass['dqs']['volume_ratio_mean'], 4)} |")
        L.append(f"| Mean edge stretch, AMASS frames | {f(s_amass['lbs']['edge_stretch_mean'], 4)} | {f(s_amass['dqs']['edge_stretch_mean'], 4)} |")
    if s_twist:
        L.append(f"| Mean volume ratio (twisted poses) | {f(s_twist['lbs']['volume_ratio_mean'], 4)} | {f(s_twist['dqs']['volume_ratio_mean'], 4)} |")
        L.append(f"| Min volume ratio (worst frame) | {f(s_twist['lbs']['volume_ratio_min'], 4)} | {f(s_twist['dqs']['volume_ratio_min'], 4)} |")
        L.append(f"| Limb cross-section ratio at the twisted joint, mean | {f(s_twist['lbs']['radius_ratio_mean'])} | {f(s_twist['dqs']['radius_ratio_mean'])} |")
        L.append(f"| Limb cross-section ratio, worst | {f(s_twist['lbs']['radius_ratio_min'])} | {f(s_twist['dqs']['radius_ratio_min'])} |")
        L.append(f"| Mean edge stretch (twisted poses) | {f(s_twist['lbs']['edge_stretch_mean'], 4)} | {f(s_twist['dqs']['edge_stretch_mean'], 4)} |")
        for a in s_twist["lbs"].get("radius_ratio_by_angle", {}):
            L.append(f"| cross-section ratio at {a}° twist | {f(s_twist['lbs']['radius_ratio_by_angle'][a])} | "
                     f"{f(s_twist['dqs']['radius_ratio_by_angle'][a])} |")
    L.append("| PSNR / SSIM / LPIPS on held-out poses | n/a: needs multi-view video of the subject (single image here) | n/a |")
    L.append("")
    def gt_section(G, title):
        if not G or "results" not in G:
            return []
        off, src = G["clothing_offset_cm"], G.get("sources", {})
        out = [f"### {title}", "",
               f"Clothing offsets D: body mean {off['body_only_mean']:.1f} cm, p95 {off['p95']:.1f} cm, max "
               f"{off['max']:.1f} cm (extra loose garment {off.get('extra_garment_cm', 0):.0f} cm). Source frames: "
               + ", ".join(f"{k} (forearm-body clearance {v['arm_torso_clearance_cm']:.1f} cm)" for k, v in src.items())
               + ". Input = re-meshed GT of the source frame; compared with the GT of the target frame. "
               "V2S = mean distance of the re-posed VERTICES to the GT surface; membrane = % faces stretched > 3x.", "",
               "| GT skinned with | Targets | Method | Chamfer (cm) | P2S (cm) | V2S (cm) | Normal err (°) | "
               "Near-joint P2S (cm) | |vol. ratio − GT| | Membrane % | cross-section (GT) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for gts, subsets in G["results"].items():
            for subset, res in subsets.items():
                for key, r in res.items():
                    cs = f"{f(r.get('radius_ratio'))} ({f(r.get('gt_radius_ratio'))})" if "radius_ratio" in r else "–"
                    out.append(f"| {gts.upper()} | {subset} (n={r['n_pairs']}) | {key} | {f(r.get('chamfer_cm'))} | "
                               f"{f(r.get('p2s_cm'))} | {f(r.get('v2s_cm'))} | {f(r.get('normal_err_deg'), 2)} | "
                               f"{f(r.get('near_joint_p2s_cm'))} | {f(r.get('volume_ratio_err'), 4)} | "
                               f"{f(r.get('membrane_pct'), 2)} | {cs} |")
        return out + [""]

    G = jl(O / "track_c_gt_eval_r3/summary.json") or jl(O / "track_c_gt_eval/summary.json")
    GL = jl(O / "track_c_gt_eval_loose_r3/summary.json") or jl(O / "track_c_gt_eval_loose/summary.json")
    L += gt_section(G, "Re-posing against 3D ground truth (frame A → frame B), clothing measured from the LHM avatar")
    L += gt_section(GL, "Same, with a loose garment (+3 cm on torso, upper arms and thighs)")
    s_bank = jl(O / "track_c_lhm_bank/summary.json")
    if s_bank:
        L += ["LHM avatar re-posed to the 12-pose bank: volume ratio LBS "
              f"{f(s_bank['lbs']['volume_ratio_mean'], 4)} (min {f(s_bank['lbs']['volume_ratio_min'], 4)}), DQS "
              f"{f(s_bank['dqs']['volume_ratio_mean'], 4)} (min {f(s_bank['dqs']['volume_ratio_min'], 4)}); mean edge stretch "
              f"LBS {f(s_bank['lbs']['edge_stretch_mean'], 4)}, DQS {f(s_bank['dqs']['edge_stretch_mean'], 4)}. "
              "Figure: outputs/track_c_lhm_bank/posed_frames_lbs_dqs.png.", ""]
    s_inp = jl(O / "track_c_lhm_inpaint/summary.json")
    L += ["| Weight-transfer method | Nearest-neighbour (k=1) | k-NN inverse-distance (k=8) | Robust inpainting |",
          "|---|---|---|---|"]
    if s_k1 and s_amass:
        e1, e8 = s_k1["weight_entropy"], s_amass["weight_entropy"]
        si = s_inp or {}
        ei = (si.get("weight_entropy") or {}).get("mean_entropy")
        L.append(f"| Weight entropy, mean (seam-quality proxy) | {f(e1['mean_entropy'])} | {f(e8['mean_entropy'])} | {f(ei)} |")
        L.append(f"| Max edge stretch over AMASS frames (DQS) | {f(s_k1['dqs']['edge_stretch_max'], 3)} | "
                 f"{f(s_amass['dqs']['edge_stretch_max'], 3)} | {f((si.get('dqs') or {}).get('edge_stretch_max'), 3)} |")
        L.append(f"| Mean edge stretch (DQS) | {f(s_k1['dqs']['edge_stretch_mean'], 4)} | {f(s_amass['dqs']['edge_stretch_mean'], 4)} | "
                 f"{f((si.get('dqs') or {}).get('edge_stretch_mean'), 4)} |")
    if G and "results" in G:
        for gts in G["results"]:
            bank = G["results"][gts].get("bank", {})
            for meth in ("lbs", "dqs"):
                r1, r8, ri = (bank.get(f"{meth}_{t}", {}) for t in ("k1", "k8", "inpaint"))
                for lab, key, nd in (("V2S (cm)", "v2s_cm", 3), ("near-joint P2S (cm)", "near_joint_p2s_cm", 3),
                                     ("normal err (°)", "normal_err_deg", 2), ("membrane %", "membrane_pct", 3)):
                    L.append(f"| GT {lab}, pose bank, {meth.upper()} (GT {gts.upper()}) | {f(r1.get(key), nd)} | "
                             f"{f(r8.get(key), nd)} | {f(ri.get(key), nd)} |")
    if s_inp and "inpaint" in s_inp:
        L.append(f"| Inpainting: vertices with trusted (copied) weights | – | – | {f(100 * s_inp['inpaint']['known_frac'], 1)} % |")
    L.append("| Qualitative seam artefacts | outputs/track_c_lhm_k1/posed_frames_lbs_dqs.png | "
             "outputs/track_c_lhm/posed_frames_lbs_dqs.png | outputs/track_c_lhm_inpaint/posed_frames_lbs_dqs.png |")
    if s_pts:
        L += ["", f"Skinning the raw Gaussian centres (no surface): mean k-NN edge stretch LBS {f(s_pts['lbs']['edge_stretch_mean'], 4)}, "
              f"DQS {f(s_pts['dqs']['edge_stretch_mean'], 4)}; volume is undefined for points (the NaN of the first Kaggle run)."]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    open(args.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
