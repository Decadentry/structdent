"""Analyse the out-of-fold ensemble predictions written by train_ensembles.py.

Writes results/per_scan.json, results/summary.json and docs/figures/*.png.
Usage: python experiments/analyse.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structdent.analysis import bootstrap_ci, loo_r2, spearman  # noqa: E402
from structdent.regions import reference_slabs  # noqa: E402
from structdent.uncertainty import VOXEL_STAT_NAMES, ensemble_report  # noqa: E402

ARCHS = ("unet8", "unet16")
CONDITIONS = ("clean", "noise0.02", "noise0.05")
N_MEMBERS = 5
N_NOISE_DRAWS = 5


def load_members(arch: str, case: str, cond: str) -> np.ndarray:
    d = ROOT / "data" / "preds" / arch
    return np.stack(
        [np.load(d / f"{case}_m{m}_{cond}.npy").astype(np.float32) for m in range(N_MEMBERS)]
    )


def r(x, k=3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def main() -> None:
    cases = sorted(p.stem for p in (ROOT / "data" / "proc").glob("ROI_L_*.npz"))
    per_scan: dict = {}
    for case in cases:
        d = np.load(ROOT / "data" / "proc" / f"{case}.npz")
        ref, sp = d["mask"], tuple(float(s) for s in d["spacing"])
        slabs = reference_slabs(ref, 4)
        per_scan[case] = {}
        for arch in ARCHS:
            for cond in CONDITIONS:
                rep = ensemble_report(ref, load_members(arch, case, cond), sp, slabs)
                per_scan[case][f"{arch}/{cond}"] = rep
            nb = np.stack(
                [
                    np.load(ROOT / "data" / "preds" / arch / f"{case}_noisebase{k}.npy").astype(
                        np.float32
                    )
                    for k in range(N_NOISE_DRAWS)
                ]
            )
            per_scan[case][f"{arch}/noise_only_baseline"] = ensemble_report(
                ref, nb, sp, slabs, compute_hd95=False
            )
        print(case, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "per_scan.json").write_text(json.dumps(per_scan, indent=1, default=float))

    summary: dict = {
        "n_scans": len(cases),
        "n_members": N_MEMBERS,
        "structures": ["total", "slab_1", "slab_2", "slab_3", "slab_4"],
        "settings": {},
    }
    keys = [f"{a}/{c}" for a in ARCHS for c in CONDITIONS]
    for key in keys + [f"{a}/noise_only_baseline" for a in ARCHS]:
        reps = [per_scan[c][key] for c in cases]
        ens_dice = [x["ensemble"]["dice"] for x in reps]
        mem_dice = [np.mean([m["dice"] for m in x["members"]]) for x in reps]
        hd = [x["ensemble"]["hd95_mm"] for x in reps]
        st = {}
        for s in summary["structures"]:
            cv = [x["structural"][s]["cv_pct"] for x in reps]
            bias = [x["structural"][s]["bias_pct_member_mean"] for x in reps]
            cov = [x["structural"][s]["covered_2sd"] for x in reps]
            pi = [x["structural"][s]["covered_pi95"] for x in reps]
            ens_bias = [x["structural"][s]["bias_pct_ensemble_mask"] for x in reps]
            st[s] = {
                "cv_pct_median": r(np.median(cv)),
                "cv_pct_iqr": [r(np.percentile(cv, 25)), r(np.percentile(cv, 75))],
                "bias_pct_mean": r(np.mean(bias)),
                "bias_pct_mean_ci95": [r(v) for v in bootstrap_ci(bias)],
                "abs_bias_pct_median": r(np.median(np.abs(bias))),
                "abs_bias_over_sd_median": r(
                    np.median([abs(x["structural"][s]["z"]) for x in reps])
                ),
                "coverage_2sd": r(np.mean(cov)),
                "coverage_2sd_n": int(np.sum(cov)),
                "coverage_pi95_n": int(np.sum(pi)),
                "bias_pct_ensemble_mask_mean": r(np.mean(ens_bias)),
            }
        best = [x["best_dice_member"] == x["lowest_abs_bias_member"] for x in reps]
        summary["settings"][key] = {
            "ensemble_dice_mean": r(np.mean(ens_dice)),
            "ensemble_dice_ci95": [r(v) for v in bootstrap_ci(ens_dice)],
            "member_dice_mean": r(np.mean(mem_dice)),
            "ensemble_hd95_mm_median": r(np.nanmedian(hd)) if np.isfinite(hd).any() else None,
            "voxel_sd_mean_median": r(np.median([x["voxelwise"]["mean"] for x in reps]), 4),
            "best_dice_member_is_least_biased": int(np.sum(best)),
            "structures": st,
        }

    # Q1: voxelwise statistics vs structural CV and |bias|, pooled over scans x structures
    q1 = {}
    for key in keys:
        feats, cvs, abias, groups = [], [], [], []
        for c in cases:
            x = per_scan[c][key]
            for s in summary["structures"][1:]:  # slabs (one row per scan x slab)
                feats.append([x["structural"][s]["voxelwise"][n] for n in VOXEL_STAT_NAMES])
                groups.append(c)
                cvs.append(x["structural"][s]["cv_pct"])
                abias.append(abs(x["structural"][s]["bias_pct_member_mean"]))
        f = np.array(feats)
        tot_cv = [per_scan[c][key]["structural"]["total"]["cv_pct"] for c in cases]
        tot_ab = [
            abs(per_scan[c][key]["structural"]["total"]["bias_pct_member_mean"]) for c in cases
        ]
        vmean = [per_scan[c][key]["voxelwise"]["mean"] for c in cases]
        q1[key] = {
            "total_n_scans": len(cases),
            "spearman_voxel_sd_mean_vs_total_cv": spearman(vmean, tot_cv),
            "spearman_voxel_sd_mean_vs_total_abs_bias": spearman(vmean, tot_ab),
            "spearman_total_cv_vs_total_abs_bias": spearman(tot_cv, tot_ab),
            "slab_rows": len(cvs),
            "spearman_slab_voxel_sd_mean_vs_slab_cv": spearman(f[:, 0], cvs),
            "spearman_slab_voxel_sd_mean_vs_slab_abs_bias": spearman(f[:, 0], abias),
            "r2_nine_stats_vs_slab_cv": loo_r2(f, np.array(cvs), groups=groups),
            "r2_nine_stats_vs_slab_abs_bias": loo_r2(f, np.array(abias), groups=groups),
            "r2_nine_stats_vs_total_cv": loo_r2(
                np.array(
                    [[per_scan[c][key]["voxelwise"][n] for n in VOXEL_STAT_NAMES] for c in cases]
                ),
                np.array(tot_cv),
            ),
        }
    summary["q1_voxelwise_vs_structural"] = q1

    # Q4: model-induced vs noise-induced variability (total volume CV)
    q4 = {}
    for a in ARCHS:
        model_cv = [per_scan[c][f"{a}/clean"]["structural"]["total"]["cv_pct"] for c in cases]
        noise_cv = [
            per_scan[c][f"{a}/noise_only_baseline"]["structural"]["total"]["cv_pct"] for c in cases
        ]
        q4[a] = {
            "model_cv_median": r(np.median(model_cv)),
            "noise_only_cv_median": r(np.median(noise_cv)),
            "scans_model_cv_greater": int(np.sum(np.array(model_cv) > np.array(noise_cv))),
        }
    summary["q4_model_vs_noise_variability"] = q4
    summary["pi95_multiplier_5_members"] = r(per_scan[cases[0]][keys[0]]["pi95_multiplier"])

    # Post hoc: does the per-scan bias follow release order or reference size?
    post = {}
    idx = [int(c[-3:]) for c in cases]
    refv = [per_scan[c][keys[0]]["structural"]["total"]["reference_ml"] for c in cases]
    for a in ARCHS:
        b = [
            per_scan[c][f"{a}/clean"]["structural"]["total"]["bias_pct_member_mean"] for c in cases
        ]
        post[a] = {
            "spearman_bias_vs_scan_index": spearman(idx, b),
            "spearman_bias_vs_reference_volume": spearman(refv, b),
        }
    summary["post_hoc_bias_patterns"] = post

    # Field of view: references touching the crop boundary (truncated structures)
    touch = 0
    for c in cases:
        m = np.load(ROOT / "data" / "proc" / f"{c}.npz")["mask"]
        edge = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
        edge = edge or m[:, :, 0].any() or m[:, :, -1].any()
        touch += bool(edge)
    summary["references_touching_crop_boundary"] = touch
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    figures(per_scan, cases)


def figures(per_scan, cases) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "legend.fontsize": 10})
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    colors = {"clean": "#1f77b4", "noise0.02": "#ff7f0e", "noise0.05": "#d62728"}
    for ax, arch in zip(axes, ARCHS, strict=True):
        for cond, col in colors.items():
            xs = [per_scan[c][f"{arch}/{cond}"]["voxelwise"]["mean"] for c in cases]
            ys = [
                abs(per_scan[c][f"{arch}/{cond}"]["structural"]["total"]["bias_pct_member_mean"])
                for c in cases
            ]
            ax.scatter(xs, ys, s=18, color=col, label=cond, alpha=0.8)
        ax.set_title(arch)
        ax.set_xlabel("mean voxelwise SD (union of masks)")
        ax.set_ylabel("|total volume bias| (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "voxel_sd_vs_bias.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    for arch, mk in zip(ARCHS, ("o", "s"), strict=True):
        z = [per_scan[c][f"{arch}/clean"]["structural"]["total"]["z"] for c in cases]
        ax.scatter(range(len(cases)), z, marker=mk, label=arch, s=20)
    ax.axhspan(-2, 2, color="0.9", zorder=0, label="±2 SD")
    pim = per_scan[cases[0]]["unet8/clean"]["pi95_multiplier"]
    for sgn in (-1, 1):
        ax.axhline(sgn * pim, color="0.4", ls="--", lw=0.9, label="95% PI" if sgn > 0 else None)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("scan")
    ax.set_ylabel("(member mean - reference) / member SD")
    ax.set_title("Total tooth volume: bias in units of ensemble spread")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bias_in_sd_units.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figures-only":
        ps = json.loads((ROOT / "results" / "per_scan.json").read_text())
        figures(ps, sorted(ps))
    else:
        main()
