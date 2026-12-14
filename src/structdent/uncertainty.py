"""Voxelwise and structural uncertainty for an ensemble of segmentations of one scan.

Follows the evaluation idea of Trautmann, Wijeratne, Ronen and Simpson (MLMI 2025,
arXiv:2503.10527): voxelwise standard deviation across ensemble members, summarised by
nine statistics inside the union of member segmentations, compared with structural
measures (coefficient of variation of structure volumes across members, and bias of
volumes against a reference segmentation).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from structdent.metrics import component_count, dice, hd95, percent_volume_difference, volume_ml
from structdent.regions import structure_masks

VOXEL_STAT_NAMES = ("mean", "median", "max", "min", "std", "p5", "p25", "p75", "p95")


def _check_members(members: np.ndarray) -> np.ndarray:
    arr = np.asarray(members, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"members must have shape (M, X, Y, Z), got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("need at least two ensemble members")
    if np.isnan(arr).any() or arr.min() < 0 or arr.max() > 1:
        raise ValueError("member values must be probabilities or masks in [0, 1]")
    return arr


def voxelwise_stats(
    members: np.ndarray, threshold: float = 0.5, within: np.ndarray | None = None
) -> dict[str, float]:
    """Nine summary statistics of the per-voxel SD across members, inside the union mask.

    Members are probability maps or binary masks. The union is the set of voxels that any
    member labels foreground at ``threshold``; ``within`` optionally restricts it further
    (e.g. to one structure's region). Returns NaN statistics if the union is empty.
    """
    arr = _check_members(members)
    sd = arr.std(axis=0)
    union = (arr >= threshold).any(axis=0)
    if within is not None:
        union &= np.asarray(within).astype(bool)
    vals = sd[union]
    if vals.size == 0:
        return {k: float("nan") for k in VOXEL_STAT_NAMES}
    p5, p25, p50, p75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
    return {
        "mean": float(vals.mean()),
        "median": float(p50),
        "max": float(vals.max()),
        "min": float(vals.min()),
        "std": float(vals.std()),
        "p5": float(p5),
        "p25": float(p25),
        "p75": float(p75),
        "p95": float(p95),
    }


def ensemble_report(
    reference: np.ndarray,
    members: np.ndarray,
    spacing: Sequence[float],
    regions: np.ndarray | None,
    threshold: float = 0.5,
    compute_hd95: bool = True,
) -> dict:
    """Per-scan report: member metrics, ensemble-mean metrics, voxelwise and structural uncertainty.

    Parameters
    ----------
    reference : binary reference mask (X, Y, Z)
    members : (M, X, Y, Z) probabilities or binary masks, one per ensemble member
    spacing : voxel size in mm
    regions : label image from :func:`structdent.regions.reference_slabs`, or None (total only)
    """
    arr = _check_members(members)
    ref = np.asarray(reference).astype(bool)
    if not ref.any():
        raise ValueError("reference mask is empty")
    if arr.shape[1:] != ref.shape:
        raise ValueError("members and reference must have the same spatial shape")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    masks = arr >= threshold
    ref_s = structure_masks(ref, regions)
    ref_vol = {k: volume_ml(v, spacing) for k, v in ref_s.items()}

    member_rows = []
    for m in masks:
        s = structure_masks(m, regions)
        vols = {k: volume_ml(v, spacing) for k, v in s.items()}
        member_rows.append(
            {
                "dice": dice(m, ref),
                "hd95_mm": hd95(m, ref, spacing) if compute_hd95 else float("nan"),
                "volume_ml": vols,
                "pct_volume_diff": {
                    k: percent_volume_difference(vols[k], ref_vol[k]) for k in vols
                },
                "components": component_count(m, spacing),
            }
        )

    mean_prob = arr.mean(axis=0)
    ens_mask = mean_prob >= threshold
    ens_s = structure_masks(ens_mask, regions)
    ens_vol = {k: volume_ml(v, spacing) for k, v in ens_s.items()}

    n_m = arr.shape[0]
    # 95% prediction interval for one new draw exchangeable with the members (t, n-1 df)
    pi_mult = float(stats.t.ppf(0.975, n_m - 1) * np.sqrt(1 + 1 / n_m))
    structural = {}
    region_of = {"total": None}
    if regions is not None:
        for j in range(1, int(regions.max()) + 1):
            region_of[f"slab_{j}"] = regions == j
    for k in ref_vol:
        v = np.array([r["volume_ml"][k] for r in member_rows])
        mean, sd = float(v.mean()), float(v.std(ddof=1))
        structural[k] = {
            "reference_ml": ref_vol[k],
            "member_mean_ml": mean,
            "member_sd_ml": sd,
            "cv_pct": float(100 * sd / mean) if mean > 0 else float("nan"),
            "bias_pct_member_mean": percent_volume_difference(mean, ref_vol[k]),
            "bias_pct_ensemble_mask": percent_volume_difference(ens_vol[k], ref_vol[k]),
            "z": float((mean - ref_vol[k]) / sd) if sd > 0 else float("nan"),
            "covered_2sd": bool(abs(mean - ref_vol[k]) <= 2 * sd),
            "covered_pi95": bool(abs(mean - ref_vol[k]) <= pi_mult * sd),
            "voxelwise": voxelwise_stats(arr, threshold, region_of[k]),
        }

    dices = np.array([r["dice"] for r in member_rows])
    abs_bias = np.array([abs(r["pct_volume_diff"]["total"]) for r in member_rows])
    return {
        "n_members": int(arr.shape[0]),
        "threshold": threshold,
        "n_regions": 0 if regions is None else int(regions.max()),
        "members": member_rows,
        "ensemble": {
            "dice": dice(ens_mask, ref),
            "hd95_mm": hd95(ens_mask, ref, spacing) if compute_hd95 else float("nan"),
            "volume_ml": ens_vol,
            "components": component_count(ens_mask, spacing),
        },
        "reference": {"volume_ml": ref_vol, "components": component_count(ref, spacing)},
        "voxelwise": voxelwise_stats(arr, threshold),
        "structural": structural,
        "best_dice_member": int(dices.argmax()),
        "best_dice_member_abs_bias_pct": float(abs_bias[dices.argmax()]),
        "lowest_abs_bias_member": int(np.nanargmin(abs_bias))
        if np.isfinite(abs_bias).any()
        else -1,
        "pi95_multiplier": pi_mult,
    }
