"""Command-line interface: ``structdent evaluate`` and ``structdent demo``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from structdent.regions import reference_slabs
from structdent.synthetic import phantom, simulated_ensemble
from structdent.uncertainty import ensemble_report

DISCLAIMER = "Research and education use only. Not a medical device."


def _load(path: str) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix == ".npy":
        return np.load(p), None
    if p.name.endswith((".nii", ".nii.gz")):
        try:
            import nibabel as nib
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("reading NIfTI needs nibabel: pip install structdent[nifti]") from exc
        img = nib.load(str(p))
        return np.asarray(img.dataobj), tuple(float(s) for s in img.header.get_zooms()[:3])
    raise ValueError(f"unsupported file type: {path} (use .npy, .nii or .nii.gz)")


def _clean(o):
    """Recursively convert NumPy scalars and NaN/inf to JSON-safe values (NaN -> null)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def cmd_evaluate(args: argparse.Namespace) -> int:
    if args.slabs < 0:
        raise ValueError("--slabs must be >= 0")
    ref, sp = _load(args.reference)
    members = []
    for m in args.members:
        arr, msp = _load(m)
        if sp is None:
            sp = msp
        elif msp is not None and not np.allclose(msp, sp, rtol=1e-3, atol=1e-4):
            raise ValueError(f"voxel size of {m} {msp} differs from the reference {sp}")
        arr = np.asarray(arr)
        if args.label is not None and np.issubdtype(arr.dtype, np.integer):
            arr = arr == args.label
        members.append(arr.astype(np.float32))
    spacing = tuple(args.spacing) if args.spacing else sp
    if spacing is None:
        raise ValueError("--spacing is required when no input is NIfTI")
    ref = np.asarray(ref) == args.label if args.label is not None else np.asarray(ref) > 0
    regions = reference_slabs(ref, args.slabs) if args.slabs > 0 else None
    rep = ensemble_report(ref, np.stack(members), spacing, regions, threshold=args.threshold)
    rep["spacing_mm"] = list(spacing)
    rep["note"] = DISCLAIMER
    text = json.dumps(_clean(rep), indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    ref = phantom(seed=args.seed)
    spacing = (0.5, 0.5, 0.5)
    regions = reference_slabs(ref, 4)
    rows = {}
    for name, bias, spread in (("unbiased_low_spread", 0.0, 0.3), ("biased_low_spread", 1.0, 0.1)):
        ens = simulated_ensemble(ref, 5, bias_voxels=bias, spread=spread, seed=args.seed)
        r = ensemble_report(ref, ens, spacing, regions, compute_hd95=False)
        rows[name] = {
            "ensemble_dice": round(r["ensemble"]["dice"], 3),
            "total_bias_pct": round(r["structural"]["total"]["bias_pct_member_mean"], 2),
            "total_cv_pct": round(r["structural"]["total"]["cv_pct"], 2),
            "covered_2sd": r["structural"]["total"]["covered_2sd"],
            "voxel_sd_mean": round(r["voxelwise"]["mean"], 4),
        }
    print(json.dumps(_clean({"demo": rows, "note": DISCLAIMER}), indent=2, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="structdent", description=__doc__ + " " + DISCLAIMER)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="report voxelwise vs structural uncertainty for one scan")
    e.add_argument("--reference", required=True, help="reference mask (.nii/.nii.gz/.npy)")
    e.add_argument("--members", nargs="+", required=True, help=">= 2 member masks/probabilities")
    e.add_argument("--spacing", nargs=3, type=float, help="voxel size in mm (needed for .npy)")
    e.add_argument(
        "--label",
        type=int,
        help="label value of the structure in the reference (and in integer-typed members); "
        "default: any value > 0 in the reference",
    )
    e.add_argument("--slabs", type=int, default=4, help="axial slabs (0 = total only)")
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--out", help="write JSON here instead of stdout")
    e.set_defaults(func=cmd_evaluate)
    d = sub.add_parser("demo", help="synthetic example: biased but confident vs unbiased ensemble")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
