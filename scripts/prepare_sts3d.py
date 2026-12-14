"""Down-sample the downloaded STS-3D-Tooth ROI cases to ~0.6 mm and save as .npz.

Usage: python scripts/prepare_sts3d.py [--raw data/raw] [--out data/proc] [--mm 0.6]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from structdent.io import load_case  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/proc")
    ap.add_argument("--mm", type=float, default=0.6)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for img in sorted((Path(a.raw) / "Image").glob("ROI_L_*.nii.gz")):
        name = img.name.replace(".nii.gz", "")
        image, mask, sp = load_case(img, Path(a.raw) / "Mask" / img.name, a.mm)
        np.savez_compressed(
            Path(a.out) / f"{name}.npz", image=image, mask=mask, spacing=np.array(sp)
        )
        print(name, image.shape, [round(s, 3) for s in sp])


if __name__ == "__main__":
    main()
