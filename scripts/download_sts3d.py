"""Download the labelled ROI subset of STS-3D-Tooth (22 CBCT crops + masks, ~1.4 GB).

Dataset: Wang et al., Scientific Data 2025;12:117 (doi:10.1038/s41597-024-04306-9).
Licence: CC BY 4.0 (Zenodo record 10.5281/zenodo.10597292). Files are fetched from the
Hugging Face mirror MedOtter/STS-3D-Tooth (same licence). They are NOT redistributed in this
repository; please cite the dataset paper when you use them.

Usage: python scripts/download_sts3d.py [--out data/raw]
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/MedOtter/STS-3D-Tooth/resolve/main/ROI/Labeled"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n", type=int, default=22)
    a = ap.parse_args()
    print("STS-3D-Tooth (CC BY 4.0) - Wang et al., Sci Data 2025;12:117. Not redistributed.")
    for i in range(1, a.n + 1):
        for kind in ("Mask", "Image"):
            name = f"ROI_L_{i:03d}.nii.gz"
            dest = Path(a.out) / kind / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(5):
                try:
                    urllib.request.urlretrieve(f"{BASE}/{kind}/{name}", dest)
                    break
                except OSError as exc:
                    print(f"retry {attempt + 1} for {name}: {exc}")
                    time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit(f"failed to download {kind}/{name}")
        print("ok", i)


if __name__ == "__main__":
    main()
