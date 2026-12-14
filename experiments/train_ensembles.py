"""Train seed ensembles with 3-fold patient-level cross-validation on STS-3D-Tooth ROI.

Writes out-of-fold foreground probabilities (float16) for every case, member and input
condition to data/preds/<arch>/. CPU only; fixed seeds.

Usage: python experiments/train_ensembles.py --arch unet8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structdent.model import predict_volume, train_member  # noqa: E402

ARCHS = {
    "unet8": {"base": 8, "depth": 3, "epochs": 8},
    "unet16": {"base": 16, "depth": 3, "epochs": 5},
}
N_MEMBERS = 5
N_FOLDS = 3
NOISE_SD = (0.02, 0.05)  # Gaussian noise SD on the [0, 1]-scaled image (HU -1000..3095)
N_NOISE_DRAWS = 5  # noise-only baseline: member 0, independent draws at NOISE_SD[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), required=True)
    ap.add_argument("--proc", default=str(ROOT / "data" / "proc"))
    args = ap.parse_args()
    import torch

    torch.set_num_threads(2)
    cfg = ARCHS[args.arch]
    cases = sorted(p.stem for p in Path(args.proc).glob("ROI_L_*.npz"))
    data = {c: np.load(Path(args.proc) / f"{c}.npz") for c in cases}
    out = ROOT / "data" / "preds" / args.arch
    out.mkdir(parents=True, exist_ok=True)
    log = {"arch": args.arch, "config": cfg, "folds": {}, "timing_s": {}}
    for fold in range(N_FOLDS):
        test = [c for i, c in enumerate(cases) if i % N_FOLDS == fold]
        train = [c for c in cases if c not in test]
        log["folds"][fold] = test
        for m in range(N_MEMBERS):
            seed = 1000 * fold + m
            done = all((out / f"{c}_m{m}_clean.npy").exists() for c in test)
            if done:
                continue
            t = time.time()
            net = train_member(
                [data[c]["image"] for c in train],
                [data[c]["mask"] for c in train],
                seed=seed,
                base=cfg["base"],
                depth=cfg["depth"],
                epochs=cfg["epochs"],
            )
            for c in test:
                img = data[c]["image"]
                rng = np.random.default_rng(int(c[-3:]))  # same noise for every member
                np.save(
                    out / f"{c}_m{m}_clean.npy",
                    predict_volume(net, img, cfg["depth"]).astype(np.float16),
                )
                for sd in NOISE_SD:
                    noisy = img + rng.normal(0, sd, img.shape).astype(np.float32)
                    np.save(
                        out / f"{c}_m{m}_noise{sd}.npy",
                        predict_volume(net, noisy, cfg["depth"]).astype(np.float16),
                    )
                if m == 0:
                    for k in range(N_NOISE_DRAWS):
                        r2 = np.random.default_rng(10_000 + 100 * int(c[-3:]) + k)
                        noisy = img + r2.normal(0, NOISE_SD[0], img.shape).astype(np.float32)
                        np.save(
                            out / f"{c}_noisebase{k}.npy",
                            predict_volume(net, noisy, cfg["depth"]).astype(np.float16),
                        )
            log["timing_s"][f"fold{fold}_m{m}"] = round(time.time() - t, 1)
            print(
                args.arch,
                "fold",
                fold,
                "member",
                m,
                log["timing_s"][f"fold{fold}_m{m}"],
                flush=True,
            )
    (out / "train_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
