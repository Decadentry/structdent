"""Loading and down-sampling of STS-3D-Tooth ROI volumes (needs nibabel)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

TOOTH_LABEL = 1  # other labels in the released masks are a single full-slice artefact
FULL_SLICE_FRACTION = 0.5


def _block_reduce(a: np.ndarray, factors: tuple[int, int, int]) -> np.ndarray:
    fx, fy, fz = factors
    x, y, z = (a.shape[0] // fx) * fx, (a.shape[1] // fy) * fy, (a.shape[2] // fz) * fz
    a = a[:x, :y, :z]
    return a.reshape(x // fx, fx, y // fy, fy, z // fz, fz).mean(axis=(1, 3, 5))


def downsample_case(
    image: np.ndarray, mask: np.ndarray, spacing: tuple[float, float, float], target_mm: float
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Block-mean down-sampling to roughly ``target_mm`` voxels.

    Image intensities are clipped to [-1000, 3095] and scaled to [0, 1]. The mask is the
    tooth label (1) only, with axial slices where the label covers > 50% of the slice cleared
    (annotation artefact); a down-sampled voxel is tooth when >= 50% of its sub-voxels are.
    """
    if image.shape != mask.shape:
        raise ValueError("image and mask shapes differ")
    factors = tuple(max(1, int(round(target_mm / s))) for s in spacing)
    img = (np.clip(image.astype(np.float32), -1000, 3095) + 1000) / 4095.0
    tooth = mask == TOOTH_LABEL
    # Artefact: whole axial slices carrying the tooth label (ROI_L_001 slices 217-218).
    # A tooth cannot fill more than half of an axial slice of the crop, so such slices are cleared.
    full = tooth.mean(axis=(0, 1)) > FULL_SLICE_FRACTION
    tooth = tooth.copy()
    tooth[:, :, full] = False
    tooth = tooth.astype(np.float32)
    img_d = _block_reduce(img, factors).astype(np.float32)
    m_d = _block_reduce(tooth, factors) >= 0.5
    new_sp = tuple(float(s * f) for s, f in zip(spacing, factors, strict=True))
    return img_d, m_d, new_sp


def load_case(image_path: str | Path, mask_path: str | Path, target_mm: float = 0.6):
    """Load one ROI case and down-sample it. Returns (image, mask, spacing)."""
    import nibabel as nib

    img = nib.load(str(image_path))
    msk = nib.load(str(mask_path))
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return downsample_case(np.asarray(img.dataobj), np.asarray(msk.dataobj), spacing, target_mm)
