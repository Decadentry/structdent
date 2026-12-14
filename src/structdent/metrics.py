"""Overlap, surface and volume metrics for binary 3D masks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage as ndi


def _as_bool(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"expected a 3D mask, got shape {arr.shape}")
    return arr.astype(bool)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice similarity coefficient. Two empty masks give 1.0."""
    a, b = _as_bool(a), _as_bool(b)
    if a.shape != b.shape:
        raise ValueError("masks must have the same shape")
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denom)


def volume_ml(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Volume of a binary mask in millilitres (spacing in mm)."""
    m = _as_bool(mask)
    if len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("spacing must be three positive numbers (mm)")
    return float(m.sum() * float(np.prod(spacing)) / 1000.0)


def percent_volume_difference(pred_ml: float, ref_ml: float) -> float:
    """Signed percentage volume difference 100 * (pred - ref) / ref (NaN if ref is 0)."""
    if ref_ml == 0:
        return float("nan")
    return float(100.0 * (pred_ml - ref_ml) / ref_ml)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask, border_value=0)


def hd95(a: np.ndarray, b: np.ndarray, spacing: Sequence[float]) -> float:
    """Symmetric 95th-percentile Hausdorff distance (mm). NaN if either mask is empty."""
    a, b = _as_bool(a), _as_bool(b)
    if a.shape != b.shape:
        raise ValueError("masks must have the same shape")
    if not a.any() or not b.any():
        return float("nan")
    sa, sb = _surface(a), _surface(b)
    dt_b = ndi.distance_transform_edt(~sb, sampling=spacing)
    dt_a = ndi.distance_transform_edt(~sa, sampling=spacing)
    d = np.concatenate([dt_b[sa], dt_a[sb]])
    return float(np.percentile(d, 95))


def component_count(mask: np.ndarray, spacing: Sequence[float], min_ml: float = 0.01) -> int:
    """Number of 26-connected components with volume >= ``min_ml`` millilitres."""
    m = _as_bool(mask)
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3)))
    if n == 0:
        return 0
    sizes = np.bincount(lab.ravel())[1:] * float(np.prod(spacing)) / 1000.0
    return int((sizes >= min_ml).sum())
