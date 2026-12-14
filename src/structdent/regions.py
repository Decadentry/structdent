"""Structures for read-outs: whole dentition and reference-defined axial slabs.

The released STS-3D-Tooth masks are binary (tooth vs background) and neighbouring teeth touch,
so per-tooth labels are not available, and at the working resolution a distance-transform
watershed does not separate teeth reliably. We therefore use a simple, reproducible partition:
axial slabs that each contain an equal share of the *reference* tooth volume (inferior to
superior). The partition is computed once per scan from the reference and applied unchanged to
every ensemble member, so member volumes differ only because member masks differ.
"""

from __future__ import annotations

import numpy as np


def reference_slabs(reference: np.ndarray, n_slabs: int = 4, axis: int = 2) -> np.ndarray:
    """Label image (int32, 1..n_slabs) of axial slabs with equal reference tooth volume.

    Slab boundaries are the slice indices where the cumulative reference volume along ``axis``
    is closest to each quantile; ValueError if any slab would hold no reference voxels;
    all voxels of the volume (inside and outside the mask) receive a slab label, so voxels a
    member labels outside the reference still count in the slab they fall in.
    Raises ValueError for an empty mask or n_slabs < 1.
    """
    ref = np.asarray(reference).astype(bool)
    if ref.ndim != 3:
        raise ValueError("reference must be 3D")
    if not ref.any():
        raise ValueError("reference mask is empty")
    if n_slabs < 1:
        raise ValueError("n_slabs must be >= 1")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    other = tuple(i for i in range(3) if i != axis)
    cum = np.cumsum(ref.sum(axis=other)) / ref.sum()
    # boundary = first slice of the upper slab, placed where the cumulative share is closest
    # to each quantile (ties and rounding are at slice granularity)
    bounds = [int(np.argmin(np.abs(cum - q))) + 1 for q in np.arange(1, n_slabs) / n_slabs]
    if len(set(bounds)) < len(bounds):
        raise ValueError(f"reference spans too few slices for {n_slabs} slabs")
    lab = np.searchsorted(np.array(bounds), np.arange(ref.shape[axis]), side="right") + 1
    shape = [1, 1, 1]
    shape[axis] = -1
    out = np.broadcast_to(lab.reshape(shape), ref.shape).astype(np.int32).copy()
    if any(not (ref & (out == k)).any() for k in range(1, n_slabs + 1)):
        raise ValueError(f"reference spans too few slices for {n_slabs} slabs")
    return out


def structure_masks(mask: np.ndarray, regions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return {'total': mask} plus {'slab_k': mask & (regions == k)} for each region label."""
    m = np.asarray(mask).astype(bool)
    out = {"total": m}
    if regions is not None:
        if regions.shape != m.shape:
            raise ValueError("regions and mask shapes differ")
        for k in range(1, int(regions.max()) + 1):
            out[f"slab_{k}"] = m & (regions == k)
    return out
