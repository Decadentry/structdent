"""Synthetic dentition phantoms and simulated ensembles (for tests, demos and teaching)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def phantom(shape=(64, 64, 48), n_teeth: int = 6, seed: int = 0) -> np.ndarray:
    """Two rows of ellipsoidal 'teeth' (lower and upper) separated by an empty gap."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(
        np.arange(shape[2]), np.arange(shape[1]), np.arange(shape[0]), indexing="ij"
    )
    m = np.zeros(shape[::-1], bool)
    for jaw, zc in ((0, shape[2] * 0.3), (1, shape[2] * 0.7)):
        for i in range(n_teeth // 2):
            xc = shape[0] * (0.2 + 0.6 * i / max(1, n_teeth // 2 - 1))
            yc = shape[1] * 0.5 + rng.normal(0, 2)
            r = np.array([4, 5, 7]) * (1 + 0.1 * rng.standard_normal(3))
            m |= ((xx - xc) / r[0]) ** 2 + ((yy - yc) / r[1]) ** 2 + ((zz - zc) / r[2]) ** 2 <= 1
        del jaw
    return np.transpose(m, (2, 1, 0))


def simulated_ensemble(
    reference: np.ndarray,
    n_members: int = 5,
    bias_voxels: float = 0.0,
    spread: float = 0.5,
    noise: float = 0.05,
    seed: int = 0,
) -> np.ndarray:
    """Probability maps from a signed-distance model.

    ``bias_voxels`` shifts every member's boundary outwards (positive) or inwards; ``spread``
    is the SD of a member-specific boundary shift; ``noise`` is voxelwise logit noise.
    """
    rng = np.random.default_rng(seed)
    ref = reference.astype(bool)
    sdf = ndi.distance_transform_edt(~ref) - ndi.distance_transform_edt(ref)
    out = []
    for _ in range(n_members):
        shift = bias_voxels + rng.normal(0, spread)
        logit = -(sdf - shift) * 3 + rng.normal(0, noise * 10, ref.shape)
        out.append(1 / (1 + np.exp(-logit)))
    return np.stack(out).astype(np.float32)
