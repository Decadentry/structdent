import numpy as np
import pytest

from structdent.regions import reference_slabs, structure_masks
from structdent.synthetic import phantom


def test_slabs_equal_reference_volume():
    ref = phantom(seed=1)
    lab = reference_slabs(ref, 4)
    assert lab.shape == ref.shape
    assert set(np.unique(lab)) == {1, 2, 3, 4}
    vols = [(ref & (lab == k)).sum() for k in range(1, 5)]
    assert sum(vols) == ref.sum()
    # each slab holds roughly a quarter (slice granularity)
    assert max(vols) / ref.sum() < 0.30 and min(vols) / ref.sum() > 0.20
    # slabs are ordered along z
    z_means = [np.nonzero(lab == k)[2].mean() for k in range(1, 5)]
    assert z_means == sorted(z_means)


def test_slabs_errors_and_single():
    with pytest.raises(ValueError):
        reference_slabs(np.zeros((5, 5, 5), bool))
    with pytest.raises(ValueError):
        reference_slabs(np.ones((5, 5, 5), bool), 0)
    assert np.all(reference_slabs(np.ones((5, 5, 5), bool), 1) == 1)
    thin = np.zeros((5, 5, 10), bool)
    thin[:, :, 4:6] = True
    with pytest.raises(ValueError):
        reference_slabs(thin, 4)
    with pytest.raises(ValueError):
        reference_slabs(thin, 2, axis=3)


def test_structure_masks():
    ref = phantom(seed=2)
    s = structure_masks(ref)
    assert list(s) == ["total"]
    lab = reference_slabs(ref, 3)
    s = structure_masks(ref, lab)
    assert list(s) == ["total", "slab_1", "slab_2", "slab_3"]
    assert sum(s[f"slab_{k}"].sum() for k in (1, 2, 3)) == s["total"].sum()
    with pytest.raises(ValueError):
        structure_masks(ref, lab[:-1])
