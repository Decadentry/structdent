import numpy as np
import pytest

from structdent.metrics import (
    component_count,
    dice,
    hd95,
    percent_volume_difference,
    volume_ml,
)


def cube(shape=(20, 20, 20), lo=5, hi=15):
    m = np.zeros(shape, bool)
    m[lo:hi, lo:hi, lo:hi] = True
    return m


def test_dice_identical_and_disjoint():
    a = cube()
    assert dice(a, a) == 1.0
    b = np.zeros_like(a)
    b[0:2, 0:2, 0:2] = True
    assert dice(a, b) == 0.0
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_dice_half_overlap():
    a = np.zeros((10, 10, 10), bool)
    b = np.zeros_like(a)
    a[:4] = True
    b[2:6] = True
    assert dice(a, b) == pytest.approx(0.5)


def test_volume_ml_and_pct():
    m = cube()  # 1000 voxels
    assert volume_ml(m, (1, 1, 1)) == pytest.approx(1.0)
    assert volume_ml(m, (0.5, 0.5, 0.5)) == pytest.approx(0.125)
    assert percent_volume_difference(1.1, 1.0) == pytest.approx(10.0)
    assert np.isnan(percent_volume_difference(1.0, 0.0))
    with pytest.raises(ValueError):
        volume_ml(m, (1, 1))
    with pytest.raises(ValueError):
        volume_ml(m, (1, 0, 1))


def test_hd95_shift():
    a = cube()
    b = np.roll(a, 2, axis=0)
    d = hd95(a, b, (1, 1, 1))
    assert 1.0 <= d <= 2.0 + 1e-9
    assert hd95(a, a, (1, 1, 1)) == 0.0
    assert np.isnan(hd95(a, np.zeros_like(a), (1, 1, 1)))
    # anisotropic spacing scales the distance
    assert hd95(a, b, (2, 1, 1)) == pytest.approx(2 * d)


def test_shape_errors():
    with pytest.raises(ValueError):
        dice(np.zeros((3, 3, 3)), np.zeros((3, 3, 4)))
    with pytest.raises(ValueError):
        dice(np.zeros((3, 3)), np.zeros((3, 3)))


def test_component_count():
    m = np.zeros((30, 30, 30), bool)
    m[2:6, 2:6, 2:6] = True
    m[20:25, 20:25, 20:25] = True
    m[12, 12, 12] = True  # tiny speck
    assert component_count(m, (1, 1, 1), min_ml=0.01) == 2
    assert component_count(m, (1, 1, 1), min_ml=0.0) == 3
    assert component_count(np.zeros_like(m), (1, 1, 1)) == 0
