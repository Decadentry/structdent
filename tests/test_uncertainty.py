import numpy as np
import pytest

from structdent.analysis import bootstrap_ci, loo_r2, spearman
from structdent.regions import reference_slabs
from structdent.synthetic import phantom, simulated_ensemble
from structdent.uncertainty import VOXEL_STAT_NAMES, ensemble_report, voxelwise_stats

SP = (0.5, 0.5, 0.5)


def test_voxelwise_stats_zero_for_identical_members():
    ref = phantom()
    ens = np.stack([ref.astype(np.float32)] * 3)
    st = voxelwise_stats(ens)
    assert set(st) == set(VOXEL_STAT_NAMES)
    assert st["max"] == 0.0 and st["mean"] == 0.0


def test_voxelwise_stats_empty_union_nan():
    st = voxelwise_stats(np.zeros((2, 4, 4, 4), np.float32))
    assert all(np.isnan(v) for v in st.values())


def test_member_validation():
    ref = phantom()
    with pytest.raises(ValueError):
        voxelwise_stats(ref[None].astype(np.float32))  # one member
    with pytest.raises(ValueError):
        voxelwise_stats(np.full((2, 3, 3, 3), 1.5, np.float32))
    with pytest.raises(ValueError):
        voxelwise_stats(np.zeros((2, 3, 3), np.float32))
    bad = np.zeros((2, 3, 3, 3), np.float32)
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        voxelwise_stats(bad)


def test_report_detects_bias_with_low_spread():
    ref = phantom(seed=3)
    lab = reference_slabs(ref, 4)
    biased = simulated_ensemble(ref, 5, bias_voxels=1.0, spread=0.05, noise=0.0, seed=1)
    r = ensemble_report(ref, biased, SP, lab, compute_hd95=False)
    tot = r["structural"]["total"]
    assert tot["bias_pct_member_mean"] > 10  # outward shift inflates the volume
    assert tot["covered_2sd"] is False  # confident but wrong
    assert set(r["structural"]) == {"total", "slab_1", "slab_2", "slab_3", "slab_4"}
    assert r["n_members"] == 5 and len(r["members"]) == 5


def test_report_unbiased_is_covered_more_often():
    ref = phantom(seed=4)
    covered = {0.0: 0, 2.0: 0}
    for bias in covered:
        for s in range(10):
            ens = simulated_ensemble(ref, 8, bias_voxels=bias, spread=1.0, noise=0.0, seed=s)
            r = ensemble_report(ref, ens, SP, None, compute_hd95=False)
            covered[bias] += r["structural"]["total"]["covered_2sd"]
    assert covered[0.0] >= 5
    assert covered[0.0] > covered[2.0]


def test_report_identical_members():
    ref = phantom(seed=5)
    ens = np.stack([ref.astype(np.float32)] * 2)
    r = ensemble_report(ref, ens, SP, None)
    assert r["ensemble"]["dice"] == 1.0
    assert r["structural"]["total"]["cv_pct"] == 0.0
    assert np.isnan(r["structural"]["total"]["z"])
    assert r["structural"]["total"]["covered_2sd"] is True  # exact agreement counts as covered
    assert r["members"][0]["hd95_mm"] == 0.0


def test_report_errors():
    ref = phantom(seed=6)
    ens = simulated_ensemble(ref, 2, seed=0)
    with pytest.raises(ValueError):
        ensemble_report(ref[:-1], ens, SP, None)
    with pytest.raises(ValueError):
        ensemble_report(ref, ens, SP, None, threshold=1.0)
    with pytest.raises(ValueError):
        ensemble_report(np.zeros_like(ref), ens, SP, None)


def test_spearman_and_r2():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = 2 * x + rng.normal(scale=0.1, size=40)
    assert spearman(x, y)["rho"] > 0.9
    r = loo_r2(x, y)
    assert r["r2_in_sample"] > 0.95 and r["r2_loo"] > 0.95
    noise = loo_r2(rng.normal(size=(30, 9)), rng.normal(size=30))
    assert noise["r2_loo"] < noise["r2_in_sample"]
    assert np.isnan(spearman([1, 2], [1, 2])["rho"])
    grp = np.repeat(np.arange(10), 4)
    xg = rng.normal(size=40)
    yg = xg + rng.normal(scale=0.1, size=40)
    rg = loo_r2(xg, yg, groups=grp)
    assert rg["n_groups"] == 10 and rg["r2_loo"] > 0.9
    with pytest.raises(ValueError):
        loo_r2(xg, yg, groups=grp[:-1])
    assert np.isnan(loo_r2(np.ones((5, 9)), np.ones(5))["r2_loo"])


def test_bootstrap_ci():
    lo, hi = bootstrap_ci(np.arange(100.0))
    assert lo < 49.5 < hi
    assert all(np.isnan(bootstrap_ci([np.nan])))


def test_voxelwise_within_region_and_per_structure():
    ref = phantom(seed=10)
    lab = reference_slabs(ref, 2)
    ens = simulated_ensemble(ref, 4, spread=0.8, seed=3)
    full = voxelwise_stats(ens)
    part = voxelwise_stats(ens, within=lab == 1)
    assert np.isfinite(part["mean"]) and part != full
    none = voxelwise_stats(ens, within=np.zeros(ref.shape, bool))
    assert np.isnan(none["mean"])
    r = ensemble_report(ref, ens, SP, lab, compute_hd95=False)
    assert r["structural"]["total"]["voxelwise"] == r["voxelwise"]
    assert r["structural"]["slab_1"]["voxelwise"]["mean"] == pytest.approx(part["mean"])
