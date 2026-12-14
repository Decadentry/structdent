import json

import numpy as np

from structdent.cli import main
from structdent.synthetic import phantom, simulated_ensemble


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["demo"]["biased_low_spread"]["covered_2sd"] is False
    assert "Not a medical device" in out["note"]


def test_evaluate_npy(tmp_path, capsys):
    ref = phantom(seed=7)
    np.save(tmp_path / "ref.npy", ref.astype(np.uint8))
    ens = simulated_ensemble(ref, 3, seed=1)
    paths = []
    for i, m in enumerate(ens):
        p = tmp_path / f"m{i}.npy"
        np.save(p, m)
        paths.append(str(p))
    out = tmp_path / "r.json"
    code = main(
        [
            "evaluate",
            "--reference",
            str(tmp_path / "ref.npy"),
            "--members",
            *paths,
            "--spacing",
            "0.5",
            "0.5",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    text = out.read_text()
    assert "NaN" not in text
    rep = json.loads(text)
    assert rep["n_members"] == 3 and "slab_4" in rep["structural"]
    assert rep["pi95_multiplier"] > 3


def test_evaluate_errors(tmp_path, capsys):
    ref = phantom(seed=8)
    np.save(tmp_path / "ref.npy", ref.astype(np.uint8))
    np.save(tmp_path / "m.npy", ref.astype(np.float32))
    # missing spacing for npy
    try:
        main(
            [
                "evaluate",
                "--reference",
                str(tmp_path / "ref.npy"),
                "--members",
                str(tmp_path / "m.npy"),
                str(tmp_path / "m.npy"),
            ]
        )
    except SystemExit as e:
        assert "spacing" in str(e)
    # missing file
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(tmp_path / "nope.npy"),
                "--members",
                str(tmp_path / "m.npy"),
                str(tmp_path / "m.npy"),
                "--spacing",
                "1",
                "1",
                "1",
            ]
        )
        == 2
    )
    # one member only
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(tmp_path / "ref.npy"),
                "--members",
                str(tmp_path / "m.npy"),
                "--spacing",
                "1",
                "1",
                "1",
            ]
        )
        == 2
    )
    # bad extension
    (tmp_path / "x.txt").write_text("x")
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(tmp_path / "x.txt"),
                "--members",
                str(tmp_path / "m.npy"),
                str(tmp_path / "m.npy"),
                "--spacing",
                "1",
                "1",
                "1",
            ]
        )
        == 2
    )


def test_evaluate_nifti(tmp_path):
    nib = __import__("pytest").importorskip("nibabel")
    ref = phantom(seed=9).astype(np.uint8)
    aff = np.diag([0.4, 0.4, 0.4, 1.0])
    nib.save(nib.Nifti1Image(ref, aff), tmp_path / "ref.nii.gz")
    ens = simulated_ensemble(ref.astype(bool), 2, seed=2)
    for i, m in enumerate(ens):
        nib.save(nib.Nifti1Image(m, aff), tmp_path / f"m{i}.nii.gz")
    out = tmp_path / "r.json"
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(tmp_path / "ref.nii.gz"),
                "--members",
                str(tmp_path / "m0.nii.gz"),
                str(tmp_path / "m1.nii.gz"),
                "--slabs",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads(out.read_text())
    assert rep["spacing_mm"] == [0.4000000059604645] * 3 or abs(rep["spacing_mm"][0] - 0.4) < 1e-6
    assert list(rep["structural"]) == ["total"]


def test_evaluate_nifti_spacing_mismatch_and_label(tmp_path):
    nib = __import__("pytest").importorskip("nibabel")
    ref = phantom(seed=11).astype(np.uint8) * 2
    nib.save(nib.Nifti1Image(ref, np.diag([0.5, 0.5, 0.5, 1.0])), tmp_path / "ref.nii.gz")
    nib.save(nib.Nifti1Image(ref, np.diag([1.0, 1.0, 1.0, 1.0])), tmp_path / "bad.nii.gz")
    nib.save(nib.Nifti1Image(ref, np.diag([0.5, 0.5, 0.5, 1.0])), tmp_path / "ok.nii.gz")
    args = ["evaluate", "--reference", str(tmp_path / "ref.nii.gz"), "--members"]
    assert main(args + [str(tmp_path / "ok.nii.gz"), str(tmp_path / "bad.nii.gz")]) == 2
    out = tmp_path / "r.json"
    assert (
        main(
            args
            + [
                str(tmp_path / "ok.nii.gz"),
                str(tmp_path / "ok.nii.gz"),
                "--label",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["ensemble"]["dice"] == 1.0
