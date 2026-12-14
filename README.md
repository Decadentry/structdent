# structdent

[![tests](https://github.com/Decadentry/structdent/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/structdent/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25211890.svg)](https://doi.org/10.5281/zenodo.25211890)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Structural versus voxelwise uncertainty for dental CBCT segmentation ensembles.**
A small Python library and command-line tool that takes a reference mask and an ensemble of
segmentations (masks or probability maps) and reports, side by side, the usual voxelwise
uncertainty (per-voxel SD across members) and the structural read-outs a clinician or a
downstream analysis actually uses: structure volumes, their spread across members (CV), their
bias against the reference, whether the ensemble spread covers the reference, component counts,
Dice and HD95. It comes with a cohort study of seed ensembles on public dental CBCT data.

> Research and education use only. Not a medical device.

## Why

Trautmann, Wijeratne, Ronen and Simpson asked whether voxelwise uncertainty maps are useful
surrogates for the structural uncertainty that matters downstream
([MLMI 2025, doi:10.1007/978-3-032-09513-8_49](https://doi.org/10.1007/978-3-032-09513-8_49);
[arXiv:2503.10527 v2](https://arxiv.org/abs/2503.10527v2), August 2025, which we read). In that version,
seed ensembles of U-Net, variational-network and RIM reconstructions of 5x accelerated brain MRI
(Calgary-Campinas) were segmented with SynthSeg; nine statistics of the voxelwise SD predicted the
across-member coefficient of variation (CV) of structure volumes poorly (regression R² about
0.14-0.32), model-induced variation exceeded noise-induced variation, and the RIM, with the best
PSNR/SSIM and the least variance, showed the most volume bias. (The first arXiv version, February
2025, used a different set of models and analyses.)

Dental AI papers almost always report overlap (Dice) and, when they report uncertainty at all,
voxelwise maps. structdent carries the same question to dental CBCT segmentation and packages the
evaluation so it can be applied to any ensemble. It is independent work (no public code from the
paper was found) and is not endorsed by the paper's authors.

## Install

```bash
pip install "structdent[nifti] @ git+https://github.com/Decadentry/structdent"
structdent demo      # synthetic phantom, no data needed
```

## Quick start

```bash
# one scan: reference mask + >= 2 ensemble members (NIfTI or .npy)
structdent evaluate --reference ref.nii.gz --members m0.nii.gz m1.nii.gz m2.nii.gz --out report.json
# .npy inputs need the voxel size; --slabs 0 reports the total volume only
structdent evaluate --reference ref.npy --members m0.npy m1.npy m2.npy --spacing 0.6 0.6 0.6 --slabs 4
# integer label maps: --label picks the structure (reference and integer-typed members)
```

The JSON report writes missing values (for example a CV with zero mean) as `null`.

```python
from structdent import ensemble_report, reference_slabs
rep = ensemble_report(ref_mask, members, spacing=(0.6, 0.6, 0.6), regions=reference_slabs(ref_mask, 4))
rep["structural"]["total"]   # reference_ml, member_mean_ml, member_sd_ml, cv_pct, bias_pct_*, z, covered_pi95, covered_2sd, voxelwise
rep["voxelwise"]             # nine statistics of the per-voxel SD inside the union of member masks
```

## What it does

| Module | Content |
|---|---|
| `metrics` | Dice, HD95 (mm, symmetric 95th percentile of surface distances), volume (ml), % volume difference, connected components >= 0.01 ml |
| `regions` | `reference_slabs`: axial slabs that each hold an equal share of the *reference* tooth volume; computed once per scan and applied unchanged to every member |
| `uncertainty` | `voxelwise_stats` (mean, median, max, min, std, p5, p25, p75, p95 of the per-voxel SD inside the union of member masks, optionally within a structure); `ensemble_report` (member and ensemble-mean Dice/HD95, structure volumes, CV, bias, z = (mean - reference)/SD, coverage of the reference by the 95% prediction interval and by mean ± 2 SD, per-structure voxelwise statistics, whether the best-Dice member is the least biased) |
| `analysis` | Spearman correlations; in-sample and leave-one-(group)-out R² of a ridge model; bootstrap CIs |
| `synthetic` | ellipsoid "dentition" phantom and simulated ensembles with controlled bias and spread |
| `model`, `io` | small slice-wise 2D U-Net for CPU ensembles; STS-3D-Tooth loading and down-sampling |
| `cli` | `structdent evaluate`, `structdent demo` |

## Study: seed ensembles on STS-3D-Tooth

**Data.** STS-3D-Tooth ROI subset (Wang et al., [Sci Data 2025;12:117](https://doi.org/10.1038/s41597-024-04306-9);
CC BY 4.0; [Zenodo 10.5281/zenodo.10597292](https://doi.org/10.5281/zenodo.10597292)): 22 labelled CBCT
crops of partial dental arches with expert tooth masks (native voxels 0.156 x 0.156 x 0.150 mm; two crops 0.078 mm in-plane). `scripts/download_sts3d.py` fetches them
(about 1.4 GB, not redistributed here); `scripts/prepare_sts3d.py` down-samples to about 0.6 mm.
The released masks are binary (tooth vs background); a second label marks one full artefact slice
and is ignored, and two full slices labelled tooth in ROI_L_001 (slices 217-218) are cleared.

**Models.** Two 2D U-Nets (base 8 channels / 8 epochs, "unet8"; base 16 / 5 epochs, "unet16"),
5 seeds each (seed changes initialisation, slice order and flips), 3-fold cross-validation by scan
(the release does not say whether two crops can come from one patient), so every scan is predicted
by models that never saw it. Sizes and epochs were fixed in advance by the CPU time budget, not
tuned on results. CPU only.

**Structures.** Total tooth volume and four axial slabs with (as nearly as slice granularity allows) equal reference volume. Per-tooth
labels are not in the release; an upper/lower split at an axial plane was valid in only 2 of 22
scans (teeth in occlusion) and a distance-transform watershed merged most teeth at 0.6 mm, so
both were dropped before any results were computed.

**Conditions.** Clean input; Gaussian input noise SD 0.02 and 0.05 (on the [0, 1]-scaled
intensity range, same noise for all members); noise-only baseline (one model, five noise draws
at SD 0.02), mirroring the paper's noise baseline.

Run: `python experiments/train_ensembles.py --arch unet8` (and `--arch unet16`; about 35 and
45 min on 2 CPU cores), then `python experiments/analyse.py` -> `results/summary.json`,
`results/per_scan.json`, `docs/figures/`.

### Results (22 scans; all numbers from `results/summary.json`)

| Setting | Ensemble Dice (95% CI) | Total volume CV across seeds, median | Total volume bias, mean (95% CI) | abs. bias, median | Reference inside 95% PI / inside mean ± 2 SD |
|---|---|---|---|---|---|
| unet8, clean | 0.890 (0.88-0.90) | 4.0% | +4.1% (-1.9 to +10.0) | 12.5% | 12 / 22 · 5 / 22 |
| unet16, clean | 0.886 (0.875-0.898) | 4.8% | +1.5% (-5.1 to +8.1) | 11.2% | 12 / 22 · 9 / 22 |
| unet8, noise 0.05 | 0.817 (0.789-0.843) | 6.7% | +36.5% (+24.9 to +47.6) | 34.3% | 10 / 22 · 7 / 22 |
| unet16, noise 0.05 | 0.812 (0.777-0.843) | 10.0% | +34.7% (+20.9 to +48.9) | 28.3% | 13 / 22 · 9 / 22 |
| unet8, noise-only baseline | 0.873 | 0.17% | +10.2% (+3.7 to +16.4) | 15.6% | 2 / 22 · 2 / 22 |
| unet16, noise-only baseline | 0.863 | 0.19% | +7.3% (-1.3 to +15.7) | 16.4% | 0 / 22 · 0 / 22 |

Bias CIs are percentile bootstrap intervals over scans (2,000 resamples); regressions use ridge 1e-3 on standardised features. Bias is the member-mean volume against the reference (the volume of the ensemble-mean mask gives
+3.1% / +1.2% on clean data). The 95% prediction interval (PI) treats the reference as one more draw
exchangeable with the 5 members: mean ± t(0.975, 4)·√(1 + 1/5)·SD = mean ± 3.04 SD; ± 2 SD is shown
for comparison (nominal coverage about 86% under the same assumption).

1. **The ensemble spread is smaller than the structural error.** On clean data the median absolute
   total-volume bias (12.5% / 11.2%) is 3.1 / 2.3 times the median across-seed CV (4.0% / 4.8%); the median
   |bias| / SD is 2.9 / 2.7, and the reference volume falls inside the 95% PI in only 12 / 22 scans
   for both architectures (5 / 22 and 9 / 22 inside ± 2 SD). Per scan the bias is positive and
   negative, so the near-zero mean bias hides errors of ±20% and more
   (`docs/figures/bias_in_sd_units.png`).
2. **Voxelwise SD tracks variability better than bias.** The mean voxelwise SD correlates with the
   across-seed CV of total volume (Spearman 0.78 / 0.84, p < 0.001) but not clearly with the
   absolute total bias (0.28, p = 0.20 / 0.25, p = 0.26); CV and |bias| are themselves weakly related
   (0.30 / 0.24). With statistics computed inside each slab, the nine voxelwise statistics predict
   slab CV out of sample (leave-one-scan-out R² 0.82 / 0.79) but slab |bias| hardly at all
   (0.11 / 0.01; in-sample 0.38 / 0.49), although the pooled slab-level rank correlation with |bias|
   is moderate (0.47 / 0.51; 4 non-independent slabs per scan, so its p-value is optimistic). For the
   total volume, the nine-statistic regression does not hold up out of sample even for CV
   (leave-one-out R² 0.25 / -0.01 vs in-sample 0.72 / 0.78): nine correlated statistics are too many
   for 22 scans. The pattern is not uniform across conditions: at noise SD 0.02, unet16 predicts slab
   |bias| moderately (leave-one-scan-out R² 0.52), and at noise SD 0.05 the unet8 slab-CV model fails
   (-0.19). For segmentation ensembles a link to *variability* is expected, because member volume
   differences are sums of voxel disagreements (and the union region grows with disagreement); the
   bias shared by all members is what the voxelwise map cannot show.
3. **Model-induced variability dominates noise-induced variability**, as in the paper: median
   total-volume CV 4.0% / 4.8% across seeds vs 0.17% / 0.19% across noise draws for one model,
   larger in all 22 scans for both architectures.
4. **Input noise inflates volumes.** At noise SD 0.05, Dice falls to 0.82 / 0.81 and total volume is
   over-estimated by about +35% on average; the median voxelwise SD rises (0.073 -> 0.128 for unet8)
   and correlates with |bias| (0.76 / 0.62). By design, all members see the same noise realisation.
5. **Best Dice and least bias.** The seed with the highest Dice was also the least volume-biased in
   16 / 22 scans for unet8 and 6 / 22 for unet16 on clean data (13 and 17 / 22 for unet16 under noise).
   Dice and volume error are mechanically linked, so 1 in 5 is not the right null and we draw no
   conclusion about architectures from these counts.
6. **Post hoc patterns in the bias.** The per-scan bias rises with the scan's position in the release
   (Spearman 0.52 / 0.53, p = 0.013 / 0.012) and falls with reference volume (-0.43, p = 0.045 /
   -0.38, p = 0.085): small references tend to be over-segmented and large ones under-segmented.
   Annotation style that differs across the release and shrinkage of the models towards a typical
   volume are both possible explanations; we did not test them.

**Comparison with the paper.** We reproduce two of its findings in a different setting: structural
bias is largely invisible to voxelwise uncertainty, and model-induced variation exceeds
noise-induced variation. For structural *variability* the result differs: per-structure voxelwise
statistics predicted slab-volume CV well here on clean data, while the paper found voxelwise
statistics poor predictors of volume CV; at the total-volume level our nine-statistic model also
failed out of sample. The settings differ (reconstruction ensembles followed by a fixed segmenter vs
segmentation ensembles measured directly; brain MRI vs dental CBCT; 11-15 vs 5 members; 20 vs 22
scans), so this is an extension, not a replication.

## Limitations

- 22 scans from one public source; small, briefly trained CPU U-Nets (5-8 epochs, Dice about 0.89), far
  from state-of-the-art tooth segmentation, so the shared bias may partly reflect under-fitting (untested on
  well-converged models); five members per ensemble; seed ensembles only (no MC dropout, no test-time
  augmentation).
- Volumes come from masks down-sampled to about 0.6 mm (a voxel is tooth when at least half of its
  sub-voxels are) and from a fixed 0.5 probability threshold; partial-volume effects at tooth
  surfaces and the threshold choice shift absolute volumes (no sensitivity analysis yet).
- The crops show partial arches: 14 of 22 references touch the crop boundary, so structures are
  truncated by the field of view.
- Structures are geometric slabs of a binary mask, not anatomical teeth. The outer slabs (1 and 4)
  also collect any false positives above or below the reference extent, which partly explains their
  larger CV and bias. Per-tooth volumes would be the clinically natural read-out.
- The reference is one consensus annotation; see finding 6 for bias patterns that may reflect
  annotation style.
- Slab rows from one scan are not independent; R² uses leave-one-scan-out, but pooled correlation
  p-values are optimistic. Many tests across six settings, no multiplicity correction: read p-values
  as descriptive. Regressions with nine correlated statistics on 22 scans are unstable.
- The noise-only baseline uses one model per fold (member 0) and noise SD 0.02 only.
- The voxelwise SD uses the population SD across members (ddof 0); volume SDs use ddof 1.

## Intended use

Evaluation and teaching: checking whether an ensemble's uncertainty says anything about the
structural quantities a study reports. Not for clinical use, not a medical device.

## How to cite

Software: Boustani Hezarani H. structdent: structural versus voxelwise uncertainty for dental CBCT
segmentation ensembles. Version 1.0.0. Zenodo; 2026. doi:[10.5281/zenodo.25211891](https://doi.org/10.5281/zenodo.25211891)
(all versions: [10.5281/zenodo.25211890](https://doi.org/10.5281/zenodo.25211890); see `CITATION.cff`).
Technical note: [doi:10.5281/zenodo.25211950](https://doi.org/10.5281/zenodo.25211950) (also `docs/technical_note.pdf`).

Please also cite the source paper:
Trautmann LLC, Wijeratne PA, Ronen I, Simpson IJA. Evaluating structural uncertainty in accelerated
MRI: are voxelwise measures useful surrogates? MLMI 2025, LNCS. doi:10.1007/978-3-032-09513-8_49.
Data: Wang Y, et al. A multi-modal dental dataset for semi-supervised deep learning image
segmentation. Sci Data 2025;12:117. doi:10.1038/s41597-024-04306-9.

## Acknowledgements

The evaluation design follows Trautmann, Wijeratne, Ronen and Simpson (2025). Data: STS-3D-Tooth
(Wang et al., 2025), CC BY 4.0. Copyright Hossein Boustani Hezarani / Decadentry, MIT licence.
