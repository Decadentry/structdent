# structdent - specification (S1, 14 Dec 2026)

## Problem
Uncertainty for medical image segmentation and reconstruction is usually reported as voxelwise
maps (per-voxel variance or entropy across an ensemble) and accuracy as overlap metrics (Dice).
Clinical read-outs are structural: the volume of a structure, the number of separate objects,
surface distances. Trautmann, Wijeratne, Ronen and Simpson (MLMI 2025; arXiv:2503.10527) showed
for accelerated brain MRI that voxelwise uncertainty statistics predict the variability (CV) and
bias of downstream structure volumes poorly (regression R^2 about 0.14-0.32), and that the model
with the best PSNR/SSIM showed the most volume bias.

## Source paper (method in our words)
Seed ensembles (11-15 members) of three reconstruction networks (U-Net, VN, RIM) on Calgary-Campinas
(5x acceleration); SynthSeg volumes on every reconstruction; voxelwise SD across members summarised
by nine statistics inside the union of segmentations; structural variability = coefficient of
variation of volumes across members; bias = % volume difference from the fully sampled reference;
correlation and regression of voxelwise statistics against CV; noise-only baseline (Gaussian noise
on fully sampled data). No public code found.

## What we build (the "edges")
- A small, tested library + CLI that takes a reference mask and an ensemble of member masks or
  probability maps (NumPy or NIfTI) and reports: member and ensemble Dice/HD95, structure volumes,
  CV, bias, z-score and +-2 SD coverage of the reference volume, nine voxelwise SD statistics,
  component counts, and whether the best-Dice member is also the least biased.
- Across-scan analysis helpers: Spearman correlations and in-sample vs leave-one-out R^2.
- Transfer of the evaluation question to dental CBCT segmentation (segmentation ensembles, not
  reconstruction): 2 architectures x 5 seeds, 3-fold patient-level CV, test-time input noise
  (SD 0.02, 0.05 of the scaled range) and a noise-only baseline (one model, 5 noise draws).
- Pre-specified questions: Q1 do voxelwise statistics predict volume CV and |bias| (Spearman,
  R^2 in-sample and LOO)? Q2 does the across-seed SD cover the reference volume (coverage of
  +-2 SD; z-scores)? Q3 is the best-Dice member the least volume-biased? Q4 model-induced vs
  noise-induced variability. Q5 how input noise changes Dice, bias, CV and voxelwise SD.

## Data and licence
STS-3D-Tooth (Wang et al., Sci Data 2025;12:117, doi:10.1038/s41597-024-04306-9), CC BY 4.0;
Zenodo 10.5281/zenodo.10597292; files fetched from the Hugging Face mirror MedOtter/STS-3D-Tooth
(also CC BY 4.0) by scripts/download_sts3d.py; never redistributed. ROI labelled subset: 22 CBCT
crops. Masks are binary teeth (label 1); a second label occupies one full slice (artefact) and
is ignored. Down-sampled by block mean to ~0.6 mm.

Structures: total tooth volume and four axial slabs holding equal shares of the reference tooth
volume (defined from the reference, applied unchanged to members). Per-tooth labels are not in
the release; an upper/lower jaw split by an axial plane was valid in only 2/22 scans (teeth in
occlusion) and a distance-transform watershed merged most teeth at 0.6 mm, so both were dropped.

## Metrics
Dice, HD95 (mm), volume (ml), % volume difference, CV % across members, z = (mean - ref)/SD,
coverage of ref within mean +- 2 SD, voxelwise SD statistics (mean, median, max, min, std,
p5, p25, p75, p95) in the union of member masks, connected components >= 0.01 ml.

## Acceptance
Tests pass (pytest, ruff) on Python 3.10-3.12; every number in README/tech note comes from
results/*.json; research and education use only.

## Repo
Name: structdent. One line: "Structural versus voxelwise uncertainty for dental CBCT segmentation
ensembles". Topics: dental-ai, oral-health, uncertainty-quantification, cbct, segmentation,
medical-imaging, ensembles, reproducibility.
