structdent v1.0.0: structural versus voxelwise uncertainty for dental CBCT segmentation ensembles.

- Library and CLI (`structdent evaluate`, `structdent demo`) reporting, for an ensemble of segmentations:
  Dice/HD95, structure volumes, across-member CV, bias against a reference, 95% prediction-interval and
  ±2 SD coverage, nine voxelwise SD statistics (overall and per structure), component counts.
- Study on 22 public STS-3D-Tooth CBCT scans (CC BY 4.0; fetched by script): two 2D U-Nets x 5 seeds,
  3-fold cross-validation by scan, test-time noise and a noise-only baseline. Clean data: ensemble Dice
  0.890 / 0.886; median |total-volume bias| 12.5% / 11.2% vs median across-seed CV 4.0% / 4.8%; reference
  inside the 95% PI in 12 / 22 scans. Voxelwise SD tracked volume CV (Spearman 0.78 / 0.84) but not |bias|
  (0.28 / 0.25).
- Technical note (PDF attached).
- Follows the evaluation question of Trautmann, Wijeratne, Ronen and Simpson (MLMI 2025,
  doi:10.1007/978-3-032-09513-8_49); independent work, not endorsed by the authors.

Research and education use only. Not a medical device.
