# Rubric coverage map

| Rubric area | Evidence in report and package |
|---|---|
| Introduction and literature (20) | Section I: JPEG quality/artifacts, fixed restoration bitrate, learned codec components, Ballé/Minnen/ELIC/RDVQ motivations, mechanisms and limitations. |
| Restoration (20) | Section III: residual architecture, L1 training, PSNR/SSIM definition in II, required five-quality test table, curves and two representative reconstruction figures. `runs/restoration_full`. |
| Compression (30) | Section IV: explicit published-versus-course scope table, encoder/codebook/indices/decoder, soft assignment and straight-through equations, rate/distortion gradients, deployment discrepancy, actual decoding checks. |
| Evaluation and ablations (30) | Section V: identical test crops/JPEG settings, full-file BPP, JPEG reference table, full and zoomed RD curves, controlled K and rate-weight families, decoded montages, quantified results and limitations. `runs/compression_study`. |
| Delivery and reproducibility | IEEE PDF, repository URL, README, exact splits/configurations/seeds, dataset download/checksum, selected models, metric and codec checks. |

Coverage is evidence of addressed topics, not a grade guarantee. The course-simplified RDVQ scope is explicitly disclosed; the full published architecture is not implemented. Private-repository access and presentation arrangements require final administrative attention.
