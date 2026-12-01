# Completed experiment results

## Restoration: all 1,653 held-out patches

| Q | JPEG PSNR | CNN PSNR | PSNR gain | JPEG SSIM | CNN SSIM |
|---:|---:|---:|---:|---:|---:|
| 10 | 26.24 | 28.66 | 2.42 | 0.7807 | 0.8478 |
| 15 | 27.77 | 30.21 | 2.44 | 0.8223 | 0.8808 |
| 20 | 28.83 | 31.15 | 2.33 | 0.8473 | 0.8976 |
| 25 | 29.62 | 31.80 | 2.19 | 0.8646 | 0.9081 |
| 30 | 30.22 | 32.26 | 2.04 | 0.8774 | 0.9148 |

## Compression: fixed 256-patch held-out sample

| K | Rate weight | Complete BPP | Latent BPP | PSNR | SSIM |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.0001 | 1.523 | 1.211 | 32.31 | 0.9262 |
| 64 | 0.0001 | 1.245 | 0.933 | 31.40 | 0.9141 |
| 128 | 0.0001 | 1.358 | 1.046 | 31.85 | 0.9208 |
| 256 | 0 | 1.526 | 1.214 | 32.43 | 0.9257 |
| 256 | 0.001 | 1.428 | 1.116 | 32.26 | 0.9242 |
| 256 | 0.01 | 1.141 | 0.829 | 31.24 | 0.9117 |

All JPEG comparisons use the same clean crops within each experiment. Complete DNN and JPEG files include their headers. Shared checkpoint/context bytes are excluded and reported separately.

The training ablations use the supplied single-scale teaching approximation. The separate official pretrained evaluation below uses the full architecture and actual authors' coder; it does not repeat published training.

## Official pretrained RDVQ: identical 256 center crops

| Author checkpoint | Complete BPP | PSNR | SSIM |
|---|---:|---:|---:|
| lam_0.8_tau_0.01.pt | 0.0503 | 19.50 | 0.5268 |
| lam_4.8_tau_0.1.pt | 0.0353 | 18.84 | 0.4852 |
| lam_12_tau_0.1.pt | 0.0139 | 16.79 | 0.3543 |

All 768 actual saved streams recover all 336 latent indices exactly. One additional fresh-process decode per checkpoint reproduces the floating reconstruction exactly. All 28 slices are transmitted. Full-file bitrate includes 21 header bytes; each shared author checkpoint is approximately 1.008 GB and is excluded from per-image BPP. This is frozen-weight inference, without retraining.

Same-crop JPEG and teaching-baseline results, plus payload/estimated rates, are recorded in `runs/official_rdvq/aggregate_summary.json`. The official models operate below the measured JPEG rate range; no matched-rate superiority or extrapolated BD-rate is claimed. These 256-pixel results must not be combined with the earlier 64-pixel training ablations.

## Controlled official-model transmitted-slice ablation

One fixed author checkpoint (`lam_4.8_tau_0.1.pt`), all 256 prespecified center crops, fixed greedy completion, and unchanged entropy coder/metrics. Only transmitted-slice count changes.

| Slices | Transmitted indices | Generated indices | Complete BPP | PSNR | SSIM |
|---:|---:|---:|---:|---:|---:|
| 12 | 80 | 256 | 0.0057 | 14.83 | 0.3341 |
| 20 | 208 | 128 | 0.0216 | 16.92 | 0.3973 |
| 28 | 336 | 0 | 0.0353 | 18.84 | 0.4852 |

All 512 new files decode their transmitted indices exactly; omitted suffix indices are generated, not losslessly recovered. Each reduced-prefix setting additionally passes fresh-process floating reconstruction verification. The existing all-28-slice baseline is reused. Generated suffix coincidence with encoder indices is 14.1% (12 slices) and 16.9% (20 slices), demonstrating why generated detail must not be described as recovered tissue structure.

The final report uses IEEE double-column conference style, with the body starting at the abstract and includes a source-attributed architecture schematic.

## Explicit objective-weight analysis

The fixed-K=256 lambda sweep (0, 0.0001, 0.001, 0.01) is analyzed separately in the report. Raising lambda from 0 to 0.01 reduces complete-file BPP by 25.2%, from 1.526 to 1.141, at a PSNR reduction from 32.43 to 31.24 dB and SSIM reduction from 0.9257 to 0.9117. Lambda 0.001 saves 6.2% of file bits relative to 0.0001 with a 0.06 dB PSNR reduction. The report explains the different estimated, payload, and complete-file trends and the slight non-monotonic SSIM response at weak regularization. `build_lambda_analysis.py` recomputes these findings from the existing trained runs; no new training is claimed.
