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

The codec is the supplied single-scale teaching approximation, not the full published RDVQ system. The report includes Aaron Emmanuel and George Mikhaiel as authors and uses the agreed course-provided simplified RDVQ scope. The final GitHub repository URL and presentation details remain before submission.
