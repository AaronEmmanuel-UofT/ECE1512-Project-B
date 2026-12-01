# Reproducibility checklist

- [x] Dataset source URL and exact downloaded archive SHA256 recorded in `dataset_source.json`.
- [x] Source-group split rule, seed 1512, and all 15,768 patch paths recorded in `dataset_split_manifest.json`.
- [x] Original image bytes retained; duplicate image bytes checked during preparation.
- [x] Train/validation/test source-name groups are disjoint.
- [x] Restoration full run: all 12,335 training patches, all 1,780 validation patches; deterministic center crops for evaluation; random training crops and horizontal/vertical flips.
- [x] Restoration training Q = 10,20,30; evaluation Q = 10,15,20,25,30; qualities 15 and 25 unseen in training.
- [x] Restoration full-run crop size 128, width 32, depth 5, batch 16, 10 epochs, AdamW learning rate 0.0002, weight decay 0.0001, cosine schedule, seed 42.
- [x] Restoration checkpoint selected by validation PSNR; final evaluation uses all 1,653 test patches.
- [x] Compression grid fixed before test access: K = 64/128/256 at lambda 0.0001; lambda = 0/0.0001/0.001/0.01 at K = 256.
- [x] Compression sample budget: 1,024 train / 128 validation / 256 test; exact paths recorded in `runs/compression_study/protocol.json`.
- [x] Compression input crop 64, batch 32, width 64, latent dimension 16, one downsampling level, straight-through reconstruction, seed 1512.
- [x] Shared eight-epoch continuous warmup; CPU k-means initialized from training-only latent samples; fixed shared temperature schedule; augmentation RNG reset after each codebook initialization.
- [x] Each compression run uses 40 epochs, Adam learning rate 0.0002, gradient clipping at norm 1; hard validation MSE + lambda times estimated rate selects checkpoints.
- [x] Entropy tables use training crops only; crop/augmentation RNG reset per configuration.
- [x] PSNR is per-image RGB and averaged; SSIM Gaussian window 11, sigma 1.5, population moments, reflection padding, full-map average. Independent reference checks pass.
- [x] JPEG encoder settings: Pillow RGB, subsampling 0, optimize False. Complete file bytes are measured directly.
- [x] DNN rates include bitstream metadata and payload; latent-only and estimated rates are reported separately. Shared checkpoint/context weights are excluded from per-image BPP and sizes reported.
- [x] Codec checks cover odd dimensions, index gradients, arithmetic round trips, complete-file BPP, and rejection of mismatching decoder weights.
- [x] CPU and Apple MPS runs are distinguished in protocols. A fixed seed is not a guarantee of bitwise equality across hardware.

The controlled teaching study uses a simplified architecture. A separate frozen-weight evaluation uses the full official RDVQ architecture and pretrained checkpoints. Multi-stage large-scale training and published benchmark performance are not reproduced.

## Official frozen-weight inference

- [x] Public author source pinned to a full Git commit; device-only CPU patch included.
- [x] Three author checkpoints identified by URL, size, and SHA256; no modified neural parameters.
- [x] All 256 pre-existing test paths retained; deterministic 256-pixel center crops and original-file hashes recorded.
- [x] Same-crop JPEG and frozen teaching-baseline measurements, separate from 64-pixel training ablations.
- [x] Actual authors' rANS files retained; full-file/payload/estimated bitrate separated.
- [x] Strict checkpoint loading, all-index roundtrips, and fresh-process decoder receipts retained.
- [x] Evaluation/weight-download/plot scripts and environment requirements included; pretrained weights downloaded separately.

## Controlled official-model transmission ablation

- [x] Fixed checkpoint, all 256 prespecified images, crop protocol, metrics, coder settings, and greedy completion policy.
- [x] Only transmitted-slice count varies (12, 20, 28); all-28 baseline reused without retraining.
- [x] Exact transmitted-index checks separated from generated suffix coincidence; full file sizes counted.
- [x] Fresh-process reconstruction checks for both reduced-prefix settings.
- [x] Source-attributed original architecture schematic and regeneration script included.
